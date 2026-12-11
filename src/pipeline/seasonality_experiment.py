from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FeatureConfig, PipelineConfig
from .data import load_dataset
from .importance_experiment import SELECTED_RUNS
from .run import run
from .seasonality import SEOUL_LATITUDE, WARMTH, add_seasonality, meteorological_season
from .validation import chronological_split, make_time_series_cv

SNAPSHOT = Path("results/reference/seasonality.json")
_SEMANTIC = {"season_warmth": True, "transition_season": True}
VARIANTS = {
    "control": {},
    "drop_season": {"include_seasons": False},
    "drop_month": {"month": False},
    "drop_both": {"include_seasons": False, "month": False},
    "warmth_add": {"season_warmth": True},
    "warmth_replace": {"season_warmth": True, "include_seasons": False},
    "transition_add": {"transition_season": True},
    "transition_replace": {"transition_season": True, "include_seasons": False},
    "semantic_add": _SEMANTIC,
    "semantic_replace": _SEMANTIC | {"include_seasons": False},
    "semantic_no_month": _SEMANTIC | {"include_seasons": False, "month": False},
    "similarity_add": {"season_similarity": True},
    "similarity_replace": {"season_similarity": True, "include_seasons": False},
    "similarity_no_month": {"season_similarity": True, "include_seasons": False, "month": False},
    "daylight_add": {"daylight_hours": True},
    "daylight_replace": {"daylight_hours": True, "month": False},
    "progress_add": {"season_progress": True},
    "progress_replace": {"season_progress": True, "month": False},
}


def _diagnostics(train: pd.DataFrame, validation: pd.DataFrame, config: PipelineConfig) -> dict:
    features = FeatureConfig(
        season_warmth=True, transition_season=True, season_similarity=True,
        daylight_hours=True, season_progress=True,
    )
    by_split = {}
    frames = {}
    for name, part in (("train", train), ("validation", validation)):
        actual = part["seasons"]
        if not actual.eq(meteorological_season(part["date"])).all():
            raise ValueError(f"{name}: метки CSV отличаются от календарного правила")
        frames[name] = pd.DataFrame(add_seasonality(part, features))
        by_split[name] = {
            "season_counts": actual.value_counts().to_dict(),
            "distribution": frames[name]
            .describe(percentiles=[.05, .5, .95]).drop(index=["count", "std"]).to_dict(),
        }
    histograms = {}
    for column in frames["train"].columns:
        edges = np.histogram_bin_edges(pd.concat([part[column] for part in frames.values()]), bins=24)
        histograms[column] = {
            "edges": edges.tolist(),
            **{name: np.histogram(frame[column], bins=edges)[0].tolist()
               for name, frame in frames.items()},
        }

    dates = pd.Series(pd.date_range("2020-01-15", periods=12, freq=pd.DateOffset(months=1)), name="date")
    calendar = pd.DataFrame({
        "month": dates.dt.month,
        "season": meteorological_season(dates),
        **add_seasonality(dates.to_frame(), features),
    })
    train_seasons = train["seasons"]
    coverage = [
        {
            "fit": train_seasons.iloc[fit].value_counts().to_dict(),
            "score": train_seasons.iloc[score].value_counts().to_dict(),
        }
        for fit, score in make_time_series_cv(config.split).split(train)
    ]
    return {
        "by_split": by_split, "histograms": histograms, "example_year": 2020,
        "calendar": calendar.to_dict("records"), "cv_seasons": coverage,
    }


def run_seasonality(root: Path, data_path: str | None = None) -> dict:
    """Сравнивает альтернативные календарные входы на протоколе FE."""
    manifest = json.loads((root / "configs/experiments/feature_engineering.json").read_text(encoding="utf-8"))
    reference = json.loads((root / "results/reference/feature_engineering.json").read_text(encoding="utf-8"))
    base = manifest["base"]
    protocol = PipelineConfig.from_dict(base)
    raw = load_dataset(data_path or base["data_path"], base["dataset"], target=base["target"])
    dataset = raw.attrs["dataset"]
    if dataset["sha256"] != reference["dataset_sha256"]:
        raise ValueError("SHA-256 CSV отличается от эталона FE")
    train, validation, _ = chronological_split(raw, protocol.split)
    models = {}

    for reference_run in SELECTED_RUNS:
        spec = manifest["runs"][reference_run]
        model = spec["model"]
        original = base["features"] | spec["features"]
        reports = {}

        for name, flags in VARIANTS.items():
            print(f"{model}: {name}", flush=True)
            cfg = PipelineConfig.from_dict({
                **base, "data_path": dataset["path"], "features": original | flags,
                "model": manifest["models"][model], "evaluate_test": False,
            })
            if cfg.tuning.method != "none":
                raise ValueError("Тюнинг в эксперименте не предусмотрен")
            with contextlib.redirect_stdout(io.StringIO()):
                report = run(cfg, validation_group_column="seasons")
            metadata = report["metadata"]
            if any(metadata[key] != reference[key] for key in ("splits", "cv_folds")):
                raise ValueError("Границы разбиения или CV отличаются от эталона FE")
            reports[name] = {
                "flags": flags, "input_columns": metadata["feature_columns"],
                "cv_rmse": report["cv_rmse_folds"], "cv_mean": report["cv_rmse_mean"],
                "validation": report["val_metrics"],
                "validation_by_season": report["validation_groups"],
                "validation_all_hours": report["all_hours_evaluation"]["validation"]["metrics"],
            }

        expected = reference["metrics"][reference_run]
        control = reports["control"]
        np.testing.assert_allclose(control["cv_rmse"], expected["cv_folds"], rtol=0, atol=.01)
        np.testing.assert_allclose(
            control["validation"]["RMSE"], expected["validation"]["RMSE"], rtol=0, atol=.01,
        )
        models[model] = {"reference_run": reference_run, "runs": reports}

    return {
        "dataset_sha256": dataset["sha256"],
        "splits": {key: reference["splits"][key] for key in ("train", "validation")},
        "split_config": base["split"], "cv_folds": reference["cv_folds"],
        "latitude": SEOUL_LATITUDE, "warmth": WARMTH,
        "diagnostics": _diagnostics(train, validation, protocol),
        "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=run_seasonality.__doc__)
    parser.add_argument("--data-path")
    parser.add_argument("--output", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = run_seasonality(root, args.data_path)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
