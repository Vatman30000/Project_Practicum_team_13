from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FeatureConfig, PipelineConfig
from .data import BASE_NUMERIC, CAT_COLUMNS, add_features, load_dataset
from .importance import association_matrix
from .importance_experiment import SELECTED_RUNS
from .run import run
from .validation import chronological_split, make_time_series_cv
from .weather import WEATHER_FEATURES

SNAPSHOT = Path("results/reference/seasonal_weather.json")
MONTH_VARIANTS = {
    "drop_month": {"month": False},
    "cycle_only": {"month": False, "month_cyclic": True},
    "cycle_plus_month": {"month_cyclic": True},
}
MIN_GAIN = 0.1  # аренд/ч, практический порог сравнения, а не проверка значимости
WEATHER_FAMILIES = {
    "dew_point_deficit": "moisture",
    "vapor_pressure_deficit": "moisture",
    "apparent_temperature": "comfort",
    "wind_chill_deficit": "comfort",
    "heat_index_excess": "comfort",
    "temperature_solar": "radiation",
}


def _diagnostics(raw: pd.DataFrame, config: PipelineConfig) -> dict:
    train, validation, _ = chronological_split(raw, config.split)
    features = FeatureConfig(month_cyclic=True, **dict.fromkeys(WEATHER_FEATURES, True))
    splits = {
        "train": add_features(train, features),
        "validation": add_features(validation, features),
    }
    new = ["month_sin", "month_cos", *WEATHER_FEATURES]
    original = [*BASE_NUMERIC, "month"]
    histogram_edges = {
        column: np.histogram_bin_edges(
            pd.concat([frame[column] for frame in splits.values()]), bins=24,
        )
        for column in new
    }
    diagnostics = {}
    for split, frame in splits.items():
        diag = {}
        # Корреляция с константой неопределена. В JSON сохраняется как null.
        pearson = frame[new + original].corr().loc[new, original].astype(object)
        diag["pearson"] = pearson.where(pearson.notna(), None).to_dict("index")
        matrix = association_matrix(frame[new + CAT_COLUMNS], CAT_COLUMNS)
        diag["categorical_eta"] = matrix.loc[new, CAT_COLUMNS].to_dict("index")
        diag["distribution"] = {}
        for column in new:
            series = frame[column]
            edges = histogram_edges[column]
            counts, _ = np.histogram(series, bins=edges)
            diag["distribution"][column] = {
                "edges": edges.tolist(), "counts": counts.tolist(),
                "quantiles": series.quantile([0, .05, .5, .95, 1]).tolist(),
                "nonzero": int(series.ne(0).sum()),
            }
        diag["rows"] = len(frame)
        diag["months"] = {str(key): int(count) for key, count in frame["month"].value_counts().items()}
        diagnostics[split] = diag

    coverage = []
    for training, scoring in make_time_series_cv(config.split).split(train):
        fold = {}
        for name, indices in (("train", training), ("scoring", scoring)):
            part = splits["train"].iloc[indices]
            fold[name] = {
                "rows": len(part),
                **{
                    column: int(part[column].gt(0).sum())
                    for column in ("wind_chill_deficit", "heat_index_excess")
                },
            }
        coverage.append(fold)
    diagnostics["cv_coverage"] = coverage
    diagnostics["input_ranges"] = {
        key: frame[["temperature", "dew_point_temp", "humidity", "wind_speed", "solar_radiation"]]
        .agg(["min", "max"]).to_dict("index")
        for key, frame in splits.items()
    }
    return diagnostics


def _evaluate(cfg: PipelineConfig, reference: dict) -> dict:
    if cfg.evaluate_test or cfg.tuning.method != "none":
        raise ValueError("Исследование выполняется без Test и тюнинга")
    with contextlib.redirect_stdout(io.StringIO()):
        report = run(cfg)
    metadata = report["metadata"]
    if any(metadata[key] != reference[key] for key in ("splits", "cv_folds")):
        raise ValueError("Разбиение или CV-фолды отличаются от эталона FE")
    return {
        "validation": report["val_metrics"],
        "validation_all_hours": report["all_hours_evaluation"]["validation"]["metrics"],
        "cv_rmse": report["cv_rmse_folds"],
        "cv_mean": report["cv_rmse_mean"],
        "input_columns": metadata["feature_columns"],
    }


def _combination_candidates(runs: dict) -> dict[str, tuple[str, str]]:
    """Подбирает пары по временному CV. Validation в критерий не входит."""
    base = runs["control"]

    def promising(names):
        candidates = [
            name for name in names
            if runs[name]["cv_mean"] < base["cv_mean"] - MIN_GAIN
            and sum(
                current < original - MIN_GAIN
                for current, original in zip(runs[name]["cv_rmse"], base["cv_rmse"], strict=True)
            ) >= 2
        ]
        return sorted(candidates, key=lambda name: runs[name]["cv_mean"])

    months = promising(MONTH_VARIANTS)
    weather = promising(WEATHER_FAMILIES)
    pairs = {}
    if months and weather:
        pairs["calendar_weather"] = (months[0], weather[0])
    if weather:
        family = WEATHER_FAMILIES[weather[0]]
        other = next((name for name in weather if WEATHER_FAMILIES[name] != family), None)
        if other:
            pairs["weather_pair"] = (weather[0], other)
    return pairs


def run_seasonal_weather(root: Path, data_path: str | None = None) -> dict:
    """Сравнивает новый календарь и физические признаки на протоколе FE."""
    manifest = json.loads((root / "configs/experiments/feature_engineering.json").read_text(encoding="utf-8"))
    reference = json.loads((root / "results/reference/feature_engineering.json").read_text(encoding="utf-8"))
    base = manifest["base"]
    raw = load_dataset(data_path or base["data_path"], base["dataset"], target=base["target"])
    dataset = raw.attrs["dataset"]
    if dataset["sha256"] != reference["dataset_sha256"]:
        raise ValueError("SHA-256 CSV отличается от эталона FE")

    variants = {
        "control": {},
        **MONTH_VARIANTS,
        **{name: {name: True} for name in WEATHER_FEATURES},
        "apparent_calm": {"apparent_temperature": True, "apparent_temperature_wind": False},
    }
    reports = {}
    for run_id in SELECTED_RUNS:
        spec = manifest["runs"][run_id]
        model = spec["model"]
        original = base["features"] | spec["features"]
        scores = {}

        def evaluate_variant(name, flags, components):
            print(f"{model}: {name}", flush=True)
            cfg = PipelineConfig.from_dict({
                **base, "data_path": dataset["path"], "features": original | flags,
                "model": manifest["models"][model], "evaluate_test": False,
            })
            scores[name] = {
                **_evaluate(cfg, reference), "flags": flags, "components": components,
            }

        for name, flags in variants.items():
            evaluate_variant(name, flags, [])
        for name, (first, second) in _combination_candidates(scores).items():
            evaluate_variant(name, variants[first] | variants[second], [first, second])

        control = scores["control"]
        expected = reference["metrics"][run_id]
        np.testing.assert_allclose(control["cv_rmse"], expected["cv_folds"], rtol=0, atol=0.01)
        np.testing.assert_allclose(
            control["validation"]["RMSE"], expected["validation"]["RMSE"], rtol=0, atol=0.01,
        )
        reports[model] = {
            "reference_run": run_id,
            "feature_config": PipelineConfig.from_dict({"features": original}).to_dict()["features"],
            "model_config": manifest["models"][model],
            "runs": scores,
        }

    return {
        "dataset_sha256": dataset["sha256"],
        "split_config": base["split"],
        "splits": {name: reference["splits"][name] for name in ("train", "validation")},
        "cv_folds": reference["cv_folds"],
        "min_gain": MIN_GAIN,
        "diagnostics": _diagnostics(raw, PipelineConfig.from_dict(base)),
        "models": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=run_seasonal_weather.__doc__)
    parser.add_argument("--data-path")
    parser.add_argument("--output", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = run_seasonal_weather(root, args.data_path)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
