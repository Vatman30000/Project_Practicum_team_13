from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from .astronomy import (
    ASTRONOMICAL_COLUMNS, SEOUL_LATITUDE, SEOUL_LONGITUDE, SEOUL_TIMEZONE, STANDARD_HORIZON,
    astronomy_features, clock_sunrise_sunset,
)
from .config import PipelineConfig
from .data import load_dataset
from .importance import permutation_importance
from .importance_experiment import SELECTED_RUNS
from .run import run
from .validation import chronological_split

SNAPSHOT = Path("results/reference/astronomy.json")
REPEATS = 12
SEED = 42
MIN_GAIN = 0.1
VARIANTS = {
    "control": (),
    "daylight_hours": ("daylight_hours",),
    **{column: (column,) for column in ASTRONOMICAL_COLUMNS},
    "elevation_daylight": ("solar_elevation", "is_daylight"),
    "sunrise_sunset": ("hours_since_sunrise", "hours_to_sunset"),
}
_FAMILIES = (
    ("solar_elevation", "is_daylight", "elevation_daylight"),
    ("hours_since_sunrise", "hours_to_sunset", "sunrise_sunset"),
    ("daylight_change",),
)


def _cv_combination(results: dict) -> list[str]:
    """Выбирает максимум один лучший вариант на механизм исключительно по CV."""
    control = results["control"]

    def qualifies(name):
        scores = results[name]
        return scores["cv_mean"] < control["cv_mean"] - MIN_GAIN and sum(
            delta < -MIN_GAIN
            for delta in np.subtract(scores["cv_rmse"], control["cv_rmse"])
        ) >= 2

    winners = [
        min((name for name in family if qualifies(name)),
            key=lambda name: results[name]["cv_mean"], default=None)
        for family in _FAMILIES
    ]
    return sorted(
        (name for name in winners if name is not None), key=lambda name: results[name]["cv_mean"],
    )[:2]


def _validation_analysis(pipeline, X, y, predictions, *, masks: dict, columns: tuple) -> dict:
    errors = {
        label: {
            "rows": int(mask.sum()),
            "RMSE": float(np.sqrt(mean_squared_error(y.loc[mask], predictions.loc[mask]))),
        }
        for label, mask in masks.items()
    }
    importance = {}
    if columns:
        groups = [(column,) for column in columns]
        for label in ("validation", "summer", "autumn"):
            mask = masks[label]
            baseline, scores = permutation_importance(
                pipeline, X.loc[mask], y.loc[mask], groups, repeats=REPEATS, random_state=SEED,
            )
            importance[label] = {
                "baseline_rmse": baseline,
                "columns": {column: scores[(column,)] for column in columns},
            }
    return {"errors": errors, "importance": importance}


def _diagnostics(partitions: dict, features: dict) -> dict:
    histogram = {}
    for column in ASTRONOMICAL_COLUMNS:
        edges = np.histogram_bin_edges(pd.concat([part[column] for part in features.values()]), bins=24)
        histogram[column] = {
            "edges": edges.tolist(),
            **{name: np.histogram(part[column], bins=edges)[0].tolist()
               for name, part in features.items()},
        }
    distributions, radiation, hour_correlations = {}, {}, {}
    rad_edges = np.linspace(0, max(part["solar_radiation"].max() for part in partitions.values()), 25)
    elevation_edges = np.linspace(-90, 90, 37)
    for name, part in partitions.items():
        values = features[name]
        distributions[name] = values.describe(percentiles=[.05, .5, .95]).to_dict()
        hour_correlations[name] = values.corrwith(part["hour"]).to_dict()
        pairs = values[["solar_elevation"]].join(part[["solar_radiation"]])
        correlations = {}
        for label, subset in (("all", pairs), ("daylight", pairs.loc[values["is_daylight"].eq(1)])):
            correlations[label] = {
                method: float(subset.corr(method=method).iloc[0, 1])
                for method in ("pearson", "spearman")
            }
        hist, _, _ = np.histogram2d(pairs["solar_elevation"], pairs["solar_radiation"],
                                      bins=(elevation_edges, rad_edges))
        radiation[name] = {"correlations": correlations, "counts": hist.astype(int).tolist()}

    example_days = pd.to_datetime(["2017-12-21", "2018-03-20", "2018-06-21", "2018-09-23"])
    cases = {}
    for date, rise, setting in zip(example_days, *clock_sunrise_sunset(example_days), strict=True):
        hours = pd.Series(range(24), name="hour")
        sample = astronomy_features(pd.Series(date, index=hours.index), hours)
        cases[date.date().isoformat()] = {
            "sunrise_minutes": float(rise), "sunset_minutes": float(setting),
            "hourly": sample.assign(hour=hours).to_dict("records"),
        }
    return {
        "histograms": histogram, "distributions": distributions, "examples": cases,
        "hour_correlations": hour_correlations,
        "radiation": {"elevation_edges": elevation_edges.tolist(), "radiation_edges": rad_edges.tolist(),
                      **radiation},
    }


def run_astronomy(root: Path, data_path: str | None = None) -> dict:
    """Сравнивает почасовые астрономические входы на протоколе FE."""
    manifest = json.loads((root / "configs/experiments/feature_engineering.json").read_text(encoding="utf-8"))
    reference = json.loads((root / "results/reference/feature_engineering.json").read_text(encoding="utf-8"))
    seasonal = json.loads((root / "results/reference/seasonality.json").read_text(encoding="utf-8"))
    base = manifest["base"]
    protocol = PipelineConfig.from_dict(base)
    raw = load_dataset(data_path or base["data_path"], base["dataset"], target=base["target"])
    dataset = raw.attrs["dataset"]
    if dataset["sha256"] != reference["dataset_sha256"]:
        raise ValueError("SHA-256 CSV отличается от эталона FE")
    train, validation, _ = chronological_split(raw, protocol.split)
    partitions = {"train": train, "validation": validation}
    features = {
        key: astronomy_features(part["date"], part["hour"]) for key, part in partitions.items()
    }
    summer = validation["seasons"].eq("Summer")
    autumn = validation["seasons"].eq("Autumn")
    daylight = features["validation"]["is_daylight"].eq(1)
    masks = {
        "validation": pd.Series(True, index=validation.index),
        "summer": summer, "autumn": autumn, "daylight": daylight, "dark": ~daylight,
        "summer_daylight": summer & daylight, "summer_dark": summer & ~daylight,
        "autumn_daylight": autumn & daylight, "autumn_dark": autumn & ~daylight,
    }

    models = {}
    for reference_run in SELECTED_RUNS:
        spec = manifest["runs"][reference_run]
        model = spec["model"]
        original = base["features"] | spec["features"]
        scores = {}

        def evaluate(name, columns, components):
            print(f"{model}: {name}", flush=True)
            cfg = PipelineConfig.from_dict({
                **base, "data_path": dataset["path"], "model": manifest["models"][model],
                "features": original | dict.fromkeys(columns, True), "evaluate_test": False,
            })
            if cfg.tuning.method != "none":
                raise ValueError("Тюнинг в эксперименте не предусмотрен")

            def analyze(pipeline, X, y, predictions):
                return _validation_analysis(pipeline, X, y, predictions, masks=masks, columns=columns)

            with contextlib.redirect_stdout(io.StringIO()):
                result = run(cfg, validation_analysis=analyze)
            metadata = result["metadata"]
            if any(metadata[key] != reference[key] for key in ("splits", "cv_folds")):
                raise ValueError("Границы разбиения или CV отличаются от эталона FE")
            scores[name] = {
                "added_columns": list(columns), "components": components,
                "input_columns": metadata["feature_columns"],
                "cv_rmse": result["cv_rmse_folds"], "cv_mean": result["cv_rmse_mean"],
                "validation": result["val_metrics"],
                "validation_all_hours": result["all_hours_evaluation"]["validation"]["metrics"],
                **result["validation_analysis"],
            }

        for name, columns in VARIANTS.items():
            evaluate(name, columns, [])
        components = _cv_combination(scores)
        if len(components) == 2:
            columns = tuple(column for name in components for column in VARIANTS[name])
            evaluate("cv_combination", columns, components)

        for name, old_run in (("control", "control"), ("daylight_hours", "daylight_add")):
            expected = seasonal["models"][model]["runs"][old_run]
            np.testing.assert_allclose(scores[name]["cv_rmse"], expected["cv_rmse"], rtol=0, atol=.01)
            np.testing.assert_allclose(
                scores[name]["validation"]["RMSE"], expected["validation"]["RMSE"], rtol=0, atol=.01,
            )
        models[model] = {"reference_run": reference_run, "runs": scores}

    return {
        "dataset_sha256": dataset["sha256"],
        "splits": {key: reference["splits"][key] for key in ("train", "validation")},
        "cv_folds": reference["cv_folds"], "split_config": base["split"],
        "location": {
            "latitude": SEOUL_LATITUDE, "longitude": SEOUL_LONGITUDE,
            "timezone": SEOUL_TIMEZONE, "event_horizon": STANDARD_HORIZON,
        },
        "pi_seed": SEED, "pi_repeats": REPEATS, "cv_min_gain": MIN_GAIN,
        "diagnostics": _diagnostics(partitions, features), "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=run_astronomy.__doc__)
    parser.add_argument("--data-path")
    parser.add_argument("--output", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = run_astronomy(root, args.data_path)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
