from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from math import isnan
from pathlib import Path

from sklearn.compose import ColumnTransformer

from .config import PipelineConfig
from .data import add_features, feature_groups, load_dataset
from .importance import correlation_groups, permutation_importance
from .models import build_pipeline
from .validation import chronological_split

SELECTED_RUNS = (
    "R3",
    "C3",
    "lightgbm__correct_holidays_day_type",
    "X1",
)
REPEATS = 20
SEED = 42
MIN_ASSOCIATION = 0.75
SNAPSHOT = Path("results/reference/feature_importance.json")

_SEMANTIC_GROUPS = {
    "Час": ("hour", "hour_sin", "hour_cos", "hour_dist_to_8", "hour_dist_to_18", "hour_dist_to_peak"),
    "Годовой календарь": ("month", "seasons"),
    "Недельный календарь": ("day_of_week", "is_weekend", "holiday", "day_type"),
    "Температура и влажность": ("temperature", "dew_point_temp", "humidity"),
    "Дождь": ("rainfall", "has_rain"),
    "Снег": ("snowfall", "has_snow"),
}


def semantic_groups(columns: list[str]) -> dict[str, tuple[str, ...]]:
    groups = {}
    for name, candidates in _SEMANTIC_GROUPS.items():
        group = tuple(column for column in columns if column in candidates)
        if group:
            groups[name] = group
    grouped = {column for group in groups.values() for column in group}
    groups.update({column: (column,) for column in columns if column not in grouped})
    return groups


def _describe_pipeline(pipeline) -> dict:
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    steps = [{"step": "prep", "type": type(prep).__name__}]
    if "transform" in getattr(prep, "named_steps", {}):
        for name, step in prep.steps:
            steps.append({"step": f"prep.{name}", "type": type(step).__name__})
            if isinstance(step, ColumnTransformer):
                for branch, transformer, _ in step.transformers:
                    kind = transformer if isinstance(transformer, str) else type(transformer).__name__
                    if hasattr(transformer, "drop"):
                        kind += f" (drop={transformer.drop!r})"
                    steps.append({"step": f"prep.{name}.{branch}", "type": kind})
    steps.append({"step": "model", "type": type(model).__name__})
    params = {
        key: "NaN" if isinstance(value, float) and isnan(value) else value
        for key, value in model.get_params(deep=False).items()
    }
    return {
        "steps": steps,
        "clip_negative": pipeline.clip_negative,
        "output_columns": prep.get_feature_names_out().tolist(),
        "model_params": params,
        "catboost_fitted_params": model.get_all_params() if hasattr(model, "get_all_params") else None,
    }


def run_importance(root: Path, data_path: str | None = None) -> dict:
    """Обучает четыре существующих варианта и оценивает их только на validation."""
    manifest = json.loads((root / "configs/experiments/feature_engineering.json").read_text())
    reference = json.loads((root / "results/reference/feature_engineering.json").read_text())
    base = manifest["base"]
    raw = load_dataset(data_path or base["data_path"], base["dataset"], target=base["target"])
    digest = raw.attrs["dataset"]["sha256"]
    if digest != reference["dataset_sha256"]:
        raise ValueError("SHA-256 CSV отличается от эталона FE")

    reports = {}
    for run_id in SELECTED_RUNS:
        spec = manifest["runs"][run_id]
        cfg = PipelineConfig.from_dict({
            **base,
            "features": base["features"] | spec["features"],
            "model": manifest["models"][spec["model"]],
        })
        raw_train, raw_validation, _ = chronological_split(raw, cfg.split)
        train = add_features(raw_train, cfg.features)
        validation = add_features(raw_validation, cfg.features)
        for name, frame in (("train", train), ("validation", validation)):
            timestamps = frame["timestamp"]
            actual = {
                "rows": len(frame),
                "start": timestamps.iloc[0].isoformat(),
                "end": timestamps.iloc[-1].isoformat(),
            }
            if actual != reference["splits"][name]:
                raise ValueError(f"{run_id}: границы {name} отличаются от эталона FE")

        numeric, categorical = feature_groups(cfg.features, target=cfg.target)
        columns = numeric + categorical
        X_train, X_val = train[columns], validation[columns]
        matrix, tree, clusters = correlation_groups(
            X_train, categorical, min_association=MIN_ASSOCIATION
        )
        methods = {
            "PI": {column: (column,) for column in columns},
            "GPI · смысл": semantic_groups(columns),
            "GPI · связь": {f"K{i}": group for i, group in enumerate(clusters, 1)},
        }
        groups = [group for method in methods.values() for group in method.values()]

        pipeline = build_pipeline(
            cfg.model.name, cfg.model.params, numeric, categorical, cfg.random_state,
            clip_negative=cfg.clip_negative,
        )
        pipeline.fit(X_train, train[cfg.target])
        baseline, scores = permutation_importance(
            pipeline, X_val, validation[cfg.target], groups, repeats=REPEATS, random_state=SEED,
        )
        reports[cfg.model.name] = {
            "run_id": run_id,
            "feature_config": cfg.to_dict()["features"],
            "numeric": numeric,
            "categorical": categorical,
            "pipeline": _describe_pipeline(pipeline),
            "baseline_rmse": baseline,
            "reference_rmse": reference["metrics"][run_id]["validation"]["RMSE"],
            "association": matrix.to_numpy().tolist(),
            "linkage": tree.tolist(),
            "importance": {
                method: [
                    {"name": name, "columns": list(group), **scores[group]}
                    for name, group in named_groups.items()
                ]
                for method, named_groups in methods.items()
            },
        }

    return {
        "dataset_sha256": digest,
        "splits": {name: reference["splits"][name] for name in ("train", "validation")},
        "split_config": base["split"],
        "repeats": REPEATS,
        "permutation_seed": SEED,
        "min_association": MIN_ASSOCIATION,
        "packages": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "lightgbm", "xgboost")
        },
        "models": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=run_importance.__doc__)
    parser.add_argument("--data-path")
    parser.add_argument("--output", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    report = run_importance(Path(__file__).resolve().parents[2], args.data_path)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
