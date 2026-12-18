"""Fit the nine fixed Showcase candidates and save their development outputs."""

import argparse
import json
import platform
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from warnings import catch_warnings, filterwarnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .config import ModelConfig, config_from_file
from .data import add_features, feature_groups, load_dataset
from .models import build_pipeline, effective_model_params
from .optuna_device import runtime_params
from .validation import make_time_series_cv, regression_metrics, tuning_partition, working_hours_mask


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "results/reference"
MODELS = ("ridge", "catboost", "lightgbm", "xgboost", "random_forest")
THREADS = 2
RMSE_TOLERANCE = 0.01
R2_TOLERANCE = 0.0001


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def candidates(selection):
    for model in MODELS:
        chosen = selection["selected"][model]
        source = ROOT / chosen["config_path"]
        base = config_from_file(source)
        reference = selection["models"][model][chosen["variant"]]
        require(base.to_dict() == reference["config"], f"{model}: FE config differs from its reference")

        if model == "ridge":
            yield "ridge_fe", base, source, reference["inputs"], {
                "source": REFERENCE / "feature_selection.json",
                "cv_rmse_folds": reference["cv_folds"],
                "cv_rmse_mean": reference["cv_mean"],
                "cv_rmse_std": reference["cv_std"],
                "val_metrics": reference["validation"],
            }
            continue

        study = REFERENCE / "optuna/full" / model / "cpu"
        report_path = study / "report.json"
        report = read_json(report_path)
        manifest = report["manifest"]
        require(
            manifest["backend"] == "cpu" and manifest["threads"] == THREADS
            and manifest["dataset_sha256"] == selection["dataset_sha256"]
            and manifest["feature_columns"] == reference["inputs"]
            and manifest["base_config"] == base.to_dict()
            and manifest["train"] == selection["splits"]["train"]
            and manifest["folds"] == [
                {key: fold[key] for key in ("train", "validation")} for fold in selection["cv_folds"]
            ],
            f"{model}: study manifest differs from the FE and split references",
        )
        base = replace(base, model=ModelConfig(model, {**base.model.params, **runtime_params(model, "cpu", THREADS)}))
        tuned_path = study / "pipeline_config.json"
        tuned = config_from_file(tuned_path)
        params = read_json(study / "best_params.json")
        require(params["selected"] == report["best"], f"{model}: exported trial differs from report")
        for variant, cfg, cfg_path, entry in (
            ("base", base, source, "baseline"),
            ("optuna", tuned, tuned_path, "selected"),
        ):
            expected_params = report["baseline" if entry == "baseline" else "best"]["model_params"]
            require(
                cfg.model.name == model and cfg.features == base.features
                and effective_model_params(model, cfg.model.params, cfg.random_state) == expected_params,
                f"{model}/{variant}: features or effective parameters differ from the study",
            )
            yield f"{model}_{variant}", cfg, cfg_path, reference["inputs"], {
                "source": report_path,
                **report["comparison"][entry],
            }


def time_range(frame):
    return {
        "rows": len(frame),
        "start": frame["timestamp"].iloc[0].isoformat(),
        "end": frame["timestamp"].iloc[-1].isoformat(),
    }


def fit_timed(pipeline, inputs, target):
    estimator = clone(pipeline)
    started = perf_counter()
    estimator.fit(inputs, target)
    return estimator, perf_counter() - started


def predict(pipeline, inputs):
    predictions = pipeline.predict(inputs)
    require(pipeline.clip_negative and np.isfinite(predictions).all() and (predictions >= 0).all(),
            "Predictions violate the shared clipping policy")
    return pd.Series(predictions, index=inputs.index)


def metrics_delta(metrics, reference):
    delta = {
        field: metrics[field] - reference[field] for field in ("cv_rmse_mean", "cv_rmse_std")
    }
    delta["cv_rmse_folds"] = [
        value - expected for value, expected in zip(metrics["cv_rmse_folds"], reference["cv_rmse_folds"], strict=True)
    ]
    for split in ("train_metrics", "val_metrics"):
        if split in reference:
            delta[split] = {key: value - reference[split][key] for key, value in metrics[split].items()}
    scores = [delta["cv_rmse_mean"], delta["cv_rmse_std"], *delta["cv_rmse_folds"]]
    matches = all(abs(value) <= RMSE_TOLERANCE for value in scores)
    for split in ("train_metrics", "val_metrics"):
        for metric, value in delta.get(split, {}).items():
            matches &= abs(value) <= (R2_TOLERANCE if metric == "R2" else RMSE_TOLERANCE)
    return {"reference": str(reference["source"].relative_to(ROOT)), "delta": delta, "within_tolerance": matches}


def run(data_path, output):
    selection = read_json(REFERENCE / "feature_selection.json")
    specifications = list(candidates(selection))
    control = specifications[0][1]
    for key, cfg, _, _, _ in specifications:
        require(
            cfg.split == control.split and not cfg.split.keep_non_functioning
            and cfg.clip_negative and not cfg.evaluate_test and cfg.tuning.method == "none"
            and cfg.dataset == control.dataset and cfg.target == control.target
            and cfg.random_state == control.random_state,
            f"{key}: development protocol differs from the control",
        )

    raw = load_dataset(data_path, control.dataset, target=control.target)
    digest = raw.attrs["dataset"]["sha256"]
    require(digest == selection["dataset_sha256"], f"Unexpected CSV SHA-256: {digest}")
    train, all_train = tuning_partition(raw, control.split)
    validation, all_validation = tuning_partition(raw, control.split, validation=True)
    del raw
    require(all_train["timestamp"].iloc[-1] < all_validation["timestamp"].iloc[0],
            "Train and Validation windows overlap")
    partitions = {"train": train, "validation": validation}
    for name, working, all_hours in (("train", train, all_train), ("validation", validation, all_validation)):
        require(
            working.index.equals(all_hours.index[working_hours_mask(all_hours)])
            and time_range(working) == selection["splits"][name],
            f"{name}: working-hour filter, indices or time bounds differ",
        )

    folds = list(make_time_series_cv(control.split).split(train))
    fold_reports = []
    fold_indices = []
    for number, (fit, check) in enumerate(folds, 1):
        fit_frame, check_frame = train.iloc[fit], train.iloc[check]
        gap_hours = (check_frame["timestamp"].iloc[0] - fit_frame["timestamp"].iloc[-1]).total_seconds() / 3600 - 1
        fold_reports.append({
            "fold": number, "train": time_range(fit_frame), "validation": time_range(check_frame),
            "gap_rows": int(check[0] - fit[-1] - 1), "gap_hours": gap_hours,
        })
        fold_indices.append(pd.concat([
            pd.DataFrame({"fold": number, "role": "fit", "row_id": fit_frame.index}),
            pd.DataFrame({"fold": number, "role": "check", "row_id": check_frame.index}),
        ]))
    require(fold_reports == selection["cv_folds"], "CV folds differ from the FE reference")
    predictions = {name: frame[["timestamp", control.target]].copy() for name, frame in partitions.items()}
    predictions["oof"] = pd.concat([
        predictions["train"].iloc[check].assign(fold=number)
        for number, (_, check) in enumerate(folds, 1)
    ])
    require(predictions["oof"].index.is_unique, "An observation belongs to multiple CV check windows")

    results = {}
    summary = []
    (output / "configs").mkdir()
    (output / "models").mkdir()
    for key, cfg, source, expected_inputs, reference_scores in specifications:
        numeric, categorical = feature_groups(cfg.features, target=cfg.target)
        columns = numeric + categorical
        require(columns == expected_inputs, f"{key}: feature names or order differ")
        inputs = {}
        for name, frame in partitions.items():
            featured = add_features(frame, cfg.features)
            require(
                featured.index.equals(frame.index)
                and featured["timestamp"].equals(frame["timestamp"])
                and featured[cfg.target].equals(frame[cfg.target]),
                f"{key}/{name}: feature generation changed row identity",
            )
            inputs[name] = featured[columns]
        x_train, x_val = inputs["train"], inputs["validation"]
        y_train, y_val = train[cfg.target], validation[cfg.target]
        pipeline = build_pipeline(
            cfg.model.name, cfg.model.params, numeric, categorical, cfg.random_state,
            clip_negative=cfg.clip_negative, numeric_scaler=cfg.numeric_scaler,
        )
        fitted_folds, fold_seconds, fold_rmse, oof = [], [], [], []
        for fit, check in folds:
            fitted, seconds = fit_timed(pipeline, x_train.iloc[fit], y_train.iloc[fit])
            pred = predict(fitted, x_train.iloc[check])
            fold_rmse.append(regression_metrics(y_train.iloc[check], pred, clip_negative=False)["RMSE"])
            fitted_folds.append(fitted)
            fold_seconds.append(seconds)
            oof.append(pred)
        oof = pd.concat(oof)
        require(oof.index.equals(predictions["oof"].index), f"{key}: OOF rows differ")
        fitted, full_seconds = fit_timed(pipeline, x_train, y_train)
        train_pred, val_pred = predict(fitted, x_train), predict(fitted, x_val)
        predictions["train"][key], predictions["validation"][key], predictions["oof"][key] = train_pred, val_pred, oof
        metrics = {
            "inputs": len(columns), "cv_rmse_folds": fold_rmse,
            "cv_rmse_mean": float(np.mean(fold_rmse)), "cv_rmse_std": float(np.std(fold_rmse)),
            "train_metrics": regression_metrics(y_train, train_pred, clip_negative=False),
            "val_metrics": regression_metrics(y_val, val_pred, clip_negative=False),
            "fit_seconds": full_seconds, "cv_fit_seconds": fold_seconds,
        }
        write_json(output / "configs" / f"{key}.json", cfg.to_dict())
        joblib.dump({"full": fitted, "folds": fitted_folds, "columns": columns}, output / "models" / f"{key}.joblib", compress=3)
        results[key] = {
            "source_config": str(source.relative_to(ROOT)), "feature_columns": columns, **metrics,
            "comparison": metrics_delta(metrics, reference_scores),
        }
        summary.append({
            "candidate": key, "inputs": len(columns),
            **{f"cv_F{number}_rmse": score for number, score in enumerate(fold_rmse, 1)},
            "cv_rmse_mean": metrics["cv_rmse_mean"], "cv_rmse_std": metrics["cv_rmse_std"],
            "train_rmse": metrics["train_metrics"]["RMSE"],
            "validation_rmse": metrics["val_metrics"]["RMSE"], "validation_mae": metrics["val_metrics"]["MAE"],
            "validation_r2": metrics["val_metrics"]["R2"], "train_fit_seconds": full_seconds,
            "cv_fit_seconds_total": sum(fold_seconds),
        })
        print(f"{key}: CV {metrics['cv_rmse_mean']:.4f}, Validation {metrics['val_metrics']['RMSE']:.4f}, fit {full_seconds:.3f} с", flush=True)

    pd.DataFrame(summary).sort_values("validation_rmse").to_csv(output / "comparison.csv", index=False)
    for name, frame in predictions.items():
        # Preserve the exact float32 predictions from XGBoost when read back as float64.
        frame.astype(dict.fromkeys(results, "float64")).to_csv(output / f"{name}.csv", index_label="row_id")
    pd.concat(fold_indices).to_csv(output / "fold_indices.csv", index=False)
    write_json(output / "report.json", {
        "dataset": control.dataset, "dataset_sha256": digest, "target": control.target,
        "split": asdict(control.split), "clip_negative": control.clip_negative, "cv_std_ddof": 0,
        "backend": "cpu", "threads_per_model": THREADS,
        "partitions": {
            "train": {"all_hours": time_range(all_train), "working_hours": time_range(train)},
            "validation": {"all_hours": time_range(all_validation), "working_hours": time_range(validation)},
        },
        "folds": fold_reports, "reference_tolerance": {"RMSE": RMSE_TOLERANCE, "MAE": RMSE_TOLERANCE, "R2": R2_TOLERANCE},
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {package: version(package) for package in (
                "numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl", "joblib", "catboost", "lightgbm", "xgboost",
            )},
        },
        "candidates": results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", help="Path to the pinned CSV instead of KaggleHub")
    parser.add_argument("--output", type=Path, default=Path("runs/showcase_individual"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"{output} already exists. Choose a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".showcase-individual-", dir=output.parent) as temp, threadpool_limits(limits=THREADS):
        staging = Path(temp) / "results"
        staging.mkdir()
        with catch_warnings():
            filterwarnings("ignore", message="X does not have valid feature names, but LGBMRegressor was fitted with feature names", category=UserWarning)
            run(args.data_path, staging)
        staging.rename(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
