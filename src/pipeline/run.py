from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline

from .config import ModelConfig, PipelineConfig, config_from_file
from .data import add_features, feature_groups, load_dataset
from .models import FAMILY_BY_MODEL, build_pipeline, effective_model_params
from .tuning import RMSE_SCORING, build_search
from .validation import (
    cross_validate,
    make_time_series_cv,
    regression_metrics,
    split_with_all_hours,
    working_hours_mask,
)


def _default_param_distributions(model_name: str) -> dict:
    """Небольшая сетка по умолчанию, чтобы `--tune` работал сразу."""
    if model_name == "catboost":
        return {
            "model__iterations": [300, 500, 800],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__depth": [4, 6, 8],
        }
    if model_name in ("xgboost", "lightgbm"):
        return {
            "model__n_estimators": [300, 500],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [4, 6, 8],
        }
    if model_name == "random_forest":
        return {
            "model__n_estimators": [80, 120, 180],
            "model__max_depth": [8, 14, None],
            "model__min_samples_leaf": [1, 3, 6],
        }
    if model_name in ("ridge", "lasso", "elasticnet"):
        return {"model__alpha": [0.01, 0.1, 1.0, 10.0]}
    return {}


def _time_range(frame) -> dict:
    timestamps = frame["timestamp"]
    return {
        "rows": len(frame),
        "start": timestamps.iloc[0].isoformat(),
        "end": timestamps.iloc[-1].isoformat(),
    }


def _environment(model_name: str) -> dict:
    packages = ["numpy", "pandas", "scikit-learn", "kagglehub"]
    if model_name in {"catboost", "lightgbm", "xgboost"}:
        packages.append(model_name)
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def _model_metrics(pipeline, X_train, y_train, X_val, y_val, rmse_folds) -> tuple[dict, pd.Series]:
    val_predictions = pd.Series(pipeline.predict(X_val), index=X_val.index)
    metrics = {
        "cv_rmse_folds": [float(value) for value in rmse_folds],
        "cv_rmse_mean": float(np.mean(rmse_folds)),
        "cv_rmse_std": float(np.std(rmse_folds)),
        "train_metrics": regression_metrics(y_train, pipeline.predict(X_train), clip_negative=False),
        "val_metrics": regression_metrics(y_val, val_predictions, clip_negative=False),
    }
    return metrics, val_predictions


def _evaluate_all_hours(frame, predictions: pd.Series, target) -> dict:
    working = working_hours_mask(frame)
    working_rows = int(working.sum())
    predictions = predictions.astype(float).reindex(frame.index, fill_value=0).where(working, 0)
    return {
        **_time_range(frame),
        "working_rows": working_rows,
        "closed_rows": len(frame) - working_rows,
        "metrics": regression_metrics(frame[target], predictions, clip_negative=False),
    }


def _input_columns(cfg: PipelineConfig) -> tuple[list[str], list[str]]:
    return feature_groups(cfg.features, target=cfg.target) if cfg.model.name != "dummy" else ([], [])


def _model_inputs(cfg: PipelineConfig, frame, cols):
    if cfg.model.name != "dummy":
        frame = add_features(frame, cfg.features)
    return frame[cols], frame[cfg.target]


def _configured_pipeline(cfg: PipelineConfig, num_cols, cat_cols) -> Pipeline:
    return build_pipeline(
        cfg.model.name,
        cfg.model.params,
        num_cols=num_cols,
        cat_cols=cat_cols,
        random_state=cfg.random_state,
        clip_negative=cfg.clip_negative,
        numeric_scaler=cfg.numeric_scaler,
    )

def run(
    cfg: PipelineConfig,
    *,
    validation_group_column: str | None = None,
    validation_analysis: Callable[[Pipeline, pd.DataFrame, pd.Series, pd.Series], dict] | None = None,
) -> dict:
    """Выполняет прогон и возвращает метрики и сведения для его воспроизведения."""
    cfg = deepcopy(cfg)
    keep_non_functioning = cfg.split.keep_non_functioning
    num_cols, cat_cols = _input_columns(cfg)
    cols = num_cols + cat_cols
    pipeline = _configured_pipeline(cfg, num_cols, cat_cols)

    cv = make_time_series_cv(cfg.split)
    if cfg.tuning.method != "none" and not cfg.tuning.param_distributions:
        cfg.tuning.param_distributions = _default_param_distributions(cfg.model.name)
    search = build_search(pipeline, cfg.tuning, cv, cfg.random_state, model_name=cfg.model.name)

    df = load_dataset(cfg.data_path, cfg.dataset, target=cfg.target)
    dataset = df.attrs["dataset"]
    print(f"=== Данные ({dataset['source']}): {dataset['path']} ===")
    (train_df, val_df, test_df), (_, all_val, all_test) = split_with_all_hours(df, cfg.split)
    splits = {
        "train": _time_range(train_df),
        "validation": _time_range(val_df),
        "test": _time_range(test_df),
    }
    train_timestamps = train_df["timestamp"]
    folds = [
        {
            "fold": number,
            "train": _time_range(train_df.iloc[train_idx]),
            "validation": _time_range(train_df.iloc[val_idx]),
            "gap_rows": int(val_idx[0] - train_idx[-1] - 1),
            "gap_hours": (
                train_timestamps.iloc[val_idx[0]] - train_timestamps.iloc[train_idx[-1]]
            ).total_seconds() / 3600 - 1,
        }
        for number, (train_idx, val_idx) in enumerate(cv.split(train_df), start=1)
    ]
    effective_config = cfg.to_dict()
    effective_config["model"]["params"] = effective_model_params(
        cfg.model.name, cfg.model.params, cfg.random_state
    )
    metadata = {
        "config": effective_config,
        "dataset": dataset,
        "environment": _environment(cfg.model.name),
        "evaluation_mode": "all_hours" if keep_non_functioning else "working_hours_only",
        "feature_columns": cols,
        "splits": splits,
        "cv_folds": folds,
    }
    print(f"Сплит (train/val/test): {len(train_df)} / {len(val_df)} / {len(test_df)}")
    X_train, y_train = _model_inputs(cfg, train_df, cols)
    X_val, y_val = _model_inputs(cfg, val_df, cols)

    baseline_folds = cross_validate(pipeline, X_train, y_train, cv)
    pipeline.fit(X_train, y_train)
    baseline, val_predictions = _model_metrics(pipeline, X_train, y_train, X_val, y_val, baseline_folds)
    tuned = None

    if search is not None:
        print(f"=== Подбор гиперпараметров: {cfg.tuning.method} ===")
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        rmse_column = "score" if cfg.tuning.scoring == RMSE_SCORING else "rmse"
        best_folds = [
            -search.cv_results_[f"split{i}_test_{rmse_column}"][search.best_index_]
            for i in range(len(folds))
        ]
        tuned, val_predictions = _model_metrics(pipeline, X_train, y_train, X_val, y_val, best_folds)
        tuned.update(
            best_params=search.best_params_,
            scoring=cfg.tuning.scoring,
            best_score=float(search.best_score_),
        )
        print(f"Лучшие параметры: {tuned['best_params']}")
        print(f"Лучшая оценка CV ({tuned['scoring']}): {tuned['best_score']:.4f}")

    selected = tuned if tuned is not None else baseline
    all_hours = None
    if cfg.evaluate_all_hours:
        all_hours = {
            "mode": "all_hours_zero_closed",
            "model_variant": "tuned" if tuned is not None else "baseline",
            "validation": _evaluate_all_hours(all_val, val_predictions, cfg.target),
        }

    if cfg.evaluate_test:
        X_test, y_test = _model_inputs(cfg, test_df, cols)
        test_predictions = pd.Series(pipeline.predict(X_test), index=X_test.index)
        selected["test_metrics"] = regression_metrics(
            y_test, test_predictions, clip_negative=False
        )
        if all_hours is not None:
            all_hours["test"] = _evaluate_all_hours(all_test, test_predictions, cfg.target)

    _print_results("Исходная модель", baseline)
    if tuned is not None:
        _print_results("Настроенная модель", tuned)
    results = {
        "model": cfg.model.name,
        "baseline": baseline,
        "tuned": tuned,
        "metadata": metadata,
        **selected,
    }
    if all_hours is not None:
        results["all_hours_evaluation"] = all_hours
    if validation_group_column is not None:
        groups = val_df.groupby(validation_group_column, observed=True).groups
        results["validation_groups"] = {
            str(label): {
                "rows": len(indices),
                "RMSE": float(np.sqrt(mean_squared_error(y_val.loc[indices], val_predictions.loc[indices]))),
            }
            for label, indices in groups.items()
        }
    if validation_analysis is not None:
        results["validation_analysis"] = validation_analysis(pipeline, X_val, y_val, val_predictions)
    return results


def _print_results(title: str, results: dict) -> None:
    metrics_names = ["RMSE", "MAE", "R2"]
    rows = {
        "train": results["train_metrics"],
        "val": results["val_metrics"],
    }
    if "test_metrics" in results:
        rows["test"] = results["test_metrics"]

    print(f"\n=== {title} ===")
    header = f"{'split':<8}" + "".join(f"{m:>12}" for m in metrics_names)
    print(header)
    for split, m in rows.items():
        line = f"{split:<8}" + "".join(f"{m[name]:>12.3f}" for name in metrics_names)
        print(line)
    print(f"CV RMSE: {results['cv_rmse_mean']:.2f} ± {results['cv_rmse_std']:.2f}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Пайплайн прогноза спроса на велосипеды")
    parser.add_argument("--config", help="Путь к JSON-конфигу")
    parser.add_argument("--model", choices=sorted(FAMILY_BY_MODEL), help="Имя модели")
    parser.add_argument("--data-path", help="Локальный CSV вместо kagglehub")
    parser.add_argument("--tune", action="store_true", help="Включить подбор гиперпараметров")
    parser.add_argument("--method", choices=["random", "grid"], help="Метод тюнинга")
    parser.add_argument(
        "--evaluate-test", action=argparse.BooleanOptionalAction, help="Оценить на test"
    )
    parser.add_argument(
        "--keep-non-functioning",
        action=argparse.BooleanOptionalAction,
        help="Сохранять нерабочие часы в train, validation и test",
    )
    parser.add_argument(
        "--evaluate-all-hours",
        action=argparse.BooleanOptionalAction,
        help="Дополнительно оценить все часы с нулевым прогнозом для закрытого проката",
    )
    parser.add_argument("--output", type=Path, help="Путь для JSON-отчёта (по умолчанию runs/)")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)

    if args.config:
        cfg = config_from_file(args.config)
    else:
        cfg = PipelineConfig()

    if args.model and args.model != cfg.model.name:
        cfg.model = ModelConfig(name=args.model)
        cfg.tuning.param_distributions = {}
    if args.data_path:
        cfg.data_path = args.data_path
    if args.tune:
        cfg.tuning.method = "random"
    if args.method:
        cfg.tuning.method = args.method
    if args.evaluate_test is not None:
        cfg.evaluate_test = args.evaluate_test
    if args.keep_non_functioning is not None:
        cfg.split.keep_non_functioning = args.keep_non_functioning
    if args.evaluate_all_hours is not None:
        cfg.evaluate_all_hours = args.evaluate_all_hours

    results = run(cfg)
    output = args.output
    if output is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        output = Path("runs", f"{timestamp}-{cfg.model.name}.json")
    report = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"Отчёт: {output}")


if __name__ == "__main__":
    main()
