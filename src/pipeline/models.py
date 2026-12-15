from __future__ import annotations

from functools import cache
from inspect import Parameter, signature
from numbers import Integral, Real

from sklearn.pipeline import Pipeline

from .preprocess import build_preprocessor
from .validation import clip_predictions

FAMILY_BY_MODEL: dict[str, str] = {
    "dummy": "dummy",
    "linear": "linear",
    "ridge": "linear",
    "lasso": "linear",
    "elasticnet": "linear",
    "knn": "knn",
    "random_forest": "tree",
    "xgboost": "xgb",
    "lightgbm": "lgb",
    "catboost": "catboost",
}

_DEFAULTS: dict[str, dict] = {
    "dummy": {"strategy": "mean"},
    "linear": {},
    "ridge": {"alpha": 1.0},
    "lasso": {"alpha": 1.0},
    "elasticnet": {"alpha": 1.0, "l1_ratio": 0.5},
    "knn": {"n_neighbors": 10, "weights": "uniform", "metric": "euclidean"},
    "random_forest": {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 1,
        "n_jobs": -1,
    },
    "xgboost": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "n_jobs": -1,
        "verbosity": 0,
    },
    "lightgbm": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_jobs": -1,
        "verbosity": -1,
    },
    "catboost": {
        "iterations": 500,
        "learning_rate": 0.05,
        "depth": 6,
        "loss_function": "RMSE",
        "allow_writing_files": False,
        "verbose": 0,
    },
}


def _require(lib: str) -> None:
    """Проверяет наличие библиотеки и даёт понятную ошибку при её отсутствии."""
    try:
        __import__(lib)
    except ImportError as exc:
        raise ImportError(
            f"Для модели нужна библиотека '{lib}', которая не установлена. "
            f"Добавьте её в зависимости и выполните установку (например, uv add {lib})."
        ) from exc


def _make_estimator(
    model_name: str,
    params: dict,
    random_state: int,
):
    """Создаёт оценщик (estimator) по имени модели."""
    if model_name == "dummy":
        from sklearn.dummy import DummyRegressor

        cls = DummyRegressor
    elif model_name == "linear":
        from sklearn.linear_model import LinearRegression

        cls = LinearRegression
    elif model_name in ("ridge", "lasso", "elasticnet"):
        from sklearn.linear_model import ElasticNet, Lasso, Ridge

        cls = {"ridge": Ridge, "lasso": Lasso, "elasticnet": ElasticNet}[model_name]
    elif model_name == "knn":
        from sklearn.neighbors import KNeighborsRegressor

        cls = KNeighborsRegressor
    elif model_name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        cls = RandomForestRegressor
    elif model_name == "xgboost":
        _require("xgboost")
        from xgboost import XGBRegressor

        cls = XGBRegressor
    elif model_name == "lightgbm":
        _require("lightgbm")
        from lightgbm import LGBMRegressor

        cls = LGBMRegressor
    elif model_name == "catboost":
        _require("catboost")
        from catboost import CatBoostRegressor

        cls = CatBoostRegressor
    else:
        raise ValueError(f"Неизвестная модель: {model_name!r}")

    allowed = _model_parameter_names(model_name, cls)
    if unknown := params.keys() - allowed:
        raise ValueError(f"Неизвестные параметры модели {model_name}: {sorted(unknown)}")
    estimator = cls(**effective_model_params(model_name, params, random_state))
    validate_estimator(model_name, estimator)
    return estimator


def effective_model_params(model_name: str, params: dict, random_state: int) -> dict:
    seed = {}
    if model_name == "catboost":
        if "random_state" not in params:
            seed["random_seed"] = random_state
    elif model_name not in {"dummy", "knn", "linear"}:
        seed["random_state"] = random_state
    return {**_DEFAULTS[model_name], **seed, **params}


def model_parameter_names(model_name: str, estimator) -> set[str]:
    return set(_model_parameter_names(model_name, type(estimator)))


@cache
def _model_parameter_names(model_name: str, estimator_class: type) -> frozenset[str]:
    names = {
        param.name
        for param in signature(estimator_class).parameters.values()
        if param.kind in {Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY}
    }
    names.update(estimator_class().get_params(deep=False), _DEFAULTS[model_name])
    if model_name == "lightgbm":
        from lightgbm.basic import _ConfigAliases

        for aliases in _ConfigAliases._get_all_param_aliases().values():
            names.update(aliases)
    return frozenset(names)


def validate_estimator(model_name: str, estimator) -> None:
    """Проверяет параметры без fit там, где это поддерживает оценщик."""
    if model_name == "catboost":
        from catboost import CatBoostError
        from catboost.core import _check_train_params, _process_synonyms

        params = estimator.get_params(deep=False)
        try:
            _process_synonyms(params)
            _check_train_params(params)
        except CatBoostError as exc:
            raise ValueError(f"Некорректные параметры CatBoost: {exc}") from exc
    elif hasattr(estimator, "_parameter_constraints"):
        estimator._validate_params()
    elif model_name in {"xgboost", "lightgbm"}:
        params = estimator.get_params(deep=False)
        minimums = {"n_estimators": 0, "max_depth": 0}
        if model_name == "lightgbm":
            minimums = {"n_estimators": 1, "num_leaves": 2}
        for name, minimum in minimums.items():
            value = params[name]
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Integral) or value < minimum
            ):
                raise ValueError(f"{model_name}: {name} должен быть целым числом >= {minimum}")
        rate = params["learning_rate"]
        if rate is not None and (
            not isinstance(rate, Real) or isinstance(rate, bool) or not rate >= 0
            or (model_name == "lightgbm" and rate == 0)
        ):
            raise ValueError(f"{model_name}: недопустимое значение learning_rate: {rate!r}")


class RegressionPipeline(Pipeline):
    def __init__(self, steps, *, clip_negative=False, memory=None, verbose=False):
        super().__init__(steps, memory=memory, verbose=verbose)
        self.clip_negative = clip_negative

    def predict(self, X, **params):
        return clip_predictions(super().predict(X, **params), self.clip_negative)


def build_pipeline(
    model_name: str,
    params: dict | None = None,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    random_state: int = 42,
    *,
    clip_negative: bool = False,
    numeric_scaler: str | None = None,
) -> Pipeline:
    """Собирает полный пайплайн (предобработка + модель)."""
    if model_name not in FAMILY_BY_MODEL:
        available = ", ".join(sorted(FAMILY_BY_MODEL))
        raise ValueError(f"Неизвестная модель {model_name!r}. Доступны: {available}")

    family = FAMILY_BY_MODEL[model_name]
    num_cols = num_cols or []
    cat_cols = cat_cols or []
    model_params = params or {}
    if model_name == "catboost":
        configured = model_params.get("cat_features")
        if configured is not None and (
            not isinstance(configured, (list, tuple))
            or not all(isinstance(col, str) for col in configured)
            or sorted(configured) != sorted(cat_cols)
        ):
            raise ValueError(f"Параметр cat_features должен совпадать с cat_cols: {cat_cols!r}")
        # CatBoost копирует get_params(). Кортеж имён совместим со sklearn.clone.
        model_params = {**model_params, "cat_features": tuple(cat_cols)}

    preprocessor = build_preprocessor(family, num_cols, cat_cols, numeric_scaler=numeric_scaler)
    estimator = _make_estimator(model_name, model_params, random_state)

    return RegressionPipeline(
        steps=[("prep", preprocessor), ("model", estimator)],
        clip_negative=clip_negative,
    )


__all__ = ["FAMILY_BY_MODEL", "build_pipeline"]
