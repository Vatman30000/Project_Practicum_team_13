from __future__ import annotations

from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    ParameterSampler,
    RandomizedSearchCV,
)

from .config import TuningConfig
from .models import model_parameter_names, validate_estimator

RMSE_SCORING = "neg_root_mean_squared_error"


def build_search(
    pipeline,
    cfg: TuningConfig,
    cv,
    random_state: int = 42,
    *,
    model_name: str | None = None,
):
    """Проверяет параметры и создаёт ещё не обученный поиск."""
    if cfg.method == "none":
        return None
    if cfg.method not in {"random", "grid"}:
        raise ValueError(f"Неизвестный метод тюнинга: {cfg.method!r}")
    if not cfg.param_distributions:
        raise ValueError("Для тюнинга укажите TuningConfig.param_distributions")
    if cfg.method == "random" and (type(cfg.n_iter) is not int or cfg.n_iter < 1):
        raise ValueError("n_iter должен быть положительным целым числом")

    grids = cfg.param_distributions
    if isinstance(grids, dict):
        grids = [grids]
    if any("model__cat_features" in grid for grid in grids):
        raise ValueError("Категориальные признаки задаются через cat_cols при сборке пайплайна")

    scorer = get_scorer(cfg.scoring)
    if model_name is not None:
        model = pipeline.named_steps["model"]
        if cfg.method == "random":
            candidates = ParameterSampler(
                cfg.param_distributions, cfg.n_iter, random_state=random_state
            )
            grids = candidates.param_distributions
        else:
            candidates = ParameterGrid(cfg.param_distributions)
            grids = candidates.param_grid
        allowed = {f"model__{name}" for name in model_parameter_names(model_name, model)}
        if unknown := {name for grid in grids for name in grid} - allowed:
            raise ValueError(
                f"Несовместимые параметры поиска для {model_name}: {sorted(unknown)}"
            )
        for candidate in candidates:
            params = {name.removeprefix("model__"): value for name, value in candidate.items()}
            validate_estimator(model_name, clone(model).set_params(**params))

    search_by_rmse = cfg.scoring == RMSE_SCORING
    common = dict(
        estimator=pipeline,
        scoring=scorer if search_by_rmse else {"objective": scorer, "rmse": RMSE_SCORING},
        cv=cv,
        refit=True if search_by_rmse else "objective",
        return_train_score=True,
        n_jobs=2,
        error_score="raise",
    )
    if cfg.method == "random":
        return RandomizedSearchCV(
            param_distributions=cfg.param_distributions,
            n_iter=cfg.n_iter,
            random_state=random_state,
            **common,
        )
    return GridSearchCV(param_grid=cfg.param_distributions, **common)


def tune(
    pipeline,
    X_train,
    y_train,
    cfg: TuningConfig,
    cv,
    random_state: int = 42,
    fit_params: dict | None = None,
):
    """Подбирает гиперпараметры. Возвращает обученный search-объект.

    У search доступны `.best_params_`, `.best_score_`, `.best_estimator_`,
    `.cv_results_`. Для `method="none"` возвращает None (без тюнинга).
    Дополнительные `fit_params` передаются в fit каждой оцениваемой конфигурации.
    """
    search = build_search(pipeline, cfg, cv, random_state)
    if search is not None:
        search.fit(X_train, y_train, **(fit_params or {}))
    return search


__all__ = ["build_search", "tune"]
