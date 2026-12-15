from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from .config import SplitConfig

_TARGET_ORIGINAL = "rented_bike_count"

TimePartitions = tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]


def working_hours_mask(df: pd.DataFrame) -> pd.Series:
    if "functioning_day" not in df.columns:
        raise ValueError("В датасете отсутствует колонка functioning_day")
    status = df["functioning_day"].astype("string").str.strip().str.lower()
    valid = status.isin(("yes", "no"))
    if not valid.all():
        invalid = df.loc[~valid, "functioning_day"].unique().tolist()
        raise ValueError(f"Недопустимые статусы functioning_day: {invalid!r}")
    return status.eq("yes")



def chronological_split(
    df: pd.DataFrame,
    cfg: SplitConfig,
    target: str = _TARGET_ORIGINAL,
) -> TimePartitions:
    """Делит отсортированный по времени датафрейм на train/val/test.

    Порядок индексов хронологический (без shuffle). Test замораживается и
    не используется при подборе. Если `keep_non_functioning` выключен,
    нерабочие часы отфильтровываются из всех трёх выборок после разбиения.
    """
    selected, _ = split_with_all_hours(df, cfg)
    return selected


def _split_boundaries(df: pd.DataFrame, cfg: SplitConfig) -> tuple[int, int]:
    n = len(df)

    train_end = int(n * cfg.train_frac)
    val_end = train_end + int(n * cfg.val_frac)

    if not (0 < train_end < val_end < n):
        raise ValueError(
            "Некорректные доли train/val: "
            "проверьте train_frac и val_frac"
        )
    return train_end, val_end


def _filter_working_hours(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    working = frame.loc[working_hours_mask(frame)]
    if working.empty:
        raise ValueError(f"Выборка {name} оказалась пустой после фильтрации")
    return working.copy()


def tuning_partition(df: pd.DataFrame, cfg: SplitConfig, *, validation: bool = False):
    """Извлекает одну выборку для тюнинга, сохраняя исходные границы сплита."""
    train_end, val_end = _split_boundaries(df, cfg)
    name = "Validation" if validation else "Train"
    all_hours = df.iloc[train_end:val_end] if validation else df.iloc[:train_end]
    working = all_hours.copy() if cfg.keep_non_functioning else _filter_working_hours(all_hours, name)
    return working, all_hours


def split_with_all_hours(df: pd.DataFrame, cfg: SplitConfig) -> tuple[TimePartitions, TimePartitions]:
    """Возвращает рабочие выборки пайплайна и исходные интервалы до фильтрации."""
    train_end, val_end = _split_boundaries(df, cfg)

    all_hours = (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:val_end].copy(),
        df.iloc[val_end:].copy(),
    )
    if cfg.keep_non_functioning:
        return all_hours, all_hours

    working_hours = (
        _filter_working_hours(all_hours[0], "Train"),
        _filter_working_hours(all_hours[1], "Validation"),
        _filter_working_hours(all_hours[2], "Test"),
    )
    return working_hours, all_hours



def make_time_series_cv(cfg: SplitConfig) -> TimeSeriesSplit:
    """TimeSeriesSplit для кросс-валидации внутри train."""
    return TimeSeriesSplit(n_splits=cfg.cv_splits, gap=cfg.cv_gap)


def cross_validate(
    pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv,
    fit_params: dict | None = None,
) -> np.ndarray:
    """RMSE по каждому временному фолду (положительные значения).

    Ручной цикл с deepcopy обучает отдельную копию пайплайна на каждом фолде
    и передаёт в fit дополнительные `fit_params`, если они заданы.
    """
    fit_params = fit_params or {}
    scores = []
    for train_idx, val_idx in cv.split(X_train):
        fold_model = deepcopy(pipeline)
        fold_model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx], **fit_params)
        pred = fold_model.predict(X_train.iloc[val_idx])
        scores.append(float(np.sqrt(mean_squared_error(y_train.iloc[val_idx], pred))))
    return np.asarray(scores)


def clip_predictions(y_pred, clip_negative: bool) -> np.ndarray:
    predictions = np.asarray(y_pred)
    return np.maximum(predictions, 0) if clip_negative else predictions


def regression_metrics(
    y_true,
    y_pred,
    clip_negative: bool = True,
) -> dict[str, float]:
    """Основная (RMSE) и вспомогательные (MAE, R²) метрики."""
    y_pred = clip_predictions(y_pred, clip_negative)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


__all__ = ["chronological_split", "make_time_series_cv", "cross_validate", "regression_metrics"]
