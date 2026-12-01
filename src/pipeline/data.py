from __future__ import annotations

import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FeatureConfig

BASE_NUMERIC = [
    "hour",
    "temperature",
    "humidity",
    "wind_speed",
    "visibility",
    "dew_point_temp",
    "solar_radiation",
    "rainfall",
    "snowfall",
]

CAT_COLUMNS = ["seasons", "holiday"]

_ADDED_HOLIDAYS = ("2018-05-05", "2018-05-07", "2018-06-13", "2018-09-26")


def norm_col(name: str) -> str:
    """Приводит название колонки из CSV к единому нижнему регистру."""
    name = str(name).strip().lower()
    name = name.replace("°c", "").replace("°", "")
    name = name.replace("%", "")
    name = name.replace("(", "").replace(")", "")
    name = name.replace("/", "_")
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


_RENAME_MAP = {
    "wind_speed_m_s": "wind_speed",
    "visibility_10m": "visibility",
    "dew_point_temperature": "dew_point_temp",
    "solar_radiation_mj_m2": "solar_radiation",
    "rainfallmm": "rainfall",
    "snowfall_cm": "snowfall",
}


def load_dataset(
    data_path: str | None = None,
    dataset: str = "joebeachcapital/seoul-bike-sharing/versions/1",
    *,
    target: str = "rented_bike_count",
) -> pd.DataFrame:
    """Загружает датасет (локальный CSV или через kagglehub) и нормализует.

    Возвращает DataFrame с нормализованными колонками, колонкой `date`
    типа datetime и признаком `timestamp` для сортировки. Целевая колонка
    по умолчанию — `rented_bike_count`. Источник и хеш CSV доступны в attrs.
    """
    if data_path:
        csv_path = Path(data_path).expanduser().resolve()
    else:
        import kagglehub

        csv_path = Path(kagglehub.dataset_download(dataset), "SeoulBikeData.csv").resolve()

    content = csv_path.read_bytes()
    df = pd.read_csv(BytesIO(content), encoding="unicode_escape")

    df.columns = [norm_col(c) for c in df.columns]
    df = df.rename(columns=_RENAME_MAP)

    if not df.columns.is_unique:
        raise ValueError("После нормализации имён есть повторяющиеся колонки")
    missing = {"date", *BASE_NUMERIC, *CAT_COLUMNS, target} - set(df.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют обязательные колонки: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    if df["date"].isna().any():
        raise ValueError("В CSV есть пустые даты")
    hours = pd.to_numeric(df["hour"], errors="coerce")
    if not (hours.between(0, 23) & hours.mod(1).eq(0)).all():
        raise ValueError("В CSV час должен быть целым числом от 0 до 23")
    df["hour"] = hours.astype(int)
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"], unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError("В данных есть повторяющиеся комбинации дата + час")
    if len(df) != 8760:
        raise ValueError(f"Ожидалось 8760 строк, получено {len(df)}")
    if not df["timestamp"].diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Временная сетка должна быть непрерывной с шагом в один час")

    df.attrs["dataset"] = {
        "source": "local" if data_path else "kagglehub",
        "dataset": None if data_path else dataset,
        "path": str(csv_path),
        "sha256": sha256(content).hexdigest(),
    }
    return df


def add_time_features(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Добавляет временные признаки согласно FeatureConfig."""
    out = df.copy()

    if cfg.day_of_week or cfg.day_type:
        out["day_of_week"] = out["date"].dt.day_of_week
    if cfg.month:
        out["month"] = out["date"].dt.month
    if cfg.is_weekend and not cfg.day_type:
        out["is_weekend"] = (out["date"].dt.day_of_week >= 5).astype(int)
    if cfg.hour_cyclic:
        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    if cfg.hour_peak_distance:
        for peak in (8, 18):
            distance = (out["hour"] - peak).abs()
            out[f"hour_dist_to_{peak}"] = np.minimum(distance, 24 - distance)
        out["hour_dist_to_peak"] = out[["hour_dist_to_8", "hour_dist_to_18"]].min(axis=1)

    if cfg.correct_holidays:
        out.loc[out["date"].isin(pd.to_datetime(_ADDED_HOLIDAYS)), "holiday"] = "Holiday"
    if cfg.day_type:
        holiday = out["holiday"].eq("Holiday").to_numpy(dtype=bool, na_value=False)
        weekend = out["day_of_week"].ge(5).to_numpy(dtype=bool, na_value=False)
        out["day_type"] = np.select(
            [holiday, weekend], ["holiday", "weekend"], default="weekday"
        )

    return out


def add_features(df: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Применяет построчные погодные и календарные преобразования."""
    out = add_time_features(df, cfg)
    if cfg.precipitation_flags:
        out["has_rain"] = out["rainfall"].gt(0).fillna(False).astype(int)
        out["has_snow"] = out["snowfall"].gt(0).fillna(False).astype(int)
    if cfg.log_precipitation:
        columns = ["rainfall", "snowfall"]
        precipitation = out[columns]
        if precipitation.lt(0).any().any():
            raise ValueError("Для log1p значения осадков должны быть неотрицательными")
        out[columns] = np.log1p(precipitation)
    if cfg.restore_humidity:
        zero = out["humidity"].eq(0).fillna(False)
        if zero.any():
            temperature, dew_point = out.loc[
                zero, ["temperature", "dew_point_temp"]
            ].to_numpy(dtype=float, na_value=np.nan).T
            if (
                not np.isfinite([temperature, dew_point]).all()
                or (temperature == -243.5).any()
                or (dew_point == -243.5).any()
            ):
                raise ValueError("Некорректная температура для восстановления влажности")
            out["humidity"] = out["humidity"].astype(float)
            out.loc[zero, "humidity"] = 100 * np.exp(
                17.67 * dew_point / (243.5 + dew_point)
                - 17.67 * temperature / (243.5 + temperature)
            )
    return out


def feature_columns(cfg: FeatureConfig, *, keep_non_functioning: bool = True) -> list[str]:
    """Порядок признаков, подаваемых в модель (числовые + категориальные)."""
    num = [
        col for col in BASE_NUMERIC if not (cfg.drop_dew_point and col == "dew_point_temp")
    ]
    if cfg.precipitation_flags:
        num += ["has_rain", "has_snow"]
    if cfg.day_of_week or cfg.day_type:
        num.append("day_of_week")
    if cfg.month:
        num.append("month")
    if cfg.is_weekend and not cfg.day_type:
        num.append("is_weekend")
    if cfg.hour_cyclic:
        num += ["hour_sin", "hour_cos"]
    if cfg.hour_peak_distance:
        num += ["hour_dist_to_8", "hour_dist_to_18", "hour_dist_to_peak"]
    cat_cols = [
        "day_type" if cfg.day_type and col == "holiday" else col
        for col in CAT_COLUMNS
        if keep_non_functioning or col != "functioning_day"
    ]
    return num + cat_cols


__all__ = [
    "BASE_NUMERIC",
    "CAT_COLUMNS",
    "norm_col",
    "load_dataset",
    "add_time_features",
    "add_features",
    "feature_columns",
]
