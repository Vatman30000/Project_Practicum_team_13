from __future__ import annotations

import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from .astronomy import ASTRONOMICAL_COLUMNS, astronomy_features
from .config import CATEGORY_LEVELS, FeatureConfig
from .seasonality import add_seasonality, seasonality_columns
from .weather import WEATHER_FEATURES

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


def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    if not df.columns.is_unique:
        raise ValueError("В данных есть повторяющиеся имена колонок")
    if missing := set(columns) - set(df.columns):
        raise ValueError(f"В данных отсутствуют обязательные колонки: {sorted(missing)}")


def _validate_values(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> None:
    _require_columns(df, num_cols + cat_cols)
    for col in num_cols:
        values = df[col]
        if (
            not pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_complex_dtype(values)
            or not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all()
        ):
            raise ValueError(f"Колонка {col!r} должна содержать конечные числовые значения")
    for col in cat_cols:
        valid = df[col].isin(CATEGORY_LEVELS[col])
        if not valid.all():
            invalid = df.loc[~valid, col].unique().tolist()
            raise ValueError(f"Недопустимые значения категории {col!r}: {invalid!r}")


def _validate_hours(hours: pd.Series) -> None:
    if not (hours.between(0, 23) & hours.mod(1).eq(0)).fillna(False).all():
        raise ValueError("Час должен быть целым числом от 0 до 23")


def load_dataset(
    data_path: str | None = None,
    dataset: str = "joebeachcapital/seoul-bike-sharing/versions/1",
    *,
    target: str = "rented_bike_count",
    row_limit: int | None = None,
) -> pd.DataFrame:
    """Загружает датасет (локальный CSV или через kagglehub) и нормализует.

    Возвращает DataFrame с нормализованными колонками, колонкой `date`
    типа datetime и признаком `timestamp` для сортировки. Целевая колонка
    по умолчанию — `rented_bike_count`. Источник и хеш CSV доступны в attrs.
    Для закреплённого CSV `row_limit` ограничивает разбор первыми строками
    исходного файла. Хеш относится ко всему файлу.
    """
    if data_path:
        csv_path = Path(data_path).expanduser().resolve()
    else:
        import kagglehub

        csv_path = Path(kagglehub.dataset_download(dataset), "SeoulBikeData.csv").resolve()

    if row_limit is not None and not 0 < row_limit <= 8760:
        raise ValueError("row_limit должен лежать в диапазоне от 1 до 8760")
    expected_rows = 8760 if row_limit is None else row_limit
    content = csv_path.read_bytes()
    df = pd.read_csv(BytesIO(content), encoding="unicode_escape", nrows=row_limit)

    df.columns = [norm_col(c) for c in df.columns]
    df = df.rename(columns=_RENAME_MAP)

    _require_columns(df, ["date", *BASE_NUMERIC, *CAT_COLUMNS, "functioning_day", target])
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    if df["date"].isna().any():
        raise ValueError("В CSV есть пустые даты")
    hours = pd.to_numeric(df["hour"], errors="coerce")
    _validate_hours(hours)
    df["hour"] = hours.astype(int)
    _validate_values(df, [*BASE_NUMERIC, target], [*CAT_COLUMNS, "functioning_day"])
    df["timestamp"] = df["date"] + pd.to_timedelta(df["hour"], unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)

    if df["timestamp"].duplicated().any():
        raise ValueError("В данных есть повторяющиеся комбинации дата + час")
    if len(df) != expected_rows:
        raise ValueError(f"Ожидалось {expected_rows} строк, получено {len(df)}")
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
    if cfg.month_cyclic:
        angle = 2 * np.pi * (out["date"].dt.month - 1) / 12
        out["month_sin"] = np.sin(angle)
        out["month_cos"] = np.cos(angle)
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
    """Проверяет исходные признаки и возвращает копию с новыми колонками."""
    _require_columns(df, ["date"])
    if not pd.api.types.is_datetime64_any_dtype(df["date"]) or df["date"].isna().any():
        raise ValueError("Колонка 'date' должна содержать даты без пропусков")
    cat_cols = [*CAT_COLUMNS, "functioning_day"] if "functioning_day" in df else CAT_COLUMNS
    _validate_values(df, BASE_NUMERIC, cat_cols)
    _validate_hours(df["hour"])
    out = add_time_features(df, cfg)
    astronomical = [column for column in ASTRONOMICAL_COLUMNS if getattr(cfg, column)]
    if astronomical:
        out[astronomical] = astronomy_features(out["date"], out["hour"])[astronomical]
    for column, values in add_seasonality(out, cfg).items():
        out[column] = values
    for column, transform in WEATHER_FEATURES.items():
        if getattr(cfg, column):
            out[column] = transform(out, cfg)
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


def feature_groups(
    cfg: FeatureConfig,
    *,
    target: str = "rented_bike_count",
) -> tuple[list[str], list[str]]:
    """Возвращает списки числовых и категориальных входов в порядке модели."""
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
    if cfg.month_cyclic:
        num += ["month_sin", "month_cos"]
    num += [column for column in WEATHER_FEATURES if getattr(cfg, column)]
    num += seasonality_columns(cfg)
    num += [column for column in ASTRONOMICAL_COLUMNS if getattr(cfg, column)]
    cat_cols = ["day_type" if cfg.day_type and col == "holiday" else col for col in CAT_COLUMNS]
    if not cfg.include_seasons:
        cat_cols.remove("seasons")

    required = set(num + cat_cols) | {"date", "timestamp", "functioning_day"}
    if cfg.day_type:
        required.add("holiday")
    if any((cfg.restore_humidity, cfg.dew_point_deficit, cfg.vapor_pressure_deficit,
            cfg.apparent_temperature, cfg.heat_index_excess)):
        required.add("dew_point_temp")
    if target in required:
        raise ValueError(f"Целевая колонка {target!r} используется во входных признаках или разбиении")
    return num, cat_cols


def feature_columns(
    cfg: FeatureConfig,
    *,
    keep_non_functioning: bool = True,
    target: str = "rented_bike_count",
) -> list[str]:
    """Порядок входов модели, общий для всех семейств.

    keep_non_functioning сохранён для совместимости. Статус работы используется
    при разбиении и оценке и не входит в набор признаков общего пайплайна.
    """
    num, cat = feature_groups(cfg, target=target)
    return num + cat


__all__ = [
    "BASE_NUMERIC",
    "CAT_COLUMNS",
    "norm_col",
    "load_dataset",
    "add_time_features",
    "add_features",
    "feature_columns",
    "feature_groups",
]
