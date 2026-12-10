from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FeatureConfig

SEOUL_LATITUDE = 37.5714  # NOAA GML, station SEL
SEASON_BY_MONTH = (
    "Winter", "Winter", "Spring", "Spring", "Spring", "Summer",
    "Summer", "Summer", "Autumn", "Autumn", "Autumn", "Winter",
)
WARMTH = {"Winter": -1, "Spring": 0, "Summer": 1, "Autumn": 0}
SIMILARITY_COLUMNS = {label: f"similarity_{label.lower()}" for label in WARMTH}


def meteorological_season(dates: pd.Series) -> pd.Series:
    return dates.dt.month.map(dict(enumerate(SEASON_BY_MONTH, 1)))


def daylight_hours(dates: pd.Series) -> pd.Series:
    """Геометрическая продолжительность дня в Сеуле, часы (FAO-56)."""
    latitude = np.deg2rad(SEOUL_LATITUDE)
    day = dates.dt.day_of_year
    declination = 0.409 * np.sin(2 * np.pi * day / 365 - 1.39)
    sunset_angle = np.arccos(-np.tan(latitude) * np.tan(declination))
    return 24 / np.pi * sunset_angle


def season_progress(dates: pd.Series) -> pd.Series:
    """Доля сезона от 0 в первый день до 1 в последний день."""
    month = dates.dt.month
    start_month = 3 * ((month % 12) // 3)
    start_year = dates.dt.year - ((start_month == 0) & (month < 12)).astype(int)
    start = pd.to_datetime({
        "year": start_year, "month": start_month.replace(0, 12), "day": 1,
    })
    end = start + pd.DateOffset(months=3)
    return (dates.dt.normalize() - start).dt.days / ((end - start).dt.days - 1)


def add_seasonality(frame: pd.DataFrame, config: FeatureConfig) -> dict[str, pd.Series]:
    """Рассчитывает только включённые календарные входы по дате."""
    dates = frame["date"]
    features = {}
    if config.season_warmth or config.transition_season or config.season_similarity:
        warmth = meteorological_season(dates).map(WARMTH)
        if config.season_warmth:
            features["season_warmth"] = warmth
        if config.transition_season:
            features["transition_season"] = warmth.eq(0).astype(int)
        if config.season_similarity:
            for label, column in SIMILARITY_COLUMNS.items():
                features[column] = 1 - (warmth - WARMTH[label]).abs() / 2
    if config.daylight_hours:
        features["daylight_hours"] = daylight_hours(dates)
    if config.season_progress:
        features["season_progress"] = season_progress(dates)
    return features


def seasonality_columns(config: FeatureConfig) -> list[str]:
    columns = [
        name for name in ("season_warmth", "transition_season", "daylight_hours", "season_progress")
        if getattr(config, name)
    ]
    if config.season_similarity:
        columns.extend(SIMILARITY_COLUMNS.values())
    return columns
