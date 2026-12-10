from __future__ import annotations

import numpy as np
import pandas as pd

from .seasonality import SEOUL_LATITUDE

SEOUL_LONGITUDE = 126.9658  # NOAA GML, station SEL
SEOUL_TIMEZONE = "Asia/Seoul"
STANDARD_HORIZON = -0.833  # геометрическая высота центра Солнца в градусах
ASTRONOMICAL_COLUMNS = (
    "solar_elevation", "is_daylight", "hours_since_sunrise", "hours_to_sunset", "daylight_change",
)


def _solar_terms(day: pd.DatetimeIndex, clock_minutes) -> tuple[np.ndarray, np.ndarray]:
    """Ряд NOAA для уравнения времени (минуты) и склонения (радианы)."""
    year_days = np.where(day.is_leap_year, 366, 365)
    angle = 2 * np.pi / year_days * (day.day_of_year - 1 + (clock_minutes - 720) / 1440)
    eqtime = 229.18 * (
        0.000075 + 0.001868 * np.cos(angle) - 0.032077 * np.sin(angle)
        - 0.014615 * np.cos(2 * angle) - 0.040849 * np.sin(2 * angle)
    )
    declination = (
        0.006918 - 0.399912 * np.cos(angle) + 0.070257 * np.sin(angle)
        - 0.006758 * np.cos(2 * angle) + 0.000907 * np.sin(2 * angle)
        - 0.002697 * np.cos(3 * angle) + 0.00148 * np.sin(3 * angle)
    )
    return np.asarray(eqtime), np.asarray(declination)


def _utc_offset_minutes(local_times: pd.DatetimeIndex) -> np.ndarray:
    delta = local_times.tz_localize(None) - local_times.tz_convert("UTC").tz_localize(None)
    return np.asarray(delta.total_seconds() / 60)


def clock_sunrise_sunset(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Приближённые минуты местного времени для восхода и заката."""
    noon = (dates + pd.Timedelta(hours=12)).tz_localize(SEOUL_TIMEZONE)
    eqtime, declination = _solar_terms(noon, 720)
    latitude = np.deg2rad(SEOUL_LATITUDE)
    horizon = np.deg2rad(STANDARD_HORIZON)
    crossing = (np.sin(horizon) - np.sin(latitude) * np.sin(declination)) / (
        np.cos(latitude) * np.cos(declination)
    )
    arc_minutes = 4 * np.rad2deg(np.arccos(np.clip(crossing, -1, 1)))
    solar_noon = 720 - 4 * SEOUL_LONGITUDE - eqtime + _utc_offset_minutes(noon)
    return solar_noon - arc_minutes, solar_noon + arc_minutes


def astronomy_features(dates: pd.Series, hours: pd.Series) -> pd.DataFrame:
    """Рассчитывает пять астрономических признаков по местной дате и часу."""
    days = pd.DatetimeIndex(dates.dt.normalize())
    clock_minutes = hours.to_numpy(dtype=float) * 60
    times = (days + pd.to_timedelta(clock_minutes, unit="min")).tz_localize(SEOUL_TIMEZONE)
    eqtime, declination = _solar_terms(times, clock_minutes)
    true_solar_minutes = clock_minutes + eqtime + 4 * SEOUL_LONGITUDE - _utc_offset_minutes(times)
    hour_angle = np.deg2rad(true_solar_minutes / 4 - 180)
    latitude = np.deg2rad(SEOUL_LATITUDE)
    sine_elevation = (
        np.sin(latitude) * np.sin(declination)
        + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle)
    )
    elevation = np.rad2deg(np.arcsin(np.clip(sine_elevation, -1, 1)))
    sunrise, sunset = clock_sunrise_sunset(days)
    previous_rise, previous_set = clock_sunrise_sunset(days - pd.Timedelta(days=1))
    return pd.DataFrame({
        "solar_elevation": elevation,
        "is_daylight": (elevation > 0).astype(int),
        "hours_since_sunrise": (clock_minutes - sunrise) / 60,
        "hours_to_sunset": (sunset - clock_minutes) / 60,
        "daylight_change": (sunset - sunrise) - (previous_set - previous_rise),
    }, index=dates.index)
