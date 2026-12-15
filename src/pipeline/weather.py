from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FeatureConfig

_MPH_PER_MPS = 3600 / 1609.344


def dew_point_deficit(frame: pd.DataFrame, cfg: FeatureConfig) -> pd.Series:
    """Разность температуры воздуха и точки росы, °C (NOAA/NWS)."""
    return frame["temperature"] - frame["dew_point_temp"]


def saturation_pressure(temperature: pd.Series) -> pd.Series:
    """Давление насыщения над водой, кПа, по уравнению FAO-56."""
    if temperature.le(-237.3).any():
        raise ValueError("Температура вне области определения формулы давления насыщения")
    return 0.6108 * np.exp(17.27 * temperature / (temperature + 237.3))


def vapor_pressure_deficit(frame: pd.DataFrame, cfg: FeatureConfig) -> pd.Series:
    """Почасовой VPD над жидкой водой, кПа."""
    saturated = saturation_pressure(frame["temperature"])
    actual = saturation_pressure(frame["dew_point_temp"])
    return (saturated - actual).clip(lower=0)


def comfort_humidity(frame: pd.DataFrame) -> pd.Series:
    """RH в процентах. Для записанных нулей восстанавливаем RH по T и Td."""
    humidity = frame["humidity"].astype(float)
    if not humidity.between(0, 100).all():
        raise ValueError("Относительная влажность должна быть от 0 до 100%")
    zero = humidity.eq(0)
    if zero.any():
        dewpoint = saturation_pressure(frame.loc[zero, "dew_point_temp"])
        saturated = saturation_pressure(frame.loc[zero, "temperature"])
        humidity.loc[zero] = (100 * dewpoint / saturated).clip(upper=100)
    return humidity


def apparent_temperature(frame: pd.DataFrame, cfg: FeatureConfig) -> pd.Series:
    """Теневая формула Bureau of Meteorology, °C. Скорость ветра в м/с."""
    temperature = frame["temperature"]
    vapor_hpa = (comfort_humidity(frame) / 100) * 6.105 * np.exp(
        17.27 * temperature / (237.7 + temperature)
    )
    wind = frame["wind_speed"] if cfg.apparent_temperature_wind else 0
    return temperature + 0.33 * vapor_hpa - 0.70 * wind - 4.0


def wind_chill_deficit(frame: pd.DataFrame, cfg: FeatureConfig) -> pd.Series:
    """Охлаждение T − WCT, °C. Вне режима Wind Chill добавка равна нулю."""
    air_f = 1.8 * frame["temperature"] + 32
    wind_mph = _MPH_PER_MPS * frame["wind_speed"]
    active = air_f.le(50) & wind_mph.gt(3)
    speed_factor = wind_mph.loc[active] ** 0.16
    air = air_f.loc[active]
    chill = 35.74 + 0.6215 * air - 35.75 * speed_factor + 0.4275 * air * speed_factor
    deficit = pd.Series(0.0, index=frame.index)
    deficit.loc[active] = ((air - chill) / 1.8).clip(lower=0)
    return deficit


def heat_index_air_inputs(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    air_f = 1.8 * frame["temperature"] + 32
    humidity = comfort_humidity(frame)
    simple = 0.5 * (air_f + 61.0 + 1.2 * (air_f - 68.0) + 0.094 * humidity)
    return air_f, humidity, (simple + air_f) / 2


def heat_index_excess(frame: pd.DataFrame, cfg: FeatureConfig) -> pd.Series:
    """Превышение Heat Index над T, °C, в тёплом режиме NWS."""
    air_f, humidity, screening = heat_index_air_inputs(frame)
    active = screening.ge(80)
    t, rh = air_f.loc[active], humidity.loc[active]
    hi = (
        -42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
        - 0.00683783 * t**2 - 0.05481717 * rh**2 + 0.00122874 * t**2 * rh
        + 0.00085282 * t * rh**2 - 0.00000199 * t**2 * rh**2
    )
    dry = rh.lt(13) & t.between(80, 112)
    hi.loc[dry] -= (13 - rh.loc[dry]) / 4 * np.sqrt((17 - (t.loc[dry] - 95).abs()) / 17)
    wet = rh.gt(85) & t.between(80, 87)
    hi.loc[wet] += (rh.loc[wet] - 85) / 10 * (87 - t.loc[wet]) / 5
    excess = pd.Series(0.0, index=frame.index)
    excess.loc[active] = ((hi - t) / 1.8).clip(lower=0)
    return excess


def temperature_solar(frame: pd.DataFrame, cfg: FeatureConfig) -> pd.Series:
    """Билинейное взаимодействие T × радиация, °C·МДж/м²."""
    return frame["temperature"] * frame["solar_radiation"]


WEATHER_FEATURES = {
    "dew_point_deficit": dew_point_deficit,
    "vapor_pressure_deficit": vapor_pressure_deficit,
    "apparent_temperature": apparent_temperature,
    "wind_chill_deficit": wind_chill_deficit,
    "heat_index_excess": heat_index_excess,
    "temperature_solar": temperature_solar,
}
