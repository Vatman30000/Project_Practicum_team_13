import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def hourly_data():
    timestamp = pd.date_range("2018-05-04", periods=120, freq="h")
    row = np.arange(len(timestamp))
    return pd.DataFrame({
        "timestamp": timestamp,
        "date": timestamp.normalize(),
        "hour": timestamp.hour,
        "temperature": 12.0 + row / 10,
        "humidity": 70.0 - row / 5,
        "wind_speed": 1.0 + row % 5,
        "visibility": 1000 + row,
        "dew_point_temp": 8.0 + row / 15,
        "solar_radiation": row % 7 / 10,
        "rainfall": (row % 3).astype(float),
        "snowfall": (row % 4).astype(float),
        "seasons": ["Spring"] * len(timestamp),
        "holiday": np.where(row >= 96, "Holiday", "No Holiday"),
        "functioning_day": np.where(row % 11 == 0, "No", "Yes"),
        "rented_bike_count": 50 + row % 24,
    })


@pytest.fixture
def calendar_weather_rows(hourly_data):
    frame = hourly_data.iloc[[23, 24, 32, 66, 72, 96]].reset_index(drop=True)
    frame["rainfall"] = [0.0, 3.0, 0.0, 0.0, 0.0, 0.0]
    frame["snowfall"] = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    frame.loc[0, ["temperature", "dew_point_temp", "humidity"]] = [10.0, 0.0, 0.0]
    return frame
