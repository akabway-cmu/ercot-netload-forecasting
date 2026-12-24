"""Day-ahead features that only use information known when the forecast is made."""

import holidays
import numpy as np
import pandas as pd

# Reference point for the sun's position: West Texas, where most ERCOT solar is built.
SOLAR_LAT, SOLAR_LON = 31.5, -102.0


def solar_elevation(utc_index, lat=SOLAR_LAT, lon=SOLAR_LON):
    """Sun elevation angle in degrees at the middle of each hour (NOAA approximation).

    ERCOT time stamps mark the end of each hour, so the middle is 30 minutes earlier.
    """
    t = utc_index - pd.Timedelta(minutes=30)
    day = t.day_of_year.to_numpy()
    hour = t.hour.to_numpy() + t.minute.to_numpy() / 60
    g = 2 * np.pi / 365 * (day - 1 + (hour - 12) / 24)
    eq_time = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                        - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    solar_time = hour * 60 + eq_time + 4 * lon
    hour_angle = np.radians(solar_time / 4 - 180)
    lat_r = np.radians(lat)
    cos_zenith = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(hour_angle)
    return np.degrees(np.arcsin(np.clip(cos_zenith, -1, 1)))



def build_features(df):
    """Return the feature table and the target (net load) for day-ahead forecasting.

    A forecast is made at 10:00 Texas time for every hour of the next day. The latest
    target hour is 37 hours after that, so net load from 48 hours before each target
    hour is always known in time. Anything more recent would leak future information.
    """
    local = df["local_time"]
    us_holidays = holidays.country_holidays("US", years=range(2021, 2025))
    sun = np.clip(np.sin(np.radians(solar_elevation(df.index))), 0, None)

    X = pd.DataFrame(index=df.index)
    X["hour"] = local.dt.hour
    X["weekday"] = local.dt.day_of_week
    X["month"] = local.dt.month
    X["holiday"] = local.dt.date.map(lambda d: d in us_holidays).astype(int)
    X["sun_height"] = sun
    X["solar_installed"] = df["solar_installed"]
    X["wind_installed"] = df["wind_installed"]
    X["net_load_lag48"] = df["net_load"].shift(48)
    X["net_load_lag168"] = df["net_load"].shift(168)

    y = df["net_load"]
    keep = X.notna().all(axis=1)
    return X[keep], y[keep]