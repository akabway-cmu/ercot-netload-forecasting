"""Load the ERCOT hourly file and check its quality."""

from pathlib import Path

import pandas as pd

LOCAL_TZ = "America/Chicago"
DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "ercot_2021_2024_hourly.csv"



def load_ercot(path=DATA_FILE):
    """Return the data indexed by UTC hour, with a local_time column in Central Time.

    The file stores UTC without a time zone, so every hour is unique even across
    daylight-saving changes. Rows outside 2021-2024 in Central Time are dropped.
    """
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize("UTC")
    df = df.set_index("time").sort_index()
    df["local_time"] = df.index.tz_convert(LOCAL_TZ)
    df = df[df["local_time"].dt.year.between(2021, 2024)]
    return df



def check_quality(df):
    """Return a dictionary of simple checks on the data."""
    full_range = pd.date_range(df.index.min(), df.index.max(), freq="h")
    net_load_check = df["total_load"] - df["wind_generation"] - df["solar_generation"]
    night = df["clear_sky_proxy"] == 0
    power_cols = ["total_load", "wind_generation", "solar_generation"]
    return {
        "rows": len(df),
        "first_local": str(df["local_time"].iloc[0]),
        "last_local": str(df["local_time"].iloc[-1]),
        "missing_hours": len(full_range.difference(df.index)),
        "duplicate_hours": int(df.index.duplicated().sum()),
        "missing_values": int(df.isna().sum().sum()),
        "negative_values": int((df[power_cols] < 0).sum().sum()),
        "net_load_max_error_mw": float((net_load_check - df["net_load"]).abs().max()),
        "max_solar_at_night_mw": float(df.loc[night, "solar_generation"].max()),
    }