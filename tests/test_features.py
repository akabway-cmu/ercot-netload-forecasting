import pandas as pd

from netload.data import load_ercot
from netload.features import build_features, solar_elevation


def test_no_feature_uses_data_after_the_forecast_is_made():
    df = load_ercot()
    issue = pd.Timestamp("2023-07-10 10:00", tz="America/Chicago")
    next_day = df["local_time"].dt.date == pd.Timestamp("2023-07-11").date()

    X_before, _ = build_features(df)

    changed = df.copy()
    changed.loc[changed["local_time"] > issue, "net_load"] = 1e9
    X_after, _ = build_features(changed)

    rows = X_before.index.intersection(df.index[next_day])
    assert len(rows) == 24
    pd.testing.assert_frame_equal(X_before.loc[rows], X_after.loc[rows])


def test_sun_is_high_at_noon_in_june_and_below_horizon_at_midnight():
    noon = pd.DatetimeIndex([pd.Timestamp("2024-06-21 13:00", tz="America/Chicago")]).tz_convert("UTC")
    midnight = pd.DatetimeIndex([pd.Timestamp("2024-06-21 00:00", tz="America/Chicago")]).tz_convert("UTC")
    assert solar_elevation(noon)[0] > 60
    assert solar_elevation(midnight)[0] < 0