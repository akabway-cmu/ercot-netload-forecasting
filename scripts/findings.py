"""Two findings: forecast difficulty by year, and reserve sizing on 2024."""

from pathlib import Path

import numpy as np
import pandas as pd

from netload.data import load_ercot
from netload.evaluate import interval_scores, point_errors
from netload.features import build_features
from netload.models import TREE_FEATURES, xgb_quantile_model

RESULTS = Path(__file__).resolve().parents[1] / "results"

df = load_ercot()
X, y = build_features(df)
year = df["local_time"].loc[X.index].dt.year

# Finding 1: train on all earlier years, test on each later year.
rows = {}
for test_year in [2022, 2023, 2024]:
    train, test = year < test_year, year == test_year
    model = xgb_quantile_model().fit(X.loc[train, TREE_FEATURES], y[train])
    f = np.sort(model.predict(X.loc[test, TREE_FEATURES]), axis=1)
    in_year = df["local_time"].dt.year == test_year
    rows[test_year] = {
        "solar_installed_end_gw": df.loc[in_year, "solar_installed"].iloc[-1] / 1000,
        "solar_share_pct": 100 * df.loc[in_year, "solar_generation"].sum() / df.loc[in_year, "total_load"].sum(),
        "baseline_mae_pct": point_errors(y[test], X.loc[test, "net_load_lag48"])["mae_pct"],
        "p50_mae_pct": point_errors(y[test], f[:, 1])["mae_pct"],
        "raw_band_coverage_pct": interval_scores(y[test], f[:, 0], f[:, 2])["coverage_pct"],
    }
by_year = pd.DataFrame(rows).T.round(1)
by_year.index.name = "test_year"
by_year.to_csv(RESULTS / "error_by_year.csv")
print("Finding 1: forecast difficulty by year (each year forecast from all earlier years)")
print(by_year.to_string())

# Finding 2: reserve to cover 95% of hours where net load comes in above the P50 forecast.
train, val, test = year <= 2022, year == 2023, year == 2024
model = xgb_quantile_model(quantiles=[0.5, 0.95]).fit(X.loc[train, TREE_FEATURES], y[train])
f_val = np.sort(model.predict(X.loc[val, TREE_FEATURES]), axis=1)
f_test = np.sort(model.predict(X.loc[test, TREE_FEATURES]), axis=1)
y_val, y_test = y[val].to_numpy(), y[test].to_numpy()
level = 0.95 * (1 + 1 / len(y_val))

# Fixed rule: reserve is a constant share of the P50 forecast, set on 2023.
share = np.quantile((y_val - f_val[:, 0]) / f_val[:, 0], level)
fixed = share * f_test[:, 0]

# Forecast-based rule: reserve is P95 minus P50, with P95 raised by an amount set on 2023.
lift = np.quantile(y_val - f_val[:, 1], level)
dynamic = f_test[:, 1] + lift - f_test[:, 0]

reserve = pd.DataFrame({
    f"Fixed {100 * share:.1f}% of forecast": {
        "covered_pct": 100 * np.mean(y_test <= f_test[:, 0] + fixed),
        "mean_reserve_mw": fixed.mean(), "max_reserve_mw": fixed.max()},
    "Forecast-based (P95 - P50)": {
        "covered_pct": 100 * np.mean(y_test <= f_test[:, 0] + dynamic),
        "mean_reserve_mw": dynamic.mean(), "max_reserve_mw": dynamic.max()},
}).T.round(1)
reserve.index.name = "rule"
reserve.to_csv(RESULTS / "reserve_2024.csv")
print("\nFinding 2: reserve on 2024 (rules set on 2023)")
print(reserve.to_string())

# Where do the misses fall? Coverage in the 5% of 2024 hours with the highest net load,
# picked two ways: by the P50 forecast (known a day ahead) and by the actual net load (known only afterwards).
peak_sets = {
    "Top 5% by forecast": f_test[:, 0] >= np.quantile(f_test[:, 0], 0.95),
    "Top 5% by actual": y_test >= np.quantile(y_test, 0.95),
}
peak_rows = []
for hours, peak in peak_sets.items():
    for rule, r in [(f"Fixed {100 * share:.1f}% of forecast", fixed),
                    ("Forecast-based (P95 - P50)", dynamic)]:
        peak_rows.append({"hours": hours, "rule": rule,
                          "covered_pct": 100 * np.mean((y_test <= f_test[:, 0] + r)[peak]),
                          "mean_reserve_mw": r[peak].mean()})
peaks = pd.DataFrame(peak_rows).set_index(["hours", "rule"]).round(1)
peaks.to_csv(RESULTS / "reserve_2024_peak_hours.csv")
print("\nThe same rules in the 5% of 2024 hours with the highest net load")
print(peaks.to_string())