"""Figures of the 2024 forecast band and the two reserve rules for one summer week."""

from pathlib import Path

import numpy as np

from netload.data import load_ercot
from netload.evaluate import conformal_widening
from netload.features import build_features
from netload.models import TREE_FEATURES, xgb_quantile_model
from netload.plots import forecast_week, reserve_week

RESULTS = Path(__file__).resolve().parents[1] / "results"
WEEK = ("2024-08-19", "2024-08-26")

df = load_ercot()
X, y = build_features(df)
local = df["local_time"].loc[X.index]
year = local.dt.year
train, val, test = year <= 2022, year == 2023, year == 2024

band_model = xgb_quantile_model().fit(X.loc[train, TREE_FEATURES], y[train])
b_val = np.sort(band_model.predict(X.loc[val, TREE_FEATURES]), axis=1)
b_test = np.sort(band_model.predict(X.loc[test, TREE_FEATURES]), axis=1)
widen = conformal_widening(y[val], b_val[:, 0], b_val[:, 2])

res_model = xgb_quantile_model(quantiles=[0.5, 0.95]).fit(X.loc[train, TREE_FEATURES], y[train])
r_val = np.sort(res_model.predict(X.loc[val, TREE_FEATURES]), axis=1)
r_test = np.sort(res_model.predict(X.loc[test, TREE_FEATURES]), axis=1)
level = 0.95 * (1 + 1 / val.sum())
share = np.quantile((y[val] - r_val[:, 0]) / r_val[:, 0], level)
lift = np.quantile(y[val] - r_val[:, 1], level)

t = local[test]
week = ((t >= WEEK[0]) & (t < WEEK[1])).to_numpy()
forecast_week(t[week], y[test][week], b_test[week, 0] - widen, b_test[week, 1], b_test[week, 2] + widen,
              RESULTS / "forecast_week_2024.png")
reserve_week(t[week], share * r_test[week, 0], r_test[week, 1] + lift - r_test[week, 0],
             RESULTS / "reserve_week_2024.png")
print("Saved forecast_week_2024.png and reserve_week_2024.png for", WEEK[0], "to", WEEK[1])