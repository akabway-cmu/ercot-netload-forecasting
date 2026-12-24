"""Final scores on the untouched test year 2024.

Every model is trained on 2021-2022. The quantile band is widened using 2023 only,
then checked on 2024.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from netload.data import load_ercot
from netload.evaluate import conformal_widening, interval_scores, point_errors, split_by_year
from netload.features import build_features
from netload.models import TREE_FEATURES, linear_model, xgb_model, xgb_quantile_model

RESULTS = Path(__file__).resolve().parents[1] / "results"

df = load_ercot()
X, y = build_features(df)
parts = split_by_year(X, y, df["local_time"])
X_train, y_train = parts["train"]
X_val, y_val = parts["validation"]
X_test, y_test = parts["test"]

linear = linear_model().fit(X_train, y_train)
xgb = xgb_model().fit(X_train[TREE_FEATURES], y_train)
quant = xgb_quantile_model().fit(X_train[TREE_FEATURES], y_train)

q_val = np.sort(quant.predict(X_val[TREE_FEATURES]), axis=1)
q_test = np.sort(quant.predict(X_test[TREE_FEATURES]), axis=1)
widen = conformal_widening(y_val, q_val[:, 0], q_val[:, 2])

point = {
    "Same hour 2 days earlier": point_errors(y_test, X_test["net_load_lag48"]),
    "Same hour 1 week earlier": point_errors(y_test, X_test["net_load_lag168"]),
    "Linear regression": point_errors(y_test, linear.predict(X_test)),
    "XGBoost": point_errors(y_test, xgb.predict(X_test[TREE_FEATURES])),
    "XGBoost quantile, P50": point_errors(y_test, q_test[:, 1]),
}
point_table = pd.DataFrame(point).T.round(1)
point_table.index.name = "model"
point_table.to_csv(RESULTS / "test_2024_point.csv")

bands = {
    "Raw 90% band": interval_scores(y_test, q_test[:, 0], q_test[:, 2]),
    "Calibrated 90% band": interval_scores(y_test, q_test[:, 0] - widen, q_test[:, 2] + widen),
}
band_table = pd.DataFrame(bands).T.round(1)
band_table.index.name = "band"
band_table.to_csv(RESULTS / "test_2024_bands.csv")

print("Test year 2024, point forecasts")
print(point_table.to_string())
print(f"\nWidening learned on 2023: {widen:.0f} MW on each side")
print("\nTest year 2024, 90% bands")
print(band_table.to_string())