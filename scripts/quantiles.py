"""Fit XGBoost quantile forecasts on 2021-2022 and check the 90% band on 2023."""

from pathlib import Path

import numpy as np
import pandas as pd

from netload.data import load_ercot
from netload.evaluate import interval_scores, pinball_loss, point_errors, split_by_year
from netload.features import build_features
from netload.models import QUANTILES, TREE_FEATURES, xgb_quantile_model

RESULTS = Path(__file__).resolve().parents[1] / "results"

df = load_ercot()
X, y = build_features(df)
parts = split_by_year(X, y, df["local_time"])
X_train, y_train = parts["train"]
X_val, y_val = parts["validation"]

model = xgb_quantile_model()
model.fit(X_train[TREE_FEATURES], y_train)

summary = {}
for name, (X_part, y_part) in [("train 2021-2022", (X_train, y_train)), ("validation 2023", (X_val, y_val))]:
    f = np.sort(model.predict(X_part[TREE_FEATURES]), axis=1)
    p5, p50, p95 = f[:, 0], f[:, 1], f[:, 2]
    row = interval_scores(y_part, p5, p95)
    row["p50_mae_pct"] = point_errors(y_part, p50)["mae_pct"]
    for i, q in enumerate(QUANTILES):
        row[f"pinball_p{int(q * 100)}_mw"] = pinball_loss(y_part, f[:, i], q)
    summary[name] = row

table = pd.DataFrame(summary).T.round(1)
table.to_csv(RESULTS / "quantiles_check.csv")
print(table.to_string())