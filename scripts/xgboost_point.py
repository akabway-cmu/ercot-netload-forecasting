"""Fit XGBoost on 2021-2022 and score it on 2023, with and without installed capacity."""

from pathlib import Path

import pandas as pd

from netload.data import load_ercot
from netload.evaluate import point_errors, split_by_year
from netload.features import build_features
from netload.models import TREE_FEATURES, xgb_model

RESULTS = Path(__file__).resolve().parents[1] / "results"

df = load_ercot()
X, y = build_features(df)
parts = split_by_year(X, y, df["local_time"])
X_train, y_train = parts["train"]
X_val, y_val = parts["validation"]

rows = {}
for label, columns in [("XGBoost, all features", list(X.columns)),
                       ("XGBoost, without installed capacity", TREE_FEATURES)]:
    model = xgb_model()
    model.fit(X_train[columns], y_train)
    rows[label] = point_errors(y_val, model.predict(X_val[columns]))

table = pd.read_csv(RESULTS / "validation_2023.csv", index_col=0)
table = pd.concat([table, pd.DataFrame(rows).T.round(1)])
table.index.name = "model"
table.to_csv(RESULTS / "validation_2023.csv")
print("Validation year 2023")
print(table.to_string())