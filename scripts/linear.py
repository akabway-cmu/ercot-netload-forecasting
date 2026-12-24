"""Fit linear regression on 2021-2022 and score it on 2023."""

from pathlib import Path

import pandas as pd

from netload.data import load_ercot
from netload.evaluate import point_errors, split_by_year
from netload.features import build_features
from netload.models import linear_model

RESULTS = Path(__file__).resolve().parents[1] / "results"

df = load_ercot()
X, y = build_features(df)
parts = split_by_year(X, y, df["local_time"])
X_train, y_train = parts["train"]
X_val, y_val = parts["validation"]

model = linear_model()
model.fit(X_train, y_train)
forecast = model.predict(X_val)

baselines = pd.read_csv(RESULTS / "baselines_validation_2023.csv", index_col=0)
table = pd.concat([baselines, pd.DataFrame({"Linear regression": point_errors(y_val, forecast)}).T.round(1)])
table.index.name = "model"
table.to_csv(RESULTS / "validation_2023.csv")
print("Validation year 2023")
print(table.to_string())