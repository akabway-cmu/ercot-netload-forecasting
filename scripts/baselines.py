"""Score the two persistence baselines on the validation year (2023)."""

from pathlib import Path

import pandas as pd

from netload.data import load_ercot
from netload.evaluate import point_errors, split_by_year
from netload.features import build_features

RESULTS = Path(__file__).resolve().parents[1] / "results"

df = load_ercot()
X, y = build_features(df)
parts = split_by_year(X, y, df["local_time"])
X_val, y_val = parts["validation"]

rows = {
    "Same hour 2 days earlier": point_errors(y_val, X_val["net_load_lag48"]),
    "Same hour 1 week earlier": point_errors(y_val, X_val["net_load_lag168"]),
}
table = pd.DataFrame(rows).T.round(1)
table.index.name = "baseline"
table.to_csv(RESULTS / "baselines_validation_2023.csv")
print("Validation year 2023")
print(table.to_string())
print("\nRows: train", len(parts["train"][0]), "| validation", len(X_val), "| test", len(parts["test"][0]))