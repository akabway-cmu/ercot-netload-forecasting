"""Forecast error measures and the train, validation and test split."""

import numpy as np


def split_by_year(X, y, local_time):
    """Train on 2021-2022, validate on 2023, test on 2024 (Texas calendar years)."""
    year = local_time.loc[X.index].dt.year
    parts = {"train": year <= 2022, "validation": year == 2023, "test": year == 2024}
    return {name: (X[mask], y[mask]) for name, mask in parts.items()}


def point_errors(actual, forecast):
    """Mean absolute error, root mean square error (MW) and MAE as % of mean net load."""
    err = np.asarray(forecast) - np.asarray(actual)
    mae = np.mean(np.abs(err))
    return {
        "mae_mw": mae,
        "rmse_mw": np.sqrt(np.mean(err ** 2)),
        "mae_pct": 100 * mae / np.mean(np.asarray(actual)),
    }