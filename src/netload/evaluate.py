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


def pinball_loss(actual, forecast, q):
    """Average quantile (pinball) loss in MW for quantile level q."""
    diff = np.asarray(actual) - np.asarray(forecast)
    return np.mean(np.maximum(q * diff, (q - 1) * diff))


def interval_scores(actual, lower, upper):
    """Share of hours inside the band and the band's average width in MW."""
    actual, lower, upper = map(np.asarray, (actual, lower, upper))
    return {
        "coverage_pct": 100 * np.mean((actual >= lower) & (actual <= upper)),
        "mean_width_mw": np.mean(upper - lower),
    }


def conformal_widening(actual, lower, upper, coverage=0.9):
    """MW to add on both sides of a band so it would have covered `coverage` of these hours."""
    actual, lower, upper = map(np.asarray, (actual, lower, upper))
    scores = np.maximum(lower - actual, actual - upper)
    level = min(1.0, coverage * (1 + 1 / len(scores)))
    return float(np.quantile(scores, level))