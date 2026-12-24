"""Forecasting models."""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORIES = ["hour", "weekday", "month"]
NUMBERS = ["holiday", "sun_height", "solar_installed", "wind_installed",
           "net_load_lag48", "net_load_lag168"]


def linear_model():
    """Linear regression with one switch per hour, weekday and month, and scaled numbers."""
    prepare = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        ("numbers", StandardScaler(), NUMBERS),
    ])
    return make_pipeline(prepare, LinearRegression())