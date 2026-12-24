"""Forecasting models."""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

CATEGORIES = ["hour", "weekday", "month"]
NUMBERS = ["holiday", "sun_height", "solar_installed", "wind_installed",
           "net_load_lag48", "net_load_lag168"]


# Trees cannot extrapolate. Installed capacity in 2023-2024 lies above anything seen
# in training, so trees would treat every later hour as the end of 2022.
TREE_FEATURES = ["hour", "weekday", "month", "holiday", "sun_height",
                 "net_load_lag48", "net_load_lag168"]

QUANTILES = [0.05, 0.5, 0.95]

def linear_model():
    """Linear regression with one switch per hour, weekday and month, and scaled numbers."""
    prepare = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
        ("numbers", StandardScaler(), NUMBERS),
    ])
    return make_pipeline(prepare, LinearRegression())



def xgb_model(**settings):
    """Gradient-boosted trees for a point forecast."""
    params = dict(n_estimators=600, max_depth=6, learning_rate=0.03,
                  subsample=0.8, colsample_bytree=0.8, random_state=0)
    params.update(settings)
    return XGBRegressor(**params)


def xgb_quantile_model(quantiles=QUANTILES, **settings):
    """One XGBoost model that forecasts several quantiles of net load at once."""
    return xgb_model(objective="reg:quantileerror", quantile_alpha=list(quantiles), **settings)