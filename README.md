# Day-ahead net-load forecasting for ERCOT

A Python study of how well ERCOT net load (load minus wind and solar) can be forecast a day ahead,
how wide the uncertainty is, and how much reserve that uncertainty calls for. It uses hourly ERCOT
data for 2021 to 2024.

## What the study does

| Part | Method |
|---|---|
| Data | Hourly load, wind and solar for ERCOT, 2021 to 2024, with quality checks |
| Forecast set-up | Forecast made at 10:00 Texas time for every hour of the next day, using only data known by then. A test confirms no feature uses later data. |
| Features | Hour, weekday, month, US holidays, sun elevation, net load 48 hours and one week earlier. Installed capacity was tested and left out. |
| Models | Persistence baselines, linear regression, XGBoost, and XGBoost quantile regression for P5, P50 and P95 |
| Uncertainty | 90% band from P5 to P95, widened using 2023 so that it would have covered 90% of that year |
| Evaluation | Train on 2021 to 2022, tune and calibrate on 2023, test once on 2024 |

## Results

**Forecast accuracy on 2024.** Linear regression and the P50 of the quantile model were about equally accurate, with errors 12.3% and 12.6% below the best baseline. The quantile model also gives an uncertainty band, which linear regression does not.

| Model | MAE (MW) | MAE (% of mean net load) |
|---|---|---|
| Same hour 2 days earlier | 6,855 | 19.7 |
| Same hour 1 week earlier | 7,861 | 22.6 |
| Linear regression | 6,009 | 17.3 |
| XGBoost | 6,265 | 18.0 |
| XGBoost quantile, P50 | 5,988 | 17.2 |

**Models that cannot extrapolate.** Installed solar in 2023 and 2024 was far above anything in the training years, and by the end of 2024 it was about twice the training maximum. With installed capacity as a feature, XGBoost's 2023 error rose from 16.3% to 26.2%, and linear regression's 2024 error was 28.5% against 17.3% without it. So the final models leave it out.

**Uncertainty band.** The raw 90% band covered only 80.0% of 2024 hours. Widening it by 1,781 MW on each side, learned from 2023, raised coverage to 88.5%, with an average width of 22.9 GW.

![Forecast week](results/forecast_week_2024.png)

**Did net load get harder to forecast?** Not clearly. Each year below was forecast from all earlier years. Solar's share of demand nearly doubled, but the baseline error stayed between 18% and 20%. What did matter was retraining: a model left on 2021 to 2022 data gave 17.2% error on 2024, against 16.8% when 2023 was added. In every year the raw band was overconfident.

| Year | Solar share of demand (%) | Baseline MAE (%) | P50 MAE (%) |
|---|---|---|---|
| 2022 | 5.5 | 19.8 | 16.7 |
| 2023 | 7.1 | 18.3 | 15.9 |
| 2024 | 10.3 | 19.7 | 16.8 |

**Reserve.** Two rules for the reserve held above the P50 forecast were set on 2023 to cover 95% of hours, then tested on 2024. One was a fixed 40.1% of the forecast. The other was forecast-based, P95 minus P50. Neither quite reached 95%, but the forecast-based rule came closer and held slightly less reserve on average.

Peak hours can be picked in two ways. Picked a day ahead from the forecast, as an operator would, the fixed rule covered all of them but held over two and a half times as much reserve as the forecast-based rule, which covered 91.6%. Picked afterwards by actual net load, the peaks include the hours the forecast got most wrong, and there the forecast-based rule covered only 67.7%.

| Hours checked | Fixed rule: covered (%) | Fixed rule: mean reserve (GW) | Forecast-based: covered (%) | Forecast-based: mean reserve (GW) |
|---|---|---|---|---|
| All 2024 hours | 91.5 | 13.5 | 94.7 | 13.0 |
| Top 5% by forecast | 100.0 | 21.7 | 91.6 | 8.2 |
| Top 5% by actual net load | 88.4 | 19.9 | 67.7 | 9.4 |

The week of 19 August 2024 shows why. Demand reached 85.5 GW on 20 August, the highest in the data. Without a weather forecast the model's uncertainty did not grow, and its evening forecasts were about 11 GW low.

![Reserve week](results/reserve_week_2024.png)

**Daylight feature.** The daylight column in the source file assumes sunrise at 06:00 and sunset at 18:00 all year, so it marks summer evenings with up to 15.2 GW of solar as night. It was replaced by the sun's elevation for a West Texas point, which tracks solar output with a correlation of 0.91 against 0.73.

## How to run it

```bash
git clone https://github.com/akabway-cmu/ercot-netload-forecasting.git
cd ercot-netload-forecasting
pip install -r requirements.txt
pip install -e .

python scripts/explore.py       # yearly summary and summer profile
python scripts/baselines.py     # persistence baselines on 2023
python scripts/linear.py        # linear regression on 2023
python scripts/xgboost_point.py # XGBoost on 2023, with and without installed capacity
python scripts/quantiles.py     # quantile forecasts and band coverage
python scripts/final_test.py    # final scores on 2024
python scripts/findings.py      # error by year and reserve sizing
python scripts/figures.py       # figures for August 2024

pytest                          # data, leakage and metric tests
```

## Repository layout

```
data/          ERCOT hourly data and its source
src/netload/
  data.py      loading and quality checks
  features.py  sun elevation and day-ahead features
  models.py    linear regression and XGBoost models
  evaluate.py  error measures, band coverage and calibration
  plots.py     figures
scripts/       one script per step, writing to results/
results/       tables and figures
tests/         checks on data, leakage and error measures
```

## Limits

- No weather forecasts are used, so errors are larger than an operator's and the model cannot see heatwaves or cold snaps coming.
- One test year (2024).
- All models are trained on 2021 to 2022 for the final test so that 2023 stays free for calibration.
- Reserve here covers forecast error only, not generator outages.
- The sun's position is taken at one West Texas point, while ERCOT solar is spread across the state.

## References

1. ERCOT, Hourly Aggregated Wind and Solar Output (EMIL ID PG7-126-M).
2. X. Li, Machine Learning with Applications in Power Systems (ECE 6378): Course Materials, University of Houston, Fall 2026. doi:10.6084/m9.figshare.35302207. The data file was prepared for this course.
3. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in Proc. KDD, 2016. doi:10.1145/2939672.2939785.
4. Y. Romano, E. Patterson and E. Candès, "Conformalized Quantile Regression," in Proc. NeurIPS, 2019.
5. NOAA Global Monitoring Laboratory, General Solar Position Calculations.

## Licence

MIT. See LICENSE. The data file is shared under CC BY 4.0 as part of reference 2.