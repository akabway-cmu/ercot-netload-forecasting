HW1 input data: ERCOT hourly load, wind and solar generation, 2021-2024

Files
- ercot_2021_2024_hourly.csv: the data file read by FCNN_net_load.ipynb and LSTM_net_load.ipynb.
- ercot_2021_2024_hourly.xlsx: the same data in Excel format, for viewing only.

The data have 35,065 hourly rows, from 2021-01-01 06:00:00 to 2025-01-01 06:00:00 (UTC).
All power and capacity values are in MW.

Columns
- time: ERCOT time stamp, converted from Central Time (America/Chicago) to UTC and stored without a time zone, so that every hour is unique and the series stays continuous at daylight-saving changes. The notebooks convert it back to Central Time to get the hour, day, month and year features.
- wind_generation: ERCOT total wind generation.
- wind_installed: ERCOT total installed wind capacity.
- total_load: ERCOT system load.
- solar_generation: ERCOT total solar generation.
- solar_installed: ERCOT total installed solar capacity.
- net_load: total_load - wind_generation - solar_generation.
- clear_sky_proxy: a simple daylight profile, max(0, sin(pi*(h - 6)/12)), where h is the hour (0-23) in Central Time. It is 0 at night and 1 at noon.

Data source
ERCOT Hourly Aggregated Wind and Solar Output (EMIL ID PG7-126-M), annual workbooks for 2021-2024:
https://www.ercot.com/mp/data-products/data-product-details?id=PG7-126-M

The original ERCOT workbooks and the notebook that builds this data file are available at:
https://github.com/rpglab/ML_ERCOT-NetLoad_Forecasting
