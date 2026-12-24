"""Make the exploratory figures and a yearly summary table."""

from pathlib import Path

from netload.data import load_ercot
from netload.plots import daily_net_load_profile, installed_capacity

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(exist_ok=True)

df = load_ercot()
year = df["local_time"].dt.year

summary = df.groupby(year)[["total_load", "wind_generation", "solar_generation", "net_load"]].mean() / 1000
summary["solar_installed"] = df.groupby(year)["solar_installed"].last() / 1000
summary["wind_installed"] = df.groupby(year)["wind_installed"].last() / 1000
summary = summary.round(1)
summary.index.name = "year"
summary.to_csv(RESULTS / "yearly_summary_gw.csv")
print("Yearly averages and year-end capacity (GW)")
print(summary.to_string())

installed_capacity(df, RESULTS / "installed_capacity.png")
profile = daily_net_load_profile(df, RESULTS / "summer_net_load_profile.png")
print("\nSummer net load by hour (GW)")
print(profile.round(1).to_string())