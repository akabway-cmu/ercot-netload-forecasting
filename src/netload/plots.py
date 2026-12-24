"""Figures for the exploratory analysis."""

import matplotlib.pyplot as plt

BLUE, ORANGE, YELLOW, PURPLE = "#0072BD", "#D95319", "#EDB120", "#7E2F8E"
YEAR_COLOURS = {2021: BLUE, 2022: ORANGE, 2023: YELLOW, 2024: PURPLE}


def _style(ax):
    ax.grid(True, alpha=0.3)
    ax.tick_params(direction="in", top=True, right=True)


def installed_capacity(df, path):
    """Installed wind and solar capacity over time, in GW."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(df["local_time"], df["wind_installed"] / 1000, color=BLUE, label="Wind")
    ax.plot(df["local_time"], df["solar_installed"] / 1000, color=ORANGE, label="Solar")
    ax.set_ylabel("Installed capacity (GW)")
    ax.legend(frameon=True)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def daily_net_load_profile(df, path, months=(6, 7, 8)):
    """Average net load by hour of day in Texas time, one line per year."""
    summer = df[df["local_time"].dt.month.isin(months)]
    hour = summer["local_time"].dt.hour
    year = summer["local_time"].dt.year
    profile = summer.groupby([year, hour])["net_load"].mean().unstack(0) / 1000
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for y in profile.columns:
        ax.plot(profile.index, profile[y], color=YEAR_COLOURS[y], marker="o", markersize=3, label=str(y))
    ax.set_xlabel("Hour of day (Texas time)")
    ax.set_ylabel("Average net load (GW)")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(frameon=True, title="June to August")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return profile