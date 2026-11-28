"""Matplotlib figures for the engineered traffic dataset.

Library module: logging.getLogger(__name__) only; pipeline.py configures handlers.
Every figure is saved as PNG and logged at INFO with its path.
"""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # headless: works on servers and Colab
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BLUE, ORANGE = "#2a78d6", "#eb6834"        # categorical slots 1 and 2
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ_CMAP = "Blues"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
})


def _rel(path: Path) -> str:
    """Path relative to the repository root, so logs are portable between machines."""
    root = Path(__file__).resolve().parents[1]
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _save(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure %s", _rel(path))
    return path


def plot_hourly_profile(df: pd.DataFrame, out_dir: Path) -> Path:
    """Average volume by hour, weekday vs weekend."""
    prof = df.groupby(["is_weekend", "hour"])["traffic_volume"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(prof.index, prof[0], color=BLUE, lw=2, marker="o", ms=4, label="Weekday")
    ax.plot(prof.index, prof[1], color=ORANGE, lw=2, marker="o", ms=4, label="Weekend")
    ax.axhline(5500, color=MUTED, lw=1, ls="--")
    ax.text(18.6, 5580, "Congestion threshold (5,500)", color=MUTED, fontsize=8)
    for col, label in [(0, "Weekday"), (1, "Weekend")]:
        ax.annotate(label, (23, prof[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    color=INK, va="center", fontsize=9)
    ax.set(title="Weekday traffic has two commuter peaks; weekends a single midday hump",
           xlabel="Hour of day", ylabel="Average vehicles per hour", xticks=range(0, 24, 2))
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.6))
    return _save(fig, out_dir, "01_hourly_profile_weekday_weekend.png")


def plot_hour_day_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    """Congestion rate (> 5,500) for every hour x day-of-week cell."""
    rate = df.pivot_table(index="day_of_week", columns="hour", values="is_congested", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(rate.values * 100, cmap=SEQ_CMAP, aspect="auto", vmin=0, vmax=100)
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24), [f"{h}" for h in range(24)], fontsize=8)
    ax.grid(False)
    for (r, c), v in np.ndenumerate(rate.values * 100):
        if v >= 40:
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v >= 65 else INK)
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label("% of hours congested")
    ax.set(title="Congestion is concentrated in weekday 07:00 and 15:00-17:00 slots",
           xlabel="Hour of day", ylabel="")
    return _save(fig, out_dir, "02_congestion_heatmap_hour_day.png")


def plot_peak_weather(df: pd.DataFrame, out_dir: Path, min_hours: int = 50) -> Path:
    """Average weekday-peak volume by weather (controls for time of day)."""
    peak = df[df["is_peak_hour"] == 1]
    g = peak.groupby("weather_main")["traffic_volume"].agg(["mean", "count"])
    g = g[g["count"] >= min_hours].sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [ORANGE if w == "Snow" else BLUE for w in g.index]
    ax.barh(g.index, g["mean"], color=colors, height=0.6)
    for i, (m, n) in enumerate(zip(g["mean"], g["count"])):
        ax.text(m + 40, i, f"{m:,.0f}  (n={n:,})", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, g["mean"].max() * 1.18)
    ax.grid(axis="y", visible=False)
    ax.set(title="At weekday peaks only snow clearly lowers traffic",
           xlabel=f"Average vehicles per hour, weekday 06-09 & 15-18 (weather with >= {min_hours} h)")
    return _save(fig, out_dir, "03_peak_hour_volume_by_weather.png")


def plot_temperature_vs_traffic(df: pd.DataFrame, out_dir: Path) -> Path:
    """Hexbin density plus binned mean, split day vs night."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    hb = ax.hexbin(df["temp_c"], df["traffic_volume"], gridsize=45, cmap=SEQ_CMAP, mincnt=1, bins="log")
    bins = np.arange(-30, 40, 2.5)
    centres = (bins[:-1] + bins[1:]) / 2
    binned = df.groupby(pd.cut(df["temp_c"], bins), observed=False)["traffic_volume"].mean().values
    ax.plot(centres, binned, color=ORANGE, lw=2, label="Mean volume per 2.5 °C band")
    r = df["temp_c"].corr(df["traffic_volume"])
    ax.text(0.01, 0.97, f"Pearson r = {r:.2f}", transform=ax.transAxes, va="top", color=INK)
    fig.colorbar(hb, ax=ax, pad=0.01).set_label("Hours (log scale)")
    ax.legend(loc="upper right")
    ax.set(title="Temperature barely moves traffic; time of day spreads every band 0-7,000",
           xlabel="Temperature (°C)", ylabel="Vehicles per hour")
    return _save(fig, out_dir, "04_temperature_vs_traffic.png")


def plot_volume_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Histogram with the quartile thresholds used for congestion_category."""
    q = df["traffic_volume"].quantile([0.25, 0.5, 0.75])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["traffic_volume"], bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
    for label, v in zip(["Q1", "Median", "Q3"], q.values):
        ax.axvline(v, color=INK, lw=1, ls="--")
        ax.text(v + 50, ax.get_ylim()[1] * 0.92, f"{label}\n{v:,.0f}", fontsize=8, color=INK)
    ax.axvline(5500, color=ORANGE, lw=1.5)
    ax.text(5550, ax.get_ylim()[1] * 0.6, "5,500\nthreshold", fontsize=8, color=INK)
    ax.set(title="Traffic volume is bimodal: quiet nights and a busy daytime plateau",
           xlabel="Vehicles per hour", ylabel="Hours")
    return _save(fig, out_dir, "05_traffic_volume_distribution.png")


def plot_monthly_congestion(df: pd.DataFrame, out_dir: Path) -> Path:
    """Monthly congestion rate over time; missing months stay as gaps."""
    monthly = (df.set_index("date_time")["is_congested"].resample("MS").agg(["mean", "count"]))
    monthly.loc[monthly["count"] < 24 * 7, "mean"] = np.nan   # under a week of data -> gap
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(monthly.index, monthly["mean"] * 100, color=BLUE, lw=2, marker="o", ms=3)
    ax.axvspan(pd.Timestamp("2014-08-08"), pd.Timestamp("2015-06-11"), color=GRID, alpha=0.8, lw=0)
    ax.text(pd.Timestamp("2014-09-15"), ax.get_ylim()[1] * 0.9, "No data\nAug 2014 - Jun 2015",
            fontsize=8, color=MUTED)
    ax.set(title="Share of congested hours by month (the 2014-15 sensor gap is left blank)",
           ylabel="% of hours > 5,500", xlabel="")
    return _save(fig, out_dir, "06_monthly_congestion_rate.png")


def make_all_figures(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    plots = [plot_hourly_profile, plot_hour_day_heatmap, plot_peak_weather,
             plot_temperature_vs_traffic, plot_volume_distribution, plot_monthly_congestion]
    paths = [plot(df, out_dir) for plot in plots]
    logger.info("Generated %d figures in %s", len(paths), _rel(out_dir))
    return paths
