"""Task 7 evidence: how model errors are distributed across conditions and time periods.

Reads reports/test_predictions.csv (written by train_supervised.py) and reports,
for each segment, the regression MAE and bias and the classifier's recall and
false-positive rate. The numbers feed responsible_ai_report.md.

Usage (from the repository root):
    python part3_machine_learning/src/fairness.py
"""
from __future__ import annotations

import argparse
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES_DIR, REPORTS_DIR, Part3Error, rel, save_json, setup_logging

logger = logging.getLogger(__name__)


def hour_band(h: int) -> str:
    return ("1 Night 22-05" if h >= 22 or h <= 5 else "2 AM peak 06-09" if h <= 9 else
            "3 Midday 10-14" if h <= 14 else "4 PM peak 15-18" if h <= 18 else "5 Evening 19-21")


def weather_group(w: str) -> str:
    return {"Clear": "Clear", "Clouds": "Cloudy", "Snow": "Snow", "Rain": "Rain/storm", "Drizzle": "Rain/storm",
            "Thunderstorm": "Rain/storm", "Squall": "Rain/storm"}.get(w, "Low visibility")


def segment_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for seg, g in df.groupby(column):
        err = g["pred_volume"] - g["traffic_volume"]
        pos, neg = g["high_risk"] == 1, g["high_risk"] == 0
        rows.append({"dimension": column, "segment": seg, "hours": len(g),
                     "mae": np.abs(err).mean(), "bias": err.mean(),
                     "mape_daytime": (np.abs(err) / g["traffic_volume"].clip(lower=1))[g["hour"].between(6, 21)].mean(),
                     "risk_positives": int(pos.sum()),
                     "risk_recall": g.loc[pos, "pred_risk"].mean() if pos.any() else np.nan,
                     "risk_fpr": g.loc[neg, "pred_risk"].mean() if neg.any() else np.nan})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Error distribution across segments")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    setup_logging(args.debug)
    logger.info("Task 7: fairness and error-distribution analysis started")
    try:
        path = REPORTS_DIR / "test_predictions.csv"
        try:
            df = pd.read_csv(path, parse_dates=["date_time"])
        except FileNotFoundError as exc:
            raise Part3Error(f"{rel(path)} not found. Run train_supervised.py first.") from exc
        logger.info("Loaded %s: %d rows", rel(path), len(df))
        df["weather_group"] = df["weather_main"].map(weather_group)
        df["hour_band"] = df["hour"].map(hour_band)
        df["day_type"] = np.where(df["is_holiday"] == 1, "Holiday",
                                  np.where(df["is_weekend"] == 1, "Weekend", "Weekday"))
        df["season"] = df["month"].map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
                                        5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer"}).fillna("Autumn")
        table = pd.concat([segment_table(df, c) for c in ("weather_group", "hour_band", "day_type", "season")])
        overall = np.abs(df["pred_volume"] - df["traffic_volume"]).mean()
        table["mae_vs_overall"] = table["mae"] / overall
        out = REPORTS_DIR / "fairness_metrics.csv"
        table.round(4).to_csv(out, index=False)
        logger.info("Saved segment metrics %s (overall MAE %.1f)", rel(out), overall)
        worst = table.sort_values("mae_vs_overall", ascending=False).head(3)
        for _, r in worst.iterrows():
            logger.warning("Uneven error: %s=%s has MAE %.0f (%.1fx overall, %d hours)", r["dimension"],
                           r["segment"], r["mae"], r["mae_vs_overall"], r["hours"])

        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
        for ax, dim in zip(axes, ("weather_group", "hour_band", "day_type", "season")):
            t = table[table["dimension"] == dim]
            ax.bar([str(s).split(" ", 1)[-1] for s in t["segment"]], t["mae"], color="#2a78d6")
            ax.axhline(overall, color="#9a9893", ls="--", lw=1)
            ax.set_title(dim.replace("_", " ").title())
            plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
        axes[0].set_ylabel("Test MAE (vehicles/hour)")
        fig.suptitle("Regression error is not evenly distributed (dashed line = overall MAE)", fontsize=11)
        fpath = FIGURES_DIR / "p3_09_error_by_segment.png"
        fig.savefig(fpath, dpi=150, bbox_inches="tight"); plt.close(fig)
        logger.info("Saved figure %s", rel(fpath))
        save_json({"overall_mae": overall, "worst_segments": worst.round(3).to_dict(orient="records")},
                  REPORTS_DIR / "fairness_summary.json")
    except (Part3Error, OSError, KeyError, ValueError) as exc:
        logger.error("Fairness analysis failed: %s", exc, exc_info=True)
        return 1
    logger.info("Task 7 analysis finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
