"""Task 2: unsupervised learning.

  * K-means clustering of traffic conditions (hour, weather severity, traffic volume).
  * Association rule mining (Apriori) on discretised time of day, day type, weather
    and temperature band, keeping rules whose consequent is a congestion level.

Usage (from the repository root):
    python part3_machine_learning/src/unsupervised.py [--debug]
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
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import tracking
from common import (FIGURES_DIR, RANDOM_STATE, REPORTS_DIR, Part3Error, load_features, rel,
                    save_json, setup_logging)

logger = logging.getLogger(__name__)

CLUSTER_FEATURES = ["hour_sin", "hour_cos", "weather_severity", "traffic_volume", "is_weekend"]
K_RANGE = range(2, 9)


# ---------------------------------------------------------------------------
# K-means
# ---------------------------------------------------------------------------
def choose_k(X: np.ndarray) -> tuple[int, pd.DataFrame]:
    rng = np.random.default_rng(RANDOM_STATE)
    sample = X[rng.choice(len(X), size=min(8000, len(X)), replace=False)]
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        sil = silhouette_score(sample, km.predict(sample))
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
        logger.debug("k=%d inertia=%.0f silhouette=%.4f", k, km.inertia_, sil)
    scores = pd.DataFrame(rows)
    # silhouette usually favours very few clusters; require at least 4 so that the
    # clusters separate weather as well as time of day, then take the best score.
    best_k = int(scores[scores["k"] >= 4].sort_values("silhouette", ascending=False)["k"].iloc[0])
    logger.info("Chose k=%d for K-means (best silhouette among k>=4: %.3f)", best_k,
                scores.loc[scores.k == best_k, "silhouette"].iloc[0])
    return best_k, scores


def circular_mean_hour(h: pd.Series) -> float:
    """Mean hour on a 24-hour clock, so 23:00 and 01:00 average to midnight, not noon."""
    angle = 2 * np.pi * h / 24
    mean = np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())
    return round(float((mean * 24 / (2 * np.pi)) % 24), 1)


def describe_cluster(c: pd.Series, overall_volume: float) -> str:
    hour = c["mean_hour"]
    part = ("overnight" if hour < 5.5 or hour >= 22 else "morning peak" if hour < 10 else
            "midday" if hour < 13.5 else "afternoon peak" if hour < 18.5 else "evening")
    level = ("very high" if c["avg_volume"] > 1.5 * overall_volume else
             "high" if c["avg_volume"] > 1.1 * overall_volume else
             "low" if c["avg_volume"] < 0.6 * overall_volume else "moderate")
    weather = "bad weather" if c["avg_weather_severity"] >= 3 else "fair weather"
    days = "weekend" if c["weekend_share"] > 0.6 else "weekday" if c["weekend_share"] < 0.2 else "mixed days"
    return f"{level.capitalize()} traffic, {part} (hours {c['hour_iqr']}), {days}, {weather}"


def kmeans_clusters(df: pd.DataFrame) -> dict:
    X = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    k, scores = choose_k(X)
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    df = df.assign(cluster=km.labels_)
    overall = df["traffic_volume"].mean()
    prof = df.groupby("cluster").agg(
        hours=("traffic_volume", "size"), avg_volume=("traffic_volume", "mean"),
        mean_hour=("hour", circular_mean_hour),
        hour_iqr=("hour", lambda h: f"{int(h.quantile(.25)):02d}-{int(h.quantile(.75)):02d}"),
        avg_weather_severity=("weather_severity", "mean"), weekend_share=("is_weekend", "mean"),
        congested_share=("is_congested", "mean"),
        top_weather=("weather_main", lambda w: ", ".join(w.value_counts().head(2).index)),
    ).reset_index()
    prof["description"] = prof.apply(describe_cluster, axis=1, overall_volume=overall)
    prof = prof.sort_values("avg_volume").reset_index(drop=True)
    for _, c in prof.iterrows():
        logger.info("Cluster %d (%d hours): %s; avg volume %.0f, %.0f%% congested",
                    c["cluster"], c["hours"], c["description"], c["avg_volume"], 100 * c["congested_share"])
    path = REPORTS_DIR / "kmeans_clusters.csv"
    prof.round(3).to_csv(path, index=False)
    logger.info("Saved cluster profiles %s", rel(path))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(scores["k"], scores["silhouette"], marker="o", color="#2a78d6")
    axes[0].axvline(k, color="#9a9893", ls="--", lw=1)
    axes[0].set(title="Silhouette score by k", xlabel="Number of clusters k", ylabel="Silhouette")
    sample = df.sample(6000, random_state=RANDOM_STATE)
    colors = plt.get_cmap("tab10")
    for i, cid in enumerate(prof["cluster"]):
        s = sample[sample["cluster"] == cid]
        jitter = np.random.default_rng(i).uniform(-0.35, 0.35, len(s))
        axes[1].scatter(s["hour"] + jitter, s["traffic_volume"], s=4, alpha=0.5, color=colors(i),
                        label=f"C{cid}: {', '.join(prof.loc[i, 'description'].split(', ')[:2])}")
    axes[1].set(title=f"K-means traffic regimes (k={k})", xlabel="Hour of day", ylabel="Vehicles per hour")
    axes[1].legend(frameon=False, fontsize=7, markerscale=3, loc="upper left", bbox_to_anchor=(1.01, 1))
    path = FIGURES_DIR / "p3_04_kmeans_clusters.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    logger.info("Saved figure %s", rel(path))

    with tracking.run("unsupervised", "kmeans", tags={"task": "clustering"}) as mlf:
        mlf.log_params({"k": k, "features": ",".join(CLUSTER_FEATURES), "n_init": 10})
        mlf.log_metrics({"silhouette": float(scores.loc[scores.k == k, "silhouette"].iloc[0]),
                         "inertia": float(km.inertia_)})
        mlf.log_artifact(str(REPORTS_DIR / "kmeans_clusters.csv"))
    return {"k": k, "profiles": prof.to_dict(orient="records")}


# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------
def time_band(h: int) -> str:
    if 6 <= h <= 9:
        return "AM peak (06-09)"
    if 10 <= h <= 14:
        return "Midday (10-14)"
    if 15 <= h <= 18:
        return "PM peak (15-18)"
    if 19 <= h <= 21:
        return "Evening (19-21)"
    return "Night (22-05)"


def weather_group(w: str) -> str:
    if w in ("Clear",):
        return "Clear"
    if w in ("Clouds",):
        return "Cloudy"
    if w in ("Rain", "Drizzle", "Thunderstorm", "Squall"):
        return "Rain/storm"
    if w == "Snow":
        return "Snow"
    return "Low visibility"


def transactions(df: pd.DataFrame) -> pd.DataFrame:
    temp_band = pd.cut(df["temp_c"], [-50, 0, 15, 50], labels=["Freezing (<=0C)", "Cool (0-15C)", "Warm (>15C)"])
    day_type = np.where(df["is_holiday"] == 1, "Holiday",
                        np.where(df["is_weekend"] == 1, "Weekend", "Weekday"))
    items = pd.DataFrame({
        "time": "time=" + df["hour"].map(time_band),
        "day": "day=" + pd.Series(day_type, index=df.index),
        "weather": "weather=" + df["weather_main"].map(weather_group),
        "temp": "temp=" + temp_band.astype(str),
        "congestion": "congestion=" + df["congestion_category"],
    })
    onehot = pd.get_dummies(items, prefix="", prefix_sep="").astype(bool)
    logger.info("Built %d transactions with %d distinct items for association mining", *onehot.shape)
    return onehot


def association_rules_mining(df: pd.DataFrame) -> dict:
    from mlxtend.frequent_patterns import apriori, association_rules

    basket = transactions(df)
    frequent = apriori(basket, min_support=0.01, use_colnames=True, max_len=4)
    logger.info("Apriori found %d frequent itemsets (min support 1%%)", len(frequent))
    rules = association_rules(frequent, metric="confidence", min_threshold=0.5)
    is_cong = rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)).startswith("congestion="))
    no_cong_lhs = rules["antecedents"].apply(lambda s: not any(i.startswith("congestion=") for i in s))
    rules = rules[is_cong & no_cong_lhs].copy()
    rules["antecedents"] = rules["antecedents"].apply(lambda s: " AND ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: next(iter(s)))
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    logger.info("Kept %d rules that predict a congestion level (confidence >= 0.5)", len(rules))

    def plain(r) -> str:
        lhs = r["antecedents"].replace("time=", "").replace("day=", "").replace("weather=", "") \
                              .replace("temp=", "").replace(" AND ", ", ")
        level = r["consequents"].split("=")[1]
        return (f"When it is {lhs}, traffic is {level} congestion {r['confidence']:.0%} of the time, "
                f"{r['lift']:.1f}x more often than the {r['consequent support']:.0%} base rate.")

    top = rules.head(15).copy()
    top["plain_language"] = top.apply(plain, axis=1)
    cols = ["antecedents", "consequents", "support", "confidence", "lift", "plain_language"]
    path = REPORTS_DIR / "association_rules_top.csv"
    top[cols].round(4).to_csv(path, index=False)
    logger.info("Saved top association rules %s", rel(path))
    for _, r in top.head(5).iterrows():
        logger.info("Rule (lift %.2f): %s", r["lift"], r["plain_language"])

    # strongest rule for each congestion level, so the report covers all four
    per_level = rules.groupby("consequents").head(1).sort_values("lift", ascending=False).copy()
    per_level["plain_language"] = per_level.apply(plain, axis=1)
    path = REPORTS_DIR / "association_rules_by_level.csv"
    per_level[cols].round(4).to_csv(path, index=False)
    logger.info("Saved best rule per congestion level %s", rel(path))

    with tracking.run("unsupervised", "association_rules", tags={"task": "association rules"}) as mlf:
        mlf.log_params({"algorithm": "apriori", "min_support": 0.01, "min_confidence": 0.5, "max_len": 4})
        mlf.log_metrics({"n_rules": len(rules), "max_lift": float(rules["lift"].max())})
        mlf.log_artifact(str(REPORTS_DIR / "association_rules_top.csv"))
    return {"n_rules": int(len(rules)), "top": top[cols].round(4).to_dict(orient="records")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Task 2: K-means and association rules")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    setup_logging(args.debug)
    logger.info("Task 2: unsupervised learning started")
    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        df = load_features()
        summary = {"kmeans": kmeans_clusters(df), "association_rules": association_rules_mining(df)}
        save_json(summary, REPORTS_DIR / "unsupervised_summary.json")
    except Part3Error as exc:
        logger.error("Unsupervised step stopped: %s", exc, exc_info=True)
        return 1
    except (OSError, ValueError, KeyError, ImportError) as exc:
        logger.error("Unsupervised step failed: %s", exc, exc_info=True)
        return 1
    logger.info("Task 2 finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
