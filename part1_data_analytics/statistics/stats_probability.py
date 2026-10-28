"""Part 1 - Tasks 2 and 3: descriptive statistics, correlation and probability.

Cross-checks the SQL results with pandas/SciPy and adds the context needed to
interpret them (significance tests, confounding by hour of day), plus the
values the Power BI visuals in Task 4 should reproduce.

Usage:
    python stats_probability.py [path/to/Metro_Interstate_Traffic_Volume.csv]
Writes statistics_results.md next to this script.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE.parents[1] / "data" / "Metro_Interstate_Traffic_Volume.csv"
OUT_FILE = HERE / "statistics_results.md"

CONGESTION = 5500   # vehicles/hour, as defined in the brief
HIGH_TEMP_K = 292   # ~18.9 C


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.4f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(v)
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    # keep_default_na=False keeps the literal 'None' in the holiday column
    df = pd.read_csv(csv_path, keep_default_na=False, parse_dates=["date_time"])
    out = ["# Part 1 - Statistics and probability results", "",
           f"Source: `{csv_path.name}`, {len(df):,} rows x {df.shape[1]} columns "
           "(raw data, as loaded into SQLite).", ""]

    # ------------------------------------------------------------------ 2.1
    v = df["traffic_volume"]
    desc = pd.DataFrame([{
        "n": len(v), "mean": v.mean(), "median": v.median(),
        "std_dev (sample)": v.std(), "variance (sample)": v.var(),
        "min": v.min(), "max": v.max(), "range": v.max() - v.min(),
        "Q1": v.quantile(.25), "Q3": v.quantile(.75), "IQR": v.quantile(.75) - v.quantile(.25),
        "coef. of variation": v.std() / v.mean(), "skewness": v.skew(),
    }])
    out += ["## 2.1 Traffic volume statistics", "", md_table(desc, "{:,.2f}"), ""]

    zero_hours = (v == 0).sum()
    night = df[df["date_time"].dt.hour.between(0, 4)]["traffic_volume"].mean()
    peak = df[df["date_time"].dt.hour.isin([7, 16])]["traffic_volume"].mean()
    out += [f"- Rows with volume = 0: {zero_hours} (likely sensor outages).",
            f"- Mean volume 00:00-04:59: {night:,.0f}; mean at 07:00 and 16:00 peaks: {peak:,.0f}.",
            "- The distribution is bimodal (night trough vs daytime plateau), which is why the "
            "standard deviation is ~61% of the mean and the median sits above the mean.", ""]

    # ------------------------------------------------------------------ 2.2
    valid = df[df["temp"] > 0]            # 10 rows at 0 K are sensor errors
    r, p = stats.pearsonr(valid["temp"], valid["traffic_volume"])
    rho, p_s = stats.spearmanr(valid["temp"], valid["traffic_volume"])
    r_all = df["temp"].corr(df["traffic_volume"])
    by_hour = (valid.assign(hour=valid["date_time"].dt.hour)
                    .groupby("hour")[["temp", "traffic_volume"]]
                    .apply(lambda g: g["temp"].corr(g["traffic_volume"])))
    temp_vs_hour = valid["temp"].corr(valid["date_time"].dt.hour.between(7, 19).astype(int))
    out += ["## 2.2 Correlation: temperature vs traffic volume", "",
            md_table(pd.DataFrame([
                {"measure": "Pearson r (0 K rows removed)", "value": r, "p_value": p},
                {"measure": "Pearson r (all rows, incl. 0 K)", "value": r_all, "p_value": np.nan},
                {"measure": "Spearman rho (0 K rows removed)", "value": rho, "p_value": p_s},
                {"measure": "r(temp, daytime 07-19 flag)", "value": temp_vs_hour, "p_value": np.nan},
            ])), "",
            f"- R-squared = {r**2:.4f}: temperature alone explains about {100*r**2:.1f}% of "
            "the variation in traffic volume.",
            f"- Within a fixed hour of day the correlation ranges from {by_hour.min():.3f} to "
            f"{by_hour.max():.3f} (median {by_hour.median():.3f}), so much of the overall "
            "positive r comes from the fact that days are warmer than nights and busier than nights "
            "(time of day is a confounder).", ""]

    # ------------------------------------------------------------------ 3.x
    cong = v > CONGESTION
    clear = df["weather_main"].eq("Clear")
    clouds = df["weather_main"].eq("Clouds")
    hot = df["temp"] > HIGH_TEMP_K
    p_c, p_clear, p_both = cong.mean(), clear.mean(), (cong & clear).mean()
    probs = pd.DataFrame([
        {"quantity": "P(Congestion)", "value": p_c},
        {"quantity": "P(Clear)", "value": p_clear},
        {"quantity": "P(Congestion AND Clear)", "value": p_both},
        {"quantity": "P(Congestion) x P(Clear)", "value": p_c * p_clear},
        {"quantity": "P(Clear | Congestion)", "value": (cong & clear).sum() / cong.sum()},
        {"quantity": "P(Congestion | Clear)", "value": (cong & clear).sum() / clear.sum()},
        {"quantity": "P(High temp > 292 K)", "value": hot.mean()},
        {"quantity": "P(High temp | Congestion)", "value": (cong & hot).sum() / cong.sum()},
        {"quantity": "P(Congestion | High temp)", "value": (cong & hot).sum() / hot.sum()},
    ])
    out += ["## 3.1-3.2 Probabilities (congestion = volume > 5,500)", "", md_table(probs), ""]

    ct = pd.crosstab(cong, clear)
    chi2, p_chi, _, _ = stats.chi2_contingency(ct)
    a = (cong & clear).sum(); b = (~cong & clear).sum()
    c = (cong & clouds).sum(); d = (~cong & clouds).sum()
    odds_ratio = (a / b) / (c / d)
    se = np.sqrt(1/a + 1/b + 1/c + 1/d)
    lo, hi = np.exp(np.log(odds_ratio) + np.array([-1.96, 1.96]) * se)
    out += ["## Independence test and odds ratio", "",
            f"- P(C and Clear) = {p_both:.4f} vs P(C) x P(Clear) = {p_c*p_clear:.4f}: not equal, "
            f"so strictly the events are not independent (ratio {p_both/(p_c*p_clear):.3f}).",
            f"- Chi-square test of independence: chi2 = {chi2:.1f}, p = {p_chi:.2e}.",
            f"- Odds ratio of congestion, Clear vs Clouds = {odds_ratio:.4f} "
            f"(95% CI {lo:.3f} to {hi:.3f}). Congestion odds under clear skies are "
            f"~{100*(1-odds_ratio):.0f}% lower than under clouds.", ""]

    # confounding check: congestion is almost entirely a peak-hour event
    hour = df["date_time"].dt.hour
    peak_mask = hour.isin([6, 7, 8, 15, 16, 17]) & (df["date_time"].dt.dayofweek < 5)
    share_peak = (cong & peak_mask).sum() / cong.sum()
    clear_night = clear[hour.between(0, 5)].mean(); clear_day = clear[hour.between(6, 18)].mean()
    pk = df[peak_mask]
    pk_cong = pk["traffic_volume"] > CONGESTION
    pk_or = ((pk_cong & pk["weather_main"].eq("Clear")).sum() / (~pk_cong & pk["weather_main"].eq("Clear")).sum()) / \
            ((pk_cong & pk["weather_main"].eq("Clouds")).sum() / (~pk_cong & pk["weather_main"].eq("Clouds")).sum())
    out += ["## Confounding by time of day", "",
            f"- {100*share_peak:.1f}% of congested hours fall in weekday peaks (06-08, 15-17).",
            f"- P(Clear) is {clear_night:.3f} at night (00-05) vs {clear_day:.3f} in the day "
            "(06-18): clear skies are over-represented in quiet night hours.",
            f"- Restricted to weekday peak hours, the Clear vs Clouds odds ratio is {pk_or:.3f}, "
            "so most of the apparent weather effect is a time-of-day effect.", ""]

    # ------------------------------------------------------------------ Power BI check values
    df["year"] = df["date_time"].dt.year
    w = df.groupby("weather_main")["traffic_volume"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    w = w.reset_index().rename(columns={"mean": "avg_volume", "count": "records"})
    h17 = (df[df["year"] == 2017].groupby(df["date_time"].dt.hour)["traffic_volume"].mean()
           .reset_index().rename(columns={"date_time": "hour", "traffic_volume": "avg_volume_2017"}))
    df["temp_c"] = df["temp"] - 273.15
    bins = pd.cut(df.loc[df["temp"] > 0, "temp_c"], range(-30, 40, 5))
    tb = (df.loc[df["temp"] > 0].groupby(bins, observed=True)["traffic_volume"]
            .agg(["mean", "count"]).reset_index()
            .rename(columns={"temp_c": "temp_band_c", "mean": "avg_volume", "count": "records"}))
    tb["temp_band_c"] = tb["temp_band_c"].astype(str)
    cat = pd.cut(v, [-1, 4499, 5500, np.inf], labels=["Low", "Medium", "High"]).value_counts().reset_index()
    out += ["## Expected Power BI values (for checking the dashboard)", "",
            "### KPI cards", "",
            f"- Total hours analysed: {len(df):,} rows ({df['date_time'].nunique():,} distinct hours)",
            f"- Average traffic volume: {v.mean():,.0f}",
            f"- Average temperature: {df.loc[df.temp > 0, 'temp_c'].mean():.1f} C "
            f"(0 K rows excluded; {df['temp_c'].mean():.1f} C if they are left in)", "",
            "### Traffic category counts", "", md_table(cat), "",
            "### C. Average traffic by weather condition", "", md_table(w, "{:,.0f}"), "",
            f"Highest: {w.iloc[0, 0]} ({w.iloc[0, 1]:,.0f}); lowest: {w.iloc[-1, 0]} "
            f"({w.iloc[-1, 1]:,.0f}, only {w.iloc[-1, 2]} records); difference "
            f"{w.iloc[0, 1] - w.iloc[-1, 1]:,.0f}. Excluding categories with < 100 records, lowest is "
            f"{w[w.records >= 100].iloc[-1, 0]} ({w[w.records >= 100].iloc[-1, 1]:,.0f}).", "",
            "### B. Average traffic by hour, 2017", "", md_table(h17, "{:,.0f}"), "",
            "### D. Temperature band vs traffic", "", md_table(tb, "{:,.0f}"), ""]

    OUT_FILE.write_text("\n".join(out), encoding="utf-8")
    print(f"Results written to {OUT_FILE}")


if __name__ == "__main__":
    main()
