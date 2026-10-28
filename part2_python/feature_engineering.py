"""Feature engineering: turn the cleaned hourly data into an ML-ready table.

Library module: it only calls logging.getLogger(__name__); handlers are set
up by the entry point (pipeline.py).

Congestion target (documented logic)
------------------------------------
congestion_category is data-driven: the quartiles of traffic_volume split the
hours into four equal-sized groups.
    volume <= Q1        -> Low
    Q1 < volume <= Q2   -> Medium
    Q2 < volume <= Q3   -> High
    volume > Q3         -> Severe
The quartile values are logged at DEBUG level. is_congested keeps the fixed
Part 1 business threshold (volume > 5,500) for comparison.
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CONGESTION_THRESHOLD = 5500
CONGESTION_LABELS = ["Low", "Medium", "High", "Severe"]

SEVERE_WEATHER = ["Thunderstorm", "Snow", "Squall"]
LOW_VISIBILITY_WEATHER = ["Fog", "Mist", "Haze", "Smoke"]
PRECIPITATION_WEATHER = ["Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"]
WEATHER_SEVERITY = {
    "Clear": 0, "Clouds": 1, "Haze": 2, "Mist": 2, "Smoke": 2, "Drizzle": 3,
    "Fog": 3, "Rain": 4, "Snow": 5, "Thunderstorm": 5, "Squall": 6,
}
PEAK_HOURS = [6, 7, 8, 15, 16, 17]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    dt = df["date_time"]
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek            # 0 = Monday
    df["day_name"] = dt.dt.day_name()
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = (df["holiday"] != "None").astype(int)
    df["is_peak_hour"] = (df["hour"].isin(PEAK_HOURS) & (df["is_weekend"] == 0)).astype(int)

    # cyclical encodings so 23:00 sits next to 00:00 and Sunday next to Monday
    for col, period in [("hour", 24), ("day_of_week", 7), ("month", 12)]:
        angle = 2 * np.pi * df[col] / period
        df[f"{col}_sin"] = np.sin(angle)
        df[f"{col}_cos"] = np.cos(angle)
    logger.info("Added time features: year, month, hour, day_of_week, is_weekend, is_holiday, "
                "is_peak_hour and sin/cos encodings of hour, day_of_week and month")
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df["temp_c"] = df["temp"] - 273.15
    df["weather_severity"] = df["weather_main"].map(WEATHER_SEVERITY).fillna(0).astype(int)
    df["is_severe_weather"] = df["weather_main"].isin(SEVERE_WEATHER).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY_WEATHER).astype(int)
    df["is_precipitation"] = (df["weather_main"].isin(PRECIPITATION_WEATHER)
                              | (df["rain_1h"] > 0) | (df["snow_1h"] > 0)).astype(int)
    df["is_freezing"] = (df["temp_c"] <= 0).astype(int)

    unknown = sorted(set(df["weather_main"]) - set(WEATHER_SEVERITY))
    if unknown:
        logger.warning("%d row(s) have weather_main values without a severity score %s; scored as 0",
                       int(df["weather_main"].isin(unknown).sum()), unknown)

    dummies = pd.get_dummies(df["weather_main"], prefix="weather", dtype=int)
    logger.debug("One-hot weather columns: %s", list(dummies.columns))
    df = pd.concat([df, dummies], axis=1)
    logger.info("Added weather features: temp_c, weather_severity, is_severe_weather, "
                "is_low_visibility, is_precipitation, is_freezing and %d one-hot weather columns",
                dummies.shape[1])
    return df


def add_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    """z-score for temperature, min-max for cloud cover, log + min-max for rain."""
    mean, std = df["temp_c"].mean(), df["temp_c"].std()
    logger.debug("temp_c scaling: mean=%.3f std=%.3f", mean, std)
    df["temp_c_z"] = (df["temp_c"] - mean) / std

    lo, hi = df["clouds_all"].min(), df["clouds_all"].max()
    logger.debug("clouds_all scaling: min=%s max=%s", lo, hi)
    df["clouds_scaled"] = (df["clouds_all"] - lo) / (hi - lo)

    rain_log = np.log1p(df["rain_1h"])
    logger.debug("rain_1h log1p scaling: max=%.3f", rain_log.max())
    df["rain_scaled"] = rain_log / rain_log.max() if rain_log.max() > 0 else 0.0
    logger.info("Added scaled features: temp_c_z (z-score), clouds_scaled (min-max), "
                "rain_scaled (log1p + min-max)")
    return df


def add_congestion_target(df: pd.DataFrame) -> pd.DataFrame:
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
    logger.debug("Congestion quartile thresholds: Q1=%.1f Q2=%.1f Q3=%.1f", q1, q2, q3)

    bins = [-np.inf, q1, q2, q3, np.inf]
    df["congestion_category"] = pd.cut(df["traffic_volume"], bins=bins, labels=CONGESTION_LABELS).astype(str)
    df["congestion_level"] = df["congestion_category"].map({k: i for i, k in enumerate(CONGESTION_LABELS)})
    df["is_congested"] = (df["traffic_volume"] > CONGESTION_THRESHOLD).astype(int)

    counts = df["congestion_category"].value_counts().reindex(CONGESTION_LABELS)
    logger.debug("Congestion category counts: %s", counts.to_dict())
    logger.info("Added congestion target from traffic_volume quartiles "
                "(Low/Medium/High/Severe) and is_congested (> %d vehicles)", CONGESTION_THRESHOLD)
    return df


def build_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    logger.info("Feature engineering input shape: %d rows x %d columns", *cleaned.shape)
    df = cleaned.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    df = add_time_features(df)
    df = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_congestion_target(df)
    logger.info("Feature engineering output shape: %d rows x %d columns", *df.shape)
    return df
