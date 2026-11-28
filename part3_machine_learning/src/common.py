"""Shared paths, data loading, the proxy label and the common feature set for Part 3.

Library module: it only calls logging.getLogger(__name__). Handlers are set up by
the entry-point scripts through setup_logging(), which is called only under
`if __name__ == "__main__":`.

Part 3 builds directly on Part 2: it reads data/processed/traffic_features.csv,
the cleaned, one-row-per-hour table written by part2_python/pipeline.py.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PART3 = Path(__file__).resolve().parents[1]
ROOT = PART3.parent
FEATURES_CSV = ROOT / "data" / "processed" / "traffic_features.csv"
MODELS_DIR = PART3 / "models"
FIGURES_DIR = PART3 / "figures"
REPORTS_DIR = PART3 / "reports"
MLFLOW_DIR = PART3 / "mlflow"
LOG_FILE = PART3 / "part3.log"

RANDOM_STATE = 42
# Chronological split: train on everything up to the end of Sep 2017, test on the
# last 12 months (Oct 2017 - Sep 2018). A random split would leak neighbouring hours.
TEST_START = pd.Timestamp("2017-10-01")

# Same weather groups as part2_python/feature_engineering.py
SEVERE_WEATHER = ["Thunderstorm", "Snow", "Squall"]
LOW_VISIBILITY_WEATHER = ["Fog", "Mist", "Haze", "Smoke"]
WEATHER_CATEGORIES = ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain",
                      "Smoke", "Snow", "Squall", "Thunderstorm"]
CONGESTION_LABELS = ["Low", "Medium", "High", "Severe"]

# Common, engineered feature set used by every supervised model (Task 1)
NUMERIC_FEATURES = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",   # cyclical time
    "is_weekend", "is_holiday", "is_peak_hour",                               # calendar flags
    "temp_c", "clouds_all", "rain_1h", "snow_1h",                             # raw weather
    "weather_severity", "is_severe_weather", "is_low_visibility",             # derived weather
    "is_precipitation", "is_freezing",
]
CATEGORICAL_FEATURES = ["weather_main"]                                       # one-hot in the model
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

WEATHER_SEVERITY = {
    "Clear": 0, "Clouds": 1, "Haze": 2, "Mist": 2, "Smoke": 2, "Drizzle": 3,
    "Fog": 3, "Rain": 4, "Snow": 5, "Thunderstorm": 5, "Squall": 6,
}
PEAK_HOURS = [6, 7, 8, 15, 16, 17]


class Part3Error(Exception):
    """Raised when a Part 3 step cannot continue."""


def setup_logging(debug: bool = False, log_file: Path = LOG_FILE) -> None:
    """Console + file handlers. Call this ONLY from an entry point's __main__ block."""
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(module)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setFormatter(fmt)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    root.addHandler(console)
    root.addHandler(file_handler)
    for noisy in ("matplotlib", "PIL", "mlflow", "alembic", "urllib3", "git", "shap",
                  "numba", "tensorflow", "absl", "h5py", "httpx", "fontTools", "jax", "jax._src.xla_bridge"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def rel(path: Path) -> str:
    """Repository-relative path for log messages."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def load_features(path: Path = FEATURES_CSV) -> pd.DataFrame:
    """Load the Part 2 feature table and add the Part 3 proxy label."""
    try:
        df = pd.read_csv(path, parse_dates=["date_time"], keep_default_na=False, na_values=[""])
    except FileNotFoundError as exc:
        raise Part3Error(f"{rel(path)} not found. Run 'python part2_python/pipeline.py' first.") from exc
    logger.info("Loaded Part 2 features %s: %d rows x %d columns", rel(path), *df.shape)
    df = df.sort_values("date_time").reset_index(drop=True)
    df = add_model_columns(df)
    df = add_proxy_risk_label(df)
    return df


def add_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the model feature columns from date_time + raw weather fields.

    The deployment API calls this same function on a single request, so training
    and serving use identical feature logic (no training/serving skew).
    """
    df = df.copy()
    dt = pd.to_datetime(df["date_time"])
    hour, dow, month = dt.dt.hour, dt.dt.dayofweek, dt.dt.month
    df["hour"], df["day_of_week"], df["month"] = hour, dow, month
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    df["month_sin"], df["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    df["is_weekend"] = (dow >= 5).astype(int)
    if "is_holiday" not in df:
        df["is_holiday"] = (df.get("holiday", "None") != "None").astype(int)
    df["is_peak_hour"] = (hour.isin(PEAK_HOURS) & (df["is_weekend"] == 0)).astype(int)
    if "temp_c" not in df:
        df["temp_c"] = df["temp"] - 273.15
    df["weather_severity"] = df["weather_main"].map(WEATHER_SEVERITY).fillna(0).astype(int)
    df["is_severe_weather"] = df["weather_main"].isin(SEVERE_WEATHER).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY_WEATHER).astype(int)
    df["is_precipitation"] = (df["weather_main"].isin(["Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"])
                              | (df["rain_1h"] > 0) | (df["snow_1h"] > 0)).astype(int)
    df["is_freezing"] = (df["temp_c"] <= 0).astype(int)
    return df


def add_proxy_risk_label(df: pd.DataFrame) -> pd.DataFrame:
    """Proxy accident-risk label, exactly as specified in the brief.

    No real accident dataset was available. congestion_category comes from the
    traffic_volume quartiles (Part 2). A record is high risk when High/Severe
    congestion coincides with severe or low-visibility weather. This is a
    teaching proxy, NOT a prediction of real accidents.
    """
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
    logger.debug("Quartiles used for congestion_category: Q1=%.1f Q2=%.1f Q3=%.1f", q1, q2, q3)

    def bucket(v):
        if v <= q1:
            return "Low"
        elif v <= q2:
            return "Medium"
        elif v <= q3:
            return "High"
        return "Severe"

    df["congestion_category"] = df["traffic_volume"].apply(bucket)
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = df["weather_main"].isin(SEVERE_WEATHER) | (df["is_low_visibility"] == 1)
    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    logger.info("Proxy accident-risk label created: %d of %d hours (%.1f%%) are high risk",
                int(df["high_risk"].sum()), len(df), 100 * df["high_risk"].mean())
    return df


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = df[df["date_time"] < TEST_START], df[df["date_time"] >= TEST_START]
    logger.info("Chronological split at %s: train %d rows, test %d rows",
                TEST_START.date(), len(train), len(test))
    return train, test


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    logger.info("Saved %s", rel(path))
