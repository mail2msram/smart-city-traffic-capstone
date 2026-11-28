"""Traffic data pipeline: load -> validate schema -> clean -> (features -> figures).

This is the entry-point script of Part 2. It is the only module that configures
logging handlers; every other module just calls logging.getLogger(__name__).

Usage:
    python pipeline.py                      # full run, INFO level
    python pipeline.py --debug              # also show DEBUG (intermediate values)
    python pipeline.py --input path/to.csv  # use another raw file
    python pipeline.py --skip-figures       # clean + features only
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import feature_engineering
from feature_engineering import WEATHER_SEVERITY

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_INPUT = ROOT / "data" / "Metro_Interstate_Traffic_Volume.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_FILE = PROCESSED_DIR / "traffic_clean.csv"
FEATURES_FILE = PROCESSED_DIR / "traffic_features.csv"
FIGURES_DIR = HERE / "figures"
LOG_FILE = HERE / "pipeline.log"

EXPECTED_COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
]
NUMERIC_COLUMNS = ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]

# Physically plausible ranges for westbound I-94, Minneapolis-St Paul
TEMP_MIN_K, TEMP_MAX_K = 233.15, 318.15      # -40 C .. 45 C (MSP record low is -41 C)
RAIN_MAX_MM = 305.0                          # world-record hourly rainfall is ~305 mm
SNOW_MAX_MM = 100.0
VOLUME_MAX = 10_000                          # well above the observed max of 7,280



class PipelineError(Exception):
    """Raised when the pipeline cannot continue (bad file, bad schema, ...)."""


# ---------------------------------------------------------------------------
# Logging setup (entry point only)
# ---------------------------------------------------------------------------
def setup_logging(debug: bool = False, log_file: Path = LOG_FILE) -> None:
    """Send logs to the console and to pipeline.log with one shared format."""
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(module)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(console)
    root.addHandler(file_handler)
    # third-party libraries stay quiet even in DEBUG mode
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Stage 1: load
# ---------------------------------------------------------------------------
def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw CSV. 'None' in the holiday column is kept as text."""
    try:
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    except FileNotFoundError as exc:
        raise PipelineError(f"Raw file not found: {path}") from exc
    except pd.errors.EmptyDataError as exc:
        raise PipelineError(f"Raw file is empty: {path}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise PipelineError(f"Raw file could not be parsed as CSV: {path}") from exc
    logger.info("Loaded raw file %s: %d rows x %d columns", path.name, df.shape[0], df.shape[1])
    return df


# ---------------------------------------------------------------------------
# Stage 2: validate schema (before any processing)
# ---------------------------------------------------------------------------
def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise PipelineError(f"Schema validation failed, missing columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        logger.warning("Dropping %d unexpected column(s) not in the schema: %s", len(extra), extra)
        df = df[EXPECTED_COLUMNS]

    for col in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            coerced = pd.to_numeric(df[col], errors="coerce")
            bad = int(coerced.isna().sum() - df[col].isna().sum())
            logger.warning("Column %s is not numeric: %d value(s) could not be converted and set to NaN",
                           col, bad)
            df = df.assign(**{col: coerced})
    logger.info("Schema validated: all %d expected columns present with usable types",
                len(EXPECTED_COLUMNS))
    return df


# ---------------------------------------------------------------------------
# Stage 3: cleaning steps (each logs its own message)
# ---------------------------------------------------------------------------
def standardise_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["holiday", "weather_main", "weather_description"]:
        df[col] = df[col].fillna("None").astype(str)

    before = df[["holiday", "weather_main", "weather_description"]].copy()
    df["holiday"] = df["holiday"].str.strip()
    df["weather_main"] = df["weather_main"].str.strip().str.title()
    df["weather_description"] = df["weather_description"].str.strip().str.lower()

    for col in before.columns:
        changed = int((before[col] != df[col]).sum())
        if changed:
            examples = sorted(set(before.loc[before[col] != df[col], col]))[:5]
            logger.warning("Standardised %d row(s) in %s (whitespace/case), e.g. %s",
                           changed, col, examples)
        else:
            logger.info("Checked %s: values already consistent", col)
    return df


def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    bad = int(df["date_time"].isna().sum())
    if bad:
        logger.warning("Dropped %d row(s) with unparseable date_time", bad)
        df = df.dropna(subset=["date_time"])
    logger.info("Parsed date_time: %s to %s", df["date_time"].min(), df["date_time"].max())
    return df


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    dupes = int(df.duplicated().sum())
    if dupes:
        logger.warning("Dropped %d exact duplicate row(s)", dupes)
        df = df.drop_duplicates()
    else:
        logger.info("No exact duplicate rows found")
    return df


def collapse_duplicate_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """One row per hour: keep the most severe weather report for that hour.

    The source repeats an hour once per weather description, with identical
    traffic_volume. Keeping every copy would double-count traffic.
    """
    extra = int(df["date_time"].duplicated().sum())
    if not extra:
        logger.info("Each timestamp appears once")
        return df
    severity = df["weather_main"].map(WEATHER_SEVERITY).fillna(0)
    df = (df.assign(_sev=severity)
            .sort_values(["date_time", "_sev"], ascending=[True, False])
            .drop_duplicates(subset="date_time", keep="first")
            .drop(columns="_sev"))
    logger.warning("Dropped %d row(s) that repeated an existing timestamp "
                   "(kept the most severe weather report per hour)", extra)
    return df


def flag_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physically impossible readings with NaN so they can be imputed."""
    df = df.copy()
    rules = {
        "temp": (df["temp"] < TEMP_MIN_K) | (df["temp"] > TEMP_MAX_K),
        "rain_1h": (df["rain_1h"] < 0) | (df["rain_1h"] > RAIN_MAX_MM),
        "snow_1h": (df["snow_1h"] < 0) | (df["snow_1h"] > SNOW_MAX_MM),
        "clouds_all": (df["clouds_all"] < 0) | (df["clouds_all"] > 100),
    }
    reasons = {
        "temp": f"outside {TEMP_MIN_K}-{TEMP_MAX_K} K (e.g. 0 K sensor faults)",
        "rain_1h": f"outside 0-{RAIN_MAX_MM} mm/h",
        "snow_1h": f"outside 0-{SNOW_MAX_MM} mm/h",
        "clouds_all": "outside 0-100 %",
    }
    for col, mask in rules.items():
        n = int(mask.sum())
        if n:
            logger.warning("Flagged %d impossible %s value(s) %s; set to NaN for imputation",
                           n, col, reasons[col])
            df.loc[mask, col] = np.nan
        else:
            logger.info("No impossible %s values", col)

    bad_volume = (df["traffic_volume"] < 0) | (df["traffic_volume"] > VOLUME_MAX) | df["traffic_volume"].isna()
    if bad_volume.any():
        logger.warning("Dropped %d row(s) with missing or impossible traffic_volume (target)",
                       int(bad_volume.sum()))
        df = df[~bad_volume]
    zero_volume = int((df["traffic_volume"] == 0).sum())
    if zero_volume:
        logger.warning("Kept %d row(s) with traffic_volume = 0 (possible sensor outage); "
                       "they are flagged by is_zero_volume", zero_volume)
    df["is_zero_volume"] = (df["traffic_volume"] == 0).astype(int)
    return df


def impute_by_month(df: pd.DataFrame, columns=("temp", "rain_1h", "snow_1h", "clouds_all")) -> pd.DataFrame:
    """Fill NaNs with the median of the same calendar month (not a global value)."""
    df = df.copy()
    month = df["date_time"].dt.month
    for col in columns:
        missing = df[col].isna()
        if not missing.any():
            logger.info("No missing %s values to impute", col)
            continue
        for m in sorted(month[missing].unique()):
            mask = missing & (month == m)
            median = df.loc[(month == m) & ~missing, col].median()
            if np.isnan(median):
                median = df[col].median()
                logger.warning("No valid %s values in month %d; fell back to global median", col, m)
            df.loc[mask, col] = median
            logger.warning("Imputed %d %s value(s) in month %02d with the monthly median %.2f",
                           int(mask.sum()), col, m, median)
    return df


def propagate_holidays(df: pd.DataFrame) -> pd.DataFrame:
    """The source labels a holiday only on its 00:00 row; apply it to the whole day."""
    df = df.copy()
    date = df["date_time"].dt.normalize()
    labelled = df.loc[df["holiday"] != "None"].groupby(date)["holiday"].first()
    new_labels = date.map(labelled)
    to_fill = (df["holiday"] == "None") & new_labels.notna()
    df.loc[to_fill, "holiday"] = new_labels[to_fill]
    logger.warning("Extended holiday labels from 00:00 to the full day: %d row(s) modified "
                   "across %d holiday date(s)", int(to_fill.sum()), len(labelled))
    return df


def report_gaps(df: pd.DataFrame, min_hours: int = 24) -> None:
    gaps = df["date_time"].sort_values().diff()
    big = gaps[gaps > pd.Timedelta(hours=min_hours)]
    if len(big):
        longest = big.max()
        logger.warning("Found %d gap(s) longer than %d h in the hourly record (longest %.1f days); "
                       "gaps are left as-is, not interpolated", len(big), min_hours,
                       longest / pd.Timedelta(days=1))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = standardise_categoricals(df)
    df = parse_datetimes(df)
    df = remove_exact_duplicates(df)
    df = collapse_duplicate_timestamps(df)
    df = flag_impossible_values(df)
    df = impute_by_month(df)
    df = propagate_holidays(df)
    report_gaps(df)
    df = df.sort_values("date_time").reset_index(drop=True)
    logger.info("Cleaning finished: %d rows x %d columns", df.shape[0], df.shape[1])
    return df


def rel(path: Path) -> str:
    """Path relative to the repository root, so logs are portable between machines."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved %s (%d rows x %d columns)", rel(path), df.shape[0], df.shape[1])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smart City traffic data pipeline")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="raw CSV path")
    p.add_argument("--debug", action="store_true", help="log DEBUG messages")
    p.add_argument("--skip-figures", action="store_true", help="do not generate figures")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    # imported here so matplotlib is only loaded when figures are needed
    import visualizations

    raw = load_raw(args.input)
    validated = validate_schema(raw)
    cleaned = clean(validated)
    save_csv(cleaned, CLEAN_FILE)

    features = feature_engineering.build_features(cleaned)
    save_csv(features, FEATURES_FILE)

    if args.skip_figures:
        logger.info("Figure generation skipped (--skip-figures)")
    else:
        visualizations.make_all_figures(features, FIGURES_DIR)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(debug=args.debug)
    logger.info("Pipeline started (input=%s, debug=%s)", rel(args.input), args.debug)
    try:
        run(args)
    except PipelineError as exc:
        logger.error("Pipeline stopped: %s", exc, exc_info=True)
        return 1
    except ImportError as exc:
        logger.error("Pipeline stopped: a required package is missing (%s). "
                     "Run 'pip install -r requirements.txt'", exc, exc_info=True)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Pipeline stopped by an unexpected data or I/O error: %s", exc, exc_info=True)
        return 1
    logger.info("Pipeline completed successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
