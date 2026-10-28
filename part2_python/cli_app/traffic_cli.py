"""Mini traffic analytics app: query the processed I-94 dataset from the command line.

Run the pipeline first (python pipeline.py), then for example:

    python cli_app/traffic_cli.py lookup --datetime "2017-05-01 08:00"
    python cli_app/traffic_cli.py day --date 2016-07-04
    python cli_app/traffic_cli.py peaks --day-type weekday --top 5
    python cli_app/traffic_cli.py compare
    python cli_app/traffic_cli.py recommend --day-type weekday --weather Snow --from-hour 6 --to-hour 20

print() is used only for the answers shown to the user. Logging goes to
cli_app/cli_app.log (INFO and above); errors are also shown on the console
as a one-line message instead of a traceback.
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parents[1] / "data" / "processed" / "traffic_features.csv"
LOG_FILE = HERE / "cli_app.log"


class UserInputError(Exception):
    """Invalid input supplied on the command line."""


def setup_logging(debug: bool = False) -> None:
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(module)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.ERROR)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    root.addHandler(file_handler)
    root.addHandler(console)


# ---------------------------------------------------------------------------
# Data access and input parsing
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, parse_dates=["date_time"], keep_default_na=False, na_values=[""])
    except FileNotFoundError as exc:
        raise UserInputError(f"Processed data not found at {path}. Run 'python pipeline.py' first.") from exc
    logger.info("Loaded processed data %s: %d rows x %d columns", path.name, *df.shape)
    return df


def parse_datetime(text: str) -> pd.Timestamp:
    try:
        ts = pd.to_datetime(text, format="mixed")
    except (ValueError, TypeError) as exc:
        raise UserInputError(f"'{text}' is not a valid date/time. Use YYYY-MM-DD HH:MM, e.g. 2017-05-01 08:00") from exc
    return ts.floor("h")


def parse_date(text: str) -> pd.Timestamp:
    try:
        return pd.to_datetime(text, format="%Y-%m-%d")
    except (ValueError, TypeError) as exc:
        raise UserInputError(f"'{text}' is not a valid date. Use YYYY-MM-DD, e.g. 2016-07-04") from exc


def filter_day_type(df: pd.DataFrame, day_type: str) -> pd.DataFrame:
    if day_type == "weekday":
        return df[(df["is_weekend"] == 0) & (df["is_holiday"] == 0)]
    if day_type == "weekend":
        return df[(df["is_weekend"] == 1) | (df["is_holiday"] == 1)]
    return df


def fmt_hour(h: int) -> str:
    return f"{h:02d}:00"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_lookup(df: pd.DataFrame, args: argparse.Namespace) -> None:
    ts = parse_datetime(args.datetime)
    row = df[df["date_time"] == ts]
    if row.empty:
        nearest = df.iloc[(df["date_time"] - ts).abs().argsort().iloc[0]]
        logger.warning("No record for %s; nearest record is %s", ts, nearest["date_time"])
        print(f"No record for {ts:%Y-%m-%d %H:%M} (the dataset has gaps). "
              f"Nearest record: {nearest['date_time']:%Y-%m-%d %H:%M}.")
        return
    r = row.iloc[0]
    typical = df[(df["hour"] == r["hour"]) & (df["is_weekend"] == r["is_weekend"])]["traffic_volume"].mean()
    holiday = "" if r["holiday"] == "None" else f" ({r['holiday']})"
    print(f"{ts:%A %d %B %Y, %H:%M}{holiday}")
    print(f"  Traffic volume : {r['traffic_volume']:,} vehicles ({r['congestion_category']} congestion)")
    print(f"  Typical for this hour/day type: {typical:,.0f} vehicles")
    print(f"  Weather        : {r['weather_main']} - {r['weather_description']}, {r['temp_c']:.1f} °C, "
          f"clouds {r['clouds_all']}%, rain {r['rain_1h']} mm, snow {r['snow_1h']} mm")


def cmd_day(df: pd.DataFrame, args: argparse.Namespace) -> None:
    day = parse_date(args.date)
    d = df[df["date_time"].dt.normalize() == day].sort_values("date_time")
    if d.empty:
        print(f"No records for {day:%Y-%m-%d}.")
        return
    busiest = d.loc[d["traffic_volume"].idxmax()]
    holiday = d.loc[d["holiday"] != "None", "holiday"]
    print(f"{day:%A %d %B %Y}" + (f" ({holiday.iloc[0]})" if len(holiday) else ""))
    print(f"  Hours recorded : {len(d)}")
    print(f"  Total volume   : {d['traffic_volume'].sum():,} vehicles")
    print(f"  Busiest hour   : {busiest['date_time']:%H:%M} with {busiest['traffic_volume']:,} vehicles")
    print(f"  Congested hours: {int(d['is_congested'].sum())} (> 5,500 vehicles)")
    print(f"  Temperature    : {d['temp_c'].min():.1f} to {d['temp_c'].max():.1f} °C")
    print(f"  Weather        : " + ", ".join(f"{w} ({n}h)" for w, n in d["weather_main"].value_counts().items()))


def cmd_peaks(df: pd.DataFrame, args: argparse.Namespace) -> None:
    if args.top < 1 or args.top > 24:
        raise UserInputError("--top must be between 1 and 24")
    sub = filter_day_type(df, args.day_type)
    g = sub.groupby("hour").agg(avg=("traffic_volume", "mean"), cong=("is_congested", "mean"))
    top = g.sort_values("avg", ascending=False).head(args.top)
    print(f"Top {args.top} busiest hours ({args.day_type}):")
    for hour, r in top.iterrows():
        print(f"  {fmt_hour(hour)}  avg {r['avg']:>6,.0f} vehicles   congested {r['cong']:>5.0%} of the time")


def cmd_compare(df: pd.DataFrame, args: argparse.Namespace) -> None:
    print(f"{'':22}{'Weekday':>12}{'Weekend/holiday':>18}")
    rows = {}
    for label in ["weekday", "weekend"]:
        sub = filter_day_type(df, label)
        hourly = sub.groupby("hour")["traffic_volume"].mean()
        rows[label] = [f"{sub['traffic_volume'].mean():,.0f}", fmt_hour(int(hourly.idxmax())),
                       f"{hourly.max():,.0f}", f"{sub['is_congested'].mean():.1%}", f"{len(sub):,}"]
    for i, name in enumerate(["Average volume", "Busiest hour", "Busiest hour avg", "Congested hours",
                              "Hours of data"]):
        print(f"{name:22}{rows['weekday'][i]:>12}{rows['weekend'][i]:>18}")
    w, e = filter_day_type(df, "weekday")["traffic_volume"].mean(), filter_day_type(df, "weekend")["traffic_volume"].mean()
    print(f"\nWeekend/holiday traffic is {1 - e / w:.0%} lower on average than weekday traffic.")


def cmd_recommend(df: pd.DataFrame, args: argparse.Namespace) -> None:
    lo, hi = args.from_hour, args.to_hour
    if not (0 <= lo <= 23 and 0 <= hi <= 23 and lo <= hi):
        raise UserInputError("--from-hour and --to-hour must be 0-23 with from-hour <= to-hour")
    sub = filter_day_type(df, args.day_type)
    weather_note = ""
    if args.weather:
        known = sorted(df["weather_main"].unique())
        match = [w for w in known if w.lower() == args.weather.lower()]
        if not match:
            raise UserInputError(f"Unknown weather '{args.weather}'. Choose from: {', '.join(known)}")
        w_sub = sub[sub["weather_main"] == match[0]]
        if len(w_sub) >= 100:
            sub, weather_note = w_sub, f" in {match[0].lower()} conditions"
        else:
            logger.warning("Only %d hours with weather %s; using all weather", len(w_sub), match[0])
            weather_note = f" (too little {match[0].lower()} data, so all weather is used)"

    g = sub[sub["hour"].between(lo, hi)].groupby("hour")["traffic_volume"].agg(["mean", "count"])
    g = g[g["count"] >= 20]
    if g.empty:
        print("Not enough data for that combination.")
        return
    best = g.sort_values("mean").head(3)
    busiest = g["mean"].idxmax()
    b = int(best.index[0])
    print(f"For a {args.day_type} journey{weather_note} between {fmt_hour(lo)} and {fmt_hour(hi + 1 if hi < 23 else 23)}, "
          f"consider travelling at {fmt_hour(b)}-{fmt_hour((b + 1) % 24)}, when traffic averages "
          f"{best['mean'].iloc[0]:,.0f} vehicles/hour, about {1 - best['mean'].iloc[0] / g['mean'].max():.0%} "
          f"below the busiest hour in that window ({fmt_hour(int(busiest))}, {g['mean'].max():,.0f}).")
    print("Other quieter options: " + ", ".join(f"{fmt_hour(int(h))} ({m:,.0f})" for h, m in best["mean"].iloc[1:].items()))


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="traffic_cli", description="Query I-94 westbound traffic insights")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="processed features CSV")
    p.add_argument("--debug", action="store_true", help="log DEBUG messages to cli_app.log")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("lookup", help="traffic and weather for a specific date/time")
    s.add_argument("--datetime", required=True, help='e.g. "2017-05-01 08:00"')
    s.set_defaults(func=cmd_lookup)

    s = sub.add_parser("day", help="summary of traffic and weather for one date")
    s.add_argument("--date", required=True, help="YYYY-MM-DD")
    s.set_defaults(func=cmd_day)

    s = sub.add_parser("peaks", help="identify high-traffic hours")
    s.add_argument("--day-type", choices=["weekday", "weekend", "all"], default="weekday")
    s.add_argument("--top", type=int, default=5)
    s.set_defaults(func=cmd_peaks)

    s = sub.add_parser("compare", help="compare weekday and weekend traffic")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("recommend", help="recommend a lower-traffic travel window")
    s.add_argument("--day-type", choices=["weekday", "weekend"], default="weekday")
    s.add_argument("--weather", help="e.g. Clear, Rain, Snow")
    s.add_argument("--from-hour", type=int, default=6)
    s.add_argument("--to-hour", type=int, default=20)
    s.set_defaults(func=cmd_recommend)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.debug)
    arg_view = {k: v for k, v in vars(args).items() if k not in ("func", "debug", "data")}
    logger.info("Command invoked: %s with arguments %s", args.command, arg_view)
    try:
        df = load_data(args.data)
        args.func(df, args)
    except UserInputError as exc:
        logger.error("Invalid input for '%s': %s", args.command, exc)
        return 2
    logger.info("Command %s completed", args.command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
