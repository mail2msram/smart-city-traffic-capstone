"""Task 5: travel-time Recommendation System for the westbound I-94 corridor.

The dataset covers a single corridor, so the system recommends WHEN to travel,
not which route. For each candidate hour it combines two sources of evidence:

  1. Model forecast : the production Task 1 regressor predicts volume for the
                      requested day type, weather and temperature.
  2. History        : the average volume and the share of congested hours
                      (> 5,500 vehicles) for the same hour, day type and,
                      where there are enough hours, the same weather.

score = 0.5 * forecast + 0.5 * historical average. The window with the lowest
mean score is recommended, and hours with a high congestion probability are
flagged as hours to avoid.

Examples (from the repository root):
    python part3_machine_learning/recommendation_system/recommender.py --day-type weekday
    python part3_machine_learning/recommendation_system/recommender.py --date 2018-12-14 --weather Snow --temp-c -8
    python part3_machine_learning/recommendation_system/recommender.py --day-type weekend --from-hour 8 --to-hour 20 --duration 2
    python part3_machine_learning/recommendation_system/recommender.py --scenarios   # writes reports/recommendations.md

print() is used only for the recommendation shown to the user; progress goes to the log.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (MODEL_FEATURES, MODELS_DIR, REPORTS_DIR, WEATHER_CATEGORIES, Part3Error,  # noqa: E402
                    add_model_columns, load_features, rel, setup_logging)

logger = logging.getLogger(__name__)

CONGESTION = 5500
MIN_WEATHER_HOURS = 100
AVOID_PROBABILITY = 0.5


class RecommendationError(Part3Error):
    """Invalid request."""


@dataclass
class Request:
    day_type: str = "weekday"           # weekday | weekend | holiday
    weather: str = "Clouds"
    temp_c: float | None = None
    from_hour: int = 6
    to_hour: int = 20
    duration: int = 1
    date: str | None = None


def load_model():
    registry = json.loads((MODELS_DIR / "model_registry.json").read_text())
    version = registry["production"]["regression"]
    model = joblib.load(MODELS_DIR / f"regressor_{version}.joblib")
    logger.info("Loaded production regressor %s", version)
    return model, version


def validate(req: Request) -> Request:
    if req.weather not in WEATHER_CATEGORIES:
        match = [w for w in WEATHER_CATEGORIES if w.lower() == str(req.weather).lower()]
        if not match:
            raise RecommendationError(f"Unknown weather '{req.weather}'. Choose from: {', '.join(WEATHER_CATEGORIES)}")
        req.weather = match[0]
    if not (0 <= req.from_hour <= 23 and 0 <= req.to_hour <= 23 and req.from_hour <= req.to_hour):
        raise RecommendationError("from-hour and to-hour must be 0-23 with from-hour <= to-hour")
    if not 1 <= req.duration <= req.to_hour - req.from_hour + 1:
        raise RecommendationError("duration must be at least 1 hour and fit inside the time window")
    if req.date:
        try:
            day = pd.Timestamp(req.date)
        except ValueError as exc:
            raise RecommendationError(f"'{req.date}' is not a valid date. Use YYYY-MM-DD") from exc
        if req.day_type != "holiday":
            req.day_type = "weekend" if day.dayofweek >= 5 else "weekday"
    if req.day_type not in ("weekday", "weekend", "holiday"):
        raise RecommendationError("day-type must be weekday, weekend or holiday")
    return req


def scenario_rows(req: Request, history: pd.DataFrame) -> pd.DataFrame:
    """24 hypothetical hours for the requested day, in the model's input format."""
    if req.date:
        day = pd.Timestamp(req.date)
    else:   # a representative date: next Wednesday for weekdays, Saturday for weekends/holidays
        day = pd.Timestamp("2018-10-03") if req.day_type == "weekday" else pd.Timestamp("2018-10-06")
    temp = req.temp_c
    if temp is None:
        temp = float(history.loc[history["month"] == day.month, "temp_c"].median())
        logger.info("No temperature given; using the historical median for month %d: %.1f C", day.month, temp)
    rows = pd.DataFrame({
        "date_time": pd.date_range(day, periods=24, freq="h"),
        "weather_main": req.weather, "temp_c": temp,
        "clouds_all": float(history.loc[history["weather_main"] == req.weather, "clouds_all"].median()),
        "rain_1h": float(history.loc[history["weather_main"] == req.weather, "rain_1h"].mean()),
        "snow_1h": 0.0, "is_holiday": int(req.day_type == "holiday"),
    })
    rows = add_model_columns(rows)
    if req.day_type == "weekday" and rows["is_weekend"].iloc[0] == 1:
        raise RecommendationError("the date given is a weekend; use --day-type weekend")
    return rows


def historical_profile(history: pd.DataFrame, req: Request) -> tuple[pd.DataFrame, str]:
    if req.day_type == "holiday":
        sub = history[history["is_holiday"] == 1]
    elif req.day_type == "weekend":
        sub = history[(history["is_weekend"] == 1) & (history["is_holiday"] == 0)]
    else:
        sub = history[(history["is_weekend"] == 0) & (history["is_holiday"] == 0)]
    note = "all weather"
    w = sub[sub["weather_main"] == req.weather]
    if len(w) >= MIN_WEATHER_HOURS:
        sub, note = w, f"{req.weather.lower()} hours"
    else:
        logger.warning("Only %d historical %s hours for %s; history uses all weather", len(w),
                       req.weather, req.day_type)
    prof = sub.groupby("hour").agg(hist_mean=("traffic_volume", "mean"),
                                   p_congested=("traffic_volume", lambda v: (v > CONGESTION).mean()),
                                   hours=("traffic_volume", "size"))
    return prof, note


def recommend(req: Request, model, history: pd.DataFrame) -> dict:
    req = validate(req)
    rows = scenario_rows(req, history)
    rows["forecast"] = np.clip(model.predict(rows[MODEL_FEATURES]), 0, None)
    prof, note = historical_profile(history, req)
    table = rows[["hour", "forecast"]].merge(prof, left_on="hour", right_index=True, how="left")
    table["hist_mean"] = table["hist_mean"].fillna(table["forecast"])
    table["p_congested"] = table["p_congested"].fillna(0.0)
    table["score"] = 0.5 * table["forecast"] + 0.5 * table["hist_mean"]

    window = table[table["hour"].between(req.from_hour, req.to_hour)].reset_index(drop=True)
    scores = window["score"].rolling(req.duration).mean()
    end = int(scores.idxmin())
    start = end - req.duration + 1
    best = window.iloc[start:end + 1]
    peak = window.loc[window["score"].idxmax()]
    avoid = window[window["p_congested"] >= AVOID_PROBABILITY]["hour"].tolist()

    s_hour, e_hour = int(best["hour"].iloc[0]), int(best["hour"].iloc[-1]) + 1
    expected = best["score"].mean()
    saving = 1 - expected / peak["score"]
    when = {"weekday": "a weekday", "weekend": "a weekend", "holiday": "a public holiday"}[req.day_type]
    if req.date:
        when = f"{pd.Timestamp(req.date):%A %d %B %Y}"
    weather_txt = "" if req.weather in ("Clear", "Clouds") else f" in {req.weather.lower()}"
    text = (f"For a journey on {when}{weather_txt}, consider travelling between {s_hour:02d}:00 and "
            f"{e_hour:02d}:00, when traffic is expected to be about {expected:,.0f} vehicles per hour, "
            f"roughly {saving:.0%} lower than at {int(peak['hour']):02d}:00, the busiest hour in your window.")
    if avoid:
        text += (f" Avoid {', '.join(f'{h:02d}:00' for h in avoid)} if you can: those hours were congested "
                 f"(over 5,500 vehicles) more than half of the time.")
    logger.info("Recommendation: %s %s weather=%s window=%02d-%02d best=%02d:00-%02d:00",
                req.day_type, req.date or "", req.weather, req.from_hour, req.to_hour, s_hour, e_hour)
    return {"request": req.__dict__, "recommendation": text, "best_start": s_hour, "best_end": e_hour,
            "expected_volume": round(float(expected)), "busiest_hour": int(peak["hour"]),
            "hours_to_avoid": avoid, "history_basis": note,
            "hourly": window[["hour", "forecast", "hist_mean", "p_congested", "score"]].round(3).to_dict(orient="records")}


SCENARIOS = [
    Request("weekday", "Clouds", None, 6, 20, 1),
    Request("weekday", "Clouds", None, 6, 10, 1),
    Request("weekday", "Clouds", None, 14, 19, 1),
    Request("weekday", "Snow", -8.0, 6, 20, 1),
    Request("weekday", "Rain", 12.0, 6, 20, 2),
    Request("weekend", "Clear", 22.0, 8, 22, 2),
    Request("holiday", "Clear", None, 6, 20, 1),
]


def write_scenarios(model, version, history) -> Path:
    lines = ["# Travel-time recommendations (Task 5)", "",
             f"Generated by `recommender.py --scenarios` with the production regressor `{version}` "
             "blended 50/50 with historical hourly averages.", "",
             "| Day type | Weather | Window | Best time | Expected volume | Hours to avoid |", "|---|---|---|---|---|---|"]
    texts = []
    for req in SCENARIOS:
        r = recommend(Request(**req.__dict__), model, history)
        lines.append(f"| {req.day_type} | {req.weather} | {req.from_hour:02d}-{req.to_hour + 1:02d} | "
                     f"{r['best_start']:02d}:00-{r['best_end']:02d}:00 | {r['expected_volume']:,} | "
                     f"{', '.join(f'{h:02d}' for h in r['hours_to_avoid']) or 'none'} |")
        texts.append(f"- {r['recommendation']}")
    lines += ["", "## Plain-language output", ""] + texts + [""]
    path = REPORTS_DIR / "recommendations.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved scenario recommendations %s", rel(path))
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Recommend lower-traffic travel windows on westbound I-94")
    p.add_argument("--day-type", choices=["weekday", "weekend", "holiday"], default="weekday")
    p.add_argument("--date", help="YYYY-MM-DD (sets weekday/weekend automatically)")
    p.add_argument("--weather", default="Clouds", help=f"one of {', '.join(WEATHER_CATEGORIES)}")
    p.add_argument("--temp-c", type=float, help="temperature in Celsius (default: monthly median)")
    p.add_argument("--from-hour", type=int, default=6)
    p.add_argument("--to-hour", type=int, default=20)
    p.add_argument("--duration", type=int, default=1, help="length of the journey window in hours")
    p.add_argument("--scenarios", action="store_true", help="write reports/recommendations.md")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    setup_logging(args.debug)
    logger.info("Recommender invoked with %s", {k: v for k, v in vars(args).items() if k != "debug"})
    try:
        model, version = load_model()
        history = load_features()
        if args.scenarios:
            print(f"Wrote {rel(write_scenarios(model, version, history))}")
            return 0
        req = Request(args.day_type, args.weather, args.temp_c, args.from_hour, args.to_hour,
                      args.duration, args.date)
        result = recommend(req, model, history)
        print(json.dumps(result, indent=2) if args.json else result["recommendation"])
    except RecommendationError as exc:
        logger.error("Invalid request: %s", exc)
        return 2
    except (Part3Error, OSError, KeyError, ValueError) as exc:
        logger.error("Recommender failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
