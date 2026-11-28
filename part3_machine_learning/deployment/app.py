"""Task 6.3: FastAPI deployment mock-up.

Serves the production models listed in models/model_registry.json:

  GET  /health                 liveness + which model versions are loaded
  POST /predict/volume         hourly traffic volume (Task 1 regressor)
  POST /predict/risk           PROXY accident-risk probability (Task 1 classifier)
  GET  /recommend              lower-traffic travel window (Task 5 recommender)
  GET  /monitoring/status      latest PASS / WATCH / ALERT status (Task 6.5)

Run locally (from the repository root):
    uvicorn part3_machine_learning.deployment.app:app --port 8000
    # or: python part3_machine_learning/deployment/app.py
Interactive docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

PART3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PART3 / "src"))
sys.path.insert(0, str(PART3 / "recommendation_system"))
from common import MODEL_FEATURES, MODELS_DIR, WEATHER_CATEGORIES, add_model_columns  # noqa: E402

logger = logging.getLogger(__name__)

WeatherName = Literal["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain", "Smoke", "Snow",
                      "Squall", "Thunderstorm"]


class TrafficConditions(BaseModel):
    date_time: datetime = Field(..., examples=["2018-10-03T08:00:00"])
    weather_main: WeatherName = Field("Clouds")
    temp_c: float = Field(10.0, ge=-45, le=45)
    clouds_all: float = Field(50, ge=0, le=100)
    rain_1h: float = Field(0.0, ge=0, le=305)
    snow_1h: float = Field(0.0, ge=0, le=100)
    is_holiday: bool = False


class VolumePrediction(BaseModel):
    date_time: datetime
    predicted_volume: int
    congestion_category: str
    congested: bool
    model_version: str


class RiskPrediction(BaseModel):
    date_time: datetime
    high_risk_probability: float
    high_risk: bool
    model_version: str
    disclaimer: str = ("Proxy label: high congestion during severe or low-visibility weather. "
                       "It is NOT trained on accident records and must not be used as an accident forecast.")


@lru_cache(maxsize=1)
def registry() -> dict:
    return json.loads((MODELS_DIR / "model_registry.json").read_text())


@lru_cache(maxsize=2)
def model(task: str):
    version = registry()["production"][task]
    prefix = "regressor" if task == "regression" else "classifier"
    loaded = joblib.load(MODELS_DIR / f"{prefix}_{version}.joblib")
    logger.info("Loaded %s model %s", task, version)
    return loaded, version


def to_frame(c: TrafficConditions) -> pd.DataFrame:
    row = pd.DataFrame([{**c.model_dump(), "is_holiday": int(c.is_holiday)}])
    return add_model_columns(row)[MODEL_FEATURES]


def congestion_category(volume: float) -> str:
    q1, q2, q3 = registry()["congestion_quartiles"]
    return "Low" if volume <= q1 else "Medium" if volume <= q2 else "High" if volume <= q3 else "Severe"


app = FastAPI(title="I-94 Traffic Intelligence API (mock-up)", version="1.0.0",
              description="Capstone deployment simulation. Not a production service.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": registry()["production"], "registry_generated_at": registry()["generated_at"]}


@app.post("/predict/volume", response_model=VolumePrediction)
def predict_volume(conditions: TrafficConditions) -> VolumePrediction:
    m, version = model("regression")
    volume = float(np.clip(m.predict(to_frame(conditions))[0], 0, None))
    logger.info("predict/volume %s %s -> %.0f", conditions.date_time, conditions.weather_main, volume)
    return VolumePrediction(date_time=conditions.date_time, predicted_volume=round(volume),
                            congestion_category=congestion_category(volume), congested=volume > 5500,
                            model_version=version)


@app.post("/predict/risk", response_model=RiskPrediction)
def predict_risk(conditions: TrafficConditions) -> RiskPrediction:
    m, version = model("classification")
    p = float(m.predict_proba(to_frame(conditions))[0, 1])
    logger.info("predict/risk %s %s -> %.3f", conditions.date_time, conditions.weather_main, p)
    return RiskPrediction(date_time=conditions.date_time, high_risk_probability=round(p, 4),
                          high_risk=p >= 0.5, model_version=version)


@lru_cache(maxsize=1)
def history() -> pd.DataFrame:
    from common import load_features
    return load_features()


@app.get("/recommend")
def recommend(day_type: Literal["weekday", "weekend", "holiday"] = "weekday",
              weather: WeatherName = "Clouds", temp_c: float | None = Query(None, ge=-45, le=45),
              from_hour: int = Query(6, ge=0, le=23), to_hour: int = Query(20, ge=0, le=23),
              duration: int = Query(1, ge=1, le=24)) -> dict:
    import recommender
    try:
        result = recommender.recommend(
            recommender.Request(day_type, weather, temp_c, from_hour, to_hour, duration),
            model("regression")[0], history())
    except recommender.RecommendationError as exc:
        logger.warning("Rejected /recommend request: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {k: result[k] for k in ("recommendation", "best_start", "best_end", "expected_volume",
                                   "hours_to_avoid", "history_basis")}


@app.get("/monitoring/status")
def monitoring_status() -> dict:
    path = PART3 / "monitoring" / "monitoring_report.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="No monitoring report yet. Run monitoring/monitor.py.")
    report = json.loads(path.read_text())
    return {"current_status": report["current_status"], "summary": report["summary"],
            "model_version": report["model_version"], "generated_at": report["generated_at"]}


if __name__ == "__main__":
    import uvicorn
    from common import setup_logging

    setup_logging()
    logger.info("Starting API on http://127.0.0.1:8000 (docs at /docs); weather options: %s",
                ", ".join(WEATHER_CATEGORIES))
    uvicorn.run(app, host="127.0.0.1", port=8000, log_config=None)
