"""Task 6.4 and 6.5: model monitoring (drift) and PASS/ALERT status.

The production regressor is "deployed" on 1 Oct 2017. Each month of the test
year is treated as one production batch and checked for:

  * Prediction error drift : batch MAE against the acceptance MAE measured in
                             the first three months after deployment (Oct-Dec 2017).
  * Feature distribution drift : Population Stability Index (PSI) of temp_c,
                             hour, weather_main and traffic_volume against the SAME
                             calendar month in the training years. Comparing with
                             the same month removes normal seasonality, so a July
                             batch is not flagged just for being warmer than the
                             yearly average.

Thresholds
  MAE ratio  : <= 1.25 PASS, 1.25-1.5 WATCH, > 1.5 ALERT
  PSI        : <= 0.25 PASS, 0.25-1.0 WATCH, > 1.0 ALERT
A batch is ALERT if any check is ALERT; WATCH is reported but does not page anyone.

Why the PSI limits are wider than the usual 0.1/0.25 rule of thumb: one month of
Minnesota weather legitimately differs from the same month in other years (a
cold March, a wet August). With 0.25 as the ALERT line, 8 of 12 real months
alerted even though the model's error never moved, which is alert fatigue.
Feature drift on its own is therefore a WATCH for an analyst; it becomes an ALERT
only when it is extreme (PSI > 1.0, e.g. a sensor reporting in the wrong unit)
or when prediction error drifts as well.

A final, simulated batch ("2018-10 simulated incident") injects a temperature
sensor offset and a lane-closure drop in peak volumes, to show that the alert fires.

Outputs: monitoring/monitoring_report.json, monitoring/status_dashboard.html,
figures/p3_08_monitoring.png

Usage (from the repository root):
    python part3_machine_learning/monitoring/monitor.py [--debug]
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (FIGURES_DIR, MODEL_FEATURES, MODELS_DIR, PART3, RANDOM_STATE, TEST_START,  # noqa: E402
                    WEATHER_CATEGORIES, Part3Error, add_model_columns, load_features, rel, save_json,
                    setup_logging)

logger = logging.getLogger(__name__)

MONITOR_DIR = PART3 / "monitoring"
ACCEPTANCE_END = pd.Timestamp("2018-01-01")
MAE_WATCH, MAE_ALERT = 1.25, 1.5
PSI_WATCH, PSI_ALERT = 0.25, 1.0
NUMERIC_DRIFT = {"temp_c": np.arange(-40, 46, 5), "traffic_volume": np.arange(0, 7501, 500),
                 "hour": np.arange(0, 25, 3)}


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Population Stability Index between two frequency vectors."""
    e = expected / expected.sum() + eps
    a = actual / actual.sum() + eps
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(ref: pd.Series, cur: pd.Series, bins: np.ndarray) -> float:
    edges = np.concatenate([[-np.inf], bins[1:-1], [np.inf]])
    return psi(np.histogram(ref, edges)[0].astype(float), np.histogram(cur, edges)[0].astype(float))


def categorical_psi(ref: pd.Series, cur: pd.Series) -> float:
    r = ref.value_counts().reindex(WEATHER_CATEGORIES, fill_value=0).to_numpy(float)
    c = cur.value_counts().reindex(WEATHER_CATEGORIES, fill_value=0).to_numpy(float)
    return psi(r, c)


def level(value: float, watch: float, alert: float) -> str:
    return "ALERT" if value > alert else "WATCH" if value > watch else "PASS"


def check_batch(name: str, batch: pd.DataFrame, reference: pd.DataFrame, acceptance_mae: float) -> dict:
    mae = float(np.mean(np.abs(batch["traffic_volume"] - batch["pred_volume"])))
    bias = float(np.mean(batch["pred_volume"] - batch["traffic_volume"]))
    checks = {"mae_ratio": {"value": mae / acceptance_mae,
                            "status": level(mae / acceptance_mae, MAE_WATCH, MAE_ALERT)}}
    for col, bins in NUMERIC_DRIFT.items():
        v = numeric_psi(reference[col], batch[col], bins)
        checks[f"psi_{col}"] = {"value": v, "status": level(v, PSI_WATCH, PSI_ALERT)}
    v = categorical_psi(reference["weather_main"], batch["weather_main"])
    checks["psi_weather_main"] = {"value": v, "status": level(v, PSI_WATCH, PSI_ALERT)}

    statuses = [c["status"] for c in checks.values()]
    status = "ALERT" if "ALERT" in statuses else "WATCH" if "WATCH" in statuses else "PASS"
    reasons = [f"{k}={c['value']:.2f} ({c['status']})" for k, c in checks.items() if c["status"] != "PASS"]
    msg = "; ".join(reasons) or "all checks within limits"
    if status == "ALERT":
        logger.warning("Monitoring ALERT for batch %s: %s", name, msg)
    elif status == "WATCH":
        logger.info("Monitoring WATCH for batch %s: %s", name, msg)
    else:
        logger.info("Monitoring PASS for batch %s (MAE %.0f)", name, mae)
    return {"batch": name, "rows": int(len(batch)), "mae": mae, "bias": bias, "status": status,
            "label": "PASS / Normal" if status == "PASS" else
                     "WATCH / Keep an eye on it" if status == "WATCH" else "ALERT / Requires investigation",
            "reasons": reasons, "checks": checks}


def simulated_incident(model, template: pd.DataFrame) -> pd.DataFrame:
    """Oct 2017 inputs shifted one year, with a +12 C sensor offset and a peak-hour lane closure."""
    sim = template.copy()
    sim["date_time"] = sim["date_time"] + pd.DateOffset(years=1)
    sim["temp_c"] = sim["temp_c"] + 12.0                     # faulty temperature sensor
    sim = add_model_columns(sim.drop(columns=["temp_c"]).assign(temp_c=sim["temp_c"]))
    peak = sim["is_peak_hour"] == 1
    rng = np.random.default_rng(RANDOM_STATE)
    sim.loc[peak, "traffic_volume"] = (sim.loc[peak, "traffic_volume"] * rng.uniform(0.45, 0.6, peak.sum())).round()
    sim["pred_volume"] = np.clip(model.predict(sim[MODEL_FEATURES]), 0, None)
    logger.warning("Simulated incident batch created: %d rows, +12 C temperature offset, "
                   "peak-hour volume cut to 45-60%% (lane closure)", len(sim))
    return sim


def dashboard(report: dict, path: Path) -> None:
    colors = {"PASS": "#1f7a3a", "WATCH": "#a15c00", "ALERT": "#b3261e"}
    rows = []
    for b in report["batches"]:
        cells = "".join(f"<td>{b['checks'][k]['value']:.2f}</td>" for k in report["check_names"])
        rows.append(f"<tr><td>{html.escape(b['batch'])}</td><td>{b['rows']}</td><td>{b['mae']:.0f}</td>{cells}"
                    f"<td><b style='color:{colors[b['status']]}'>{html.escape(b['label'])}</b></td></tr>")
    current = report["current_status"]
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Model monitoring</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#0b0b0b;background:#fff}}
table{{border-collapse:collapse;font-size:14px}}td,th{{border-bottom:1px solid #e4e3df;padding:6px 10px;text-align:right}}
td:first-child,th:first-child,td:last-child,th:last-child{{text-align:left}}
.banner{{padding:14px 18px;border-radius:8px;color:#fff;background:{colors[current['status']]};margin-bottom:18px}}</style>
</head><body><h1>I-94 traffic model monitoring</h1>
<div class="banner"><b>Current status: {html.escape(current['label'])}</b> (latest batch: {html.escape(current['batch'])})<br>
{html.escape('; '.join(current['reasons']) or 'All checks within limits')}</div>
<p>Model <code>{html.escape(report['model_version'])}</code>. Acceptance MAE {report['acceptance_mae']:.0f}
vehicles/hour (Oct-Dec 2017). Thresholds: MAE ratio &gt; {MAE_ALERT} or PSI &gt; {PSI_ALERT} = ALERT;
MAE ratio &gt; {MAE_WATCH} or PSI &gt; {PSI_WATCH} = WATCH.</p>
<table><tr><th>Batch</th><th>Hours</th><th>MAE</th>{''.join(f'<th>{k}</th>' for k in report['check_names'])}<th>Status</th></tr>
{''.join(rows)}</table><p>Generated {report['generated_at']} by monitoring/monitor.py.</p></body></html>"""
    path.write_text(page, encoding="utf-8")
    logger.info("Saved monitoring dashboard %s", rel(path))


def plot(report: dict) -> None:
    b = pd.DataFrame([{"batch": x["batch"], "mae_ratio": x["checks"]["mae_ratio"]["value"],
                       "max_psi": max(v["value"] for k, v in x["checks"].items() if k.startswith("psi")),
                       "status": x["status"]} for x in report["batches"]])
    colors = b["status"].map({"PASS": "#2a78d6", "WATCH": "#e8a33d", "ALERT": "#b3261e"})
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    axes[0].bar(b["batch"], b["mae_ratio"], color=colors)
    axes[0].axhline(MAE_ALERT, color="#b3261e", ls="--", lw=1)
    axes[0].axhline(MAE_WATCH, color="#e8a33d", ls=":", lw=1)
    axes[0].set(ylabel="MAE / acceptance MAE", title="Prediction error drift by monthly batch")
    axes[1].bar(b["batch"], b["max_psi"], color=colors)
    axes[1].axhline(PSI_ALERT, color="#b3261e", ls="--", lw=1)
    axes[1].axhline(PSI_WATCH, color="#e8a33d", ls=":", lw=1)
    axes[1].set(ylabel="Largest feature PSI", title="Feature distribution drift (vs same month in training)")
    plt.setp(axes[1].get_xticklabels(), rotation=45, ha="right")
    path = FIGURES_DIR / "p3_08_monitoring.png"
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    logger.info("Saved figure %s", rel(path))


def run() -> dict:
    registry = json.loads((MODELS_DIR / "model_registry.json").read_text())
    version = registry["production"]["regression"]
    model = joblib.load(MODELS_DIR / f"regressor_{version}.joblib")
    df = load_features()
    train, test = df[df["date_time"] < TEST_START], df[df["date_time"] >= TEST_START].copy()
    test["pred_volume"] = np.clip(model.predict(test[MODEL_FEATURES]), 0, None)
    accept = test[test["date_time"] < ACCEPTANCE_END]
    acceptance_mae = float(np.mean(np.abs(accept["traffic_volume"] - accept["pred_volume"])))
    logger.info("Acceptance MAE for %s (Oct-Dec 2017): %.1f", version, acceptance_mae)

    batches = []
    for period, batch in test.groupby(test["date_time"].dt.to_period("M")):
        reference = train[train["month"] == period.month]
        batches.append(check_batch(str(period), batch, reference, acceptance_mae))
    oct17 = test[test["date_time"].dt.to_period("M") == pd.Period("2017-10")]
    sim = simulated_incident(model, oct17[["date_time", "weather_main", "temp_c", "clouds_all", "rain_1h",
                                           "snow_1h", "is_holiday", "traffic_volume"]])
    batches.append(check_batch("2018-10 (simulated incident)", sim, train[train["month"] == 10], acceptance_mae))

    report = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "model_version": version, "acceptance_mae": acceptance_mae,
              "thresholds": {"mae_ratio": [MAE_WATCH, MAE_ALERT], "psi": [PSI_WATCH, PSI_ALERT]},
              "check_names": list(batches[0]["checks"].keys()), "batches": batches,
              "current_status": {k: batches[-1][k] for k in ("batch", "status", "label", "reasons")},
              "summary": {s: sum(b["status"] == s for b in batches) for s in ("PASS", "WATCH", "ALERT")}}
    save_json(report, MONITOR_DIR / "monitoring_report.json")
    dashboard(report, MONITOR_DIR / "status_dashboard.html")
    plot(report)
    logger.info("Monitoring summary: %s", report["summary"])
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Drift monitoring and PASS/ALERT status")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    setup_logging(args.debug)
    logger.info("Task 6.4-6.5: monitoring started")
    try:
        run()
    except (Part3Error, OSError, KeyError, ValueError) as exc:
        logger.error("Monitoring failed: %s", exc, exc_info=True)
        return 1
    logger.info("Monitoring finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
