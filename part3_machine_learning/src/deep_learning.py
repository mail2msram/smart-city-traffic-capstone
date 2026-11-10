"""Task 3: LSTM for next-hour traffic demand, with SHAP explainability.

Problem      : forecast traffic_volume for hour t from the previous 24 hours.
Deep model   : a small LSTM (Keras 3, JAX backend) over 24-hour windows.
Baselines    : persistence (t-1) and same hour yesterday (t-24).
Explainability: an LSTM is hard to explain directly, so, as the brief allows,
               SHAP TreeExplainer is applied to a comparable gradient-boosted tree
               model trained on the SAME problem (lag features of the same 24-hour
               window). SHAP is also applied to the Task 1 regression model so the
               calendar/weather drivers are explained too.

Windows are only built where 25 consecutive hourly records exist, so the
2014-15 sensor gap and other gaps never get bridged.

Usage (from the repository root):
    python part3_machine_learning/src/deep_learning.py [--epochs 40] [--debug]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "jax")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

import tracking
from common import (FIGURES_DIR, MODEL_FEATURES, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, TEST_START,
                    Part3Error, load_features, rel, save_json, setup_logging)

logger = logging.getLogger(__name__)

WINDOW = 24
SEQ_FEATURES = ["volume_scaled", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday",
                "weather_severity_scaled", "temp_scaled"]
TARGET_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday", "is_weekend",
                   "weather_severity", "temp_c"]                     # known for the hour being predicted
LAGS = [1, 2, 3, 24]
VOLUME_SCALE = 7500.0                                                # just above the observed maximum


def build_windows(df: pd.DataFrame) -> dict:
    df = df.sort_values("date_time").reset_index(drop=True)
    df["volume_scaled"] = df["traffic_volume"] / VOLUME_SCALE
    df["weather_severity_scaled"] = df["weather_severity"] / 6.0
    train_mask = df["date_time"] < TEST_START
    t_mean, t_std = df.loc[train_mask, "temp_c"].mean(), df.loc[train_mask, "temp_c"].std()
    logger.debug("Temperature scaling from training rows: mean=%.3f std=%.3f", t_mean, t_std)
    df["temp_scaled"] = (df["temp_c"] - t_mean) / t_std

    # a window ending at row i is valid only if rows i-24..i are consecutive hours
    step = df["date_time"].diff().dt.total_seconds().div(3600).fillna(99).to_numpy()
    consecutive = np.convolve((step == 1).astype(int), np.ones(WINDOW, dtype=int), mode="full")[:len(df)]
    valid = np.where(consecutive == WINDOW)[0]
    valid = valid[valid >= WINDOW]
    logger.info("Built %d valid 24-hour windows out of %d rows (windows across gaps are skipped)",
                len(valid), len(df))
    logger.warning("Skipped %d row(s) as forecast targets because the previous 24 hours were not complete",
                   len(df) - WINDOW - len(valid))

    seq = df[SEQ_FEATURES].to_numpy(dtype="float32")
    X_seq = np.stack([seq[i - WINDOW:i] for i in valid])
    X_target = df.loc[valid, TARGET_FEATURES].to_numpy(dtype="float32")
    X_target_scaled = X_target.copy()
    X_target_scaled[:, -1] = (X_target[:, -1] - t_mean) / t_std
    X_target_scaled[:, -2] = X_target[:, -2] / 6.0
    y = df.loc[valid, "traffic_volume"].to_numpy(dtype="float32")

    vol = df["traffic_volume"].to_numpy()
    lag_table = pd.DataFrame({f"lag_{lag}": vol[valid - lag] for lag in LAGS})
    lag_table["rolling_mean_24"] = [vol[i - WINDOW:i].mean() for i in valid]
    lag_table["rolling_max_24"] = [vol[i - WINDOW:i].max() for i in valid]
    for j, name in enumerate(TARGET_FEATURES):
        lag_table[name] = X_target[:, j]
    is_test = (df.loc[valid, "date_time"] >= TEST_START).to_numpy()
    return {"X_seq": X_seq, "X_target": X_target_scaled, "y": y, "lags": lag_table,
            "is_test": is_test, "dates": df.loc[valid, "date_time"].to_numpy()}


def build_lstm(n_steps: int, n_seq: int, n_target: int):
    import keras
    from keras import layers

    keras.utils.set_random_seed(RANDOM_STATE)
    seq_in = keras.Input(shape=(n_steps, n_seq), name="past_24h")
    tgt_in = keras.Input(shape=(n_target,), name="target_hour")
    x = layers.LSTM(48, name="lstm")(seq_in)
    x = layers.Concatenate()([x, tgt_in])
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1, name="volume_scaled")(x)
    model = keras.Model([seq_in, tgt_in], out, name="lstm_next_hour")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mae")
    return model


def regression_metrics(y, pred) -> dict:
    return {"mae": float(mean_absolute_error(y, pred)), "rmse": float(root_mean_squared_error(y, pred)),
            "r2": float(r2_score(y, pred))}


def train_lstm(w: dict, epochs: int) -> tuple[dict, np.ndarray]:
    import keras

    tr, te = ~w["is_test"], w["is_test"]
    model = build_lstm(WINDOW, len(SEQ_FEATURES), len(TARGET_FEATURES))
    logger.info("Training LSTM on %d windows, testing on %d (epochs=%d)", tr.sum(), te.sum(), epochs)
    start = time.perf_counter()
    history = model.fit([w["X_seq"][tr], w["X_target"][tr]], w["y"][tr] / VOLUME_SCALE,
                        validation_split=0.1, epochs=epochs, batch_size=128, verbose=0,
                        callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    fit_s = time.perf_counter() - start
    for epoch, (loss, val) in enumerate(zip(history.history["loss"], history.history["val_loss"]), 1):
        logger.debug("LSTM epoch %d: loss=%.5f val_loss=%.5f", epoch, loss, val)
    pred = np.clip(model.predict([w["X_seq"][te], w["X_target"][te]], verbose=0).ravel() * VOLUME_SCALE, 0, None)
    metrics = regression_metrics(w["y"][te], pred) | {"train_seconds": fit_s,
                                                       "epochs_run": len(history.history["loss"])}
    logger.info("LSTM next-hour: MAE=%.1f RMSE=%.1f R2=%.4f (%d epochs, %.0fs)", metrics["mae"],
                metrics["rmse"], metrics["r2"], metrics["epochs_run"], fit_s)
    path = MODELS_DIR / "lstm_next_hour.keras"
    model.save(path)
    logger.info("Saved model %s", rel(path))

    with tracking.run("deep-learning-lstm", "lstm_next_hour", tags={"task": "deep learning"}) as mlf:
        mlf.log_params({"window_hours": WINDOW, "lstm_units": 48, "dense_units": 32, "optimizer": "adam",
                        "learning_rate": 1e-3, "loss": "mae", "batch_size": 128, "max_epochs": epochs,
                        "seq_features": ",".join(SEQ_FEATURES), "backend": os.environ["KERAS_BACKEND"]})
        for epoch, (loss, val) in enumerate(zip(history.history["loss"], history.history["val_loss"]), 1):
            mlf.log_metrics({"train_loss": loss, "val_loss": val}, step=epoch)
        mlf.log_metrics(metrics)
        mlf.log_artifact(str(path))
    return metrics, pred


def train_tree_twin(w: dict) -> tuple[dict, np.ndarray, HistGradientBoostingRegressor]:
    tr, te = ~w["is_test"], w["is_test"]
    X = w["lags"]
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=RANDOM_STATE)
    model.fit(X[tr], w["y"][tr])
    pred = np.clip(model.predict(X[te]), 0, None)
    metrics = regression_metrics(w["y"][te], pred)
    logger.info("Tree twin (same next-hour problem, lag features): MAE=%.1f R2=%.4f",
                metrics["mae"], metrics["r2"])
    path = MODELS_DIR / "tree_twin_next_hour.joblib"
    joblib.dump(model, path)
    logger.info("Saved model %s", rel(path))
    with tracking.run("deep-learning-lstm", "tree_twin_next_hour", tags={"task": "explainability twin"}) as mlf:
        mlf.log_params({"model": "HistGradientBoostingRegressor", "max_iter": 400, "learning_rate": 0.05,
                        "features": ",".join(X.columns)})
        mlf.log_metrics(metrics)
    return metrics, pred, model


def shap_plots(model, X: pd.DataFrame, name: str, title: str) -> dict:
    import shap

    sample = X.sample(min(2000, len(X)), random_state=RANDOM_STATE)
    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(sample)
        method = "TreeExplainer"
    except Exception as exc:  # noqa: BLE001 - SHAP raises many types for unsupported models
        logger.warning("TreeExplainer unavailable for %s (%s); using the permutation explainer on 300 rows",
                       name, exc)
        sample = sample.head(300)
        explainer = shap.Explainer(model.predict, sample)
        values = explainer(sample).values
        method = "PermutationExplainer"
    importance = (pd.Series(np.abs(values).mean(axis=0), index=sample.columns)
                    .sort_values(ascending=False))
    logger.info("SHAP (%s) top drivers for %s: %s", method, name,
                ", ".join(f"{k} ({v:,.0f})" for k, v in importance.head(5).items()))

    shap.summary_plot(values, sample, show=False, max_display=12, plot_size=(8, 5))
    plt.title(title, fontsize=11)
    path = FIGURES_DIR / f"p3_{name}_shap_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close("all")
    logger.info("Saved figure %s", rel(path))
    return {"method": method, "mean_abs_shap": importance.round(2).to_dict()}


def shap_for_task1_model(df: pd.DataFrame) -> dict:
    """Explain the Task 1 production regressor on its own transformed features."""
    import json
    registry = json.loads((MODELS_DIR / "model_registry.json").read_text())
    best = registry["production"]["regression"]
    pipe = joblib.load(MODELS_DIR / f"regressor_{best}.joblib")
    test = df[df["date_time"] >= TEST_START]
    Xt = pipe.named_steps["prep"].transform(test[MODEL_FEATURES])
    names = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    return shap_plots(pipe.named_steps["model"], pd.DataFrame(Xt, columns=names), "06_task1_regressor",
                      f"SHAP: what drives the Task 1 volume model ({best})")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Task 3: LSTM + SHAP")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    setup_logging(args.debug)
    logger.info("Task 3: deep learning and explainability started")
    try:
        df = load_features()
        w = build_windows(df)
        te = w["is_test"]
        y_te = w["y"][te]
        baselines = {"persistence_t-1": regression_metrics(y_te, w["lags"]["lag_1"][te]),
                     "same_hour_yesterday_t-24": regression_metrics(y_te, w["lags"]["lag_24"][te])}
        for k, m in baselines.items():
            logger.info("Baseline %s: MAE=%.1f R2=%.4f", k, m["mae"], m["r2"])
        lstm_metrics, lstm_pred = train_lstm(w, args.epochs)
        twin_metrics, twin_pred, twin = train_tree_twin(w)

        dates = pd.to_datetime(w["dates"][te])
        week = (dates >= "2018-03-05") & (dates < "2018-03-12")
        fig, ax = plt.subplots(figsize=(10, 3.8))
        ax.plot(dates[week], y_te[week], color="#0b0b0b", lw=1.6, label="Actual")
        ax.plot(dates[week], lstm_pred[week], color="#2a78d6", lw=1.5, ls="--", label="LSTM")
        ax.plot(dates[week], twin_pred[week], color="#eb6834", lw=1.2, ls=":", label="Tree twin")
        ax.set(title="Next-hour forecast, one test week (Mar 2018)", ylabel="Vehicles per hour")
        ax.legend(frameon=False)
        path = FIGURES_DIR / "p3_05_lstm_forecast_week.png"
        fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
        logger.info("Saved figure %s", rel(path))

        explain_twin = shap_plots(twin, w["lags"][te], "07_tree_twin",
                                  "SHAP: drivers of the next-hour forecast (tree twin of the LSTM)")
        explain_task1 = shap_for_task1_model(df)
        save_json({"problem": "next-hour traffic_volume from the previous 24 hours",
                   "test_windows": int(te.sum()), "baselines": baselines, "lstm": lstm_metrics,
                   "tree_twin": twin_metrics,
                   "shap": {"tree_twin": explain_twin, "task1_regressor": explain_task1}},
                  REPORTS_DIR / "deep_learning_summary.json")
    except Part3Error as exc:
        logger.error("Deep learning step stopped: %s", exc, exc_info=True)
        return 1
    except (OSError, ValueError, KeyError, ImportError) as exc:
        logger.error("Deep learning step failed: %s", exc, exc_info=True)
        return 1
    logger.info("Task 3 finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
