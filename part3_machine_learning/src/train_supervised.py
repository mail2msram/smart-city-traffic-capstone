"""Task 1 (supervised ML) + Task 6.1/6.2 (model versioning and MLflow tracking).

Two problems share one engineered feature set (common.MODEL_FEATURES):
  * Regression     : predict hourly traffic_volume.
  * Classification : predict the proxy accident-risk label `high_risk`.
Each problem is solved with a linear baseline and tree-based ensembles. Every
model is logged to MLflow (params, metrics, model artifact) and registered as a
new version; the same information is written to models/model_registry.json.

Usage (from the repository root):
    python part3_machine_learning/src/train_supervised.py [--debug]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
                             root_mean_squared_error)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import tracking
from common import (CATEGORICAL_FEATURES, FIGURES_DIR, MODEL_FEATURES, MODELS_DIR, NUMERIC_FEATURES,
                    RANDOM_STATE, REPORTS_DIR, WEATHER_CATEGORIES, Part3Error, load_features, rel,
                    save_json, setup_logging, time_split)

logger = logging.getLogger(__name__)

REG_EXPERIMENT, REG_REGISTRY = "traffic-volume-regression", "traffic_volume_regressor"
CLF_EXPERIMENT, CLF_REGISTRY = "proxy-risk-classification", "proxy_risk_classifier"


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("weather", OneHotEncoder(categories=[WEATHER_CATEGORIES], handle_unknown="ignore",
                                  sparse_output=False), CATEGORICAL_FEATURES),
    ])


# Each entry becomes one model version. Versions are ordered so the history reads
# baseline -> ensemble -> tuned ensemble.
REGRESSORS = [
    ("v1_linear_regression", "Linear regression baseline", lambda: LinearRegression(), {}),
    ("v2_hist_gradient_boosting", "Gradient-boosted trees, default settings",
     lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE), {}),
    ("v3_hist_gradient_boosting_tuned", "Gradient-boosted trees, more and deeper trees",
     lambda: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=63,
                                           l2_regularization=1.0, random_state=RANDOM_STATE), {}),
]
CLASSIFIERS = [
    ("v1_logistic_regression", "Logistic regression baseline (class-weighted)",
     lambda: LogisticRegression(max_iter=2000, class_weight="balanced"), {}),
    ("v2_hist_gradient_boosting", "Gradient-boosted trees (class-weighted)",
     lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE), {}),
    ("v3_hist_gradient_boosting_tuned", "Gradient-boosted trees, tuned (class-weighted)",
     lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                            l2_regularization=1.0, class_weight="balanced",
                                            random_state=RANDOM_STATE), {}),
]


def model_params(model) -> dict:
    est = model.named_steps["model"]
    params = {k: v for k, v in est.get_params().items() if isinstance(v, (int, float, str, bool)) or v is None}
    return {k: ("None" if v is None else v) for k, v in params.items()}


def train_regressors(train: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    X_tr, y_tr = train[MODEL_FEATURES], train["traffic_volume"]
    X_te, y_te = test[MODEL_FEATURES], test["traffic_volume"]
    results = []
    for version, desc, make, _ in REGRESSORS:
        model = Pipeline([("prep", preprocessor()), ("model", make())])
        start = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - start
        pred = np.clip(model.predict(X_te), 0, None)
        metrics = {"mae": mean_absolute_error(y_te, pred), "rmse": root_mean_squared_error(y_te, pred),
                   "r2": r2_score(y_te, pred), "train_seconds": fit_s}
        logger.info("Regression %s: MAE=%.1f RMSE=%.1f R2=%.4f (fit %.1fs)",
                    version, metrics["mae"], metrics["rmse"], metrics["r2"], fit_s)

        with tracking.run(REG_EXPERIMENT, version, tags={"task": "regression", "description": desc}) as mlf:
            mlf.log_params(model_params(model) | {"n_features": len(MODEL_FEATURES),
                                                  "train_rows": len(X_tr), "test_rows": len(X_te),
                                                  "split": "train < 2017-10-01 <= test"})
            mlf.log_metrics(metrics)
            reg_version = tracking.log_sklearn_model(mlf, model, REG_REGISTRY, X_tr.head(3))
        path = MODELS_DIR / f"regressor_{version}.joblib"
        joblib.dump(model, path)
        logger.info("Saved model %s", rel(path))
        results.append({"task": "regression", "version": version, "description": desc,
                        "mlflow_registered_version": reg_version, "file": rel(path),
                        "metrics": metrics, "pred": pred})
    return results


def train_classifiers(train: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    X_tr, y_tr = train[MODEL_FEATURES], train["high_risk"]
    X_te, y_te = test[MODEL_FEATURES], test["high_risk"]
    logger.info("Proxy label prevalence: train %.1f%%, test %.1f%%", 100 * y_tr.mean(), 100 * y_te.mean())
    results = []
    for version, desc, make, _ in CLASSIFIERS:
        model = Pipeline([("prep", preprocessor()), ("model", make())])
        start = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - start
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = {"accuracy": accuracy_score(y_te, pred),
                   "precision": precision_score(y_te, pred, zero_division=0),
                   "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
                   "roc_auc": roc_auc_score(y_te, proba), "train_seconds": fit_s}
        logger.info("Classification %s: acc=%.3f prec=%.3f rec=%.3f F1=%.3f AUC=%.3f",
                    version, metrics["accuracy"], metrics["precision"], metrics["recall"],
                    metrics["f1"], metrics["roc_auc"])
        with tracking.run(CLF_EXPERIMENT, version, tags={"task": "classification", "description": desc,
                                                         "label": "PROXY high_risk (not real accidents)"}) as mlf:
            mlf.log_params(model_params(model) | {"n_features": len(MODEL_FEATURES),
                                                  "train_rows": len(X_tr), "test_rows": len(X_te),
                                                  "threshold": 0.5})
            mlf.log_metrics(metrics)
            reg_version = tracking.log_sklearn_model(mlf, model, CLF_REGISTRY, X_tr.head(3))
        path = MODELS_DIR / f"classifier_{version}.joblib"
        joblib.dump(model, path)
        logger.info("Saved model %s", rel(path))
        results.append({"task": "classification", "version": version, "description": desc,
                        "mlflow_registered_version": reg_version, "file": rel(path),
                        "metrics": metrics, "proba": proba, "pred": pred})
    return results


def save_figures(test: pd.DataFrame, reg: list[dict], clf: list[dict]) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    best = max(reg, key=lambda r: r["metrics"]["r2"])
    week = test["date_time"].between("2018-03-05", "2018-03-11 23:00")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(test.loc[week, "date_time"], test.loc[week, "traffic_volume"], color="#0b0b0b", lw=1.6, label="Actual")
    ax.plot(test.loc[week, "date_time"], best["pred"][week.to_numpy()], color="#2a78d6", lw=1.6, ls="--",
            label=f"Predicted ({best['version']})")
    ax.set(title="Regression: actual vs predicted hourly volume, one test week (Mar 2018)",
           ylabel="Vehicles per hour")
    ax.legend(frameon=False)
    path = FIGURES_DIR / "p3_01_regression_actual_vs_predicted.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    logger.info("Saved figure %s", rel(path))

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for r, color in zip(clf, ["#9a9893", "#eb6834", "#2a78d6"]):
        fpr, tpr, _ = roc_curve(test["high_risk"], r["proba"])
        ax.plot(fpr, tpr, color=color, lw=1.8, label=f"{r['version']} (AUC {r['metrics']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#cfcdc7", lw=1, ls=":")
    ax.set(title="Proxy-risk classifiers: ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    path = FIGURES_DIR / "p3_02_classification_roc.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    logger.info("Saved figure %s", rel(path))

    best_c = max(clf, key=lambda r: r["metrics"]["f1"])
    cm = confusion_matrix(test["high_risk"], best_c["pred"])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "#0b0b0b")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Low risk", "High risk"],
           yticklabels=["Low risk", "High risk"], xlabel="Predicted", ylabel="Actual",
           title=f"Confusion matrix ({best_c['version']})")
    ax.grid(False)
    path = FIGURES_DIR / "p3_03_classification_confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    logger.info("Saved figure %s", rel(path))


def write_outputs(test: pd.DataFrame, reg: list[dict], clf: list[dict], quartiles: list[float]) -> None:
    best_reg = max(reg, key=lambda r: r["metrics"]["r2"])
    best_clf = max(clf, key=lambda r: r["metrics"]["f1"])
    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    registry = {
        "generated_at": trained_at,
        "feature_set": MODEL_FEATURES,
        "split": {"train": "2012-10-02 to 2017-09-30", "test": "2017-10-01 to 2018-09-30"},
        "production": {"regression": best_reg["version"], "classification": best_clf["version"]},
        "congestion_quartiles": quartiles,
        "versions": [{k: v for k, v in r.items() if k not in ("pred", "proba")} for r in reg + clf],
    }
    save_json(registry, MODELS_DIR / "model_registry.json")

    preds = test[["date_time", "traffic_volume", "high_risk", "weather_main", "hour", "is_weekend",
                  "is_holiday", "is_low_visibility", "is_severe_weather", "month"]].copy()
    preds["pred_volume"] = best_reg["pred"]
    preds["pred_risk_proba"] = best_clf["proba"]
    preds["pred_risk"] = best_clf["pred"]
    path = REPORTS_DIR / "test_predictions.csv"
    preds.to_csv(path, index=False)
    logger.info("Saved test predictions for monitoring and fairness analysis: %s (%d rows)", rel(path), len(preds))

    rows = []
    for r in reg + clf:
        m = r["metrics"]
        rows.append({"task": r["task"], "version": r["version"],
                     **{k: round(v, 4) for k, v in m.items()}})
    table = pd.DataFrame(rows)
    path = REPORTS_DIR / "supervised_metrics.csv"
    table.to_csv(path, index=False)
    logger.info("Saved model comparison table %s", rel(path))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--debug", action="store_true")
    args = p.parse_args(argv)
    setup_logging(args.debug)
    logger.info("Task 1: supervised models started")
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        df = load_features()
        train, test = time_split(df)
        reg = train_regressors(train, test)
        clf = train_classifiers(train, test)
        save_figures(test.reset_index(drop=True), reg, clf)
        quartiles = [float(q) for q in df["traffic_volume"].quantile([0.25, 0.5, 0.75])]
        write_outputs(test.reset_index(drop=True), reg, clf, quartiles)
    except Part3Error as exc:
        logger.error("Supervised training stopped: %s", exc, exc_info=True)
        return 1
    except (OSError, ValueError, KeyError, ImportError) as exc:
        logger.error("Supervised training failed: %s", exc, exc_info=True)
        return 1
    logger.info("Task 1 finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
