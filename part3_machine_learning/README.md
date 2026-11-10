# Part 3 – Machine Learning and AI: Intelligent Mobility Solution

This folder is the Part 3 deliverable (`capstone_part3`). It turns the cleaned, feature-engineered data from Part 2 (`data/processed/traffic_features.csv`) into predictive models, unsupervised insights, a deep-learning forecaster with explainability, MLflow tracking, a recommendation system, a deployment mock-up, monitoring, and a responsible-AI review.

> **Accident data: a documented proxy was used.** No real accident dataset was sourced. The classification task uses the proxy label specified in the brief: `high_risk = 1` when congestion is High or Severe (traffic-volume quartiles) **and** the weather is severe (Thunderstorm, Snow or Squall) or low-visibility (Fog, Mist, Haze or Smoke). The label is built in `src/common.py::add_proxy_risk_label`. It demonstrates the classification workflow only and **is not a prediction of real accidents**. See `responsible_ai_report.pdf`, Section 2.

## Project structure

```
part3_machine_learning/
├── run_all.py                       # entry point: runs every step below in order
├── src/
│   ├── common.py                    # paths, logging setup, data loading, proxy label, shared feature set
│   ├── tracking.py                  # MLflow helpers (SQLite store + model registry)
│   ├── train_supervised.py          # Task 1 + 6.1/6.2: regression and classification, 3 versions each
│   ├── unsupervised.py              # Task 2: K-means and Apriori association rules
│   ├── deep_learning.py             # Task 3: LSTM next-hour forecaster + SHAP
│   └── fairness.py                  # Task 7: error by weather, time band, day type and season
├── notebooks/part3_walkthrough.ipynb  # executed notebook that loads and discusses every result
├── models/                          # saved models (.joblib, .keras) + model_registry.json (6.1)
├── mlflow/                          # MLflow tracking store: mlflow.db + artifacts/ (6.2)
├── recommendation_system/recommender.py   # Task 5 CLI + library
├── deployment/
│   ├── app.py                       # Task 6.3 FastAPI mock-up
│   ├── test_api.py                  # endpoint tests (pytest) + sample_responses.md generator
│   └── sample_responses.md
├── monitoring/
│   ├── monitor.py                   # Task 6.4/6.5 drift checks and PASS/WATCH/ALERT status
│   ├── monitoring_report.json
│   └── status_dashboard.html        # open in a browser
├── figures/                         # p3_01 ... p3_09 PNGs
├── reports/                         # metrics tables, cluster profiles, rules, recommendations, predictions
├── responsible_ai_report.md / .pdf  # Task 7 bias, fairness, governance and sustainability report
├── part3.log                        # sample log from a full run_all.py --fresh run
└── README.md
```

## How to run

Requires Python 3.10 or later. Run everything from the repository root.

```bash
pip install -r requirements.txt
python part2_python/pipeline.py                 # Part 2 output is Part 3's input
python part3_machine_learning/run_all.py --fresh # every Part 3 step (about 1.5 minutes on CPU)

# or step by step
python part3_machine_learning/src/train_supervised.py
python part3_machine_learning/src/unsupervised.py
python part3_machine_learning/src/deep_learning.py          # --epochs 40 by default, early stopping
python part3_machine_learning/recommendation_system/recommender.py --scenarios
python part3_machine_learning/monitoring/monitor.py
python part3_machine_learning/src/fairness.py

# recommendation system (Task 5)
python part3_machine_learning/recommendation_system/recommender.py --day-type weekday --from-hour 6 --to-hour 10
python part3_machine_learning/recommendation_system/recommender.py --date 2018-12-14 --weather Snow --temp-c -8

# deployment mock-up (Task 6.3)
python -m pytest part3_machine_learning/deployment/test_api.py -q
uvicorn part3_machine_learning.deployment.app:app --port 8000   # then open http://127.0.0.1:8000/docs

# experiment tracking UI (Task 6.2)
mlflow ui --backend-store-uri sqlite:///part3_machine_learning/mlflow/mlflow.db
```

The deep-learning step uses Keras 3 on the JAX backend (`KERAS_BACKEND=jax`, set by the script). TensorFlow or PyTorch backends also work if you have one installed: set `KERAS_BACKEND` before running.

## Results at a glance

All metrics are on the chronological test year (1 Oct 2017 to 30 Sep 2018, 8,733 hours). Models were trained on data up to 30 Sep 2017.

| Task | Model | Key result |
|---|---|---|
| 1 Regression | Linear regression (v1) / gradient-boosted trees (v2) / tuned trees (v3, production) | MAE 603 / 236 / **235**; R² 0.847 / 0.962 / **0.962** |
| 1 Classification (proxy) | Logistic regression (v1) / trees (v2, production) / tuned trees (v3) | F1 0.889 / **0.934** / 0.934; ROC AUC 0.997 / 0.998 / 0.998 (inflated by label circularity, see the report) |
| 2 K-means | k = 8 on hour (cyclical), weather severity, volume and weekend | Separates AM and PM weekday peaks, the weekend afternoon, bad-weather daytime, evenings and nights |
| 2 Association rules | Apriori, 125 rules predicting a congestion level | Top rule: Weekday + AM peak + cool weather → Severe congestion (confidence 92%, lift 3.7) |
| 3 LSTM | 24-hour window → next hour | MAE **195**, R² 0.976, against 589 for persistence; a tree twin on the same problem reaches MAE 150 |
| 3 SHAP | TreeExplainer | Hour of day dominates. For next-hour forecasts, the last hour's volume is the main driver |
| 6 Monitoring | 12 monthly batches + 1 simulated incident | 4 PASS, 8 WATCH (seasonal weather drift, error stable), 1 ALERT (simulated sensor fault and lane closure) |

## Task 4: advanced technique, MLflow experiment tracking

- **Why MLflow:** it links directly to the MLOps tasks. One tool records parameters, metrics, model artifacts and versions, so every number in the reports can be traced back to the exact run that produced it.
- **How it is implemented:** `src/tracking.py` points MLflow at a local SQLite store (`mlflow/mlflow.db`, which also holds the model registry) with artifacts in `mlflow/artifacts/`. Every training script opens a run in a named experiment (`traffic-volume-regression`, `proxy-risk-classification`, `unsupervised`, `deep-learning-lstm`) and logs its parameters and metrics. The LSTM logs loss and validation loss per epoch. Each supervised model is registered as a new version of `traffic_volume_regressor` or `proxy_risk_classifier`.
- **Value added:** reproducibility (each model is tied to its parameters and data split); side-by-side comparison of versions in the MLflow UI; and a registry that the deployment step can promote from. `models/model_registry.json` mirrors the production choice, so the API does not need an MLflow server.
- **Limitations:** this is a single-user, file-based store with no authentication. It does not version the *data* itself (that would need DVC or a hash of the input file). Running the scripts again adds runs instead of replacing them, so use `run_all.py --fresh` for a clean store. MLflow 3 also requires trusted types to be declared when it serialises sklearn tree models.

## Logging

The same rules as Part 2 apply. Every module calls `logging.getLogger(__name__)`. Handlers are configured only by entry points, through `common.setup_logging()` inside `if __name__ == "__main__":`. Each entry point writes to the console and appends to `part3_machine_learning/part3.log`, using the format `timestamp | LEVEL | module | message`.

- **DEBUG** (only with `--debug`): quartile thresholds, silhouette scores for each k, LSTM loss for each epoch, scaling parameters.
- **INFO:** data loaded (rows × columns), each model's metrics, each saved model, figure and report (with its path), MLflow runs and registered versions, and the PASS/WATCH status of monitoring batches.
- **WARNING:** rows skipped (LSTM windows across gaps), a monitoring ALERT, uneven error across segments, the recommender falling back to all-weather history, and simulated incident data being created.
- **ERROR:** a step that cannot continue (missing Part 2 output, MLflow failure, invalid recommender input). These are logged with `exc_info=True` where a traceback helps, and the script exits with a non-zero code.

`print()` is used only for the answer that the recommender CLI shows its user.
