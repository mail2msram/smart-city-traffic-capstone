# Brief compliance checklist

Every requirement in `Capstone_Project_instructions.docx`, with where it is met. Status: ✅ met.

## Part 1 – Data Analytics

| Requirement | Status | Evidence |
|---|---|---|
| 1.1 Load CSV into SQLite and verify | ✅ | `sql/load_to_sqlite.py` (48,204 rows checked); queries 1.1a–e |
| 1.2 Yearly totals 2012–2017, changes, two or more observations | ✅ | queries 1.2a–c; insights report §2 |
| 1.3 New Year / Labor Day temperature 2015–17 | ✅ | queries 1.3a–c; insights report §2 |
| 2.1 Mean, median, std dev, variance, range and interpretation | ✅ | `statistics/statistics_results.md`; SQL 2.1 |
| 2.2 Temperature–volume correlation, direction, strength, causation | ✅ | `statistics_results.md` §2.2; insights report |
| 3.1–3.2 Probabilities, conditionals, independence test, odds ratio, conclusion | ✅ | `statistics_results.md`; SQL 3.1–3.3 |
| 4.1 Power Query: rows/cols, nulls, types, Hour, Celsius, Traffic Category | ✅ | `powerbi/traffic_dashboard.pbix`; M script in `powerbi/powerbi_build_guide.md`; profiling evidence `powerbi/powerquery_column_quality.png` |
| 4.2 A–D visuals and 4.3 KPI cards and slicers | ✅ | `powerbi/traffic_dashboard.pbix` and `traffic_dashboard.pdf` |
| Deliverable: SQL file/db, stats, dashboard, 1–2 page report | ✅ | `insights_report.pdf` (2 pages); `powerbi/traffic_dashboard.pbix` |

## Part 2 – Python pipeline

| Requirement | Status | Evidence |
|---|---|---|
| `pipeline.py`: load with try/except (no bare except), validate schema first | ✅ | `load_raw`, `validate_schema` |
| Clean: categoricals, datetimes, duplicates, impossible values, monthly median imputation with loops | ✅ | `clean()` steps; `impute_by_month` loops over months |
| Logging: `getLogger(__name__)`, INFO on load with shape, WARNING with count and reason, ERROR with `exc_info`, one message per step | ✅ | `pipeline.log` |
| Feature engineering: hour, day of week, weekend, cyclical, weather encodings, two or more scaled, documented quartile target, shapes logged, DEBUG thresholds | ✅ | `feature_engineering.py`; `pipeline_debug_sample.log` |
| Three or more Matplotlib figures with interpretation, INFO per saved figure | ✅ | 6 figures; `report.md` §2 |
| CLI with three or more commands, logs command and arguments, clean ERROR on bad input | ✅ | `cli_app/traffic_cli.py` (5 commands) |
| Handlers only in the entry point, console and file, timestamp/level/module/message | ✅ | `setup_logging()` in `pipeline.py` only |
| No `print()` for status | ✅ | only CLI answers use `print()` |
| Git repo, incremental commits, README with logging docs | ✅ | commit history; `part2_python/README.md` |
| Deliverables: scripts, app, figures, `pipeline.log`, report, README | ✅ | folder `part2_python/` (the brief's suggested name; the README marks it as `capstone_part2`) |

## Part 3 – Machine learning and AI

| Requirement | Status | Evidence |
|---|---|---|
| Proxy accident-risk label exactly as specified | ✅ | `src/common.py::add_proxy_risk_label` |
| Task 1: shared features (time, weather, holiday, cyclical); classifier and regressor, two or more algorithms each; MAE/R² and Acc/P/R/F1/AUC | ✅ | `src/train_supervised.py`; `reports/supervised_metrics.csv` |
| Task 2: K-means with interpretation; association rules with highest lift in plain language | ✅ | `src/unsupervised.py`; `reports/kmeans_clusters.csv`, `association_rules_*.csv` |
| Task 3: LSTM plus SHAP (on a comparable tree model, choice explained) | ✅ | `src/deep_learning.py`; `figures/p3_06`, `p3_07`; final report |
| Task 4: advanced technique (MLflow): why, how, value, limitations | ✅ | `src/tracking.py`; Part 3 README; final report |
| Task 5: recommender with day type, weather, travel windows, plain language | ✅ | `recommendation_system/recommender.py`; `reports/recommendations.md` |
| 6.1 Model versions and 6.2 MLflow params/metrics/versions/experiments | ✅ | `models/model_registry.json`; `mlflow/mlflow.db` |
| 6.3 FastAPI serving a model | ✅ | `deployment/app.py`; `test_api.py` (5 tests) |
| 6.4 Error drift and feature drift; 6.5 PASS/ALERT | ✅ | `monitoring/monitor.py`; `status_dashboard.html` |
| Task 7: bias and fairness (coverage, proxy risks, uneven errors), governance, sustainability | ✅ | `responsible_ai_report.pdf`; `reports/fairness_metrics.csv` |
| Logging rules in every script | ✅ | `part3.log`; Part 3 README §Logging |
| Deliverables: models, notebooks, scripts, MLflow logs, deployment, recommender, final report, bias report, README stating proxy | ✅ | `part3_machine_learning/`; `final_capstone_report.pdf` |

## Final submission

| Requirement | Status | Evidence |
|---|---|---|
| One repository with all three parts in the suggested structure | ✅ | repository root |
| `final_capstone_report.pdf` | ✅ | root |
