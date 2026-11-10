---
title: "Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility"
subtitle: "Final Capstone Report · NUS AIMLDS · Sreeramkumar Mandem"
---

# Executive summary

We turned about 48,000 hourly records of westbound I-94 traffic near Minneapolis–St Paul (October 2012 to September 2018, with weather and holiday data) into an end-to-end traffic-intelligence solution. Each part builds on the one before. **Part 1** explored the data with SQL, statistics, probability and a Power BI dashboard. **Part 2** rebuilt that work as a reproducible, logged Python pipeline with an analytics CLI. **Part 3** used the Part 2 feature table to build predictive models, unsupervised insights, an LSTM with SHAP explanations, MLflow tracking, a travel-time recommender, a FastAPI deployment mock-up, drift monitoring and a responsible-AI review.

**Key findings for the mobility team:**

1. **Congestion follows the commuter clock.** Over 90% of congested hours (more than 5,500 vehicles) fall in weekday 06:00–09:00 and 15:00–18:00 windows. The PM peak is the worst: Tuesday to Thursday at 16:00 are congested 94–96% of the time.
2. **Weather matters far less than time of day, except for snow.** Most of the apparent clear-vs-cloudy effect disappears once hour of day is held fixed (peak-hour odds ratio 0.96). Snow lowers peak volumes by about 10%.
3. **Traffic is highly predictable from calendar and weather:** test-year R² is 0.96 (MAE 235 vehicles per hour). With the last 24 hours as input, the next-hour forecast reaches R² 0.976 with the LSTM and 0.986 with a tree model.
4. **Off-peak travel is a realistic lever.** Weekday 10:00–11:00 is expected to carry about 4,500 vehicles per hour, against more than 6,000 at the 07:00 and 16:00 peaks.
5. **Models are least reliable when they matter most.** Snow and holiday hours have about twice the average error. A human must stay in the loop, and the proxy risk model must not be used as an accident predictor.

# Part 1: data analytics

**Data and quality.** SQLite verified 48,204 rows × 9 columns with no nulls. It also surfaced the problems that Part 2 had to fix: 7,629 rows repeating a timestamp, 17 exact duplicates, 10 temperature readings of 0 K, a 9,831 mm rain value, holiday labels only on the 00:00 row, and a 308-day gap (August 2014 to June 2015).

**Annual trends.** Raw yearly totals swing from −44% to +108%. Most of that swing reflects coverage, though: only 41–51% of hours are present in 2014–15. Average volume per recorded hour is stable at 3,194–3,377. On that like-for-like basis 2017 was the busiest year (+5.7% on 2016).

**Statistics.** Traffic volume has a mean of 3,260, a median of 3,380, a standard deviation of 1,987 and a range of 0–7,280. The distribution is bimodal: quiet nights and busy days. Temperature and volume are weakly and positively correlated (r = 0.13, R² = 1.8%). Within a fixed hour of day the correlation is weaker still, because daylight and season drive both temperature and traffic, so the association is not causal.

**Probability.** P(Congestion) = 0.147, P(Clear) = 0.278 and P(Congestion ∩ Clear) = 0.037, against 0.041 under independence. The events are therefore not strictly independent (χ² p < 0.001). The odds ratio of congestion under clear vs cloudy skies is 0.74, but it rises to 0.96 within weekday peak hours, so time of day is the confounder. P(High temperature | Congestion) = 0.263, against an unconditional P(High temperature) of 0.244.

**Dashboard.** The Power BI dashboard shows daily trends for 2015–17, the hourly profile for 2017, average traffic by weather (highest: Clouds, 3,618; lowest: Squall, 2,062, from only 4 records), temperature against volume, and KPI cards with slicers. It is built from the Power Query steps in `part1_data_analytics/powerbi/powerbi_build_guide.md`.

# Part 2: reproducible Python pipeline

`pipeline.py` loads the CSV with explicit exception handling and validates the schema before any processing. It then runs separately logged cleaning steps: standardising categories, parsing datetimes, removing duplicates, collapsing repeated timestamps, flagging impossible values, imputing them with monthly medians in a loop over months, and extending holiday labels. The result is 40,575 hourly rows. `feature_engineering.py` expands these to 47 columns: time and cyclical features, weather encodings and flags, scaled variables, and a congestion target based on quartiles (Q1 1,248.5 / median 3,427 / Q3 4,952). Six Matplotlib figures, a five-command CLI and five pytest tests complete the deliverable. The logging follows the brief's rules throughout: `getLogger(__name__)` in every module, handlers only in the entry point, console and file output, DEBUG used only for intermediate values, and no status `print()` calls.

# Part 3: machine learning and AI

**Design choices.** All models use one shared feature set (`src/common.py`): sin/cos encodings of hour, day of week and month; weekend, holiday and peak flags; temperature, cloud cover, rain and snow; weather severity and low-visibility, precipitation and freezing flags; and one-hot `weather_main`. Training uses data up to September 2017 and testing uses October 2017 to September 2018. This chronological split prevents neighbouring hours from leaking between the training and test sets. The same feature function serves training and the API, so there is no training/serving skew.

## Task 1: supervised learning

| Model | MAE | R² | | Classifier (proxy risk) | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|---|---|
| Linear regression | 603 | 0.847 | | Logistic regression | 0.80 | 1.00 | 0.889 | 0.997 |
| Gradient-boosted trees | 236 | 0.962 | | Gradient-boosted trees | 0.89 | 0.98 | **0.934** | 0.998 |
| Tuned trees (production) | **235** | **0.962** | | Tuned trees | 0.89 | 0.98 | 0.934 | 0.998 |

The tree ensembles cut regression error by 61% because they capture the interaction between hour and day type, which a linear model cannot represent. The proxy classifier's near-perfect AUC reflects how the label is built, not real skill: weather is both an input and half of the label definition. The figures are reported for completeness and discussed critically in the responsible-AI report.

## Task 2: unsupervised learning

**K-means** clustering on hour (cyclical), weather severity, volume and a weekend flag, with k = 8 chosen by silhouette among k ≥ 4, finds interpretable traffic regimes. These include the weekday afternoon peak (5,439 vehicles per hour on average, congested 48% of the time), the weekday morning peak (5,192, 35%), bad-weather weekday daytime (4,914, 28%), the weekend afternoon (3,924, 1%), and evening and overnight regimes with no congestion. Notably, bad-weather hours form their own cluster instead of merging with fair-weather peaks, which agrees with the Part 1 snow finding.

**Association rules** (Apriori, minimum support 1%, minimum confidence 50%) on time band, day type, weather group and temperature band produced 125 rules that predict a congestion level. The highest-lift rules are:

- **Weekday + AM peak + cool (0–15 °C) → Severe congestion** (confidence 92%, lift 3.7). In plain terms, a cool weekday morning commute is almost always in the busiest quarter of hours.
- **Weekend + PM peak + warm (above 15 °C) → High congestion** (91%, lift 3.6). Summer weekend afternoons are busy, but they stay below the weekday severe level.
- **Weekday + AM peak + low visibility → Severe** (90%, lift 3.6). Fog and mist do not deter commuters.
- **Weekend + night + freezing → Low** (79%, lift 3.2).

## Task 3: deep learning with explainability

An LSTM (48 units) reads the previous 24 hours of volume, time and weather, together with the target hour's calendar and weather, and predicts the next hour's volume. Windows are only built where 24 consecutive hours exist, so the model never bridges a data gap. On 8,304 test windows it reaches **MAE 195 and R² 0.976**, a large improvement on persistence (MAE 589) and same-hour-yesterday (MAE 568). A gradient-boosted "tree twin" trained on the same problem with lag features does even better (MAE 150). That makes it the recommended production forecaster, since it is also cheaper and easier to explain.

Because an LSTM is hard to explain directly, SHAP TreeExplainer was applied to the tree twin, which the brief allows. The last hour's volume dominates (mean |SHAP| about 1,290 vehicles), followed by hour of day (about 550) and the same hour yesterday (about 130). For the Task 1 calendar-and-weather model, hour of day (cosine and sine terms) and the weekday-peak flag explain most of the predictions. Temperature contributes about 60 vehicles and weather even less, which agrees with the Part 1 and Part 2 findings.

## Task 4: advanced technique (MLflow)

MLflow was chosen because it connects modelling to MLOps. Each script logs to a SQLite-backed store (`part3_machine_learning/mlflow/`) across four experiments, recording parameters, metrics (including per-epoch LSTM losses) and model artifacts. Every supervised model is registered as a new version of `traffic_volume_regressor` or `proxy_risk_classifier`. The value is traceability and side-by-side comparison. The limitations: the store is local and single-user, it does not version the data itself, and repeated runs accumulate unless `run_all.py --fresh` is used.

## Task 5: recommendation system

`recommender.py` blends the production model's forecast for the requested day type, weather and temperature 50/50 with historical hourly averages for the same conditions. It then picks the quietest window of the requested length and lists the hours to avoid (those congested more than half the time). Example output: *"For a journey on a weekday, consider travelling between 10:00 and 11:00, when traffic is expected to be about 4,502 vehicles per hour, roughly 28% lower than at 07:00, the busiest hour in your window. Avoid 06:00, 07:00, 08:00 if you can."* Weather-specific history is used only when at least 100 matching hours exist.

## Task 6: MLOps and deployment simulation

- **6.1 Versioning:** three versions per supervised task, with metrics recorded in `models/model_registry.json` and the MLflow registry. Production is the best version on the test year.
- **6.2 Tracking:** MLflow, as described in Task 4.
- **6.3 Deployment:** a FastAPI mock-up (`deployment/app.py`) serves `/predict/volume`, `/predict/risk` (with a proxy disclaimer), `/recommend`, `/monitoring/status` and `/health`. Pydantic validates input and rejects unknown weather types or malformed dates with a 422 response. Five endpoint tests pass.
- **6.4 Monitoring:** each month of the test year is treated as a production batch. Error drift is the batch MAE against the October–December acceptance MAE (277). Feature drift is the PSI of temperature, hour, weather and volume against the *same calendar month* in training, so normal seasonality is not flagged.
- **6.5 Alerting:** the result is PASS, WATCH or ALERT, shown on `monitoring/status_dashboard.html` and the API. Over the 12 real months, error never drifted (MAE ratio 0.59–1.18): 4 months passed and 8 were WATCH because of unusual weather months, such as the cold spring of 2018. A simulated incident with a +12 °C sensor fault and a peak-hour lane closure correctly raises an **ALERT** (MAE ratio 3.4, temperature PSI 4.9). An early version that used the textbook PSI ALERT line of 0.25 alerted on 8 of 12 normal months. The thresholds were widened to avoid alert fatigue, and that decision is documented.

## Task 7: responsible and sustainable AI

The full analysis is in `part3_machine_learning/responsible_ai_report.pdf`. In summary:

- **Coverage:** the data comes from one sensor and one direction, has large gaps, uses coarse weather data, includes only a few holidays, and predates COVID-19.
- **Proxy label:** it is not about accidents, it is circular with its own inputs, and its thresholds are arbitrary. It must be validated against real crash data before any use.
- **Uneven errors:** snow hours have 2.0× the average MAE and over-predict volume by about 150 vehicles. Holidays have 1.9× the average MAE. The PM peak is under-predicted.
- **Governance:** advisory use only, with a human in the loop, a validation gate with segment-level criteria, named model and business owners, monitoring with incident response, and retirement rules.
- **Sustainability:** gradient-boosted trees give the best accuracy for the compute they use. The LSTM costs about 20 times more training time for a worse result than its tree twin.

# Recommendations for the mobility team

1. **Focus operations on the weekday 06:00–09:00 and 15:00–18:00 windows.** This covers signal timing, ramp metering, incident staffing and roadworks scheduling.
2. **Run off-peak travel campaigns** backed by the recommender's quantified savings (about 25–55% lower volume). Target employers and freight operators who have flexible hours.
3. **Use snow, not generic "bad weather", as the operational weather trigger,** and widen forecast uncertainty on snow days and holidays.
4. **Deploy the gradient-boosted volume model** (or the next-hour tree twin) behind the API in advisory mode, with monthly monitoring. Keep the proxy-risk model internal until it has been validated against real crash data.
5. **Invest in data:** more sensors and directions, road-surface and snow-depth data, and crash records. Track sensor coverage as a KPI, because gaps were the biggest data-quality issue across all three parts.

# Repository map

| Part | Folder | Main deliverables |
|---|---|---|
| 1 | `part1_data_analytics/` | `sql/` (load script, queries, results), `statistics/`, `powerbi/` (dashboard and guide), `insights_report.pdf` |
| 2 | `part2_python/` | `pipeline.py`, `feature_engineering.py`, `visualizations.py`, `cli_app/`, `figures/`, `pipeline.log`, `report.md`, `README.md` |
| 3 | `part3_machine_learning/` | `src/`, `notebooks/`, `models/`, `mlflow/`, `deployment/`, `recommendation_system/`, `monitoring/`, `responsible_ai_report.pdf`, `README.md` |
