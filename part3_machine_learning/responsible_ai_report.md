---
title: "Bias, Fairness, Governance and Sustainability Report"
subtitle: "Smart City Traffic Intelligence Capstone, Part 3, Task 7"
---

**Scope.** This report covers the Part 3 models: the traffic-volume regressor, the proxy accident-risk classifier, the LSTM forecaster, the recommendation system and the monitoring set-up. The evidence comes from `src/fairness.py`, which writes `reports/fairness_metrics.csv` and `figures/p3_09_error_by_segment.png`, and from the test year of October 2017 to September 2018.

**Accident data.** No real accident dataset was sourced. Every "risk" output in this project comes from the documented proxy label described in Section 2.

# 1. Sampling and coverage limitations

| Limitation | Evidence | Consequence |
|---|---|---|
| **One sensor, one direction** | All records come from a single westbound I-94 station between Minneapolis and St Paul. | Nothing can be said about eastbound traffic, other corridors, arterial roads, cyclists or public transport. Recommendations apply only to this stretch of road. |
| **Large gaps** | A 308-day gap runs from August 2014 to June 2015, and Part 2 logged 12 gaps longer than 24 hours. Coverage is only 41 to 51% of hours in 2014 and 2015. | Some seasons and years are under-represented, and 11,680 hours could not be used as LSTM targets. Year-on-year comparisons need care. |
| **Duplicated and faulty records** | 7,629 rows repeated a timestamp, 10 rows had temperatures of 0 K and one row had 9,831 mm of rain. | Part 2 kept one row per hour (the most severe weather report) and imputed the bad readings with monthly medians. Both choices can bias weather statistics slightly toward severe weather. |
| **Coarse weather** | Weather comes from one nearby station and is described by 11 categories. Squall has 4 records and Smoke has 15. | Rare conditions are effectively unmodelled. Local conditions such as black ice or a crash scene are invisible. |
| **Holiday labels** | The source labels only the 00:00 row of each holiday. Part 2 extended the label to the whole day. | There are only 263 holiday hours in the test year, so holiday estimates rest on a handful of days. |
| **Time period** | The data runs from 2012 to 2018, before COVID-19 and before the rise of hybrid working. | Commuting peaks have probably changed since. The models need retraining on current data before any real use. |

# 2. The proxy label and its risks

As the brief specifies, `high_risk` = 1 when congestion is High or Severe (above the median volume of 3,427 vehicles per hour) **and** the weather is severe (Thunderstorm, Snow or Squall) or low-visibility (Fog, Mist, Haze or Smoke). 7.7% of hours are labelled high risk.

**Risk 1: it is not about accidents.** The label never saw a crash record. A model that predicts it well (ROC AUC 0.998) has learned to recognise "busy hours in bad weather". It has not learned accident likelihood. If anyone reads `high_risk_probability` as a crash probability, the result could be mis-targeted enforcement or false reassurance on clear days, when many real crashes happen. The API therefore returns a disclaimer with every risk prediction.

**Risk 2: the label leaks from the inputs.** Weather is both a model feature and half of the label definition. Time of day largely determines the other half. The near-perfect metrics are a sign of this circularity, not of real predictive skill. They should not be quoted as model quality.

**Risk 3: thresholds are arbitrary.** The quartile cut-offs and the choice of which weather counts as "risky" are design decisions. Mist, for example, is common and mild, yet it counts as risky. Moving any threshold changes who and when is flagged.

**Risk 4: it can only be validated against real crash data.** Before any operational use, the proxy must be compared with real crash records, such as Minnesota DPS crash data for this segment.

# 3. How errors are distributed

The overall test MAE of the production regressor (`v3_hist_gradient_boosting_tuned`) is **235 vehicles per hour**. Errors are not evenly spread across conditions:

| Segment | Hours | MAE | Ratio to overall | Bias (predicted minus actual) | Classifier false-positive rate |
|---|---|---|---|---|---|
| Snow | 804 | 460 | **2.0x** | **+148** (over-predicts) | **17.8%** |
| Holiday | 263 | 458 | **1.9x** | +105 | 8.3% |
| PM peak (15:00 to 18:00) | 1,457 | 329 | 1.4x | −55 | 2.2% |
| AM peak (06:00 to 09:00) | 1,455 | 307 | 1.3x | +17 | 1.4% |
| Winter | 2,154 | 296 | 1.3x | −15 | 2.8% |
| Weekend | 2,508 | 287 | 1.2x | −48 | 1.9% |
| Weekday | 5,962 | 204 | 0.9x | −12 | 0.7% |
| Clear | 3,067 | 214 | 0.9x | −15 | 0.0% |
| Night (22:00 to 05:00) | 2,901 | 145 | 0.6x | −18 | 0.2% |

**What this means:**

- **Snow hours are the worst-served condition.** The model over-predicts traffic by about 150 vehicles per hour. This is because snow suppresses travel in ways the coarse weather inputs only partly capture. The classifier also flags 18% of non-risky snow hours as risky. A system built on this model would give its least reliable advice in exactly the conditions where travellers most need good advice.
- **Holidays have twice the error** because there are few examples, and each holiday behaves differently. The recommender should fall back to "plan for weekend-like traffic, with low confidence" on holidays.
- **Peak hours carry the largest absolute errors,** and the PM peak is under-predicted. Errors of around 300 vehicles near the 5,500 congestion threshold can flip a "congested" call either way. Peak-hour error should be tracked as its own KPI.
- **Who is affected?** The data has no information about people, so no demographic fairness metrics can be computed. Indirect effects are still possible, though. Shift workers and others who must travel at peak or overnight hours, and people who travel in winter conditions, receive less accurate forecasts. Guidance that says "travel off-peak" is also only useful to people with flexible hours.

**Mitigations put in place:** a chronological split, so there is no leakage from future hours; segment-level metrics in every training run; a minimum of 100 matching hours before the recommender uses weather-specific history (otherwise it says it is using all weather); a proxy disclaimer in the API; and monthly drift monitoring.

**Recommended next steps:** add snow depth and road-surface data, weight snow and holiday hours more heavily during training, report prediction intervals rather than single numbers, and set segment-level acceptance criteria. For example, snow MAE should be no more than 1.5 times the overall MAE.

# 4. Governance: oversight before the model is trusted

1. **Named ownership.** A model owner (analytics) and a business owner (traffic operations) sign off each version. MLflow registry versions and `models/model_registry.json` record what was approved and when.
2. **Validation gate.** Before any version is promoted, it must be back-tested on the latest 12 months, pass the segment criteria above, and be compared against the current production version and a simple baseline.
3. **Human in the loop.** Model outputs are *advisory*. Signal timing, enforcement or public warnings stay with traffic-operations staff, who can override them. Risk outputs stay internal until the proxy has been validated against real crash data.
4. **Monitoring and incident response.** `monitoring/monitor.py` runs monthly, or daily in production. An ALERT pages the model owner and freezes automated use until the cause is understood. A WATCH is reviewed at the next monthly meeting.
5. **Transparency.** The documented feature list, SHAP explanations (`figures/p3_06`, `p3_07`) and this report are published with the model. Public-facing messages say that advice is based on historical patterns for one corridor.
6. **Data protection.** The current data holds no personal information. If the system is extended with probe-vehicle or phone-location data, a privacy impact assessment and aggregation rules will be required first.
7. **Retirement criteria.** Retrain or retire the model if two consecutive monthly batches ALERT, if the road layout changes, or if the data is more than 12 months old.

# 5. Sustainability and resource trade-offs

| Model | Training time (laptop CPU) | Test MAE | Comment |
|---|---|---|---|
| Linear regression (v1) | under 0.1 s | 603 | Cheapest option, but too inaccurate |
| Gradient-boosted trees (v2) | about 0.5 s | 236 | **Best accuracy for the energy used** |
| Tuned gradient-boosted trees (v3) | about 3 s | 235 | Six times the training cost for 0.4 vehicles less error |
| LSTM, next-hour forecast | about 11 s (13 epochs) | 195 | Needs the last 24 hours of data |
| Tree "twin", next-hour forecast | about 1 s | **150** | Beats the LSTM on the same task |

- **Right-size the model.** For this tabular, single-sensor problem, gradient-boosted trees match or beat the LSTM at a fraction of the compute cost, and they are easier to explain. The LSTM is kept to meet the brief and to support comparison, but a tree model is the recommended production choice.
- **Train efficiently.** Early stopping (on the LSTM), small models (0.4 to 3.5 MB for the trees, 0.2 MB for the LSTM) and CPU-only training keep the energy use of this whole project to a few watt-hours. Retraining monthly rather than continuously keeps it low in production too.
- **Storage.** The MLflow store is kept small (about 12 MB). Old runs should be pruned in a real deployment.
- **Weighing the system's own effect.** The purpose of the system is to smooth demand. If travellers shift away from the peaks, the reduced idling and stop-start driving would outweigh the system's own compute footprint by orders of magnitude. That benefit is only real if the advice is accurate, which brings us back to the snow and holiday errors in Section 3.
