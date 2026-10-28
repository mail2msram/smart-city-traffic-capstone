# Part 2 Report – Reproducible Traffic Analytics Pipeline

**Smart City Mobility Analytics Team** · Sreeramkumar Mandem

## 1. Methodology

**Pipeline design.** `pipeline.py` is the single entry point. It runs five stages: load → validate schema → clean → engineer features → save figures. Each stage is a small, testable function. Loading catches `FileNotFoundError`, `EmptyDataError`, `ParserError` and `UnicodeDecodeError` explicitly and never uses a bare `except`. Each of these is converted to a `PipelineError`, logged at ERROR with `exc_info=True`, and the pipeline exits cleanly with code 1. The schema is validated before any processing: all nine expected columns must be present, and numeric columns are checked.

**Cleaning.** This stage builds on the data-quality issues found in Part 1:
- 17 exact duplicates are dropped.
- 7,612 repeated timestamps are collapsed to one row per hour, keeping the most severe weather report. This removes the double-counting that inflated the Part 1 annual totals.
- 10 temperature readings at 0 K and one rainfall reading of 9,831 mm are treated as impossible and imputed with the **median of the same calendar month**. An explicit loop over months does this, as the brief requires.
- 1,730 inconsistent weather descriptions are standardised (`Sky is Clear` / `sky is clear`, `SQUALLS`).
- Holiday labels are extended from the 00:00 row to the whole day (1,150 rows).
- Gaps are logged but not interpolated.

Every step writes its own log line, and changes are logged at WARNING with the row count and the reason. The output is 40,575 hourly rows.

**Feature engineering.** The input of 40,575 × 10 becomes an output of 40,575 × 47, built with NumPy and pandas:
- **Time:** hour, day of week, month, year, weekend, holiday and weekday-peak flags, and sin/cos encodings of hour, day of week and month.
- **Weather:** one-hot `weather_main` (11 columns), an ordinal severity score, and flags for severe weather, low visibility, precipitation and freezing.
- **Scaled:** temperature as a z-score, cloud cover with min-max scaling, and rain with log1p then min-max scaling.
- **Target:** `congestion_category` from traffic-volume quartiles (Q1 = 1,248.5, median = 3,427, Q3 = 4,952; Low / Medium / High / Severe, about 10,140 hours each). The thresholds are logged at DEBUG. `is_congested` keeps the Part 1 business rule of more than 5,500 vehicles. These columns are the shared feature set for Part 3.

**Application and reproducibility.** `cli_app/traffic_cli.py` provides five commands: `lookup`, `day`, `peaks`, `compare` and `recommend`. Each invocation is logged at INFO with its arguments. Malformed input produces a one-line ERROR and no traceback. Five pytest tests cover the schema failure, the missing file, each cleaning fix, the features and the CLI date validation. The work is version-controlled in Git, with one commit per task.

## 2. Findings from the visualisations

1. **Hourly profile, weekday vs weekend (`01`).** Weekdays have two commuter peaks: 07:00 averages about 6,180 vehicles and 16:00 about 6,330, both above the 5,500 threshold. Weekends rise to a flat midday plateau of about 4,400 and never reach congestion on average. The two curves converge after 19:00.
2. **Congestion heatmap, hour × day (`02`).** Congestion is almost entirely a weekday 06:00–08:00 and 15:00–17:00 phenomenon. Tuesday to Thursday at 16:00 are congested in 94–96% of hours. Friday's evening peak starts earlier (14:00) and fades faster (17:00 at 63%). Weekends are under 5% at every hour.
3. **Weekday-peak volume by weather (`03`).** Holding the time of day fixed, most weather types give peak volumes between 5,750 and 6,050. **Snow is the clear exception, at 5,206, about 10% lower.** This confirms the Part 1 result that the apparent clear-vs-cloudy effect is mostly a time-of-day effect.
4. **Temperature vs traffic (`04`).** The relationship is weak (r = 0.14). Every temperature band spans 0–7,000 vehicles because the hour of the day dominates. The mean rises at 25 °C and above, which reflects summer daytime hours, and falls sharply below −25 °C, where there are few observations.
5. **Volume distribution (`05`).** The distribution is bimodal, with a night cluster at about 300–900 vehicles and a daytime cluster at about 4,500–6,000. This is why quartile categories suit the model target better than a single mean-based cut.
6. **Monthly congestion rate (`06`).** The share of congested hours varies between about 6% and 24% by month, with lows in winter holiday months and mid-summer (July 2016 is the lowest at about 6%). The 2014–15 sensor gap is shown as a blank rather than interpolated.

## 3. Implications and next steps

- The cleaned hourly table removes double-counting and impossible values. Part 3 models can therefore use it directly, with time-aware train/test splits that respect the data gaps.
- Hour, weekday, holiday and snow are the most informative signals. Temperature and generic cloud or rain add little, which sets the expectation for Part 3 feature importance.
- The `recommend` command is an early version of the Part 3 recommendation engine. That engine will replace the historical averages with model predictions.

*Limitations:* the data covers a single westbound sensor, so it says nothing about other routes or directions. Choosing the "most severe" weather when collapsing repeated hours is a judgement call. Zero-volume hours are kept but flagged.
