# Part 2 – Reproducible Traffic Analytics Pipeline (Python)

This folder is the Part 2 deliverable (`capstone_part2`). It takes the raw Metro Interstate Traffic Volume CSV through a logged pipeline (load → validate → clean → feature engineering → figures) and adds a command-line app for querying the processed data.

## Project structure

```
part2_python/
├── pipeline.py               # entry point: load, validate, clean; runs features + figures
├── feature_engineering.py    # ML-ready features and congestion target (library module)
├── visualizations.py         # 6 Matplotlib figures (library module)
├── cli_app/
│   ├── traffic_cli.py        # mini analytics app (5 commands)
│   └── cli_app.log           # sample CLI log
├── figures/                  # generated PNGs (01_… to 06_…)
├── tests/test_pipeline.py    # pytest checks for cleaning, features and CLI input
├── pipeline.log              # sample log from a normal (INFO) run
├── pipeline_debug_sample.log # sample log from a --debug run
├── report.md / report.docx   # 1–2 page methodology and findings report
└── README.md
```

Inputs and outputs outside this folder:
- `../data/Metro_Interstate_Traffic_Volume.csv`: the raw input, never modified.
- `../data/processed/traffic_clean.csv`: cleaned data, one row per hour (regenerated, not committed).
- `../data/processed/traffic_features.csv`: the ML-ready table used by the CLI and by Part 3 (regenerated, not committed).

## How to run

Requires Python 3.10 or later.

```bash
# from the repository root
pip install -r requirements.txt

cd part2_python
python pipeline.py                 # full run (about 5 seconds)
python pipeline.py --debug         # also logs DEBUG intermediate values
python pipeline.py --skip-figures  # clean + features only
python -m pytest tests -q          # 5 tests
```

**Google Colab:** upload the repository (or `git clone` it), then run `!pip install -r requirements.txt` and `%cd part2_python`, followed by `!python pipeline.py`.

### CLI app

Run the pipeline first, then (from `part2_python/`):

| Command | Example | What it answers |
|---|---|---|
| `lookup` | `python cli_app/traffic_cli.py lookup --datetime "2017-05-01 08:00"` | Traffic, congestion level and weather for one hour, against the typical value for that hour |
| `day` | `python cli_app/traffic_cli.py day --date 2016-07-04` | Daily total, busiest hour, congested hours, temperature range and weather mix |
| `peaks` | `python cli_app/traffic_cli.py peaks --day-type weekday --top 5` | The highest-traffic hours and how often each is congested |
| `compare` | `python cli_app/traffic_cli.py compare` | Weekday against weekend/holiday traffic |
| `recommend` | `python cli_app/traffic_cli.py recommend --day-type weekday --weather Snow --from-hour 6 --to-hour 20` | A plain-language suggestion of a lower-traffic travel window |

Invalid input, such as `--datetime "2017-13-45"` or an unknown weather type, prints one `ERROR:` line and exits with code 2, with no traceback.

## Logging configuration

| Item | Setting |
|---|---|
| Loggers | Every module uses `logger = logging.getLogger(__name__)`. No module logs to the root logger directly. |
| Handlers | Configured **only in entry points**: `setup_logging()` in `pipeline.py` and in `cli_app/traffic_cli.py`. Library modules (`feature_engineering.py`, `visualizations.py`) add no handlers. |
| Pipeline output | Console (stdout) **and** `part2_python/pipeline.log`, which is overwritten on each run. |
| CLI output | `cli_app/cli_app.log` (appended, INFO and above). Only ERROR messages also go to the console, so the user's answers stay readable. |
| Format | `timestamp \| LEVEL \| module \| message`, e.g. `2026-10-28 13:45:21 \| WARNING \| pipeline \| Dropped 17 exact duplicate row(s)` |
| Level | INFO by default; `--debug` switches to DEBUG. matplotlib and PIL are held at WARNING. |

**What each level means in this project:**
- **DEBUG:** intermediate values that are not part of the output, such as quartile thresholds (Q1 = 1,248.5, Q2 = 3,427, Q3 = 4,952), scaling parameters, one-hot column names and category counts. These appear only with `--debug` (compare `pipeline.log` with `pipeline_debug_sample.log`).
- **INFO:** normal milestones. Examples: the raw file loaded (with rows × columns), the schema validated, each check that found nothing to fix, dataset shape before and after feature engineering, each saved CSV or figure (with its path), each CLI command and its arguments.
- **WARNING:** recoverable changes to the data, always with the row count and the reason. This covers rows dropped (duplicates), values modified (case standardisation, holiday labels), values flagged and imputed (0 K, 9,831 mm rain), zero-volume hours kept, data gaps, and a CLI falling back to all-weather data.
- **ERROR:** the pipeline or a command cannot continue. Examples are a missing or unparseable file, a failed schema check, or malformed CLI input. The pipeline logs with `exc_info=True` and exits with code 1. The CLI logs a clear message and exits with code 2.

No `print()` is used for status or progress. `print()` appears only in `traffic_cli.py`, to show the answer to the user's command.

## Cleaning decisions (summary)

| Step | Rows affected | Decision |
|---|---|---|
| Schema validation | 0 | All 9 expected columns are required, and numeric columns are coerced if they arrive as text |
| Standardise categoricals | 1,730 | `weather_description` lower-cased (`Sky is Clear` → `sky is clear`, `SQUALLS` → `squalls`); `weather_main` title-cased; whitespace stripped |
| Parse `date_time` | 0 | Strict `%Y-%m-%d %H:%M:%S` format; rows that fail to parse are dropped |
| Exact duplicates | 17 dropped | Identical rows |
| Repeated timestamps | 7,612 dropped | The source repeats an hour once per weather description with the same volume. We keep one row per hour, choosing the **most severe** weather, so traffic is not double-counted |
| Impossible values | 10 temp + 1 rain | Temperatures outside −40 to 45 °C (0 K sensor faults) and rain above 305 mm/h are set to NaN |
| Monthly median imputation | 11 | Loops over months and imputes each missing value with **its own month's** median (January 265.5 K, February 265.9 K, July 0 mm rain), not a global average |
| Holiday labels | 1,150 modified | The source labels only the 00:00 row, so the label is extended to every hour of that date |
| Zero-volume hours | 2 kept | Flagged with `is_zero_volume` for later review |
| Gaps | 12 gaps > 24 h | Logged and left as-is, including the 308-day gap from Aug 2014 to Jun 2015; no interpolation |

The result is 40,575 hourly rows × 10 columns after cleaning, and 47 columns after feature engineering.
