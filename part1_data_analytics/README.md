# Part 1 – Data Analytics

| Folder / file | What it holds | Brief task details|
|---|---|---|
| `sql/load_to_sqlite.py` | Loads the raw CSV into `sql/traffic.db` (table `traffic`) and verifies row count | 1.1 |
| `sql/traffic_analysis.sql` | All SQL queries, labelled by task | 1.1–1.3, SQL cross-checks for 2–3 |
| `sql/run_queries.py` → `sql/query_results.md` | Runs every query and saves the results tables | 1.1–1.3 |
| `statistics/stats_probability.py` → `statistics_results.md` | Descriptive stats, correlation, probabilities, odds ratio, independence test, expected Power BI values | 2, 3 |
| `powerbi/powerbi_build_guide.md` | Power Query (M) script, DAX measures, visual layout and expected values | 4 |
| `powerbi/traffic_dashboard.pbix` / `.pdf` | Power BI dashboard (4 visuals, Weather Gap card, 3 KPI cards, 3 slicers) and its PDF export; `powerquery_column_quality.png` is the 4.1 data-quality evidence | 4 |
| `insights_report.md` / `.docx` / `.pdf` | 2-page Data Analytics Insights Report (PDF is the submission copy) | Deliverable 4 |

## How to run

```bash
pip install pandas scipy
cd part1_data_analytics/sql
python load_to_sqlite.py          # builds traffic.db from ../../data/Metro_Interstate_Traffic_Volume.csv
python run_queries.py             # writes query_results.md
cd ../statistics
python stats_probability.py       # writes statistics_results.md
```

`traffic.db` can also be opened in DB Browser for SQLite or DBeaver to run the queries in `traffic_analysis.sql` by hand.

## Analytical decisions

- **Raw data, no cleaning.** Part 1 analyses the data as supplied. Issues found here (duplicate timestamps, 0 K temperatures, a 9,831 mm rain reading, the Aug 2014–Jun 2015 gap) are documented and fixed in the Part 2 pipeline.
- **Annual totals** are reported both raw and de-duplicated (one row per hour), along with hours covered, because coverage varies from 24% to 99.5% of the year.
- **Holiday temperature** uses every hour on the labelled holiday date, because the dataset labels only the 00:00 row. New Year 2017 is the observed holiday, 2 Jan; New Year 2015 falls in the data gap.
- **Correlation** excludes the 10 rows at 0 K.
- **Congestion** means `traffic_volume > 5500`, **high temperature** means `temp > 292` K and **cloudy** means `weather_main = 'Clouds'`.
