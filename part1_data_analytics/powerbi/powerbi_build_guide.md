# Part 1 – Task 4: Power BI Traffic Intelligence Dashboard (build guide)

Power BI Desktop is Windows-only, so the `.pbix` has to be built on your machine.
This guide gives you everything to paste in: the Power Query (M) script, the DAX
measures, the visual-by-visual layout, and the numbers each visual should show so
you can check your work against `../statistics/statistics_results.md`.

Expected effort: about 45–60 minutes.

---

## Step 1 – Import the CSV

1. **Home → Get data → Text/CSV** → choose `Metro_Interstate_Traffic_Volume.csv`.
2. Click **Transform Data** (not Load) to open Power Query Editor.
3. Rename the query to `Traffic`.

## Step 2 – Data quality checks (4.1, first three bullets)

In Power Query Editor, turn on **View → Column quality**, **Column distribution**
and **Column profile**, and set the status bar to **"Column profiling based on entire
data set"** (bottom-left). Screenshot this for your report.

What you should find:

| Check | Result |
|---|---|
| Rows × columns | **48,204 rows × 9 columns** (status bar, or add a step `= Table.RowCount(#"Promoted Headers")`) |
| Nulls / empty | **No true nulls in any column.** `holiday` contains the text `"None"` in 48,143 rows: that is a missing-value marker, not a holiday. Only 61 rows carry a holiday name, and only on the 00:00 hour of each holiday |
| Data types | Power BI may type `date_time` as Text or Date/Time depending on locale → set it to **Date/Time** explicitly. `temp`, `rain_1h`, `snow_1h` → Decimal; `clouds_all`, `traffic_volume` → Whole number; the rest → Text |
| Other issues worth noting | 10 rows with `temp = 0` K (sensor error), 1 row with `rain_1h = 9,831` mm (impossible), 7,629 rows share a timestamp with another row (one row per weather description), 17 exact duplicate rows |

Optional: to get a table of nulls per column as evidence, create a blank query with
`= Table.Profile(Traffic)` and keep the `Column`, `Count`, `NullCount` columns.

## Step 3 – Transformations (4.1, last three bullets)

Open **Home → Advanced Editor** and replace the whole query with the script below.
Change the file path on the `Source` line to where the CSV lives on your machine.

```powerquery
let
    Source = Csv.Document(
        File.Contents("C:\Capstone\data\Metro_Interstate_Traffic_Volume.csv"),
        [Delimiter = ",", Columns = 9, Encoding = 65001, QuoteStyle = QuoteStyle.None]
    ),
    #"Promoted Headers" = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),

    // Explicit, locale-safe data types
    #"Changed Type" = Table.TransformColumnTypes(
        #"Promoted Headers",
        {
            {"holiday", type text},
            {"temp", type number},
            {"rain_1h", type number},
            {"snow_1h", type number},
            {"clouds_all", Int64.Type},
            {"weather_main", type text},
            {"weather_description", type text},
            {"date_time", type datetime},
            {"traffic_volume", Int64.Type}
        },
        "en-US"
    ),

    // 4.1  Extract Hour from DateTime
    #"Added Hour" = Table.AddColumn(#"Changed Type", "Hour", each Time.Hour([date_time]), Int64.Type),

    // Helpers for the daily-trend visual and slicers
    #"Added Date" = Table.AddColumn(#"Added Hour", "Date", each DateTime.Date([date_time]), type date),
    #"Added Year" = Table.AddColumn(#"Added Date", "Year", each Date.Year([Date]), Int64.Type),
    #"Added DayOfYear" = Table.AddColumn(#"Added Year", "Day of Year", each Date.DayOfYear([Date]), Int64.Type),
    #"Added Weekday" = Table.AddColumn(#"Added DayOfYear", "Weekday", each Date.DayOfWeekName([Date]), type text),

    // 4.1  Temperature in Celsius (0 K sensor errors become null so they don't distort averages)
    #"Added Temp C" = Table.AddColumn(
        #"Added Weekday", "Temperature (C)",
        each if [temp] = 0 then null else Number.Round([temp] - 273.15, 2),
        type number
    ),

    // 4.1  Traffic Category: <4,500 Low | 4,500-5,500 Medium | >5,500 High
    #"Added Category" = Table.AddColumn(
        #"Added Temp C", "Traffic Category",
        each if [traffic_volume] < 4500 then "Low"
             else if [traffic_volume] <= 5500 then "Medium"
             else "High",
        type text
    ),
    // Sort key so slicers/legends show Low → Medium → High
    #"Added Category Order" = Table.AddColumn(
        #"Added Category", "Category Order",
        each if [Traffic Category] = "Low" then 1 else if [Traffic Category] = "Medium" then 2 else 3,
        Int64.Type
    ),

    // Make the holiday marker an explicit flag
    #"Added Is Holiday" = Table.AddColumn(#"Added Category Order", "Is Holiday Hour", each [holiday] <> "None", type logical)
in
    #"Added Is Holiday"
```

Then **Close & Apply**.

In **Data view**, select `Traffic Category` → **Column tools → Sort by column → Category Order**.

> Decision to state in your report: the 0 K readings are set to null only in the
> Celsius column (the raw `temp` column is untouched). Full cleaning (duplicates,
> rain outlier, median imputation) is done in the Part 2 Python pipeline.

## Step 4 – DAX measures

**Home → New measure**, one at a time:

```dax
Total Hours Analysed = COUNTROWS ( Traffic )

Distinct Hours = DISTINCTCOUNT ( Traffic[date_time] )

Avg Traffic Volume = AVERAGE ( Traffic[traffic_volume] )

Avg Temperature (C) = AVERAGE ( Traffic[Temperature (C)] )

Congestion Rate =
DIVIDE (
    CALCULATE ( COUNTROWS ( Traffic ), Traffic[traffic_volume] > 5500 ),
    COUNTROWS ( Traffic )
)

Weather Gap (Highest - Lowest) =
VAR t = ADDCOLUMNS ( VALUES ( Traffic[weather_main] ), "@avg", [Avg Traffic Volume] )
RETURN MAXX ( t, [@avg] ) - MINX ( t, [@avg] )
```

Format: `Avg Traffic Volume` → whole number with thousands separator;
`Avg Temperature (C)` → 1 decimal; `Congestion Rate` → percentage, 1 decimal.

## Step 5 – Visuals (4.2)

Suggested page layout (16:9): KPI row across the top, slicers down the left,
four charts in a 2 × 2 grid.

**A. Daily traffic trends, 2015–2017** – *Line chart*
- X-axis: `Date` (set to **Continuous**), Y-axis: `Avg Traffic Volume`
- Visual-level filter: `Year` is 2015, 2016, 2017
- Alternative that compares years directly: X = `Day of Year`, Legend = `Year`
- Point out: 2015 only starts on 11 June (data gap from Aug 2014), the strong weekly
  saw-tooth (weekend dips), and holiday dips (Thanksgiving, Christmas, New Year).

**B. Hourly traffic pattern, 2017** – *Clustered column chart*
- X-axis: `Hour` (Categorical, sort ascending), Y-axis: `Avg Traffic Volume`
- Visual-level filter: `Year` = 2017
- Expect: trough ~380 at 03:00, morning peak ~4,880 at 07:00, evening peak ~5,800 at 16:00.

**C. Weather impact** – *Clustered bar chart*
- Y-axis: `weather_main`, X-axis: `Avg Traffic Volume`, sort descending
- Add a card with `Weather Gap (Highest - Lowest)`
- Expect: highest **Clouds 3,618**, lowest **Squall 2,062** (only 4 records),
  gap **≈1,557**. Excluding tiny categories, lowest is **Fog 2,704**. Mention this
  small-sample caveat in your report.

**D. Temperature vs traffic** – *Scatter chart*
- X-axis: `Temperature (C)`, Y-axis: `traffic_volume` (set to **Don't summarize**)
- Details: `date_time` (so each hour is a point; Power BI samples above ~10k points,
  which is fine – mention it)
- Optional: Analytics pane → **Trend line**
- Expect: a weak positive relationship (Pearson r ≈ 0.13), a vertical band of
  points at every temperature (time of day dominates), higher averages at 25–35 °C,
  and outliers: 0 K readings (now null, so excluded), 2 hours with volume 0, and
  very cold hours below −25 °C with low traffic.

## Step 6 – KPI cards and slicers (4.3)

**Cards** (Card visual each): `Total Hours Analysed` (48,204), `Avg Traffic Volume`
(3,260), `Avg Temperature (C)` (8.1). Optional fourth: `Congestion Rate` (14.7%).

**Slicers**
- `Hour` → slicer style **Between** (gives the hour-range slider)
- `weather_main` → **Dropdown** or tile list, multi-select on
- `Traffic Category` → **Tile** style

Test that every visual responds to each slicer (Format → Edit interactions if not).

## Step 7 – Save and export

- Save as `part1_data_analytics/powerbi/traffic_dashboard.pbix`
- **File → Export → Export to PDF** for a static copy, and take a PNG screenshot of
  the dashboard for the insights report.
- Screenshot Power Query's column-quality view and Applied Steps pane as evidence
  for 4.1.
