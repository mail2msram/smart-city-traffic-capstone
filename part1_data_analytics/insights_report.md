# Data Analytics Insights Report – I-94 Westbound Traffic (Part 1)

**Smart City Mobility Analytics Team** · Prepared by Sreeramkumar Mandem · Dataset: Metro Interstate Traffic Volume, 48,204 hourly records, Oct 2012 – Sep 2018

## 1. Purpose and data

We analysed hourly westbound I-94 traffic near Minneapolis–St Paul, with weather and federal-holiday information, to understand when the corridor congests and what drives demand. The CSV was loaded into SQLite (48,204 rows × 9 columns, no null values) and analysed with SQL, descriptive statistics, probability and a Power BI dashboard.

**Data quality issues found** (carried forward to the Part 2 cleaning pipeline): 7,629 rows repeat a timestamp (one row per weather description) and 17 rows are exact duplicates; 10 temperature readings of 0 K and one rainfall reading of 9,831 mm are physically impossible; holiday names appear only on the 00:00 row of each holiday; and there is a **308-day gap from 8 Aug 2014 to 11 Jun 2015**, plus a 10-day gap in Oct–Nov 2013.

## 2. Key findings

**Annual totals mostly measure data coverage, not demand.** Raw totals swing sharply (2013: 28.2M; 2014: 15.7M, −44%; 2015: 14.2M, −10%; 2016: 29.5M, +108%; 2017: 35.4M, +20%). But 2014 and 2015 cover only 51% and 41% of the year's hours. Average volume per recorded hour is stable at 3,194–3,377 vehicles. On that like-for-like basis, 2017 was the busiest year (3,377/hour, +5.7% on 2016), while 2016 was the quietest (3,194). *Implication:* year-on-year comparisons must be normalised for coverage before they are used for planning or reporting.

**Demand is driven by the commuter clock.** In 2017 the average volume falls to about 380 vehicles at 03:00, rises to a morning peak of about 4,880 at 07:00 and reaches an evening peak of about 5,800 at 16:00. Weekdays average 3,534 vehicles per hour against 2,571 at weekends (−27%). 91.7% of congested hours (more than 5,500 vehicles) fall in weekday peak windows (06:00–08:59 and 15:00–17:59).

**Volume is highly variable.** Mean 3,260, median 3,380, standard deviation 1,987 (variance 3.95M), range 0–7,280. The coefficient of variation of 61% and a median above the mean reflect a two-regime distribution: quiet nights and busy days. One "average" figure hides this, so operational targets should be set by hour band.

**Temperature has a weak positive association with traffic** (Pearson r = 0.13, so R² = 1.8%). Warm hours (above 25 °C) average 4,400 or more vehicles, but that is largely because warm hours are daytime, summer hours. Within a fixed hour of day the correlation is weaker (median r = 0.11). Correlation does not imply causation here: time of day, season and school terms drive both temperature and traffic.

**Congestion probability and weather.**

| Measure | Value |
|---|---|
| P(Congestion) | 0.147 |
| P(Clear) | 0.278 |
| P(Congestion ∩ Clear) | 0.037, against P(C) × P(Clear) = 0.041 |
| P(Clear given Congestion) | 0.248 |
| P(High temp above 292 K given Congestion) | 0.263, against P(High temp) = 0.244 |
| Odds ratio of congestion, Clear vs Clouds | 0.74 (95% CI 0.69–0.79) |

Strictly, the events are not independent: P(C ∩ Clear) ≠ P(C) × P(Clear), and χ² = 35.9, p < 0.001. Clear hours appear *less* congested than cloudy hours. However, clear skies are over-represented at night (32% of hours from 00:00 to 05:00 vs 24% of daytime hours). **Within weekday peak hours the odds ratio is 0.96, close to no effect.** The apparent weather effect is mostly a time-of-day effect. The one robust weather signal is **snow**: at weekday peaks, snow hours average about 5,270 vehicles against about 5,940 for clear or cloudy hours (−11%). This is consistent with reduced or slower travel.

**Holidays.** Holiday dates average 2,541 vehicles per hour against 3,281 on other dates (−23%). Labor Day cooled from 22.2 °C (2015) to 21.6 °C (2016) to 17.5 °C (2017). New Year warmed from −6.1 °C (2016) to −0.9 °C (2017, observed on 2 Jan); 2015 New Year falls inside the data gap. Holiday traffic changed by about ±560 vehicles per hour between years, but in directions that do not track temperature. With one day per year we cannot attribute these changes to temperature, so the holiday itself and the day of week matter more.

**Weather categories (dashboard).** Clouds has the highest average volume (3,618) and Squall the lowest (2,062), a gap of 1,557. Squall rests on only 4 records, so Fog (2,704) is the lowest reliable category.

## 3. Implications for the mobility team

1. **Target the 06:00–09:00 and 15:00–18:00 weekday windows.** These hold over 90% of congestion, so signal timing, ramp metering, incident-response staffing and roadworks scheduling should be planned around them.
2. **Promote off-peak travel.** Mid-morning (10:00–11:00) averages about 4,260 vehicles against 5,800 at 16:00. That makes it a natural message for flexible-hours and freight-timing campaigns.
3. **Make snow the weather trigger, not "cloudy vs clear".** Use snow forecasts for winter operations and traveller alerts. General cloud and rain conditions do not materially change peak demand.
4. **Fix data governance before trend reporting.** Sensor gaps, duplicate timestamps and impossible readings would mislead annual KPIs. Report per-hour averages, track coverage as a KPI, and add automated validation (built in Part 2).
5. **Use these findings as model features.** Hour, weekday/weekend, holiday and snow flags are the strongest signals for the Part 3 prediction models. Temperature and generic weather add little on their own.

*Supporting files:* `sql/traffic_analysis.sql`, `sql/query_results.md`, `statistics/statistics_results.md`, `powerbi/traffic_dashboard.pbix`.
