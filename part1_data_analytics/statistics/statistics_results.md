# Part 1 - Statistics and probability results

Source: `Metro_Interstate_Traffic_Volume.csv`, 48,204 rows x 9 columns (raw data, as loaded into SQLite).

## 2.1 Traffic volume statistics

| n | mean | median | std_dev (sample) | variance (sample) | min | max | range | Q1 | Q3 | IQR | coef. of variation | skewness |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 48,204 | 3,259.82 | 3,380.00 | 1,986.86 | 3,947,615.32 | 0 | 7,280 | 7,280 | 1,193.00 | 4,933.00 | 3,740.00 | 0.61 | -0.09 |

- Rows with volume = 0: 2 (likely sensor outages).
- Mean volume 00:00-04:59: 564; mean at 07:00 and 16:00 peaks: 5,192.
- The distribution is bimodal (night trough vs daytime plateau), which is why the standard deviation is ~61% of the mean and the median sits above the mean.

## 2.2 Correlation: temperature vs traffic volume

| measure | value | p_value |
|---|---|---|
| Pearson r (0 K rows removed) | 0.1323 | 0.0000 |
| Pearson r (all rows, incl. 0 K) | 0.1303 | nan |
| Spearman rho (0 K rows removed) | 0.1326 | 0.0000 |
| r(temp, daytime 07-19 flag) | 0.0935 | nan |

- R-squared = 0.0175: temperature alone explains about 1.8% of the variation in traffic volume.
- Within a fixed hour of day the correlation ranges from 0.050 to 0.394 (median 0.114), so much of the overall positive r comes from the fact that days are warmer than nights and busier than nights (time of day is a confounder).

## 3.1-3.2 Probabilities (congestion = volume > 5,500)

| quantity | value |
|---|---|
| P(Congestion) | 0.1473 |
| P(Clear) | 0.2778 |
| P(Congestion AND Clear) | 0.0366 |
| P(Congestion) x P(Clear) | 0.0409 |
| P(Clear | Congestion) | 0.2483 |
| P(Congestion | Clear) | 0.1317 |
| P(High temp > 292 K) | 0.2438 |
| P(High temp | Congestion) | 0.2630 |
| P(Congestion | High temp) | 0.1589 |

## Independence test and odds ratio

- P(C and Clear) = 0.0366 vs P(C) x P(Clear) = 0.0409: not equal, so strictly the events are not independent (ratio 0.894).
- Chi-square test of independence: chi2 = 35.9, p = 2.06e-09.
- Odds ratio of congestion, Clear vs Clouds = 0.7354 (95% CI 0.689 to 0.785). Congestion odds under clear skies are ~26% lower than under clouds.

## Confounding by time of day

- 91.7% of congested hours fall in weekday peaks (06-08, 15-17).
- P(Clear) is 0.321 at night (00-05) vs 0.244 in the day (06-18): clear skies are over-represented in quiet night hours.
- Restricted to weekday peak hours, the Clear vs Clouds odds ratio is 0.958, so most of the apparent weather effect is a time-of-day effect.

## Expected Power BI values (for checking the dashboard)

### KPI cards

- Total hours analysed: 48,204 rows (40,575 distinct hours)
- Average traffic volume: 3,260
- Average temperature: 8.1 C (0 K rows excluded; 8.1 C if they are left in)

### Traffic category counts

| traffic_volume | count |
|---|---|
| Low | 31,237 |
| Medium | 9,867 |
| High | 7,100 |

### C. Average traffic by weather condition

| weather_main | avg_volume | records |
|---|---|---|
| Clouds | 3,618 | 15,164 |
| Haze | 3,502 | 1,360 |
| Rain | 3,318 | 5,672 |
| Drizzle | 3,291 | 1,821 |
| Smoke | 3,238 | 20 |
| Clear | 3,056 | 13,391 |
| Snow | 3,017 | 2,876 |
| Thunderstorm | 3,002 | 1,034 |
| Mist | 2,933 | 5,950 |
| Fog | 2,704 | 912 |
| Squall | 2,062 | 4 |

Highest: Clouds (3,618); lowest: Squall (2,062, only 4 records); difference 1,557. Excluding categories with < 100 records, lowest is Fog (2,704).

### B. Average traffic by hour, 2017

| hour | avg_volume_2017 |
|---|---|
| 0 | 921 |
| 1 | 547 |
| 2 | 398 |
| 3 | 382 |
| 4 | 736 |
| 5 | 2,173 |
| 6 | 4,305 |
| 7 | 4,880 |
| 8 | 4,716 |
| 9 | 4,489 |
| 10 | 4,260 |
| 11 | 4,546 |
| 12 | 4,804 |
| 13 | 4,794 |
| 14 | 4,983 |
| 15 | 5,316 |
| 16 | 5,798 |
| 17 | 5,470 |
| 18 | 4,387 |
| 19 | 3,406 |
| 20 | 2,938 |
| 21 | 2,773 |
| 22 | 2,322 |
| 23 | 1,558 |

### D. Temperature band vs traffic

| temp_band_c | avg_volume | records |
|---|---|---|
| (-30, -25] | 1,910 | 118 |
| (-25, -20] | 2,588 | 726 |
| (-20, -15] | 2,992 | 1,494 |
| (-15, -10] | 2,960 | 2,109 |
| (-10, -5] | 3,036 | 3,219 |
| (-5, 0] | 2,984 | 5,697 |
| (0, 5] | 3,287 | 6,925 |
| (5, 10] | 3,205 | 4,393 |
| (10, 15] | 3,216 | 5,739 |
| (15, 20] | 3,098 | 7,810 |
| (20, 25] | 3,497 | 6,609 |
| (25, 30] | 4,404 | 2,953 |
| (30, 35] | 4,781 | 395 |
