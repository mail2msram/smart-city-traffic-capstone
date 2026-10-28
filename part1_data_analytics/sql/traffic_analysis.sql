-- =====================================================================
-- Part 1 - Task 1: SQL-Based Traffic Analysis (SQLite)
-- Dataset : Metro Interstate Traffic Volume (westbound I-94, MSP)
-- Table   : traffic  (loaded by load_to_sqlite.py)
-- Run     : python run_queries.py   (writes results to query_results.md)
--
-- Each query starts with a "-- name:" line so the runner can label output.
-- =====================================================================


-- ---------------------------------------------------------------------
-- 1.1  Verify the load
-- ---------------------------------------------------------------------

-- name: 1.1a Row and column count
SELECT
    (SELECT COUNT(*) FROM traffic)                         AS row_count,
    (SELECT COUNT(*) FROM pragma_table_info('traffic'))    AS column_count;

-- name: 1.1b Schema and data types
SELECT name AS column_name, type AS sqlite_type
FROM pragma_table_info('traffic');

-- name: 1.1c First five rows
SELECT * FROM traffic ORDER BY date_time LIMIT 5;

-- name: 1.1d Date range and nulls per column
SELECT
    MIN(date_time)                                         AS first_record,
    MAX(date_time)                                         AS last_record,
    SUM(holiday IS NULL)                                   AS null_holiday,
    SUM(temp IS NULL)                                      AS null_temp,
    SUM(rain_1h IS NULL)                                   AS null_rain,
    SUM(snow_1h IS NULL)                                   AS null_snow,
    SUM(clouds_all IS NULL)                                AS null_clouds,
    SUM(weather_main IS NULL)                              AS null_weather,
    SUM(date_time IS NULL)                                 AS null_date_time,
    SUM(traffic_volume IS NULL)                            AS null_volume
FROM traffic;

-- name: 1.1e Data quality flags (duplicates and impossible values)
SELECT
    (SELECT COUNT(*) - COUNT(DISTINCT date_time) FROM traffic)    AS extra_rows_sharing_a_timestamp,
    (SELECT COUNT(*) FROM (
        SELECT 1 FROM traffic
        GROUP BY holiday, temp, rain_1h, snow_1h, clouds_all,
                 weather_main, weather_description, date_time, traffic_volume
        HAVING COUNT(*) > 1))                                     AS fully_duplicated_groups,
    (SELECT COUNT(*) FROM traffic WHERE temp = 0)                 AS zero_kelvin_rows,
    (SELECT COUNT(*) FROM traffic WHERE rain_1h > 1000)           AS implausible_rain_rows,
    (SELECT COUNT(*) FROM traffic WHERE holiday <> 'None')        AS holiday_labelled_rows;


-- ---------------------------------------------------------------------
-- 1.2  Annual traffic trends, 2012-2017
-- Note: several timestamps appear more than once (one row per weather
-- description). Summing raw rows double-counts those hours, so we also
-- report a de-duplicated "one row per hour" total and the hours covered.
-- ---------------------------------------------------------------------

-- name: 1.2a Total yearly traffic volume (raw rows) with year-on-year change
WITH yearly AS (
    SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS year,
           SUM(traffic_volume)                         AS total_volume
    FROM traffic
    WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
    GROUP BY year
)
SELECT year,
       total_volume,
       total_volume - LAG(total_volume) OVER (ORDER BY year)            AS change_vs_prev,
       ROUND(100.0 * (total_volume - LAG(total_volume) OVER (ORDER BY year))
             / LAG(total_volume) OVER (ORDER BY year), 1)               AS pct_change,
       CASE
           WHEN LAG(total_volume) OVER (ORDER BY year) IS NULL THEN 'n/a'
           WHEN total_volume > LAG(total_volume) OVER (ORDER BY year) THEN 'Increase'
           ELSE 'Decrease'
       END                                                              AS direction
FROM yearly
ORDER BY year;

-- name: 1.2b Yearly coverage: hours recorded, de-duplicated total and average per hour
WITH hourly AS (                      -- one row per timestamp
    SELECT date_time, MAX(traffic_volume) AS traffic_volume
    FROM traffic
    GROUP BY date_time
),
yearly AS (
    SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS year,
           COUNT(*)                                    AS hours_recorded,
           SUM(traffic_volume)                         AS dedup_total_volume,
           ROUND(AVG(traffic_volume), 1)               AS avg_volume_per_hour,
           MIN(date_time)                              AS first_record,
           MAX(date_time)                              AS last_record
    FROM hourly
    WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
    GROUP BY year
)
SELECT year,
       hours_recorded,
       ROUND(100.0 * hours_recorded /
             (CASE WHEN year % 4 = 0 THEN 8784 ELSE 8760 END), 1)       AS pct_of_year_covered,
       dedup_total_volume,
       avg_volume_per_hour,
       ROUND(avg_volume_per_hour - LAG(avg_volume_per_hour) OVER (ORDER BY year), 1)
                                                                        AS avg_change_vs_prev,
       first_record,
       last_record
FROM yearly
ORDER BY year;

-- name: 1.2c Largest gaps in the hourly record (> 7 days)
WITH hourly AS (
    SELECT DISTINCT date_time FROM traffic
),
gaps AS (
    SELECT LAG(date_time) OVER (ORDER BY date_time) AS gap_start,
           date_time                                AS gap_end
    FROM hourly
)
SELECT gap_start,
       gap_end,
       ROUND(julianday(gap_end) - julianday(gap_start), 1) AS gap_days
FROM gaps
WHERE julianday(gap_end) - julianday(gap_start) > 7
ORDER BY gap_days DESC;


-- ---------------------------------------------------------------------
-- 1.3  Temperature around New Year's Day and Labor Day, 2015-2017
-- The holiday label is only set on the 00:00 row of each holiday, so we
-- take the labelled DATE and summarise every hour on that date.
-- (New Year 2017 is labelled on Mon 2 Jan, the observed federal holiday.)
-- ---------------------------------------------------------------------

-- name: 1.3a Holiday-day temperature and traffic (Kelvin and Celsius)
WITH holiday_days AS (
    SELECT DISTINCT holiday, date(date_time) AS day
    FROM traffic
    WHERE holiday IN ('New Years Day', 'Labor Day')
      AND strftime('%Y', date_time) IN ('2015', '2016', '2017')
)
SELECT h.holiday,
       CAST(strftime('%Y', h.day) AS INTEGER)       AS year,
       h.day,
       COUNT(DISTINCT t.date_time)                  AS hours_recorded,
       ROUND(AVG(t.temp), 2)                        AS avg_temp_k,
       ROUND(AVG(t.temp) - 273.15, 1)               AS avg_temp_c,
       ROUND(MIN(t.temp) - 273.15, 1)               AS min_temp_c,
       ROUND(MAX(t.temp) - 273.15, 1)               AS max_temp_c,
       ROUND(AVG(t.traffic_volume), 0)              AS avg_traffic_volume
FROM holiday_days h
JOIN traffic t ON date(t.date_time) = h.day
GROUP BY h.holiday, h.day
ORDER BY h.holiday, year;

-- name: 1.3b Year-on-year change in holiday temperature and traffic
WITH holiday_days AS (
    SELECT DISTINCT holiday, date(date_time) AS day
    FROM traffic
    WHERE holiday IN ('New Years Day', 'Labor Day')
      AND strftime('%Y', date_time) IN ('2015', '2016', '2017')
),
summary AS (
    SELECT h.holiday,
           CAST(strftime('%Y', h.day) AS INTEGER) AS year,
           AVG(t.temp) - 273.15                   AS avg_temp_c,
           AVG(t.traffic_volume)                  AS avg_traffic
    FROM holiday_days h
    JOIN traffic t ON date(t.date_time) = h.day
    GROUP BY h.holiday, h.day
)
SELECT holiday,
       year,
       ROUND(avg_temp_c, 1)                                                        AS avg_temp_c,
       ROUND(avg_temp_c - LAG(avg_temp_c) OVER (PARTITION BY holiday ORDER BY year), 1)
                                                                                   AS temp_change_c,
       ROUND(avg_traffic, 0)                                                       AS avg_traffic,
       ROUND(avg_traffic - LAG(avg_traffic) OVER (PARTITION BY holiday ORDER BY year), 0)
                                                                                   AS traffic_change
FROM summary
ORDER BY holiday, year;

-- name: 1.3c Context: holiday-day traffic vs a normal day
SELECT CASE WHEN date(date_time) IN (SELECT date(date_time) FROM traffic WHERE holiday <> 'None')
            THEN 'Holiday date' ELSE 'Non-holiday date' END AS day_type,
       COUNT(*)                                             AS records,
       ROUND(AVG(traffic_volume), 0)                        AS avg_traffic_volume
FROM traffic
GROUP BY day_type;


-- ---------------------------------------------------------------------
-- Task 2 (SQL cross-check): descriptive statistics of traffic_volume
-- SQLite has no built-in STDEV/MEDIAN, so they are computed explicitly.
-- Sample variance (n - 1) is used.
-- ---------------------------------------------------------------------

-- name: 2.1 Traffic volume descriptive statistics
WITH stats AS (
    SELECT COUNT(*) AS n, AVG(traffic_volume) AS mean,
           MIN(traffic_volume) AS min_v, MAX(traffic_volume) AS max_v
    FROM traffic
),
var AS (
    SELECT SUM((traffic_volume - s.mean) * (traffic_volume - s.mean)) / (s.n - 1) AS variance
    FROM traffic, stats s
),
ordered AS (
    SELECT traffic_volume, ROW_NUMBER() OVER (ORDER BY traffic_volume) AS rn
    FROM traffic
),
median AS (
    SELECT AVG(traffic_volume) AS median
    FROM ordered, stats s
    WHERE rn IN ((s.n + 1) / 2, (s.n + 2) / 2)
)
SELECT s.n,
       ROUND(s.mean, 2)              AS mean,
       m.median,
       ROUND(sqrt(v.variance), 2)    AS std_dev,
       ROUND(v.variance, 2)          AS variance,
       s.min_v                       AS min,
       s.max_v                       AS max,
       s.max_v - s.min_v             AS range
FROM stats s, var v, median m;

-- name: 2.2 Pearson correlation: temperature vs traffic volume (0 K rows excluded)
WITH clean AS (
    SELECT temp, traffic_volume FROM traffic WHERE temp > 0
),
m AS (
    SELECT AVG(temp) AS mx, AVG(traffic_volume) AS my FROM clean
)
SELECT ROUND(
         SUM((temp - mx) * (traffic_volume - my)) /
         sqrt(SUM((temp - mx) * (temp - mx)) * SUM((traffic_volume - my) * (traffic_volume - my))),
       4) AS pearson_r
FROM clean, m;


-- ---------------------------------------------------------------------
-- Task 3 (SQL cross-check): probability of congestion (> 5,500 vehicles)
-- ---------------------------------------------------------------------

-- name: 3.1 Basic and conditional probabilities
WITH f AS (
    SELECT traffic_volume > 5500       AS cong,
           weather_main = 'Clear'      AS clear,
           temp > 292                  AS hot
    FROM traffic
)
SELECT COUNT(*)                                              AS n,
       ROUND(AVG(cong), 4)                                   AS p_congestion,
       ROUND(AVG(clear), 4)                                  AS p_clear,
       ROUND(AVG(cong AND clear), 4)                         AS p_cong_and_clear,
       ROUND(AVG(cong) * AVG(clear), 4)                      AS p_cong_x_p_clear,
       ROUND(1.0 * SUM(cong AND clear) / SUM(cong), 4)       AS p_clear_given_cong,
       ROUND(1.0 * SUM(cong AND hot) / SUM(cong), 4)         AS p_hot_given_cong,
       ROUND(AVG(hot), 4)                                    AS p_hot
FROM f;

-- name: 3.2 Odds ratio of congestion: Clear vs Clouds
WITH c AS (
    SELECT weather_main,
           SUM(traffic_volume > 5500)  AS congested,
           SUM(traffic_volume <= 5500) AS not_congested
    FROM traffic
    WHERE weather_main IN ('Clear', 'Clouds')
    GROUP BY weather_main
)
SELECT clr.congested AS clear_cong, clr.not_congested AS clear_not,
       cld.congested AS clouds_cong, cld.not_congested AS clouds_not,
       ROUND(1.0 * clr.congested / clr.not_congested, 4)      AS odds_clear,
       ROUND(1.0 * cld.congested / cld.not_congested, 4)      AS odds_clouds,
       ROUND((1.0 * clr.congested / clr.not_congested) /
             (1.0 * cld.congested / cld.not_congested), 4)    AS odds_ratio_clear_vs_clouds
FROM c clr, c cld
WHERE clr.weather_main = 'Clear' AND cld.weather_main = 'Clouds';

-- name: 3.3 Congestion rate by weather condition
SELECT weather_main,
       COUNT(*)                                   AS records,
       SUM(traffic_volume > 5500)                 AS congested_records,
       ROUND(AVG(traffic_volume > 5500), 4)       AS p_congestion,
       ROUND(AVG(traffic_volume), 0)              AS avg_volume
FROM traffic
GROUP BY weather_main
ORDER BY p_congestion DESC;
