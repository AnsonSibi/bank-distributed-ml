-- =====================================================================
-- Part 2 : Hive analysis queries (HiveQL runs as MapReduce jobs on YARN)
-- =====================================================================
USE bank_db;

-- Q1. Overall size of the campaign and the conversion rate (class balance)
SELECT COUNT(*)                         AS customers,
       SUM(y)                           AS subscribed,
       ROUND(100 * AVG(y), 2)           AS subscription_rate_pct,
       ROUND(AVG(balance), 2)           AS avg_balance,
       ROUND(AVG(duration), 2)          AS avg_call_seconds
FROM bank_clean;

-- Q2. Subscription rate by job, ranked with a window function
SELECT job,
       COUNT(*)                                         AS customers,
       SUM(y)                                           AS subscribed,
       ROUND(100 * AVG(y), 2)                           AS rate_pct,
       ROUND(AVG(balance), 0)                           AS avg_balance,
       RANK() OVER (ORDER BY AVG(y) DESC)               AS rate_rank
FROM bank_clean
GROUP BY job
ORDER BY rate_rank;

-- Q3. Education x marital status (two level group by), only cells with 30+ people
SELECT education, marital, COUNT(*) AS customers, ROUND(100 * AVG(y), 2) AS rate_pct
FROM bank_clean
GROUP BY education, marital
HAVING COUNT(*) >= 30
ORDER BY rate_pct DESC;

-- Q4. Age groups (column created by the MapReduce ETL job)
SELECT age_group, COUNT(*) AS customers, ROUND(100 * AVG(y), 2) AS rate_pct,
       ROUND(AVG(balance), 0) AS avg_balance
FROM bank_clean
GROUP BY age_group
ORDER BY age_group;

-- Q5. Balance distribution of subscribers vs non subscribers (approximate percentiles)
SELECT y,
       COUNT(*)                                          AS customers,
       ROUND(AVG(balance), 0)                            AS mean_balance,
       percentile_approx(balance, array(0.25,0.5,0.75))  AS balance_q1_median_q3,
       MIN(balance)                                      AS min_balance,
       MAX(balance)                                      AS max_balance
FROM bank_clean
GROUP BY y;

-- Q6. Do existing loans stop people from opening a deposit?
SELECT housing, loan, COUNT(*) AS customers, ROUND(100 * AVG(y), 2) AS rate_pct
FROM bank_clean
GROUP BY housing, loan
ORDER BY rate_pct DESC;

-- Q7. Call duration buckets (CASE WHEN) - longer calls convert much better
SELECT CASE WHEN duration < 120 THEN '1: <2 min'
            WHEN duration < 300 THEN '2: 2-5 min'
            WHEN duration < 600 THEN '3: 5-10 min'
            ELSE '4: 10+ min' END                AS call_length,
       COUNT(*) AS customers,
       ROUND(100 * AVG(y), 2) AS rate_pct
FROM bank_clean
GROUP BY CASE WHEN duration < 120 THEN '1: <2 min'
              WHEN duration < 300 THEN '2: 2-5 min'
              WHEN duration < 600 THEN '3: 5-10 min'
              ELSE '4: 10+ min' END
ORDER BY call_length;

-- Q8. Outcome of the previous campaign
SELECT poutcome, COUNT(*) AS customers, ROUND(100 * AVG(y), 2) AS rate_pct
FROM bank_clean
GROUP BY poutcome
ORDER BY rate_pct DESC;

-- Q9. Diminishing returns of repeated calls in this campaign
SELECT CASE WHEN campaign >= 6 THEN '6+' ELSE CAST(campaign AS STRING) END AS calls_this_campaign,
       COUNT(*) AS customers, ROUND(100 * AVG(y), 2) AS rate_pct
FROM bank_clean
GROUP BY CASE WHEN campaign >= 6 THEN '6+' ELSE CAST(campaign AS STRING) END
ORDER BY calls_this_campaign;

-- Q10. JOIN with the month dimension -> seasonality by quarter
-- map joins: build the small table's hash table inside HiveServer2 instead of a separate child JVM
-- (the child process fails to start on my Mac; also set in hive-site.xml)
SET hive.exec.submit.local.task.via.child=false;
SELECT d.quarter, d.season, COUNT(*) AS customers, SUM(b.y) AS subscribed,
       ROUND(100 * AVG(b.y), 2) AS rate_pct
FROM bank_orc_by_month b
JOIN dim_month d ON b.month = d.month
GROUP BY d.quarter, d.season
ORDER BY d.quarter, d.season;

-- Q11. Month level view ordered by calendar month (join again for ordering)
SELECT d.month_num, b.month, COUNT(*) AS contacts, ROUND(100 * AVG(b.y), 2) AS rate_pct
FROM bank_orc_by_month b
JOIN dim_month d ON b.month = d.month
GROUP BY d.month_num, b.month
ORDER BY d.month_num;

-- Q12. Partition pruning: a filter on the partition column only reads that partition's folder
--      (each partition has its own location and statistics in the metastore)
SHOW PARTITIONS bank_orc_by_month PARTITION (month='may');

SELECT month, COUNT(*) AS contacts, ROUND(100 * AVG(y), 2) AS rate_pct
FROM bank_orc_by_month
WHERE month IN ('may', 'oct')
GROUP BY month;

-- Q13. Window function: top 3 balances inside every job
SELECT job, age, balance, y
FROM (
  SELECT job, age, balance, y,
         ROW_NUMBER() OVER (PARTITION BY job ORDER BY balance DESC) AS rn
  FROM bank_clean
) t
WHERE rn <= 3
ORDER BY job, balance DESC
LIMIT 15;

-- Q14. Bucket sampling: read 1 of the 4 bucket files only
SELECT job, COUNT(*) AS customers_in_bucket
FROM bank_bucketed_job TABLESAMPLE (BUCKET 1 OUT OF 4 ON job)
GROUP BY job;

-- Q15. CTAS: save a summary table the marketing team can query directly
DROP TABLE IF EXISTS job_segment_summary;

CREATE TABLE job_segment_summary STORED AS ORC AS
SELECT job, education,
       COUNT(*) AS customers,
       SUM(y) AS subscribed,
       ROUND(100 * AVG(y), 2) AS rate_pct,
       ROUND(AVG(balance), 0) AS avg_balance,
       ROUND(AVG(duration), 0) AS avg_duration
FROM bank_clean
GROUP BY job, education;

SELECT * FROM job_segment_summary WHERE customers >= 50 ORDER BY rate_pct DESC LIMIT 10;

-- Q16. Data quality checks done in Hive
SELECT SUM(CASE WHEN job = 'unknown' THEN 1 ELSE 0 END)        AS unknown_job,
       SUM(CASE WHEN education = 'unknown' THEN 1 ELSE 0 END)  AS unknown_education,
       SUM(CASE WHEN contact = 'unknown' THEN 1 ELSE 0 END)    AS unknown_contact,
       SUM(CASE WHEN poutcome = 'unknown' THEN 1 ELSE 0 END)   AS unknown_poutcome,
       SUM(CASE WHEN balance < 0 THEN 1 ELSE 0 END)            AS negative_balance,
       SUM(CASE WHEN pdays = -1 THEN 1 ELSE 0 END)             AS never_contacted
FROM bank_clean;
