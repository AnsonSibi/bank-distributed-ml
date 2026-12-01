-- =====================================================================
-- Part 2 : Hive - schema on read, external / managed / partitioned /
--          bucketed tables over the data that part 1 put on HDFS
-- run:  beeline -u jdbc:hive2://localhost:10000 -f part2_hive/01_create_tables.hql
--   or: python part2_hive/run_hql.py part2_hive/01_create_tables.hql
-- =====================================================================

CREATE DATABASE IF NOT EXISTS bank_db
COMMENT 'Portuguese bank direct marketing campaign (term deposit)';

USE bank_db;

-- ---------------------------------------------------------------------
-- 1) EXTERNAL table straight on top of the raw csv in HDFS.
--    Hive only stores the schema; dropping the table keeps the file.
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS bank_raw_csv;

CREATE EXTERNAL TABLE bank_raw_csv (
  age INT, job STRING, marital STRING, education STRING, `default` STRING,
  balance INT, housing STRING, loan STRING, contact STRING, day INT,
  month STRING, duration INT, campaign INT, pdays INT, previous INT,
  poutcome STRING, y STRING
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/bank/raw'
TBLPROPERTIES ('skip.header.line.count'='1');

-- ---------------------------------------------------------------------
-- 2) EXTERNAL table on the cleaned output of the MapReduce ETL job
--    (tab separated, header removed, y as 0/1, two derived columns)
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS bank_clean;

CREATE EXTERNAL TABLE bank_clean (
  age INT, job STRING, marital STRING, education STRING, `default` STRING,
  balance INT, housing STRING, loan STRING, contact STRING, day INT,
  month STRING, duration INT, campaign INT, pdays INT, previous INT,
  poutcome STRING, y INT, age_group STRING, contacted_before INT
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY '\t'
STORED AS TEXTFILE
LOCATION '/bank/processed/bank_clean';

-- ---------------------------------------------------------------------
-- 3) MANAGED table, columnar ORC + snappy, PARTITIONED by month.
--    Queries that filter on month only read that folder (partition pruning).
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS bank_orc_by_month;

CREATE TABLE bank_orc_by_month (
  age INT, job STRING, marital STRING, education STRING, `default` STRING,
  balance INT, housing STRING, loan STRING, contact STRING, day INT,
  duration INT, campaign INT, pdays INT, previous INT,
  poutcome STRING, y INT, age_group STRING, contacted_before INT
)
PARTITIONED BY (month STRING)
STORED AS ORC
TBLPROPERTIES ('orc.compress'='SNAPPY');

-- dynamic partitioning: Hive creates one partition per distinct month value
SET hive.exec.dynamic.partition=true;
SET hive.exec.dynamic.partition.mode=nonstrict;

INSERT OVERWRITE TABLE bank_orc_by_month PARTITION (month)
SELECT age, job, marital, education, `default`, balance, housing, loan, contact, day,
       duration, campaign, pdays, previous, poutcome, y, age_group, contacted_before,
       month                                  -- partition column must be last
FROM bank_clean;

-- ---------------------------------------------------------------------
-- 4) BUCKETED table: rows hashed on job into 4 files.
--    Helps sampling and bucket map joins on job.
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS bank_bucketed_job;

CREATE TABLE bank_bucketed_job (
  age INT, job STRING, marital STRING, education STRING, balance INT,
  duration INT, campaign INT, poutcome STRING, y INT, month STRING
)
CLUSTERED BY (job) INTO 4 BUCKETS
STORED AS ORC;

INSERT OVERWRITE TABLE bank_bucketed_job
SELECT age, job, marital, education, balance, duration, campaign, poutcome, y, month
FROM bank_clean;

-- ---------------------------------------------------------------------
-- 5) small dimension table for a join (month name -> number, quarter, season)
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS dim_month;

CREATE TABLE dim_month (month STRING, month_num INT, quarter STRING, season STRING)
STORED AS ORC;

INSERT INTO dim_month VALUES
  ('jan',1,'Q1','winter'),('feb',2,'Q1','winter'),('mar',3,'Q1','spring'),
  ('apr',4,'Q2','spring'),('may',5,'Q2','spring'),('jun',6,'Q2','summer'),
  ('jul',7,'Q3','summer'),('aug',8,'Q3','summer'),('sep',9,'Q3','autumn'),
  ('oct',10,'Q4','autumn'),('nov',11,'Q4','autumn'),('dec',12,'Q4','winter');

-- ---------------------------------------------------------------------
-- 6) check what we built
-- ---------------------------------------------------------------------
SHOW TABLES;
SELECT COUNT(*) AS raw_rows FROM bank_raw_csv;
SELECT COUNT(*) AS clean_rows FROM bank_clean;
SHOW PARTITIONS bank_orc_by_month;
DESCRIBE bank_clean;
