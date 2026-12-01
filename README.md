# Distributed Machine Learning on Bank Marketing Data

Capstone project: predicting term deposit subscriptions for a Portuguese bank's telephone campaign, built end to end on a distributed stack -
**Hadoop (HDFS + YARN + MapReduce) -> Hive -> Spark SQL -> Spark MLlib -> Spark Structured Streaming**.

Dataset: `data/raw/bank.csv` - 4,521 customers, 16 features + target `y` (11.5% subscribed).

## The five parts

| Part | Notebook | Source code | What it does |
|---|---|---|---|
| 1 | `notebooks/Part1_Hadoop_HDFS_MapReduce.ipynb` | `part1_hadoop/` | ingest into HDFS (block layout, replication), map-only ETL job, mapper/combiner/reducer stats by job, age group and month, combiner efficiency test |
| 2 | `notebooks/Part2_Hive_Data_Management.ipynb` | `part2_hive/` | external, managed ORC partitioned, bucketed and dimension tables; 16 HiveQL analysis queries; text vs ORC, partition pruning, local mode |
| 3 | `notebooks/Part3_Spark_EDA_Preprocessing.ipynb` | `common/bank_features.py` | distributed EDA (15 charts), 3 hypothesis tests, feature engineering, encoding/scaling pipeline, Spark optimisations, Parquet partitioned output |
| 4 | `notebooks/Part4_Spark_MLlib_Modeling.ipynb` | `common/bank_features.py` | stratified split, class weights, LR / Decision Tree / Random Forest / GBT with 3-fold parallel CrossValidator, threshold tuning, lift chart, feature importance, leakage ablation |
| 5 | `notebooks/Part5_Spark_Streaming.ipynb` | `part5_streaming/` | simulated live feed (chunk files in HDFS), real-time scoring with the saved model, tumbling + sliding event-time windows, watermark and late data, checkpoints, DStream `reduceByKeyAndWindow` |

Every notebook is saved **with its outputs** (run on my machine) and has a first cell that also sets everything up on Google Colab.

## Folder structure

```
bank-distributed-ml/
├── data/
│   ├── raw/bank.csv                 original dataset
│   ├── processed/bank_features/     engineered data (Parquet) written by Part 3
│   └── stream_chunks/               20 chunk files + 1 late chunk = the sample stream for Part 5
├── part1_hadoop/                    mapper.py, reducer.py (also the combiner), clean_mapper.py, run_part1.sh
├── part2_hive/                      01_create_tables.hql, 02_analysis_queries.hql, run_hql.py
├── common/bank_features.py          shared Spark code: schema, loading, feature engineering, ML preprocessing pipeline
├── part5_streaming/                 make_stream_chunks.py, stream_producer.py, streaming_job.py
├── notebooks/                       the 5 notebooks (code + output)
├── models/                          saved preprocessing pipeline + best model (Spark PipelineModel) + threshold
├── outputs/                         figures, MapReduce results, Hive logs, streaming outputs
├── conf/                            Hadoop xml config and Hive config template used for the single node cluster
├── scripts/                         env.sh, start/stop cluster, start HiveServer2, Colab setup
└── docs/                            reflective summary and video script
```

## Environment

Single-node (pseudo-distributed) cluster on macOS (Apple Silicon, 8 cores, 16 GB):
Java 21, Hadoop 3.5.0, Hive 4.2.1 (HiveServer2 + embedded Derby metastore, MapReduce engine), Spark / PySpark 4.3.0, Python 3.13.

## How to run locally

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
FORMAT=1 bash scripts/start_cluster.sh      # first time only formats HDFS; afterwards: bash scripts/start_cluster.sh
bash part1_hadoop/run_part1.sh              # Part 1 from the command line
bash scripts/start_hiveserver2.sh
.venv/bin/python part2_hive/run_hql.py part2_hive/01_create_tables.hql
.venv/bin/python part2_hive/run_hql.py part2_hive/02_analysis_queries.hql
# Parts 3-5: open the notebooks (kernel = the .venv)
# streaming from the command line, two terminals:
.venv/bin/python part5_streaming/stream_producer.py --delay 5
.venv/bin/python part5_streaming/streaming_job.py --input hdfs://localhost:9000/bank/stream/input
bash scripts/stop_cluster.sh
```

Web UIs while the cluster runs: HDFS http://localhost:9870, YARN http://localhost:8088, JobHistory http://localhost:19888, HiveServer2 http://localhost:10002.

## How to run on Google Colab

Upload the whole `bank-distributed-ml` folder to `MyDrive/`, open any notebook in Colab and run the first cell: it mounts Drive, copies the
project to `/content` and runs `scripts/colab_setup.sh` (installs Java 21, Hadoop 3.5.0, Hive 4.2.1 and PySpark and starts the same single-node cluster).
