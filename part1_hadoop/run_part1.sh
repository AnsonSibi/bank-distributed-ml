#!/usr/bin/env bash
# Part 1 - Data ingestion into HDFS and MapReduce processing
# run from the project root:  bash part1_hadoop/run_part1.sh
set -euo pipefail
source "$(dirname "$0")/../scripts/env.sh"

STREAMING_JAR=$(ls "$HADOOP_HOME"/share/hadoop/tools/lib/hadoop-streaming-*.jar)
PY=/usr/bin/python3                      # plain system python on every node, mapper only uses stdlib
STAGE="$HOME/.bank_dml/mr"               # hadoop -files does not like spaces in paths, so stage the scripts
mkdir -p "$STAGE" && cp "$PROJECT_ROOT"/part1_hadoop/*.py "$PROJECT_ROOT/data/raw/bank.csv" "$STAGE"/

echo "=============== 1. HDFS directory layout ==============="
hdfs dfs -rm -r -f -skipTrash /bank >/dev/null 2>&1 || true
hdfs dfs -mkdir -p /bank/raw /bank/processed /bank/mapreduce
hdfs dfs -ls /bank

echo "=============== 2. ingest bank.csv into HDFS ==============="
# 128 KB blocks (instead of the 128 MB default) so this small file is split into several blocks,
# the same way a multi-GB file would be split across a real cluster
hdfs dfs -D dfs.blocksize=131072 -put -f "$STAGE/bank.csv" /bank/raw/bank.csv
hdfs dfs -ls -h /bank/raw
echo "--- first 5 lines stored in HDFS"
hdfs dfs -head /bank/raw/bank.csv | head -5 || true
echo "--- line count read back from HDFS"
hdfs dfs -cat /bank/raw/bank.csv | wc -l

echo "=============== 3. how HDFS stored the file (blocks / replication) ==============="
hdfs fsck /bank/raw/bank.csv -files -blocks -locations 2>/dev/null | grep -E "bank.csv|blk_|Total blocks|Average block replication|Status"
hdfs dfs -stat "name=%n  size=%b bytes  blocksize=%o  replication=%r" /bank/raw/bank.csv
hdfs dfs -du -h /bank

echo "=============== 4. MapReduce job A: map-only cleaning (ETL) ==============="
hadoop jar "$STREAMING_JAR" \
  -D mapreduce.job.name="bank-clean" \
  -D mapreduce.job.reduces=0 \
  -files "$STAGE/clean_mapper.py" \
  -mapper "$PY clean_mapper.py" \
  -input /bank/raw/bank.csv \
  -output /bank/processed/bank_clean 2>&1 | grep -E "Running job|map [0-9]+% reduce|completed successfully|Launched map|Map input records|Map output records|Kept|Dropped|Number of splits" || true
hdfs dfs -ls /bank/processed/bank_clean
hdfs dfs -cat /bank/processed/bank_clean/part-00000 | head -3 || true

for KEY in job age_group month; do
  echo "=============== 5. MapReduce job B: subscription stats by $KEY ==============="
  hadoop jar "$STREAMING_JAR" \
    -D mapreduce.job.name="bank-stats-by-$KEY" \
    -D mapreduce.job.reduces=2 \
    -files "$STAGE/mapper.py,$STAGE/reducer.py" \
    -mapper "$PY mapper.py $KEY" \
    -combiner "$PY reducer.py --combine" \
    -reducer "$PY reducer.py" \
    -input /bank/raw/bank.csv \
    -output /bank/mapreduce/by_$KEY 2>&1 | grep -E "Running job|completed successfully|Launched map|Launched reduce|Map output records|Combine input records|Combine output records|Reduce input records|Reduce shuffle bytes|ValidRows|MalformedRows" || true
  echo "key | customers | subscribed | rate_% | avg_balance | avg_duration"
  hdfs dfs -cat /bank/mapreduce/by_$KEY/part-* | sort -t$'\t' -k4 -nr
done

echo "=============== 6. copy results back to local disk ==============="
mkdir -p "$PROJECT_ROOT/outputs/mapreduce"
for KEY in job age_group month; do
  hdfs dfs -cat /bank/mapreduce/by_$KEY/part-* | sort -t$'\t' -k4 -nr > "$PROJECT_ROOT/outputs/mapreduce/by_$KEY.tsv"
done
ls -l "$PROJECT_ROOT/outputs/mapreduce"
