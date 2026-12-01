#!/usr/bin/env bash
# starts HiveServer2 in the background (thrift on localhost:10000, web ui on :10002)
source "$(dirname "$0")/env.sh"
export JAVA_HOME=/opt/homebrew/opt/openjdk@21
export HADOOP_HEAPSIZE_MAX=2g          # Hive local mode runs MapReduce inside this JVM
mkdir -p "$HOME/.bank_dml/logs"
if lsof -iTCP:10000 -sTCP:LISTEN >/dev/null 2>&1; then echo "HiveServer2 already running"; exit 0; fi
nohup hive --service hiveserver2 > "$HOME/.bank_dml/logs/hiveserver2.out" 2>&1 &
echo $! > "$HOME/.bank_dml/pids/hiveserver2.pid"
for i in $(seq 1 60); do
  lsof -iTCP:10000 -sTCP:LISTEN >/dev/null 2>&1 && { echo "HiveServer2 is up on localhost:10000"; exit 0; }
  sleep 3
done
echo "HiveServer2 did not start, see ~/.bank_dml/logs/hiveserver2.out"; exit 1
