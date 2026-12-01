#!/usr/bin/env bash
# stops HiveServer2 and the single node Hadoop cluster
source "$(dirname "$0")/env.sh"
[ -f "$HADOOP_PID_DIR/hiveserver2.pid" ] && kill "$(cat "$HADOOP_PID_DIR/hiveserver2.pid")" 2>/dev/null && rm -f "$HADOOP_PID_DIR/hiveserver2.pid"
mapred --daemon stop historyserver
yarn --daemon stop nodemanager
yarn --daemon stop resourcemanager
hdfs --daemon stop datanode
hdfs --daemon stop namenode
jps
