#!/usr/bin/env bash
# starts a single node (pseudo distributed) Hadoop cluster without ssh:
#   HDFS  : NameNode + DataNode            (web ui http://localhost:9870)
#   YARN  : ResourceManager + NodeManager  (web ui http://localhost:8088)
#   MapReduce JobHistory server            (web ui http://localhost:19888)
# first run only:  FORMAT=1 bash scripts/start_cluster.sh
source "$(dirname "$0")/env.sh"
if [ "${FORMAT:-0}" = "1" ]; then hdfs namenode -format -force -nonInteractive; fi
hdfs --daemon start namenode
hdfs --daemon start datanode
yarn --daemon start resourcemanager
yarn --daemon start nodemanager
mapred --daemon start historyserver
for i in $(seq 1 30); do
  hdfs dfsadmin -safemode get 2>/dev/null | grep -q OFF && break; sleep 2
done
jps
