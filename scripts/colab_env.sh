# environment for Google Colab (written to mirror scripts/env.sh)
export PROJECT_ROOT=/content/bank-distributed-ml
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
export HADOOP_HOME=/opt/hadoop
export HADOOP_CONF_DIR=/opt/hadoop-conf
export HADOOP_LOG_DIR=/root/.bank_dml/logs
export HADOOP_PID_DIR=/root/.bank_dml/pids
export HIVE_HOME=/opt/hive
export HIVE_CONF_DIR=/root/.bank_dml/conf/hive
export HDFS_NAMENODE_USER=root HDFS_DATANODE_USER=root YARN_RESOURCEMANAGER_USER=root YARN_NODEMANAGER_USER=root
export PATH="$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$HIVE_HOME/bin:$PATH"
export PYSPARK_PYTHON=python3
