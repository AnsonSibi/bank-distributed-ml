#!/usr/bin/env bash
# One-time set-up of the same single node stack on Google Colab (Ubuntu, root):
# Java 21, Hadoop 3.5.0 (HDFS + YARN), Hive 4.2.1 (HiveServer2 + Derby), PySpark 4.3.0
set -e
source /content/bank-distributed-ml/scripts/colab_env.sh
mkdir -p "$HADOOP_LOG_DIR" "$HADOOP_PID_DIR" "$HIVE_CONF_DIR"

apt-get -qq update >/dev/null && apt-get -qq install -y openjdk-21-jdk-headless >/dev/null
pip -q install pyspark==4.3.0 "pandas<3" pyhive thrift pure-sasl thrift-sasl seaborn

cd /opt
[ -d hadoop ] || { wget -q https://archive.apache.org/dist/hadoop/common/hadoop-3.5.0/hadoop-3.5.0.tar.gz; tar xzf hadoop-3.5.0.tar.gz; mv hadoop-3.5.0 hadoop; rm hadoop-3.5.0.tar.gz; }
[ -d hive ]   || { wget -q https://archive.apache.org/dist/hive/hive-4.2.1/apache-hive-4.2.1-bin.tar.gz; tar xzf apache-hive-4.2.1-bin.tar.gz; mv apache-hive-4.2.1-bin hive; rm apache-hive-4.2.1-bin.tar.gz; }

# same xml config as the local run, only the install paths differ
mkdir -p "$HADOOP_CONF_DIR"
cp -r "$HADOOP_HOME/etc/hadoop/." "$HADOOP_CONF_DIR/"
cp "$PROJECT_ROOT"/conf/hadoop/{core-site,hdfs-site,mapred-site,yarn-site}.xml "$HADOOP_CONF_DIR/"
sed -i "s#/opt/homebrew/opt/hadoop/libexec#$HADOOP_HOME#g" "$HADOOP_CONF_DIR/mapred-site.xml"
echo "export JAVA_HOME=$JAVA_HOME" >> "$HADOOP_CONF_DIR/hadoop-env.sh"
sed -e "s#__HOME__#/root#g" -e "s#/opt/homebrew/opt/hive/libexec/lib#$HIVE_HOME/lib#g" \
    "$PROJECT_ROOT/conf/hive/hive-site.xml.template" > "$HIVE_CONF_DIR/hive-site.xml"

hdfs namenode -format -force -nonInteractive >/dev/null 2>&1
hdfs --daemon start namenode; hdfs --daemon start datanode
yarn --daemon start resourcemanager; yarn --daemon start nodemanager
mapred --daemon start historyserver
sleep 10
hdfs dfs -mkdir -p /user/hive/warehouse /tmp/hive && hdfs dfs -chmod -R 777 /tmp/hive /user/hive
schematool -dbType derby -initSchema >/dev/null 2>&1
nohup hive --service hiveserver2 > "$HADOOP_LOG_DIR/hiveserver2.out" 2>&1 &
sleep 40
touch /content/.colab_ready
jps
