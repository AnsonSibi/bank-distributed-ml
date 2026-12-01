# source this before running any hadoop / hive / spark command
# usage: source scripts/env.sh
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export JAVA_HOME="${JAVA_HOME_OVERRIDE:-/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home}"
export HADOOP_HOME=/opt/homebrew/opt/hadoop/libexec
export HADOOP_CONF_DIR="$PROJECT_ROOT/conf/hadoop"
export HADOOP_LOG_DIR="$HOME/.bank_dml/logs"
export HADOOP_PID_DIR="$HOME/.bank_dml/pids"
export HIVE_HOME=/opt/homebrew/opt/hive/libexec
export PATH="$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$HIVE_HOME/bin:$PROJECT_ROOT/.venv/bin:$PATH"
export PYSPARK_PYTHON="$PROJECT_ROOT/.venv/bin/python"
export HADOOP_ROOT_LOGGER="${HADOOP_ROOT_LOGGER:-INFO,console}"
mkdir -p "$HADOOP_LOG_DIR" "$HADOOP_PID_DIR"

# hive: render the config template with the real home path (schematool does not expand ${env:..})
export HIVE_CONF_DIR="$HOME/.bank_dml/conf/hive"
mkdir -p "$HIVE_CONF_DIR"
sed "s#__HOME__#$HOME#g" "$PROJECT_ROOT/conf/hive/hive-site.xml.template" > "$HIVE_CONF_DIR/hive-site.xml"
# beeline uses jline; without a real terminal (scripts / notebooks) force the dumb terminal
export HADOOP_CLIENT_OPTS="${HADOOP_CLIENT_OPTS:-} -Dorg.jline.terminal.dumb=true -Dorg.jline.terminal.provider=dumb"
