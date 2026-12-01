"""
Shared Spark code for parts 3, 4 and 5 so batch training and stream scoring
apply exactly the same transformations.

    from common.bank_features import get_spark, load_bank, add_features, build_preprocessing
"""
import os

from pyspark.ml import Pipeline
from pyspark.ml.feature import (OneHotEncoder, StandardScaler, StringIndexer,
                                VectorAssembler)
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HDFS = "hdfs://localhost:9000"
HDFS_RAW = f"{HDFS}/bank/raw/bank.csv"
LOCAL_RAW = os.path.join(PROJECT_ROOT, "data", "raw", "bank.csv")

# explicit schema: no extra pass over the data for inferSchema, and types are guaranteed
BANK_SCHEMA = StructType([
    StructField("age", IntegerType()), StructField("job", StringType()),
    StructField("marital", StringType()), StructField("education", StringType()),
    StructField("default", StringType()), StructField("balance", IntegerType()),
    StructField("housing", StringType()), StructField("loan", StringType()),
    StructField("contact", StringType()), StructField("day", IntegerType()),
    StructField("month", StringType()), StructField("duration", IntegerType()),
    StructField("campaign", IntegerType()), StructField("pdays", IntegerType()),
    StructField("previous", IntegerType()), StructField("poutcome", StringType()),
    StructField("y", StringType()),
])

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "poutcome", "age_group", "month"]
# 'duration' is only known after the call ended -> kept out of the realistic model (see part 3/4)
NUMERIC = ["age", "balance_log", "day", "campaign_capped", "previous_capped",
           "pdays_clean", "contacted_before", "month_num"]
LEAKY = ["duration_capped"]


def get_spark(app="bank-dml", master="local[*]", shuffle_partitions=8, extra=None):
    """SparkSession tuned for a small dataset on one machine.

    spark.sql.shuffle.partitions defaults to 200 which creates 200 tiny tasks for
    a 4.5k row dataset; 8 (= cores) is plenty. AQE coalesces partitions further.
    """
    b = (SparkSession.builder.appName(app).master(master)
         .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
         .config("spark.sql.adaptive.enabled", "true")
         .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
         .config("spark.driver.memory", "4g")
         .config("spark.ui.showConsoleProgress", "false")
         .config("spark.sql.session.timeZone", "UTC")
         .config("spark.hadoop.dfs.replication", "1"))     # single DataNode -> 1 replica (avoids under-replicated blocks)
    for k, v in (extra or {}).items():
        b = b.config(k, v)
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def hdfs_available(spark) -> bool:
    try:
        jvm = spark._jvm
        conf = spark._jsc.hadoopConfiguration()
        fs = jvm.org.apache.hadoop.fs.FileSystem.get(jvm.java.net.URI(HDFS), conf)
        return fs.exists(jvm.org.apache.hadoop.fs.Path("/bank/raw/bank.csv"))
    except Exception:
        return False


def load_bank(spark, prefer_hdfs=True) -> DataFrame:
    """Read the raw csv from HDFS (falls back to the local copy)."""
    path = HDFS_RAW if prefer_hdfs and hdfs_available(spark) else "file://" + LOCAL_RAW
    df = spark.read.csv(path, header=True, schema=BANK_SCHEMA)
    df.source_path = path
    return df


def add_features(df: DataFrame, caps: dict = None) -> DataFrame:
    """Feature engineering that does not need to be 'fitted' (safe for streaming).

    caps: upper limits for winsorising, computed once on the training data in part 3
          (defaults are the 99th percentiles of this dataset).
    """
    caps = caps or {"campaign": 16, "previous": 8, "duration": 1260}
    month_num = F.create_map(*[x for i, m in enumerate(MONTHS) for x in (F.lit(m), F.lit(i + 1))])
    return (df
            .withColumn("label", (F.col("y") == "yes").cast("double"))
            .withColumn("age_group", F.when(F.col("age") < 30, "18-29")
                        .when(F.col("age") < 40, "30-39").when(F.col("age") < 50, "40-49")
                        .when(F.col("age") < 60, "50-59").otherwise("60+"))
            .withColumn("month_num", month_num[F.col("month")].cast("int"))
            # signed log keeps the sign of overdrafts and squashes the long right tail
            .withColumn("balance_log", F.signum("balance") * F.log1p(F.abs("balance")))
            .withColumn("contacted_before", (F.col("pdays") != -1).cast("int"))
            # -1 means 'never contacted' - replace by 0 and let contacted_before carry that information
            .withColumn("pdays_clean", F.when(F.col("pdays") == -1, 0).otherwise(F.col("pdays")))
            .withColumn("campaign_capped", F.least(F.col("campaign"), F.lit(caps["campaign"])))
            .withColumn("previous_capped", F.least(F.col("previous"), F.lit(caps["previous"])))
            .withColumn("duration_capped", F.least(F.col("duration"), F.lit(caps["duration"]))))


def build_preprocessing(include_duration=False, scale=True):
    """Index + one-hot encode the categoricals, assemble (and optionally scale) the vector."""
    idx = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in CATEGORICAL]
    ohe = OneHotEncoder(inputCols=[f"{c}_idx" for c in CATEGORICAL],
                        outputCols=[f"{c}_ohe" for c in CATEGORICAL], handleInvalid="keep")
    numeric = NUMERIC + (LEAKY if include_duration else [])
    assembler = VectorAssembler(inputCols=[f"{c}_ohe" for c in CATEGORICAL] + numeric,
                                outputCol="features_raw" if scale else "features")
    stages = idx + [ohe, assembler]
    if scale:
        stages.append(StandardScaler(inputCol="features_raw", outputCol="features",
                                     withMean=False, withStd=True))
    return stages


def feature_names(df: DataFrame, col="features"):
    """Human readable name of every slot of an assembled vector column
    (read from the ML attribute metadata that VectorAssembler writes)."""
    # StandardScaler drops the slot names, so use the assembler output when it is there
    if col == "features" and "features_raw" in df.columns:
        col = "features_raw"
    meta = df.schema[col].metadata.get("ml_attr", {})
    slots = {}
    for group in meta.get("attrs", {}).values():
        for a in group:
            slots[a["idx"]] = a["name"]
    return [slots.get(i, f"f{i}") for i in range(meta.get("num_attrs", len(slots)))]
