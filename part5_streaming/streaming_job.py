"""
Part 5 - real-time scoring of the call-centre feed with Spark Structured Streaming.

Reads csv chunk files as they land in an input directory (HDFS or local),
applies the same feature engineering + saved MLlib pipeline as Part 4, and
maintains three streaming outputs:

  1. scored leads  (append)  - every customer with p(subscribe) and call_first flag -> parquet sink
  2. hourly KPIs   (update)  - 1 hour TUMBLING event-time window with a 15 min watermark
  3. job trends    (update)  - 1 hour SLIDING window every 30 min, per job

Run the producer in another terminal:
    python part5_streaming/stream_producer.py --delay 5
    python part5_streaming/streaming_job.py --input hdfs://localhost:9000/bank/stream/input
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pyspark.ml import PipelineModel                         # noqa: E402
from pyspark.ml.functions import vector_to_array             # noqa: E402
from pyspark.sql import functions as F                       # noqa: E402
from pyspark.sql.types import StringType, StructField, StructType, TimestampType  # noqa: E402

from common.bank_features import BANK_SCHEMA, add_features, get_spark  # noqa: E402

# same columns as the batch data + an id and the event time of the call
STREAM_SCHEMA = StructType([StructField("customer_id", StringType())] + list(BANK_SCHEMA.fields)
                           + [StructField("event_time", TimestampType())])


def build_streams(spark, input_dir, model_dir=None, caps=None, threshold=None):
    model_dir = model_dir or "file://" + os.path.join(ROOT, "models", "best_model")
    meta = json.load(open(os.path.join(ROOT, "models", "best_model_meta.json")))
    caps = caps or json.load(open(os.path.join(ROOT, "outputs", "caps.json")))
    threshold = threshold or meta["threshold"]
    model = PipelineModel.load(model_dir)

    events = (spark.readStream
              .schema(STREAM_SCHEMA)
              .option("header", True)
              .option("maxFilesPerTrigger", 1)          # one chunk file = one micro-batch
              .csv(input_dir))

    scored = (model.transform(add_features(events, caps))      # MLlib pipeline works on a streaming DataFrame
              .withColumn("p_subscribe", vector_to_array("probability")[1])
              .withColumn("call_first", (F.col("p_subscribe") >= threshold).cast("int"))
              .select("customer_id", "event_time", "age", "job", "month", "poutcome",
                      "label", "p_subscribe", "call_first"))

    hourly = (scored.withWatermark("event_time", "15 minutes")
              .groupBy(F.window("event_time", "1 hour"))
              .agg(F.count("*").alias("calls"),
                   F.sum("label").alias("actual_yes"),
                   F.round(F.sum("p_subscribe"), 1).alias("expected_yes"),
                   F.sum("call_first").alias("flagged"),
                   F.sum(F.col("call_first") * F.col("label")).alias("flagged_and_yes")))

    job_trend = (scored.withWatermark("event_time", "15 minutes")
                 .groupBy(F.window("event_time", "1 hour", "30 minutes"), "job")
                 .agg(F.count("*").alias("calls"), F.round(F.avg("p_subscribe"), 3).alias("avg_score"),
                      F.sum("label").alias("actual_yes")))
    return scored, hourly, job_trend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(ROOT, "data", "stream_input"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "stream"))
    ap.add_argument("--seconds", type=int, default=150, help="how long to run")
    args = ap.parse_args()

    spark = get_spark("part5-streaming", shuffle_partitions=4)
    scored, hourly, job_trend = build_streams(spark, args.input)

    q1 = (scored.writeStream.format("parquet").outputMode("append")
          .option("path", f"{args.out}/scored_leads").option("checkpointLocation", f"{args.out}/_chk/scored")
          .trigger(processingTime="5 seconds").start())
    q2 = (hourly.writeStream.format("console").outputMode("update").option("truncate", False)
          .option("checkpointLocation", f"{args.out}/_chk/hourly").trigger(processingTime="5 seconds").start())
    q3 = (job_trend.writeStream.format("console").outputMode("update").option("numRows", 10)
          .option("checkpointLocation", f"{args.out}/_chk/jobs").trigger(processingTime="5 seconds").start())
    spark.streams.awaitAnyTermination(args.seconds)
    for q in (q1, q2, q3):
        print(q.name, json.dumps(q.lastProgress, indent=1, default=str)[:600])
        q.stop()


if __name__ == "__main__":
    main()
