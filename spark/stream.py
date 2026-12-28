"""
Spark Structured Streaming consumer.

Kafka topic -> parse JSON -> saved MLlib pipeline (same pre-processing as training)
-> predictions -> Parquet files that the dashboard reads every few seconds.
"""
import os

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from common import EVENT_SCHEMA, MODEL_DIR, OUTPUT_DIR, spark_session

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
TOPIC = os.getenv("KAFKA_TOPIC", "machine-sensors")
TRIGGER = os.getenv("TRIGGER_INTERVAL", "3 seconds")
# SOURCE=file reads JSON files from a folder instead of Kafka (handy for debugging)
SOURCE = os.getenv("SOURCE", "kafka")

PRED_PATH = os.path.join(OUTPUT_DIR, "predictions")
CHECKPOINT = os.path.join(OUTPUT_DIR, "checkpoints", "predictions")

OUT_COLS = ["event_time", "processed_at", "machine_id", "udi", "type",
            "air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min",
            "temp_diff_k", "power_w", "failure_probability", "prediction",
            "label", "failure_type", "kafka_partition", "kafka_offset"]


def read_events(spark):
    if SOURCE == "file":
        src = os.getenv("FILE_SOURCE_DIR", "/app/data/incoming")
        return (spark.readStream.schema(EVENT_SCHEMA).json(src)
                .withColumn("kafka_partition", F.lit(-1))
                .withColumn("kafka_offset", F.lit(-1).cast("long")))

    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", BOOTSTRAP)
           .option("subscribe", TOPIC)
           .option("startingOffsets", "earliest")
           .option("failOnDataLoss", "false")
           .option("maxOffsetsPerTrigger", 1000)
           .load())
    return (raw.select(F.from_json(F.col("value").cast("string"), EVENT_SCHEMA).alias("e"),
                       F.col("partition").alias("kafka_partition"),
                       F.col("offset").alias("kafka_offset"))
            .select("e.*", "kafka_partition", "kafka_offset"))


def main():
    spark = spark_session("pm-stream", with_kafka=(SOURCE == "kafka"))
    model = PipelineModel.load(MODEL_DIR)
    print(f"model loaded from {MODEL_DIR}; reading from {SOURCE}", flush=True)

    events = (read_events(spark)
              .withColumn("event_time", F.to_timestamp("event_time"))
              .dropna(subset=["rpm", "torque_nm", "air_temp_k",
                              "process_temp_k", "tool_wear_min", "type"]))

    preds = (model.transform(events)
             .withColumn("failure_probability",
                         F.round(vector_to_array("probability")[1], 4))
             .withColumn("prediction", F.col("prediction").cast("int"))
             .withColumn("processed_at", F.current_timestamp())
             .withColumn("power_w", F.round("power_w", 1))
             .withColumn("temp_diff_k", F.round("temp_diff_k", 2))
             .select(*OUT_COLS))

    def write_batch(batch_df, batch_id):
        batch_df = batch_df.persist()
        n = batch_df.count()
        if n:
            batch_df.coalesce(1).write.mode("append").parquet(PRED_PATH)
            alerts = batch_df.filter("prediction = 1").count()
            print(f"--- batch {batch_id}: {n} records, {alerts} failure alerts", flush=True)
            batch_df.select("machine_id", "type", "rpm", "torque_nm", "tool_wear_min",
                            "failure_probability", "prediction", "label") \
                .show(5, truncate=False)
        batch_df.unpersist()

    query = (preds.writeStream
             .foreachBatch(write_batch)
             .option("checkpointLocation", CHECKPOINT)
             .trigger(processingTime=TRIGGER)
             .start())
    print("streaming query started - Spark UI at http://localhost:4040", flush=True)
    query.awaitTermination()


if __name__ == "__main__":
    main()
