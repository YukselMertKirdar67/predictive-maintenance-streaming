"""Shared settings and helpers for the training and streaming jobs."""
import os
from pyspark.sql import SparkSession
from pyspark.sql.types import (StructType, StructField, StringType,
                               DoubleType, IntegerType)

DATA_DIR = os.getenv("DATA_DIR", "/app/data")
MODEL_DIR = os.getenv("MODEL_DIR", "/app/models/failure_model")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/app/output")

RAW_CSV = os.path.join(DATA_DIR, "ai4i2020.csv")
STREAM_CSV = os.path.join(DATA_DIR, "stream_part.csv")   # held-out rows the producer replays

# Original column name -> clean snake_case name
RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "label",
}
# These columns reveal the failure directly (data leakage) -> never used as features
LEAKY = ["TWF", "HDF", "PWF", "OSF", "RNF"]

NUMERIC = ["air_temp_k", "process_temp_k", "rpm", "torque_nm", "tool_wear_min"]

# Schema of one Kafka message (JSON) sent by the producer
EVENT_SCHEMA = StructType([
    StructField("event_time", StringType()),
    StructField("machine_id", StringType()),
    StructField("udi", IntegerType()),
    StructField("product_id", StringType()),
    StructField("type", StringType()),
    StructField("air_temp_k", DoubleType()),
    StructField("process_temp_k", DoubleType()),
    StructField("rpm", DoubleType()),
    StructField("torque_nm", DoubleType()),
    StructField("tool_wear_min", DoubleType()),
    StructField("label", IntegerType()),        # true value, only used to score the model live
    StructField("failure_type", StringType()),  # for the dashboard only, never a feature
])


def spark_session(app_name, with_kafka=False):
    builder = (SparkSession.builder.appName(app_name)
               .master(os.getenv("SPARK_MASTER", "local[*]"))
               .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "2g"))
               .config("spark.sql.shuffle.partitions", "4")
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.ui.port", "4040")
               .config("spark.ui.showConsoleProgress", "false"))
    if with_kafka:
        builder = (builder
                   .config("spark.jars.packages",
                           "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3")
                   .config("spark.jars.ivy", os.getenv("IVY_DIR", "/root/.ivy2")))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
