"""
Shared SparkSession builder.

Centralising this in one place means every script uses identical Spark
settings, and you only have to document/justify your config once in the
report (cite this file + config/spark_config.yaml).
"""
import os
import yaml
from pathlib import Path
from pyspark.sql import SparkSession

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "spark_config.yaml"

# Redirect Spark's local temp/shuffle storage to a drive with more free
# space (Windows C: drive often has limited room; D: or another drive with
# more headroom avoids "not enough space on disk" errors during joins).
SPARK_LOCAL_DIRS = "D:\\spark_tmp"
os.makedirs(SPARK_LOCAL_DIRS, exist_ok=True)


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def get_spark_session():
    cfg = load_config()

    spark = (
        SparkSession.builder
        .appName(cfg["app_name"])
        .master(cfg["master"])
        .config("spark.driver.memory", cfg["driver_memory"])
        .config("spark.executor.memory", cfg["executor_memory"])
        .config("spark.sql.shuffle.partitions", cfg["default_shuffle_partitions"])
        .config("spark.local.dir", SPARK_LOCAL_DIRS)
        .config(
            "spark.sql.autoBroadcastJoinThreshold",
            cfg["broadcast_join_threshold_mb"] * 1024 * 1024,
        )
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")
    return spark


def show_partition_info(df, label="DataFrame"):
    n_partitions = df.rdd.getNumPartitions()
    print("[" + label + "] partitions: " + str(n_partitions) + ", rows: " + str(df.count()))
    return n_partitions