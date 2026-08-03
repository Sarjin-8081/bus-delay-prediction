"""
Step 3: Join scheduled (GTFS static) vs actual (GTFS-RT) data and compute
delay_minutes - the ML target variable.

IMPORTANT (fixed after hitting memory issues on a laptop): parsing the
protobuf files happens in plain Python/pandas, but instead of handing that
pandas DataFrame directly to Spark via spark.createDataFrame() - which is
very slow and memory-heavy at millions of rows, since it serialises every
row one at a time across the Python/Java bridge - we write it to a Parquet
file on disk first, then have Spark READ that file. Spark is built to read
files fast; it is not built to ingest large in-memory Python objects
efficiently.
"""
from pathlib import Path
from datetime import datetime, UTC

import pandas as pd
from google.transit import gtfs_realtime_pb2
from pyspark.sql import functions as F

from spark_utils import get_spark_session, show_partition_info

RAW_RT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "gtfs_rt"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def parse_all_rt_files_to_parquet():
    pb_files = sorted(RAW_RT_DIR.glob("*.pb"))
    CHUNK_SIZE = 20
    chunk_out_dir = PROCESSED_DIR / "actual_positions_raw_chunks"
    chunk_out_dir.mkdir(exist_ok=True)

    for i in range(0, len(pb_files), CHUNK_SIZE):
        chunk_files = pb_files[i:i + CHUNK_SIZE]
        records = []
        for pb_file in chunk_files:
            feed = gtfs_realtime_pb2.FeedMessage()
            feed.ParseFromString(pb_file.read_bytes())
            for entity in feed.entity:
                if not entity.HasField("vehicle"):
                    continue
                v = entity.vehicle
                if not v.trip.trip_id:
                    continue
                records.append({
                    "trip_id": v.trip.trip_id,
                    "route_id": v.trip.route_id,
                    "vehicle_id": v.vehicle.id,
                    "latitude": v.position.latitude,
                    "longitude": v.position.longitude,
                    "timestamp": datetime.fromtimestamp(v.timestamp, UTC) if v.timestamp else None,
                    "current_stop_sequence": v.current_stop_sequence,
                })

        if not records:
            continue

        chunk_df = pd.DataFrame(records)
        chunk_df["timestamp"] = pd.to_datetime(chunk_df["timestamp"], utc=True).dt.tz_localize(None).astype("datetime64[us]")
        chunk_df.to_parquet(chunk_out_dir / ("chunk_" + str(i).zfill(5) + ".parquet"), index=False)

        print("  Parsed chunk " + str(i // CHUNK_SIZE + 1) + "/" + str((len(pb_files) - 1) // CHUNK_SIZE + 1)
              + " (" + str(len(chunk_files)) + " files, " + str(len(records)) + " records)")

    return chunk_out_dir


def build_delay_dataset():
    spark = get_spark_session()

    print("Parsing .pb files to Parquet chunks (memory-safe, chunked)...")
    chunks_dir = parse_all_rt_files_to_parquet()

    print("Loading all chunks into Spark...")
    actual_df = spark.read.parquet(str(chunks_dir)).repartition(8)
    actual_df.cache()
    show_partition_info(actual_df, "actual positions")

    scheduled_df = spark.read.parquet(str(PROCESSED_DIR / "stop_times_scheduled"))

    joined = actual_df.join(
        scheduled_df,
        (actual_df.trip_id == scheduled_df.trip_id)
        & (actual_df.current_stop_sequence == scheduled_df.stop_sequence),
        how="inner",
    )

    joined = joined.withColumn(
        "scheduled_seconds",
        F.split(scheduled_df.arrival_time, ":")[0].cast("int") * 3600
        + F.split(scheduled_df.arrival_time, ":")[1].cast("int") * 60
        + F.split(scheduled_df.arrival_time, ":")[2].cast("int"),
    )
    joined = joined.withColumn(
        "actual_seconds",
        F.hour("timestamp") * 3600 + F.minute("timestamp") * 60 + F.second("timestamp"),
    )
    joined = joined.withColumn(
        "delay_minutes",
        (F.col("actual_seconds") - F.col("scheduled_seconds")) / 60.0,
    )

    joined = joined.filter((F.col("delay_minutes") > -60) & (F.col("delay_minutes") < 180))

    show_partition_info(joined, "joined delay dataset")
    joined.select(
        actual_df["trip_id"], actual_df["route_id"], "vehicle_id", "current_stop_sequence",
        "scheduled_seconds", "actual_seconds", "delay_minutes",
    ).write.mode("overwrite").parquet(str(PROCESSED_DIR / "delay_dataset"))

    print("Wrote processed delay dataset -> data/processed/delay_dataset")
    return joined


if __name__ == "__main__":
    build_delay_dataset()