"""PySpark DataFrame reference implementation for NYC Taxi demand & duration analysis."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

STANDARD_OUTPUT_COLUMNS = [
    "pickup_weekday",
    "pickup_hour",
    "trip_count",
    "total_duration_seconds",
    "avg_duration_seconds",
]


def run_dataframe_aggregation(
    input_path: Path,
    output_path: Path,
    master: str = "local[*]",
    driver_memory: str = "4g",
    shuffle_partitions: int = 8,
    timezone_name: str = "UTC",
    timestamp_col: str = "pickup_datetime",
    duration_col: str = "trip_duration",
) -> list[tuple[int, int, int, float, float]]:
    """Run PySpark DataFrame groupBy/agg analysis and write standardized CSV output."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    spark = (
        SparkSession.builder.appName("Member7_PySpark_DataFrame_Benchmark")
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.session.timeZone", timezone_name)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        df = spark.read.csv(str(input_path), header=True, inferSchema=False)

        # Align Spark's dayofweek() (1=Sunday..7=Saturday) to Monday=0..Sunday=6.
        ts_col = F.to_timestamp(F.col(timestamp_col), "yyyy-MM-dd HH:mm:ss")
        agg_df = (
            df.select(
                ((F.dayofweek(ts_col) + F.lit(5)) % F.lit(7)).cast("int").alias("pickup_weekday"),
                F.hour(ts_col).cast("int").alias("pickup_hour"),
                F.col(duration_col).cast("double").alias("_dur"),
            )
            .groupBy("pickup_weekday", "pickup_hour")
            .agg(
                F.count("*").alias("trip_count"),
                F.sum("_dur").alias("total_duration_seconds"),
            )
            .withColumn(
                "avg_duration_seconds",
                F.col("total_duration_seconds") / F.col("trip_count"),
            )
            .orderBy("pickup_weekday", "pickup_hour")
        )

        rows = [
            (
                int(r["pickup_weekday"]),
                int(r["pickup_hour"]),
                int(r["trip_count"]),
                float(r["total_duration_seconds"]),
                float(r["avg_duration_seconds"]),
            )
            for r in agg_df.collect()
        ]
    finally:
        spark.stop()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(STANDARD_OUTPUT_COLUMNS)
        for weekday, hour, count, total_dur, avg_dur in rows:
            total_out = int(total_dur) if float(total_dur).is_integer() else total_dur
            writer.writerow([weekday, hour, count, total_out, avg_dur])

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PySpark DataFrame aggregation on prepared NYC Taxi CSV input."
    )
    parser.add_argument("--input", required=True, help="Path to benchmark CSV input file.")
    parser.add_argument("--output", required=True, help="Path to write standardized output CSV.")
    parser.add_argument("--master", default="local[*]", help="Spark master URL.")
    parser.add_argument("--driver-memory", default="4g", help="Spark driver memory.")
    parser.add_argument("--shuffle-partitions", type=int, default=8, help="Spark SQL shuffle partitions.")
    parser.add_argument("--timezone", default="UTC", help="Spark SQL session timezone.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        rows = run_dataframe_aggregation(
            input_path=Path(args.input),
            output_path=Path(args.output),
            master=args.master,
            driver_memory=args.driver_memory,
            shuffle_partitions=args.shuffle_partitions,
            timezone_name=args.timezone,
        )
    except Exception as exc:
        print(f"[ERROR] PySpark DataFrame implementation failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"PySpark DataFrame aggregation completed: {len(rows)} weekday/hour groups -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
