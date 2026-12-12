"""PySpark RDD reference implementation for NYC Taxi demand & trip duration analysis."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime
from pathlib import Path

from pyspark import SparkConf, SparkContext

STANDARD_OUTPUT_COLUMNS = [
    "pickup_weekday",
    "pickup_hour",
    "trip_count",
    "total_duration_seconds",
    "avg_duration_seconds",
]


def _parse_row(line: str, ts_idx: int, dur_idx: int) -> tuple[tuple[int, int], tuple[int, float]]:
    if '"' in line:
        parts = next(csv.reader([line]))
    else:
        parts = line.split(",")

    ts_clean = parts[ts_idx].strip()
    if len(ts_clean) >= 19:
        dt = datetime(
            int(ts_clean[0:4]),
            int(ts_clean[5:7]),
            int(ts_clean[8:10]),
            int(ts_clean[11:13]),
            int(ts_clean[14:16]),
            int(ts_clean[17:19]),
        )
    else:
        dt = datetime.fromisoformat(ts_clean)

    return (dt.weekday(), dt.hour), (1, float(parts[dur_idx].strip()))


def _read_header_indices(
    input_path: Path, timestamp_col: str = "pickup_datetime", duration_col: str = "trip_duration"
) -> tuple[str, int, int]:
    """Read CSV header directly from disk so Spark avoids take(1)/first() worker resets."""
    target = input_path
    if input_path.is_dir():
        candidates = sorted(p for p in input_path.iterdir() if p.is_file() and not p.name.startswith("_"))
        if not candidates:
            raise FileNotFoundError(f"No input files found in directory: {input_path}")
        target = candidates[0]

    with target.open("r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\r\n")

    header_cols = [c.strip() for c in next(csv.reader([header]))]
    return header, header_cols.index(timestamp_col), header_cols.index(duration_col)


def run_rdd_aggregation(
    input_path: Path,
    output_path: Path,
    master: str = "local[*]",
    driver_memory: str = "4g",
    timestamp_col: str = "pickup_datetime",
    duration_col: str = "trip_duration",
) -> list[tuple[int, int, int, float, float]]:
    """Run MapReduce-style RDD transformations and write standardized CSV output."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    header, ts_idx, dur_idx = _read_header_indices(input_path, timestamp_col, duration_col)

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    conf = (
        SparkConf()
        .setAppName("Member7_PySpark_RDD_Benchmark")
        .setMaster(master)
        .set("spark.driver.memory", driver_memory)
    )
    sc = SparkContext.getOrCreate(conf=conf)
    sc.setLogLevel("ERROR")

    try:
        lines = sc.textFile(str(input_path))
        aggregated = (
            lines.filter(lambda line: line and line != header)
            .map(lambda line: _parse_row(line, ts_idx, dur_idx))
            .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
            .map(
                lambda kv: (
                    kv[0][0],
                    kv[0][1],
                    kv[1][0],
                    kv[1][1],
                    kv[1][1] / kv[1][0],
                )
            )
            .sortBy(lambda row: (row[0], row[1]))
            .collect()
        )
    finally:
        sc.stop()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(STANDARD_OUTPUT_COLUMNS)
        for weekday, hour, count, total_dur, avg_dur in aggregated:
            total_out = int(total_dur) if float(total_dur).is_integer() else total_dur
            writer.writerow([weekday, hour, count, total_out, avg_dur])

    return aggregated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PySpark RDD aggregation on prepared NYC Taxi CSV input."
    )
    parser.add_argument("--input", required=True, help="Path to benchmark CSV input file.")
    parser.add_argument("--output", required=True, help="Path to write standardized output CSV.")
    parser.add_argument("--master", default="local[*]", help="Spark master URL.")
    parser.add_argument("--driver-memory", default="4g", help="Spark driver memory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        rows = run_rdd_aggregation(
            input_path=Path(args.input),
            output_path=Path(args.output),
            master=args.master,
            driver_memory=args.driver_memory,
        )
    except Exception as exc:
        print(f"[ERROR] PySpark RDD implementation failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"PySpark RDD aggregation completed: {len(rows)} weekday/hour groups -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
