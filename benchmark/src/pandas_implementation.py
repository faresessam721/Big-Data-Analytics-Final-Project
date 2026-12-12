from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from common import STANDARD_OUTPUT_COLUMNS


def run_pandas_aggregation(
    input_path: Path,
    output_path: Path,
    timestamp_col: str = "pickup_datetime",
    duration_col: str = "trip_duration",
) -> pd.DataFrame:
    """Aggregate trip count, total duration, and average duration by weekday and hour."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(
        input_path,
        usecols=[timestamp_col, duration_col],
        parse_dates=[timestamp_col],
    )

    df["pickup_weekday"] = df[timestamp_col].dt.day_of_week.astype("int64")
    df["pickup_hour"] = df[timestamp_col].dt.hour.astype("int64")

    grouped = (
        df.groupby(["pickup_weekday", "pickup_hour"], as_index=False)
        .agg(
            trip_count=(duration_col, "count"),
            total_duration_seconds=(duration_col, "sum"),
        )
    )
    grouped["avg_duration_seconds"] = (
        grouped["total_duration_seconds"] / grouped["trip_count"]
    )
    grouped = grouped.sort_values(
        ["pickup_weekday", "pickup_hour"], ascending=[True, True]
    )[STANDARD_OUTPUT_COLUMNS]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(output_path, index=False, lineterminator="\n")
    return grouped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Pandas aggregation on prepared NYC Taxi CSV input."
    )
    parser.add_argument("--input", required=True, help="Path to benchmark CSV input file.")
    parser.add_argument("--output", required=True, help="Path to write standardized output CSV.")
    parser.add_argument("--timestamp-col", default="pickup_datetime", help="Timestamp column name.")
    parser.add_argument("--duration-col", default="trip_duration", help="Duration column name.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = run_pandas_aggregation(
            input_path=Path(args.input),
            output_path=Path(args.output),
            timestamp_col=args.timestamp_col,
            duration_col=args.duration_col,
        )
    except Exception as exc:
        print(f"[ERROR] Pandas implementation failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Pandas aggregation completed: {len(result)} weekday/hour groups -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
