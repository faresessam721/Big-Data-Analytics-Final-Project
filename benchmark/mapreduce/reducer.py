#!/usr/bin/env python3
"""Hadoop Streaming Combiner and Reducer for NYC Taxi Demand & Trip Duration Analysis.

In Combiner mode (--combiner):
    Sums partial counts and partial trip durations per (weekday, hour) key and emits:
        <weekday>,<hour>\t<partial_count>,<partial_duration_sum>
    NOTE: Averages are NEVER computed in the Combiner.

In Reducer mode (default):
    Sums counts and durations per (weekday, hour) key, computes
    avg_duration_seconds = total_duration_seconds / trip_count, and emits CSV rows:
        <weekday>,<hour>,<trip_count>,<total_duration_seconds>,<avg_duration_seconds>
"""

from __future__ import annotations

import argparse
import io
import sys


def emit_key_result(
    stdout: io.TextIOWrapper,
    key: str,
    count_sum: int,
    duration_sum: float,
    combiner_mode: bool,
) -> None:
    """Write either partial aggregation (combiner) or final CSV metrics (reducer)."""
    dur_str = str(int(duration_sum)) if float(duration_sum).is_integer() else f"{duration_sum:.6f}"
    if combiner_mode:
        stdout.write(f"{key}\t{count_sum},{dur_str}\n")
        return

    weekday_str, hour_str = key.split(",", 1)
    avg_duration = duration_sum / count_sum
    stdout.write(
        f"{int(weekday_str)},{int(hour_str)},{count_sum},{dur_str},{avg_duration:.10f}\n"
    )


def process_stream(combiner_mode: bool = False) -> None:
    """Stream sorted key-value pairs from stdin and aggregate consecutive identical keys."""
    stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n")

    current_key: str | None = None
    count_acc = 0
    duration_acc = 0.0

    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue

        key_part, val_part = line.split("\t", 1)
        count_str, dur_str = val_part.split(",", 1)
        partial_count = int(count_str)
        partial_dur = float(dur_str)

        if key_part == current_key:
            count_acc += partial_count
            duration_acc += partial_dur
        else:
            if current_key is not None:
                emit_key_result(stdout, current_key, count_acc, duration_acc, combiner_mode)
            current_key = key_part
            count_acc = partial_count
            duration_acc = partial_dur

    if current_key is not None:
        emit_key_result(stdout, current_key, count_acc, duration_acc, combiner_mode)

    stdout.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hadoop Streaming Combiner/Reducer for NYC Taxi aggregation."
    )
    parser.add_argument(
        "--combiner",
        action="store_true",
        help="Run in Combiner mode (emit partial count and sum without computing averages).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    process_stream(combiner_mode=args.combiner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
