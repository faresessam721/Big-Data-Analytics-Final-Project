#!/usr/bin/env python3
"""Hadoop Streaming Mapper for NYC Taxi Demand & Trip Duration Analysis.

Reads normalized CSV lines from stdin, extracts (pickup_weekday, pickup_hour)
from pickup_datetime where Monday=0..Sunday=6 and hour=0..23, and emits:
    <weekday>,<hour>\t1,<trip_duration>
"""

from __future__ import annotations

import csv
import io
import os
import sys
from datetime import datetime


def parse_weekday_hour(ts_str: str) -> tuple[int, int]:
    """Parse ISO-like timestamp string into (weekday 0..6, hour 0..23)."""
    ts_clean = ts_str.strip()
    if len(ts_clean) >= 19:
        # Fast path for normalized 'YYYY-MM-DD HH:MM:SS' format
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
    return dt.weekday(), dt.hour


def main() -> int:
    ts_idx = int(os.environ.get("TAXI_TS_COL_INDEX", "1"))
    dur_idx = int(os.environ.get("TAXI_DUR_COL_INDEX", "2"))

    stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n")

    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue

        if '"' in line:
            parts = next(csv.reader([line]))
        else:
            parts = line.split(",")

        if len(parts) <= max(ts_idx, dur_idx):
            continue

        ts_val = parts[ts_idx].strip()
        dur_val = parts[dur_idx].strip()

        # Skip CSV header regardless of which Hadoop input split receives it
        if ts_val == "pickup_datetime" or dur_val == "trip_duration":
            continue

        weekday, hour = parse_weekday_hour(ts_val)
        duration_num = float(dur_val)
        duration_str = str(int(duration_num)) if duration_num.is_integer() else str(duration_num)
        stdout.write(f"{weekday:d},{hour:02d}\t1,{duration_str}\n")

    stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
