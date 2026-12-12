"""Inspect a Parquet dataset's files, schema, row count, and target columns.

Read-only inspection using PyArrow metadata and streaming batches so the full
dataset does not need to be loaded into memory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from common import load_config, resolve_path


def find_parquet_files(input_path: Path) -> list[Path]:
    """Return sorted Parquet files under a file or directory path."""
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {input_path}")
    if input_path.is_file():
        return [input_path]
    files = sorted(
        p for p in input_path.rglob("*.parquet") if p.is_file()
    )
    if not files:
        raise FileNotFoundError(f"No .parquet files found under: {input_path}")
    return files


def inspect_parquet_dataset(
    input_path: Path,
    timestamp_col: str = "pickup_datetime",
    duration_col: str = "trip_duration",
) -> dict[str, Any]:
    """Inspect Parquet schema, file sizes, row count, and selected columns."""
    parquet_files = find_parquet_files(input_path)

    file_details = []
    total_size_bytes = 0
    total_rows_meta = 0
    for fpath in parquet_files:
        size_bytes = fpath.stat().st_size
        total_size_bytes += size_bytes
        pf = pq.ParquetFile(fpath)
        num_rows = pf.metadata.num_rows
        total_rows_meta += num_rows
        file_details.append(
            {
                "name": fpath.name,
                "path": str(fpath),
                "size_bytes": size_bytes,
                "size_mib": round(size_bytes / (1024 * 1024), 2),
                "num_rows": num_rows,
            }
        )

    dataset = ds.dataset(parquet_files, format="parquet")
    schema = dataset.schema
    schema_fields = [
        {
            "name": field.name,
            "type": str(field.type),
            "nullable": field.nullable,
        }
        for field in schema
    ]

    column_names = set(schema.names)
    missing_cols = [c for c in (timestamp_col, duration_col) if c not in column_names]
    if missing_cols:
        raise KeyError(
            f"Missing required column(s): {missing_cols}. "
            f"Available columns: {list(schema.names)}"
        )

    # Stream only the two analytical columns to verify nulls and min/max without high RAM usage.
    ts_nulls = 0
    dur_nulls = 0
    ts_min = None
    ts_max = None
    dur_min = None
    dur_max = None
    streamed_rows = 0

    scanner = dataset.scanner(
        columns=[timestamp_col, duration_col],
        batch_size=65536,
    )
    for batch in scanner.to_batches():
        streamed_rows += batch.num_rows
        ts_arr = batch.column(timestamp_col)
        dur_arr = batch.column(duration_col)

        ts_nulls += ts_arr.null_count
        dur_nulls += dur_arr.null_count

        ts_mm = pc.min_max(ts_arr).as_py()
        if ts_mm["min"] is not None:
            ts_min = ts_mm["min"] if ts_min is None else min(ts_min, ts_mm["min"])
            ts_max = ts_mm["max"] if ts_max is None else max(ts_max, ts_mm["max"])

        dur_mm = pc.min_max(dur_arr).as_py()
        if dur_mm["min"] is not None:
            dur_min = dur_mm["min"] if dur_min is None else min(dur_min, dur_mm["min"])
            dur_max = dur_mm["max"] if dur_max is None else max(dur_max, dur_mm["max"])

    return {
        "input_path": str(input_path),
        "file_count": len(file_details),
        "total_size_bytes": total_size_bytes,
        "total_size_mib": round(total_size_bytes / (1024 * 1024), 2),
        "total_rows": total_rows_meta,
        "streamed_rows": streamed_rows,
        "column_count": len(schema_fields),
        "schema": schema_fields,
        "selected_columns": {
            timestamp_col: {
                "type": str(schema.field(timestamp_col).type),
                "null_count": ts_nulls,
                "min": str(ts_min),
                "max": str(ts_max),
            },
            duration_col: {
                "type": str(schema.field(duration_col).type),
                "null_count": dur_nulls,
                "min": dur_min,
                "max": dur_max,
            },
        },
        "files": file_details,
    }


def print_report(report: dict[str, Any]) -> None:
    """Print a concise human-readable inspection summary."""
    print("=" * 70)
    print("PARQUET DATASET INSPECTION REPORT")
    print("=" * 70)
    print(f"Location       : {report['input_path']}")
    print(f"Parquet Files  : {report['file_count']}")
    print(f"Total Size     : {report['total_size_bytes']:,} bytes ({report['total_size_mib']} MiB)")
    print(f"Total Records  : {report['total_rows']:,}")
    print(f"Total Columns  : {report['column_count']}")
    print("\nSchema:")
    for idx, col in enumerate(report["schema"], start=1):
        print(f"  {idx:2d}. {col['name']:<22} {col['type']:<28} nullable={col['nullable']}")
    print("\nSelected Analytical Columns:")
    for col_name, stats in report["selected_columns"].items():
        print(
            f"  - {col_name}: type={stats['type']}, "
            f"nulls={stats['null_count']}, min={stats['min']}, max={stats['max']}"
        )
    print("=" * 70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect cleaned NYC Taxi Parquet files without modifying data."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (defaults to member_7_benchmark/config.yaml).",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Override Parquet directory or file path.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to save inspection output as JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    dataset_cfg = cfg["dataset"]

    input_path = (
        Path(args.input).resolve()
        if args.input
        else resolve_path(dataset_cfg["source_parquet_dir"])
    )
    ts_col = dataset_cfg["timestamp_column"]
    dur_col = dataset_cfg["duration_column"]

    try:
        report = inspect_parquet_dataset(input_path, ts_col, dur_col)
    except (FileNotFoundError, KeyError, pa.ArrowInvalid) as exc:
        print(f"[ERROR] Dataset inspection failed: {exc}", file=sys.stderr)
        return 1

    print_report(report)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Inspection JSON written to: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
