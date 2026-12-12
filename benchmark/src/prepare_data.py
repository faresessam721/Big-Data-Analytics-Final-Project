from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from common import fraction_to_label, load_config, resolve_path, subset_filename
from inspect_dataset import find_parquet_files


def _format_timestamp_column(col_arr: pa.Array) -> pa.Array:
    """Format an Arrow timestamp array as 'YYYY-MM-DD HH:MM:SS' (second precision)."""
    col_type = col_arr.type
    if pa.types.is_timestamp(col_type):
        # Cast to second precision so pc.strftime emits 'YYYY-MM-DD HH:MM:SS' without '.000000000'.
        sec_arr = pc.cast(col_arr, pa.timestamp("s", tz=col_type.tz))
        return pc.strftime(sec_arr, format="%Y-%m-%d %H:%M:%S")
    return pc.cast(col_arr, pa.string())


def compute_nested_tiers(total_rows: int, fractions: list[float], seed: int) -> tuple[np.ndarray, list[int]]:
    """Assign each row index a minimum subset tier index for nested sampling.

    Returns (tier_array, target_counts) where row r belongs to subset j iff
    tier_array[r] <= j. Guarantees subset_0 ⊂ subset_1 ⊂ ... ⊂ subset_{k-1}.
    """
    if total_rows <= 0:
        raise ValueError("Total rows must be positive.")
    sorted_fracs = sorted(fractions)
    for frac in sorted_fracs:
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"Sampling fraction must be in (0, 1], got {frac}")

    target_counts = [
        total_rows if abs(frac - 1.0) < 1e-9 else max(1, int(round(total_rows * frac)))
        for frac in sorted_fracs
    ]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_rows)

    tier = np.full(total_rows, len(sorted_fracs), dtype=np.uint8)
    for tier_idx in range(len(sorted_fracs) - 1, -1, -1):
        count = target_counts[tier_idx]
        tier[perm[:count]] = tier_idx

    del perm
    return tier, target_counts


def prepare_subsets(
    source_dir: Path,
    output_dir: Path,
    fractions: list[float],
    seed: int,
    export_columns: list[str],
    manifest_path: Path,
    batch_size: int = 65536,
) -> dict[str, Any]:
    """Stream Parquet batches and write nested CSV subsets in a single pass."""
    parquet_files = find_parquet_files(source_dir)
    total_rows = sum(pq.ParquetFile(f).metadata.num_rows for f in parquet_files)

    dataset = ds.dataset(parquet_files, format="parquet")
    missing = [c for c in export_columns if c not in dataset.schema.names]
    if missing:
        raise KeyError(
            f"Export column(s) {missing} not found in Parquet schema: {dataset.schema.names}"
        )

    sorted_fracs = sorted(fractions)
    tier, target_counts = compute_nested_tiers(total_rows, sorted_fracs, seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    subset_paths = [output_dir / subset_filename(frac) for frac in sorted_fracs]
    written_counts = [0 for _ in sorted_fracs]
    header_line = ",".join(export_columns) + "\n"

    scanner = dataset.scanner(columns=export_columns, batch_size=batch_size)

    with ExitStack() as stack:
        file_handles = [
            stack.enter_context(path.open("w", encoding="utf-8", newline="\n"))
            for path in subset_paths
        ]
        for fh in file_handles:
            fh.write(header_line)

        row_offset = 0
        for batch in scanner.to_batches():
            n_batch = batch.num_rows
            tier_slice = tier[row_offset : row_offset + n_batch]
            row_offset += n_batch

            # Build normalized string/primitive columns for this batch only.
            data_dict: dict[str, Any] = {}
            for col_name in export_columns:
                arr = batch.column(col_name)
                if pa.types.is_timestamp(arr.type):
                    data_dict[col_name] = _format_timestamp_column(arr).to_pandas()
                else:
                    data_dict[col_name] = arr.to_pandas()

            import pandas as pd  # Local import for batch serialization

            df_batch = pd.DataFrame(data_dict, columns=export_columns)

            for idx, fh in enumerate(file_handles):
                mask = tier_slice <= idx
                count_in_mask = int(np.count_nonzero(mask))
                if count_in_mask == 0:
                    continue
                if count_in_mask == n_batch:
                    df_batch.to_csv(fh, header=False, index=False, lineterminator="\n")
                else:
                    df_batch.iloc[mask].to_csv(
                        fh, header=False, index=False, lineterminator="\n"
                    )
                written_counts[idx] += count_in_mask

    subsets_meta = []
    for idx, frac in enumerate(sorted_fracs):
        out_path = subset_paths[idx]
        subsets_meta.append(
            {
                "fraction": frac,
                "label": fraction_to_label(frac),
                "target_count": target_counts[idx],
                "actual_count": written_counts[idx],
                "file_path": str(out_path),
                "file_size_bytes": out_path.stat().st_size,
            }
        )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_parquet_dir": str(source_dir),
        "total_source_records": total_rows,
        "seed": seed,
        "export_columns": export_columns,
        "nested_subsets": True,
        "subsets": subsets_meta,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare reproducible nested CSV subsets from cleaned Parquet data."
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument("--input", default=None, help="Override Parquet source path.")
    parser.add_argument("--output-dir", default=None, help="Override generated CSV output directory.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=None,
        help="Override sampling fractions (e.g. 0.10 0.25 0.50 1.00).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    dataset_cfg = cfg["dataset"]
    sampling_cfg = cfg["sampling"]

    source_dir = (
        Path(args.input).resolve()
        if args.input
        else resolve_path(dataset_cfg["source_parquet_dir"])
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else resolve_path(dataset_cfg["generated_dir"])
    )
    manifest_path = (
        output_dir / "subset_manifest.json"
        if args.output_dir
        else resolve_path(sampling_cfg["subset_manifest"])
    )
    seed = args.seed if args.seed is not None else int(sampling_cfg["seed"])
    fractions = args.fractions if args.fractions is not None else [float(f) for f in sampling_cfg["fractions"]]
    export_columns = list(dataset_cfg["export_columns"])

    try:
        manifest = prepare_subsets(
            source_dir=source_dir,
            output_dir=output_dir,
            fractions=fractions,
            seed=seed,
            export_columns=export_columns,
            manifest_path=manifest_path,
        )
    except Exception as exc:
        print(f"[ERROR] Dataset preparation failed: {exc}", file=sys.stderr)
        return 1

    print("Prepared nested benchmark subsets (no cleaning/filtering applied):")
    print(f"  Source rows : {manifest['total_source_records']:,}")
    print(f"  Random seed : {manifest['seed']}")
    for item in manifest["subsets"]:
        size_mb = item["file_size_bytes"] / (1024 * 1024)
        print(
            f"  - {item['label']:>5s}: {item['actual_count']:>9,d} rows "
            f"({size_mb:6.2f} MiB) -> {item['file_path']}"
        )
    print(f"  Manifest    : {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
