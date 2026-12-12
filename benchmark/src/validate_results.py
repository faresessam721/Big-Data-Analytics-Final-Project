from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from common import STANDARD_OUTPUT_COLUMNS


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    message: str
    group_count: int
    max_total_duration_diff: float
    max_avg_duration_diff: float


def _collect_result_files(output_path: Path) -> list[Path]:
    """Return data files from either a single output file or a Hadoop output directory."""
    if not output_path.exists():
        raise FileNotFoundError(f"Output path does not exist: {output_path}")
    if output_path.is_file():
        return [output_path]
    part_files = sorted(
        p
        for p in output_path.iterdir()
        if p.is_file() and not p.name.startswith("_") and not p.name.startswith(".")
    )
    if not part_files:
        raise FileNotFoundError(f"No output part files found in directory: {output_path}")
    return part_files


def load_standardized_output(output_path: Path) -> pd.DataFrame:
    """Parse standardized CSV or Hadoop Streaming output into a sorted DataFrame."""
    files = _collect_result_files(output_path)
    records: list[tuple[int, int, int, float, float]] = []

    for fpath in files:
        with fpath.open("r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                # Normalize Hadoop Streaming tab separator if present between key and values
                normalized = line.replace("\t", ",").rstrip(",")
                parts = [p.strip() for p in normalized.split(",") if p.strip() != ""]
                if not parts:
                    continue
                if parts[0] == "pickup_weekday":
                    continue
                if len(parts) != 5:
                    raise ValueError(
                        f"Expected 5 columns in {fpath}, got {len(parts)}: {raw_line!r}"
                    )
                weekday = int(parts[0])
                hour = int(parts[1])
                count = int(parts[2])
                total_dur = float(parts[3])
                avg_dur = float(parts[4])
                records.append((weekday, hour, count, total_dur, avg_dur))

    if not records:
        raise ValueError(f"Output contains zero aggregation records: {output_path}")

    df = pd.DataFrame(records, columns=STANDARD_OUTPUT_COLUMNS)
    if df.duplicated(subset=["pickup_weekday", "pickup_hour"]).any():
        dups = df[df.duplicated(subset=["pickup_weekday", "pickup_hour"], keep=False)]
        raise ValueError(
            f"Duplicate (pickup_weekday, pickup_hour) keys found in {output_path}:\n{dups}"
        )

    return df.sort_values(["pickup_weekday", "pickup_hour"]).reset_index(drop=True)


def validate_outputs(
    reference_path: Path,
    candidate_path: Path,
    abs_tol: float = 1e-4,
    rel_tol: float = 1e-6,
) -> ValidationResult:
    """Compare candidate aggregation output against the reference implementation."""
    ref_df = load_standardized_output(reference_path)
    cand_df = load_standardized_output(candidate_path)

    ref_keys = set(zip(ref_df["pickup_weekday"], ref_df["pickup_hour"]))
    cand_keys = set(zip(cand_df["pickup_weekday"], cand_df["pickup_hour"]))

    if ref_keys != cand_keys:
        missing = sorted(ref_keys - cand_keys)
        extra = sorted(cand_keys - ref_keys)
        return ValidationResult(
            passed=False,
            message=f"Group key mismatch: missing={missing[:5]}, extra={extra[:5]}",
            group_count=len(cand_df),
            max_total_duration_diff=float("inf"),
            max_avg_duration_diff=float("inf"),
        )

    merged = ref_df.merge(
        cand_df,
        on=["pickup_weekday", "pickup_hour"],
        suffixes=("_ref", "_cand"),
        how="inner",
    )

    count_mismatch = merged[merged["trip_count_ref"] != merged["trip_count_cand"]]
    if not count_mismatch.empty:
        row = count_mismatch.iloc[0]
        return ValidationResult(
            passed=False,
            message=(
                f"trip_count mismatch at ({int(row['pickup_weekday'])}, {int(row['pickup_hour'])}): "
                f"ref={int(row['trip_count_ref'])}, cand={int(row['trip_count_cand'])}"
            ),
            group_count=len(cand_df),
            max_total_duration_diff=float("inf"),
            max_avg_duration_diff=float("inf"),
        )

    max_total_diff = 0.0
    max_avg_diff = 0.0

    for row in merged.itertuples(index=False):
        total_diff = abs(row.total_duration_seconds_ref - row.total_duration_seconds_cand)
        max_total_diff = max(max_total_diff, total_diff)
        if not math.isclose(
            row.total_duration_seconds_ref,
            row.total_duration_seconds_cand,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        ):
            return ValidationResult(
                passed=False,
                message=(
                    f"total_duration_seconds mismatch at ({row.pickup_weekday}, {row.pickup_hour}): "
                    f"ref={row.total_duration_seconds_ref}, cand={row.total_duration_seconds_cand}"
                ),
                group_count=len(cand_df),
                max_total_duration_diff=max_total_diff,
                max_avg_duration_diff=max_avg_diff,
            )

        expected_cand_avg = row.total_duration_seconds_cand / row.trip_count_cand
        if not math.isclose(
            row.avg_duration_seconds_cand,
            expected_cand_avg,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        ):
            return ValidationResult(
                passed=False,
                message=(
                    f"Internal avg_duration_seconds inconsistency at ({row.pickup_weekday}, {row.pickup_hour}): "
                    f"reported={row.avg_duration_seconds_cand}, expected={expected_cand_avg}"
                ),
                group_count=len(cand_df),
                max_total_duration_diff=max_total_diff,
                max_avg_duration_diff=float("inf"),
            )

        avg_diff = abs(row.avg_duration_seconds_ref - row.avg_duration_seconds_cand)
        max_avg_diff = max(max_avg_diff, avg_diff)
        if not math.isclose(
            row.avg_duration_seconds_ref,
            row.avg_duration_seconds_cand,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        ):
            return ValidationResult(
                passed=False,
                message=(
                    f"avg_duration_seconds mismatch at ({row.pickup_weekday}, {row.pickup_hour}): "
                    f"ref={row.avg_duration_seconds_ref}, cand={row.avg_duration_seconds_cand}"
                ),
                group_count=len(cand_df),
                max_total_duration_diff=max_total_diff,
                max_avg_duration_diff=max_avg_diff,
            )

    return ValidationResult(
        passed=True,
        message=(
            f"PASSED ({len(cand_df)} groups; max_total_diff={max_total_diff:.6g}, "
            f"max_avg_diff={max_avg_diff:.6g})"
        ),
        group_count=len(cand_df),
        max_total_duration_diff=max_total_diff,
        max_avg_duration_diff=max_avg_diff,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate benchmark implementation outputs against the Pandas reference."
    )
    parser.add_argument("--reference", required=True, help="Path to reference output CSV.")
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="Candidate output path or 'name=path' pair (can be passed multiple times).",
    )
    parser.add_argument("--abs-tol", type=float, default=1e-4, help="Absolute float tolerance.")
    parser.add_argument("--rel-tol", type=float, default=1e-6, help="Relative float tolerance.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ref_path = Path(args.reference)
    all_passed = True

    for spec in args.candidate:
        if "=" in spec:
            name, raw_path = spec.split("=", 1)
        else:
            name, raw_path = spec, spec

        try:
            res = validate_outputs(
                reference_path=ref_path,
                candidate_path=Path(raw_path),
                abs_tol=args.abs_tol,
                rel_tol=args.rel_tol,
            )
            status = "PASS" if res.passed else "FAIL"
            print(f"[{status}] {name}: {res.message}")
            if not res.passed:
                all_passed = False
        except Exception as exc:
            print(f"[FAIL] {name}: {exc}", file=sys.stderr)
            all_passed = False

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
