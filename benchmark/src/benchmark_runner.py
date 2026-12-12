from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from common import (
    MODULE_ROOT,
    fraction_to_label,
    load_config,
    resolve_path,
    subset_filename,
)
from validate_results import validate_outputs

RESULTS_COLUMNS = [
    "implementation",
    "label",
    "dataset_fraction",
    "dataset_pct",
    "record_count",
    "run_index",
    "status",
    "elapsed_seconds",
    "validated",
    "validation_message",
    "output_path",
    "error_message",
]


def _load_manifest_counts(manifest_path: Path) -> dict[str, int]:
    if not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        item["label"]: int(item["actual_count"])
        for item in data.get("subsets", [])
    }


def _count_csv_rows(csv_path: Path) -> int:
    with csv_path.open("r", encoding="utf-8", errors="replace") as fh:
        # Exclude CSV header row
        return max(0, sum(1 for _ in fh) - 1)


def _run_subprocess(cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, float, str]:
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(MODULE_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - start
    combined_err = (proc.stderr or "").strip() or (proc.stdout or "").strip()
    return proc.returncode, elapsed, combined_err


def _build_python_command(
    impl_name: str,
    impl_cfg: dict[str, Any],
    cfg: dict[str, Any],
    input_csv: Path,
    output_csv: Path,
) -> list[str]:
    script_path = resolve_path(impl_cfg["script"])
    if not script_path.exists():
        raise FileNotFoundError(f"Implementation script not found: {script_path}")

    cmd = [
        sys.executable,
        str(script_path),
        "--input",
        str(input_csv),
        "--output",
        str(output_csv),
    ]
    if impl_name in ("pyspark_rdd", "pyspark_dataframe"):
        spark_cfg = cfg["spark"]
        cmd.extend(
            [
                "--master",
                str(spark_cfg["master"]),
                "--driver-memory",
                str(spark_cfg["driver_memory"]),
            ]
        )
        if impl_name == "pyspark_dataframe":
            cmd.extend(
                [
                    "--shuffle-partitions",
                    str(spark_cfg["shuffle_partitions"]),
                    "--timezone",
                    str(spark_cfg["timezone"]),
                ]
            )
    return cmd


def _stage_hdfs_input(cfg: dict[str, Any], local_csv: Path, frac_label: str) -> str:
    hadoop_cfg = cfg["hadoop"]
    hdfs_cmd = hadoop_cfg.get("hdfs_cmd", "hdfs")
    hdfs_dir = f"{hadoop_cfg['hdfs_input_dir'].rstrip('/')}/{frac_label}"
    hdfs_file = f"{hdfs_dir}/{local_csv.name}"

    if shutil.which(hdfs_cmd) is None:
        raise FileNotFoundError(f"HDFS CLI '{hdfs_cmd}' not found on PATH.")

    subprocess.run([hdfs_cmd, "dfs", "-mkdir", "-p", hdfs_dir], check=True, capture_output=True, text=True)
    subprocess.run([hdfs_cmd, "dfs", "-put", "-f", str(local_csv), hdfs_file], check=True, capture_output=True, text=True)
    return hdfs_file


def _execute_hadoop_streaming(
    impl_cfg: dict[str, Any],
    cfg: dict[str, Any],
    hdfs_input_file: str,
    frac_label: str,
    run_idx: int,
    local_output_dir: Path,
) -> tuple[int, float, str]:
    hadoop_cfg = cfg["hadoop"]
    hadoop_cmd = hadoop_cfg.get("hadoop_cmd", "hadoop")
    hdfs_cmd = hadoop_cfg.get("hdfs_cmd", "hdfs")
    streaming_jar = str(hadoop_cfg.get("streaming_jar", "")).strip()

    if shutil.which(hadoop_cmd) is None:
        return 1, 0.0, f"Hadoop CLI '{hadoop_cmd}' not found on PATH."
    if not streaming_jar or not Path(streaming_jar).exists():
        return 1, 0.0, f"Hadoop streaming JAR not configured or missing: '{streaming_jar}'"

    mapper = resolve_path(impl_cfg["mapper_script"])
    reducer = resolve_path(impl_cfg["reducer_script"])
    combiner = resolve_path(impl_cfg["combiner_script"])
    combiner_args = str(impl_cfg.get("combiner_args", "")).strip()
    use_combiner = bool(hadoop_cfg.get("use_combiner", True))

    ship_files = [str(mapper), str(reducer)]
    if use_combiner and str(combiner) not in ship_files:
        ship_files.append(str(combiner))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    hdfs_output_dir = f"{hadoop_cfg['hdfs_output_base_dir'].rstrip('/')}/{frac_label}/run_{run_idx}_{stamp}"

    cmd = [
        hadoop_cmd,
        "jar",
        streaming_jar,
        "-D",
        f"mapreduce.job.reduces={int(hadoop_cfg.get('num_reducers', 1))}",
        "-files",
        ",".join(ship_files),
        "-mapper",
        f"python3 {mapper.name}",
    ]
    if use_combiner:
        comb_cmd = f"python3 {combiner.name}"
        if combiner_args:
            comb_cmd = f"{comb_cmd} {combiner_args}"
        cmd.extend(["-combiner", comb_cmd])
    cmd.extend(
        [
            "-reducer",
            f"python3 {reducer.name}",
            "-input",
            hdfs_input_file,
            "-output",
            hdfs_output_dir,
        ]
    )

    rc, elapsed, err = _run_subprocess(cmd)
    if rc != 0:
        return rc, elapsed, err

    # Fetch HDFS output outside the timed boundary for correctness validation.
    if local_output_dir.exists():
        shutil.rmtree(local_output_dir)
    local_output_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [hdfs_cmd, "dfs", "-get", f"{hdfs_output_dir}/*", str(local_output_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    return 0, elapsed, ""


def _execute_local_pipe_mapreduce(
    impl_cfg: dict[str, Any],
    cfg: dict[str, Any],
    input_csv: Path,
    local_output_file: Path,
) -> tuple[int, float, str]:
    """Local streaming pipe execution (outside HDFS) for MapReduce logic testing."""
    mapper = resolve_path(impl_cfg["mapper_script"])
    reducer = resolve_path(impl_cfg["reducer_script"])
    combiner = resolve_path(impl_cfg["combiner_script"])
    combiner_args = [a for a in str(impl_cfg.get("combiner_args", "")).split() if a]
    use_combiner = bool(cfg["hadoop"].get("use_combiner", True))

    local_output_file.parent.mkdir(parents=True, exist_ok=True)

    # Use Python pipeline with explicit byte sorting to avoid OS locale sort quirks.
    pipeline_code = (
        "import subprocess, sys\n"
        f"with open({str(input_csv)!r}, 'rb') as fin:\n"
        f"    m = subprocess.run([sys.executable, {str(mapper)!r}], stdin=fin, capture_output=True, check=True)\n"
        "lines = sorted(m.stdout.splitlines(keepends=True))\n"
        "sorted_bytes = b''.join(lines)\n"
    )
    if use_combiner:
        comb_cmd = [sys.executable, str(combiner), *combiner_args]
        pipeline_code += (
            f"c = subprocess.run({comb_cmd!r}, input=sorted_bytes, capture_output=True, check=True)\n"
            "sorted_bytes = b''.join(sorted(c.stdout.splitlines(keepends=True)))\n"
        )
    pipeline_code += (
        f"r = subprocess.run([sys.executable, {str(reducer)!r}], input=sorted_bytes, capture_output=True, check=True)\n"
        f"with open({str(local_output_file)!r}, 'wb') as fout:\n"
        "    fout.write(r.stdout)\n"
    )

    return _run_subprocess([sys.executable, "-c", pipeline_code])


def generate_comparison_tables(results_df: pd.DataFrame, cfg: dict[str, Any]) -> Path:
    """Create median execution time comparison tables from recorded run results."""
    tables_dir = resolve_path(cfg["benchmark"]["comparison_tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    fractions = [float(f) for f in cfg["sampling"]["fractions"]]
    impls_cfg = cfg["implementations"]

    rows = []
    for impl_name, impl_cfg in impls_cfg.items():
        label = impl_cfg.get("label", impl_name)
        for frac in fractions:
            pct_label = fraction_to_label(frac)
            sub = results_df[
                (results_df["implementation"] == impl_name)
                & (results_df["dataset_pct"] == pct_label)
            ]
            ok = sub[(sub["status"] == "SUCCESS") & (sub["validated"] == True)]
            if ok.empty:
                status_note = "PENDING" if sub.empty else "FAILED"
                rows.append(
                    {
                        "implementation": impl_name,
                        "label": label,
                        "dataset_fraction": frac,
                        "dataset_pct": pct_label,
                        "record_count": int(sub["record_count"].iloc[0]) if not sub.empty else None,
                        "measured_runs": len(sub),
                        "valid_runs": 0,
                        "median_seconds": None,
                        "min_seconds": None,
                        "max_seconds": None,
                        "mean_seconds": None,
                        "status": status_note,
                    }
                )
            else:
                times = ok["elapsed_seconds"].astype(float)
                rows.append(
                    {
                        "implementation": impl_name,
                        "label": label,
                        "dataset_fraction": frac,
                        "dataset_pct": pct_label,
                        "record_count": int(ok["record_count"].iloc[0]),
                        "measured_runs": len(sub),
                        "valid_runs": len(ok),
                        "median_seconds": round(float(times.median()), 4),
                        "min_seconds": round(float(times.min()), 4),
                        "max_seconds": round(float(times.max()), 4),
                        "mean_seconds": round(float(times.mean()), 4),
                        "status": "VALIDATED",
                    }
                )

    summary_df = pd.DataFrame(rows)
    summary_csv = tables_dir / "comparison_summary.csv"
    summary_df.to_csv(summary_csv, index=False, lineterminator="\n")

    # Also build a clean pivot table (Technology x Dataset Size) in Markdown.
    pivot = summary_df.pivot(
        index="label", columns="dataset_pct", values="median_seconds"
    )
    ordered_cols = [fraction_to_label(f) for f in sorted(fractions)]
    pivot = pivot.reindex(columns=[c for c in ordered_cols if c in pivot.columns])

    md_lines = [
        "# Benchmark Comparison Summary (Median Execution Time in Seconds)",
        "",
        "| Technology | " + " | ".join(pivot.columns) + " |",
        "|---|" + "|".join(["---:" for _ in pivot.columns]) + "|",
    ]
    for tech_label, row in pivot.iterrows():
        cells = []
        for col in pivot.columns:
            val = row[col]
            if pd.isna(val):
                # Check if failed vs pending
                match = summary_df[
                    (summary_df["label"] == tech_label)
                    & (summary_df["dataset_pct"] == col)
                ]
                note = match["status"].iloc[0] if not match.empty else "PENDING"
                cells.append(note)
            else:
                cells.append(f"{val:.4f}s")
        md_lines.append(f"| {tech_label} | " + " | ".join(cells) + " |")

    summary_md = tables_dir / "comparison_summary.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_csv


def run_benchmarks(
    cfg: dict[str, Any],
    selected_impls: list[str] | None = None,
    selected_fractions: list[float] | None = None,
    runs_override: int | None = None,
) -> pd.DataFrame:
    generated_dir = resolve_path(cfg["dataset"]["generated_dir"])
    manifest_counts = _load_manifest_counts(resolve_path(cfg["sampling"]["subset_manifest"]))
    runs_dir = resolve_path(cfg["benchmark"]["runs_output_dir"])
    results_csv = resolve_path(cfg["benchmark"]["results_csv"])

    runs_per_exp = runs_override if runs_override is not None else int(cfg["benchmark"]["runs_per_experiment"])
    fractions = selected_fractions if selected_fractions is not None else [float(f) for f in cfg["sampling"]["fractions"]]
    fractions = sorted(fractions)

    impls_cfg = cfg["implementations"]
    if selected_impls:
        target_impls = selected_impls
    else:
        target_impls = [name for name, icfg in impls_cfg.items() if icfg.get("enabled", False)]

    ref_impl_name = cfg["benchmark"]["reference_implementation"]
    if ref_impl_name in target_impls:
        # Run reference implementation first so outputs exist for immediate validation.
        target_impls = [ref_impl_name] + [i for i in target_impls if i != ref_impl_name]

    val_cfg = cfg["benchmark"]["validation"]
    abs_tol = float(val_cfg["abs_tol"])
    rel_tol = float(val_cfg["rel_tol"])

    env = os.environ.copy()
    env.setdefault("PYSPARK_PYTHON", sys.executable)
    env.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    records: list[dict[str, Any]] = []
    reference_outputs: dict[str, Path] = {}

    for frac in fractions:
        frac_label = fraction_to_label(frac)
        input_csv = generated_dir / subset_filename(frac)
        if not input_csv.exists():
            print(
                f"[WARN] Skipping {frac_label}: input file missing ({input_csv}). "
                "Run src/prepare_data.py first.",
                file=sys.stderr,
            )
            continue

        record_count = manifest_counts.get(frac_label) or _count_csv_rows(input_csv)
        print(f"\n=== Dataset {frac_label} ({record_count:,} records) ===")

        hdfs_staged_file: str | None = None

        for impl_name in target_impls:
            if impl_name not in impls_cfg:
                raise KeyError(f"Unknown implementation in config: {impl_name}")
            icfg = impls_cfg[impl_name]
            label = icfg.get("label", impl_name)
            mode = icfg.get("mode", "local_python")

            if mode == "hadoop_streaming" and hdfs_staged_file is None:
                try:
                    hdfs_staged_file = _stage_hdfs_input(cfg, input_csv, frac_label)
                except Exception as exc:
                    for run_idx in range(1, runs_per_exp + 1):
                        records.append(
                            {
                                "implementation": impl_name,
                                "label": label,
                                "dataset_fraction": frac,
                                "dataset_pct": frac_label,
                                "record_count": record_count,
                                "run_index": run_idx,
                                "status": "FAILED",
                                "elapsed_seconds": None,
                                "validated": False,
                                "validation_message": "Not validated (HDFS staging failed)",
                                "output_path": "",
                                "error_message": str(exc),
                            }
                        )
                    print(f"  [FAIL] {label}: HDFS staging failed -> {exc}")
                    continue

            for run_idx in range(1, runs_per_exp + 1):
                run_out_base = runs_dir / frac_label / impl_name / f"run_{run_idx}"
                if mode == "hadoop_streaming":
                    out_path = run_out_base
                    rc, elapsed, err = _execute_hadoop_streaming(
                        icfg, cfg, hdfs_staged_file or "", frac_label, run_idx, out_path
                    )
                elif mode == "local_pipe":
                    out_path = run_out_base / "output.csv"
                    rc, elapsed, err = _execute_local_pipe_mapreduce(
                        icfg, cfg, input_csv, out_path
                    )
                else:
                    out_path = run_out_base / "output.csv"
                    try:
                        cmd = _build_python_command(impl_name, icfg, cfg, input_csv, out_path)
                        rc, elapsed, err = _run_subprocess(cmd, env=env)
                    except Exception as exc:
                        rc, elapsed, err = 1, 0.0, str(exc)

                if rc != 0:
                    records.append(
                        {
                            "implementation": impl_name,
                            "label": label,
                            "dataset_fraction": frac,
                            "dataset_pct": frac_label,
                            "record_count": record_count,
                            "run_index": run_idx,
                            "status": "FAILED",
                            "elapsed_seconds": round(elapsed, 4) if elapsed else None,
                            "validated": False,
                            "validation_message": "Execution failed",
                            "output_path": str(out_path),
                            "error_message": err[:500],
                        }
                    )
                    print(f"  [FAIL] {label} run {run_idx}/{runs_per_exp}: {err[:160]}")
                    continue

                if impl_name == ref_impl_name:
                    reference_outputs.setdefault(frac_label, out_path)

                ref_path = reference_outputs.get(frac_label)
                if ref_path is None:
                    # Fall back to prior reference output on disk if reference was not re-run.
                    candidate_ref = runs_dir / frac_label / ref_impl_name / "run_1" / "output.csv"
                    if candidate_ref.exists():
                        ref_path = candidate_ref

                if ref_path is None or not ref_path.exists():
                    validated = False
                    val_msg = f"Reference output ({ref_impl_name}) unavailable for validation"
                    status = "UNVALIDATED"
                else:
                    val_res = validate_outputs(
                        reference_path=ref_path,
                        candidate_path=out_path,
                        abs_tol=abs_tol,
                        rel_tol=rel_tol,
                    )
                    validated = val_res.passed
                    val_msg = val_res.message
                    status = "SUCCESS" if validated else "VALIDATION_FAILED"

                records.append(
                    {
                        "implementation": impl_name,
                        "label": label,
                        "dataset_fraction": frac,
                        "dataset_pct": frac_label,
                        "record_count": record_count,
                        "run_index": run_idx,
                        "status": status,
                        "elapsed_seconds": round(elapsed, 4),
                        "validated": validated,
                        "validation_message": val_msg,
                        "output_path": str(out_path),
                        "error_message": "" if validated else val_msg,
                    }
                )
                print(
                    f"  [{status}] {label} run {run_idx}/{runs_per_exp}: "
                    f"{elapsed:.4f}s | {val_msg}"
                )

    results_df = pd.DataFrame(records, columns=RESULTS_COLUMNS)
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(results_csv, index=False, lineterminator="\n")
    generate_comparison_tables(results_df, cfg)
    return results_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Member 7's multi-technology scalability & correctness benchmarks."
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml.")
    parser.add_argument(
        "--implementations",
        nargs="+",
        default=None,
        help="Override enabled implementations (e.g. pandas pyspark_rdd pyspark_dataframe hadoop_mapreduce).",
    )
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=None,
        help="Override dataset fractions to benchmark (e.g. 0.10 0.25 0.50 1.00).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Override number of measured executions per experiment (default from config.yaml).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    results_df = run_benchmarks(
        cfg=cfg,
        selected_impls=args.implementations,
        selected_fractions=args.fractions,
        runs_override=args.runs,
    )
    print(f"\nSaved {len(results_df)} run record(s) to {resolve_path(cfg['benchmark']['results_csv'])}")
    print(f"Saved comparison tables under {resolve_path(cfg['benchmark']['comparison_tables_dir'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
