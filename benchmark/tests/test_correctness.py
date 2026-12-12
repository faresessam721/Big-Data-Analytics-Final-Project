"""Correctness and determinism tests for Member 7's benchmarking module."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = MODULE_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from pandas_implementation import run_pandas_aggregation
from prepare_data import prepare_subsets
from validate_results import load_standardized_output, validate_outputs

SAMPLE_ROWS = [
    # Monday (2016-01-04): hour 8 (2 trips), hour 18 (1 trip)
    ("id001", "2016-01-04 08:10:00", 300),
    ("id002", "2016-01-04 08:45:12", 500),
    ("id003", "2016-01-04 18:05:00", 900),
    # Wednesday (2016-01-06): hour 0 (1 trip)
    ("id004", "2016-01-06 00:15:30", 120),
    # Saturday (2016-01-09): hour 23 (2 trips)
    ("id005", "2016-01-09 23:00:01", 600),
    ("id006", "2016-01-09 23:59:59", 1200),
    # Sunday (2016-01-10): hour 12 (2 trips)
    ("id007", "2016-01-10 12:30:00", 450),
    ("id008", "2016-01-10 12:45:00", 550),
    # Extra Monday hour 8 & Sunday hour 12 trips
    ("id009", "2016-01-11 08:00:00", 400),
    ("id010", "2016-01-17 12:15:00", 500),
]


def _write_sample_csv(path: Path) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["id", "pickup_datetime", "trip_duration"])
        writer.writerows(SAMPLE_ROWS)
    return path


def _write_sample_parquet_dir(parquet_dir: Path) -> Path:
    parquet_dir.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "id": [r[0] for r in SAMPLE_ROWS],
            "pickup_datetime": pa.array(
                pd.to_datetime([r[1] for r in SAMPLE_ROWS]),
                type=pa.timestamp("us"),
            ),
            "trip_duration": pa.array([r[2] for r in SAMPLE_ROWS], type=pa.int32()),
        }
    )
    pq.write_table(table, parquet_dir / "part-00000.snappy.parquet", compression="snappy")
    return parquet_dir


def test_pandas_matches_expected_aggregations(tmp_path: Path) -> None:
    input_csv = _write_sample_csv(tmp_path / "sample.csv")
    out_csv = tmp_path / "pandas_out.csv"

    df = run_pandas_aggregation(input_csv, out_csv)

    # Monday = 0, hour = 8 -> 3 trips (300 + 500 + 400 = 1200, avg = 400.0)
    mon_8 = df[(df["pickup_weekday"] == 0) & (df["pickup_hour"] == 8)].iloc[0]
    assert int(mon_8["trip_count"]) == 3
    assert float(mon_8["total_duration_seconds"]) == 1200.0
    assert float(mon_8["avg_duration_seconds"]) == pytest.approx(400.0)

    # Sunday = 6, hour = 12 -> 3 trips (450 + 550 + 500 = 1500, avg = 500.0)
    sun_12 = df[(df["pickup_weekday"] == 6) & (df["pickup_hour"] == 12)].iloc[0]
    assert int(sun_12["trip_count"]) == 3
    assert float(sun_12["total_duration_seconds"]) == 1500.0
    assert float(sun_12["avg_duration_seconds"]) == pytest.approx(500.0)


def test_mapreduce_with_combiner_matches_pandas(tmp_path: Path) -> None:
    input_csv = _write_sample_csv(tmp_path / "sample.csv")
    pandas_out = tmp_path / "pandas_out.csv"
    mr_out = tmp_path / "mr_out.csv"
    run_pandas_aggregation(input_csv, pandas_out)

    mapper = MODULE_ROOT / "mapreduce" / "mapper.py"
    reducer = MODULE_ROOT / "mapreduce" / "reducer.py"

    with input_csv.open("rb") as fin:
        m = subprocess.run([sys.executable, str(mapper)], stdin=fin, capture_output=True, check=True)

    sorted_map = b"".join(sorted(m.stdout.splitlines(keepends=True)))
    c = subprocess.run(
        [sys.executable, str(reducer), "--combiner"],
        input=sorted_map,
        capture_output=True,
        check=True,
    )
    sorted_comb = b"".join(sorted(c.stdout.splitlines(keepends=True)))
    r = subprocess.run(
        [sys.executable, str(reducer)],
        input=sorted_comb,
        capture_output=True,
        check=True,
    )
    mr_out.write_bytes(r.stdout)

    res = validate_outputs(pandas_out, mr_out)
    assert res.passed, res.message


def test_nested_subset_preparation_preserves_records_and_nesting(tmp_path: Path) -> None:
    parquet_dir = _write_sample_parquet_dir(tmp_path / "parquet_src")
    gen_dir = tmp_path / "generated"
    manifest_path = gen_dir / "subset_manifest.json"

    manifest = prepare_subsets(
        source_dir=parquet_dir,
        output_dir=gen_dir,
        fractions=[0.20, 0.50, 1.00],
        seed=42,
        export_columns=["id", "pickup_datetime", "trip_duration"],
        manifest_path=manifest_path,
        batch_size=4,
    )

    assert manifest["total_source_records"] == 10
    df_20 = pd.read_csv(gen_dir / "nyc_taxi_20pct.csv")
    df_50 = pd.read_csv(gen_dir / "nyc_taxi_50pct.csv")
    df_100 = pd.read_csv(gen_dir / "nyc_taxi_100pct.csv")

    assert len(df_20) == 2
    assert len(df_50) == 5
    assert len(df_100) == 10
    assert set(df_20["id"]).issubset(set(df_50["id"]))
    assert set(df_50["id"]).issubset(set(df_100["id"]))


def test_validator_rejects_mismatched_counts(tmp_path: Path) -> None:
    ref_csv = tmp_path / "ref.csv"
    bad_csv = tmp_path / "bad.csv"
    ref_csv.write_text(
        "pickup_weekday,pickup_hour,trip_count,total_duration_seconds,avg_duration_seconds\n"
        "0,8,3,1200,400.0\n",
        encoding="utf-8",
    )
    bad_csv.write_text(
        "pickup_weekday,pickup_hour,trip_count,total_duration_seconds,avg_duration_seconds\n"
        "0,8,4,1200,300.0\n",
        encoding="utf-8",
    )
    res = validate_outputs(ref_csv, bad_csv)
    assert not res.passed
    assert "trip_count mismatch" in res.message


def test_pyspark_rdd_and_dataframe_match_pandas(tmp_path: Path) -> None:
    input_csv = _write_sample_csv(tmp_path / "sample.csv")
    pandas_out = tmp_path / "pandas_out.csv"
    rdd_out = tmp_path / "rdd_out.csv"
    df_out = tmp_path / "df_out.csv"

    run_pandas_aggregation(input_csv, pandas_out)

    rdd_script = MODULE_ROOT / "pyspark" / "rdd_implementation.py"
    df_script = MODULE_ROOT / "pyspark" / "dataframe_implementation.py"

    for script, out in ((rdd_script, rdd_out), (df_script, df_out)):
        proc = subprocess.run(
            [sys.executable, str(script), "--input", str(input_csv), "--output", str(out)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            if "WinError 10013" in proc.stderr or "PermissionError" in proc.stderr:
                pytest.skip("Spark Py4J local socket blocked by sandbox environment")
            pytest.fail(f"{script.name} failed:\n{proc.stderr}\n{proc.stdout}")

        res = validate_outputs(pandas_out, out)
        assert res.passed, f"{script.name}: {res.message}"
        assert len(load_standardized_output(out)) == 5


def test_benchmark_runner_and_visualizations_end_to_end(tmp_path: Path) -> None:
    import yaml
    from benchmark_runner import run_benchmarks

    parquet_dir = _write_sample_parquet_dir(tmp_path / "parquet_src")
    gen_dir = tmp_path / "generated"
    manifest_path = gen_dir / "subset_manifest.json"
    prepare_subsets(
        source_dir=parquet_dir,
        output_dir=gen_dir,
        fractions=[0.50, 1.00],
        seed=42,
        export_columns=["id", "pickup_datetime", "trip_duration"],
        manifest_path=manifest_path,
    )

    cfg_data = yaml.safe_load((MODULE_ROOT.parent / "config.yaml").read_text(encoding="utf-8"))
    cfg_data["dataset"]["generated_dir"] = str(gen_dir)
    cfg_data["sampling"]["fractions"] = [0.50, 1.00]
    cfg_data["sampling"]["subset_manifest"] = str(manifest_path)
    cfg_data["benchmark"]["runs_per_experiment"] = 2
    cfg_data["benchmark"]["results_csv"] = str(tmp_path / "results" / "benchmark_results.csv")
    cfg_data["benchmark"]["comparison_tables_dir"] = str(tmp_path / "results" / "comparison_tables")
    cfg_data["benchmark"]["runs_output_dir"] = str(tmp_path / "results" / "runs")
    cfg_data["implementations"]["hadoop_mapreduce"]["enabled"] = True
    cfg_data["implementations"]["hadoop_mapreduce"]["mode"] = "local_pipe"

    df_res = run_benchmarks(
        cfg_data,
        selected_impls=["pandas", "hadoop_mapreduce"],
        selected_fractions=[0.50, 1.00],
        runs_override=2,
    )
    assert len(df_res) == 8
    assert (df_res["status"] == "SUCCESS").all()
    assert (df_res["validated"] == True).all()
