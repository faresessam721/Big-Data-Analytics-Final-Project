"""
NYC Taxi Trip Duration Prediction using PySpark MLlib.

Reads the cleaned NYC Taxi Parquet dataset, creates leakage-safe features,
trains Linear Regression and Random Forest Regression models, and compares
them using RMSE, MAE, and R2 on the same held-out test set.

Modelling choices (why the metrics are meaningful):
  * Implausible trips are excluded with the same rule as the feature-engineering
    notebook (`is_valid_trip`): 1 minute to 3 hours, at least 0.1 km, at most
    100 km/h. A few hundred near-24-hour records otherwise cause almost all of
    the squared error and hide how well the models predict normal trips.
  * Models are trained on log(1 + trip_duration) and their predictions are
    converted back to seconds. Metrics are reported on both scales.

Run from the project root:
    python ml/nyc_taxi_mllib.py

Or specify paths:
    python ml/nyc_taxi_mllib.py \
        --input data/nyc_taxi_parquet \
        --output ml/outputs \
        --test-size 0.2
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer,
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler,
)
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "nyc_taxi_parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml" / "outputs"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and compare MLlib models for NYC taxi trip duration."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT),
                        help="Directory containing the cleaned Parquet files.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT),
                        help="Directory where models, metrics, and predictions are saved.")
    parser.add_argument("--master", default="local[*]",
                        help="Spark master, e.g. local[*] or a cluster URL.")
    parser.add_argument("--test-size", type=float, default=0.20,
                        help="Fraction reserved for testing (default: 0.20).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-partitions", type=int, default=8)
    parser.add_argument("--driver-memory", default="4g",
                        help="Spark driver memory, e.g. 4g or 6g (raise it on "
                             "OutOfMemoryError).")
    return parser.parse_args()


def create_spark(master: str, shuffle_partitions: int,
                 driver_memory: str = "4g") -> SparkSession:
    return (
        SparkSession.builder
        .appName("NYC_Taxi_Trip_Duration_MLlib")
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "Africa/Cairo")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .getOrCreate()
    )


def prepare_features(raw_df):
    """
    Recreate the relevant features from the project's notebook.

    Target: trip_duration (seconds).

    Leakage prevention:
      - dropoff_datetime is used only for validating the trip, never as a feature.
      - speed_kmh is not calculated or used because it depends on trip_duration.
    """
    required_columns = {
        "pickup_datetime",
        "trip_duration",
        "passenger_count",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
    }
    missing = sorted(required_columns - set(raw_df.columns))
    if missing:
        raise ValueError(
            f"Parquet data is missing required columns: {missing}. "
            f"Available columns: {raw_df.columns}"
        )

    # Convert pickup time safely, whether it is stored as a timestamp or string.
    df = raw_df.withColumn(
        "_pickup_ts", F.to_timestamp(F.col("pickup_datetime"))
    )

    # Apply the project's established cleaning rules where the columns exist.
    valid_condition = (
        F.col("_pickup_ts").isNotNull()
        & F.col("trip_duration").cast("double").between(1, 86400)
        & F.col("passenger_count").cast("double").between(1, 6)
        & F.col("pickup_longitude").cast("double").between(-75, -72)
        & F.col("dropoff_longitude").cast("double").between(-75, -72)
        & F.col("pickup_latitude").cast("double").between(39, 42)
        & F.col("dropoff_latitude").cast("double").between(39, 42)
    )

    # Match the notebook's timestamp consistency check if dropoff_datetime exists.
    if "dropoff_datetime" in df.columns:
        valid_condition = valid_condition & (
            F.to_timestamp(F.col("dropoff_datetime")) > F.col("_pickup_ts")
        )

    df = df.filter(valid_condition)

    # Cast model inputs to numeric types before calculating distance.
    numeric_casts = [
        "trip_duration", "passenger_count",
        "pickup_longitude", "pickup_latitude",
        "dropoff_longitude", "dropoff_latitude",
    ]
    for name in numeric_casts:
        df = df.withColumn(name, F.col(name).cast("double"))

    n_before_plausibility = df.count()

    # Haversine straight-line distance in kilometres (same method as the notebook).
    lat1 = F.radians(F.col("pickup_latitude"))
    lat2 = F.radians(F.col("dropoff_latitude"))
    dlat = lat2 - lat1
    dlon = F.radians(F.col("dropoff_longitude")) - F.radians(F.col("pickup_longitude"))

    haversine_a = (
        F.pow(F.sin(dlat / 2), 2)
        + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin(dlon / 2), 2)
    )
    # Clamp for numerical stability before asin.
    haversine_a = F.least(F.lit(1.0), F.greatest(F.lit(0.0), haversine_a))

    df = (
        df.withColumn("distance_km", 2 * F.lit(6371.0) * F.asin(F.sqrt(haversine_a)))
        .withColumn("pickup_hour", F.hour("_pickup_ts").cast("double"))
        .withColumn("pickup_month", F.month("_pickup_ts").cast("double"))
        # Spark dayofweek: Sunday=1 ... Saturday=7 (same convention as the notebook).
        .withColumn("day_of_week", F.dayofweek("_pickup_ts").cast("double"))
        .withColumn(
            "is_weekend",
            F.col("day_of_week").isin(1.0, 7.0).cast("double"),
        )
        .withColumn(
            "time_of_day",
            F.when(F.col("pickup_hour").between(6, 11), "morning")
             .when(F.col("pickup_hour").between(12, 16), "afternoon")
             .when(F.col("pickup_hour").between(17, 21), "evening")
             .otherwise("night"),
        )
        .withColumn(
            "distance_category",
            F.when(F.col("distance_km") < 2, "short")
             .when(F.col("distance_km") < 5, "medium")
             .otherwise("long"),
        )
    )

    # Use optional original categorical fields when they exist in this dataset.
    categorical_columns = ["time_of_day", "distance_category"]
    for optional_col in ["vendor_id", "store_and_fwd_flag"]:
        if optional_col in df.columns:
            categorical_columns.append(optional_col)

    # Same plausibility rule as `is_valid_trip` in the feature-engineering notebook.
    # speed_kmh is used ONLY to filter here; it is never a model input.
    df = df.withColumn(
        "_speed_kmh", F.col("distance_km") / (F.col("trip_duration") / 3600.0)
    )
    df = df.filter(
        F.col("trip_duration").between(60, 3 * 3600)
        & (F.col("distance_km") >= 0.1)
        & (F.col("_speed_kmh") <= 100)
    )

    # Training target: log(1 + seconds). Predictions are converted back to seconds.
    df = df.withColumn("label", F.log1p(F.col("trip_duration")))

    # Fill missing category values so StringIndexer can process them.
    for name in categorical_columns:
        df = df.withColumn(name, F.coalesce(F.col(name).cast("string"), F.lit("unknown")))

    numeric_columns = [
        "passenger_count",
        "pickup_longitude", "pickup_latitude",
        "dropoff_longitude", "dropoff_latitude",
        "distance_km",
        "pickup_hour", "pickup_month", "day_of_week", "is_weekend",
    ]

    # Remove rows with missing/non-finite values in required model columns.
    # Imputer below handles any remaining nulls introduced in numeric features.
    for name in numeric_columns + ["trip_duration"]:
        df = df.filter(F.col(name).isNotNull())
        df = df.filter(~F.isnan(F.col(name)))

    return df.select(
        "trip_duration", "label", *numeric_columns, *categorical_columns
    ), numeric_columns, categorical_columns, n_before_plausibility


def build_feature_stages(numeric_columns, categorical_columns):
    """Build a shared MLlib preprocessing pipeline for both algorithms."""
    imputed_columns = [f"{c}_imputed" for c in numeric_columns]
    imputer = Imputer(
        inputCols=numeric_columns,
        outputCols=imputed_columns,
        strategy="median",
    )

    indexers = [
        StringIndexer(
            inputCol=c,
            outputCol=f"{c}_index",
            handleInvalid="keep",
        )
        for c in categorical_columns
    ]

    indexed_columns = [f"{c}_index" for c in categorical_columns]
    encoded_columns = [f"{c}_ohe" for c in categorical_columns]

    encoder = OneHotEncoder(
        inputCols=indexed_columns,
        outputCols=encoded_columns,
        handleInvalid="keep",
    )

    assembler = VectorAssembler(
        inputCols=imputed_columns + encoded_columns,
        outputCol="features",
        handleInvalid="keep",
    )

    return [imputer, *indexers, encoder, assembler]


def add_seconds(predictions):
    """Convert log-scale predictions back to seconds (never below zero)."""
    return predictions.withColumn(
        "predicted_seconds", F.greatest(F.expm1(F.col("prediction")), F.lit(0.0))
    )


def evaluate_model(predictions, model_name):
    """Return metrics on the held-out test data.

    RMSE_LOG / R2_LOG: on the log scale the model was trained on (RMSE_LOG is the
    RMSLE used by the Kaggle competition). RMSE / MAE / R2: in seconds.
    """
    def score(metric, label, pred):
        return float(RegressionEvaluator(
            labelCol=label, predictionCol=pred, metricName=metric
        ).evaluate(predictions))

    results = {
        "RMSE_LOG": score("rmse", "label", "prediction"),
        "R2_LOG": score("r2", "label", "prediction"),
        "RMSE": score("rmse", "trip_duration", "predicted_seconds"),
        "MAE": score("mae", "trip_duration", "predicted_seconds"),
        "R2": score("r2", "trip_duration", "predicted_seconds"),
    }
    results["model"] = model_name
    return results


def main():
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(
            f"Parquet input directory does not exist: {input_path}\n"
            "Extract nyc_taxi_parquet.zip into the project's data/ directory "
            "or pass the correct path with --input."
        )

    output_path.mkdir(parents=True, exist_ok=True)
    spark = create_spark(args.master, args.shuffle_partitions, args.driver_memory)
    spark.sparkContext.setLogLevel("WARN")

    try:
        print(f"Reading Parquet data from: {input_path}")
        raw_df = spark.read.parquet(str(input_path))
        print(f"Original Parquet row count: {raw_df.count():,}")
        raw_df.printSchema()

        data, numeric_columns, categorical_columns, n_before = prepare_features(raw_df)
        data = data.cache()
        usable_count = data.count()
        print(f"Rows after basic cleaning:      {n_before:,}")
        print(f"Rows after ML preparation:      {usable_count:,} "
              f"({n_before - usable_count:,} implausible trips excluded)")
        print(f"Numeric features: {numeric_columns}")
        print(f"Categorical features: {categorical_columns}")

        if usable_count < 100:
            raise ValueError(
                f"Only {usable_count} usable rows remain; not enough for a reliable split."
            )

        train_df, test_df = data.randomSplit(
            [1.0 - args.test_size, args.test_size],
            seed=args.seed,
        )
        train_df = train_df.cache()
        test_df = test_df.cache()

        train_count = train_df.count()
        test_count = test_df.count()
        print(f"Training rows: {train_count:,}")
        print(f"Testing rows:  {test_count:,}")

        feature_stages = build_feature_stages(
            numeric_columns, categorical_columns
        )

        # Model 1: Linear Regression.
        # StandardScaler is used because numerical inputs have different scales.
        linear_model = LinearRegression(
            featuresCol="scaled_features",
            labelCol="label",
            predictionCol="prediction",
            maxIter=100,
            regParam=0.01,
            elasticNetParam=0.1,
        )
        linear_pipeline = Pipeline(stages=[
            *feature_stages,
            StandardScaler(
                inputCol="features",
                outputCol="scaled_features",
                withMean=False,
                withStd=True,
            ),
            linear_model,
        ])

        print("\nTraining Linear Regression...")
        linear_fitted = linear_pipeline.fit(train_df)
        linear_predictions = add_seconds(linear_fitted.transform(test_df).select(
            "trip_duration", "label", "prediction"
        )).cache()
        linear_metrics = evaluate_model(
            linear_predictions, "Linear Regression"
        )
        linear_fitted.write().overwrite().save(
            str(output_path / "linear_regression_model")
        )

        # Model 2: Random Forest Regression.
        random_forest = RandomForestRegressor(
            featuresCol="features",
            labelCol="label",
            predictionCol="prediction",
            numTrees=30,
            maxDepth=8,
            seed=args.seed,
            subsamplingRate=0.8,
        )
        rf_pipeline = Pipeline(stages=[
            *feature_stages,
            random_forest,
        ])

        print("\nTraining Random Forest Regressor...")
        rf_fitted = rf_pipeline.fit(train_df)
        rf_predictions = add_seconds(rf_fitted.transform(test_df).select(
            "trip_duration", "label", "prediction"
        )).cache()
        rf_metrics = evaluate_model(
            rf_predictions, "Random Forest Regressor"
        )
        rf_fitted.write().overwrite().save(
            str(output_path / "random_forest_model")
        )

        # Compare both models on exactly the same test set.
        metrics = [linear_metrics, rf_metrics]
        print("\nMODEL COMPARISON (same test set)")
        print("-" * 92)
        print(f"{'Model':<26} {'RMSE_LOG':>9} {'R2_LOG':>8} "
              f"{'RMSE(s)':>10} {'MAE(s)':>10} {'R2(s)':>8}")
        for item in metrics:
            print(
                f"{item['model']:<26} "
                f"{item['RMSE_LOG']:>9.4f} "
                f"{item['R2_LOG']:>8.4f} "
                f"{item['RMSE']:>10.1f} "
                f"{item['MAE']:>10.1f} "
                f"{item['R2']:>8.4f}"
            )

        # Save compact predictions for later plots/error analysis.
        linear_output = linear_predictions.withColumn(
            "model", F.lit("Linear Regression")
        )
        rf_output = rf_predictions.withColumn(
            "model", F.lit("Random Forest Regressor")
        )
        (
            linear_output.unionByName(rf_output)
            .write.mode("overwrite")
            .parquet(str(output_path / "test_predictions"))
        )

        # Save metrics in a simple JSON file for the project report.
        report = {
            "problem": "NYC taxi trip duration prediction",
            "target": "trip_duration (seconds)",
            "input_parquet": str(input_path),
            "target_transform": "log1p(trip_duration); predictions converted back with expm1",
            "plausibility_filter": "60 <= trip_duration <= 10800 s, distance_km >= 0.1, speed <= 100 km/h",
            "rows_after_basic_cleaning": n_before,
            "rows_excluded_as_implausible": n_before - usable_count,
            "total_usable_rows": usable_count,
            "training_rows": train_count,
            "testing_rows": test_count,
            "test_fraction": args.test_size,
            "random_seed": args.seed,
            "numeric_features": numeric_columns,
            "categorical_features": categorical_columns,
            "models": metrics,
            "metric_interpretation": {
                "RMSE_LOG": "Error on the log scale the models were trained on (RMSLE); lower is better.",
                "R2_LOG": "Share of the variance of log-duration explained; closer to 1 is better.",
                "RMSE": "Typical prediction error scale in seconds; penalizes large errors more.",
                "MAE": "Average absolute prediction error in seconds.",
                "R2": "Proportion of target variance explained; closer to 1 is better.",
            },
        }
        metrics_file = output_path / "model_metrics.json"
        metrics_file.write_text(json.dumps(report, indent=4), encoding="utf-8")

        best_rmse = min(metrics, key=lambda x: x["RMSE_LOG"])
        print("\nBest model by RMSE_LOG:", best_rmse["model"])
        print("Saved metrics:", metrics_file)
        print("Saved models and test predictions under:", output_path)

        linear_predictions.unpersist()
        rf_predictions.unpersist()
        train_df.unpersist()
        test_df.unpersist()
        data.unpersist()

    finally:
        spark.stop()
        print("\nSpark session stopped.")


if __name__ == "__main__":
    main()
