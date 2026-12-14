# MLlib: NYC Taxi Trip Duration Prediction

## Goal
Predict `trip_duration` (seconds) using the cleaned NYC Taxi Parquet dataset.
The script compares two Spark MLlib regression algorithms:

1. Linear Regression
2. Random Forest Regressor

Both models use the same deterministic training/test split and are evaluated
with RMSE, MAE, and R2 (in seconds) and with RMSE_LOG / R2_LOG (log scale).

## Input data
Extract `nyc_taxi_parquet.zip` so that the project contains:

```text
data/
  nyc_taxi_parquet/
    part-....snappy.parquet
    ...
```

The script reads the Parquet directory directly. It does not require CSV
conversion or pandas.

## Install
Use the project's requirements:

```bash
pip install -r requirements.txt
```

Java must also be installed and configured for the installed PySpark version.

## Run from the project root

```bash
python ml/nyc_taxi_mllib.py
```

Optional arguments:

```bash
python ml/nyc_taxi_mllib.py --input data/nyc_taxi_parquet --output ml/outputs
```

## Target and filtering
- **Implausible trips are excluded** with the same rule as `is_valid_trip` in the
  feature-engineering notebook: 60 s to 3 h, at least 0.1 km, at most 100 km/h.
  Before this filter, about 400 near-24-hour records (0.14 % of trips) caused
  roughly 98 % of the squared error and pushed R2 to about 0.03.
- **Models are trained on `log(1 + trip_duration)`.** Predictions are converted
  back to seconds (never below zero) for RMSE / MAE / R2. `RMSE_LOG` is the RMSLE
  used by the Kaggle competition.
- Reported errors therefore describe plausible trips only. State this and the
  number of excluded trips (printed at run time, saved in `model_metrics.json`)
  in the report's limitations.

## If Spark runs out of memory
Raise the driver memory, e.g. `python ml/nyc_taxi_mllib.py --driver-memory 6g`,
and close other programs. Fewer trees (`numTrees`) or a smaller `maxDepth` in the
script also reduce memory use.

## Outputs

- `ml/outputs/linear_regression_model/` – fitted Linear Regression pipeline
- `ml/outputs/random_forest_model/` – fitted Random Forest pipeline
- `ml/outputs/model_metrics.json` – row counts, feature lists, and evaluation metrics
- `ml/outputs/test_predictions/` – actual and predicted durations for both models, in Parquet

## Feature leakage
`dropoff_datetime` is used only to validate timestamp order; it is not included
in the feature vector. `speed_kmh` is deliberately excluded because it is
calculated using `trip_duration`, the value being predicted.

The script derives pickup hour, month, weekday, weekend flag, Haversine
straight-line distance, time-of-day category, and distance category from the
original columns. It also uses `vendor_id` and `store_and_fwd_flag` if they
exist in the Parquet schema.

## Interpreting the metrics
- Lower RMSE is better.
- Lower MAE is better.
- Higher R2 is better.

Use the actual generated metrics in the report. Do not assume Random Forest
will outperform Linear Regression before running the experiment.
