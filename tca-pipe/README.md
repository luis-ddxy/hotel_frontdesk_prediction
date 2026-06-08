# TCA Pipeline - Hotel Frontdesk prediction 

[![Powered by Kedro](https://img.shields.io/badge/powered_by-kedro-ffc900?logo=kedro)](https://kedro.org)

# Hotel Front Desk Load Forecasting Pipeline

## Overview

This project implements an end-to-end forecasting pipeline for predicting the hourly front-desk load of a hotel.

The solution combines:

* SARIMA as a baseline time-series forecasting model.
* LightGBM as a residual correction model.
* Hierarchical clustering to characterize daily load shapes.
* Calendar and operational features derived from reservation data.

The project is implemented using **Kedro** to ensure reproducibility, modularity, and maintainability.

---

## Project Structure

```text
data/
├── 01_raw/
│   └── hothsp.parquet
│
├── 03_primary/
│   └── clean_ops_data.parquet
│
├── 04_feature/
│   ├── expected_flow.csv
│   ├── actual_flow.csv
│   ├── hourly_flow.csv
│   ├── cluster_feature.csv
│   ├── sarima_predictions.csv
│   ├── sarima_residuals.parquet
│   └── residual_features.parquet
│
├── 05_model_input/
│   ├── model_input_base.parquet
│   ├── model_input_features_base.parquet
│   └── lightgbm_input_table.parquet
│
├── 06_models/
│   ├── sarima_model.pkl
│   └── lightgbm_model.pkl
│
└── 07_model_output/
    ├── lightgbm_predictions.parquet
    └── final_predictions.parquet
```

---

## Pipeline Flow

### 1. Cleaning

Input:

```text
hothsp.parquet
```

Output:

```text
clean_ops_data.parquet
```

Tasks:

* Filter relevant reservation statuses.
* Handle missing values.
* Estimate missing reservation hours.
* Standardize date and time fields.

---

### 2. Flow Construction

Input:

```text
clean_ops_data
```

Outputs:

```text
expected_flow
actual_flow
hourly_flow
```

Generated metrics:

* Expected arrivals.
* Expected departures.
* Expected operational load.
* Actual arrivals.
* Actual departures.
* Actual operational load.
* Hourly front-desk load.

---

### 3. Daily Shape Clustering

Inputs:

```text
hourly_flow
actual_flow
```

Output:

```text
cluster_feature
```

Process:

* Construct one time series per day.
* Normalize hourly load using actual daily load.
* Compute correlation distance.
* Apply hierarchical clustering.
* Assign one cluster label per day.
* Expand cluster labels back to hourly granularity.

---

### 4. Base Modeling Dataset

Inputs:

```text
hourly_flow
expected_flow
cluster_feature
```

Output:

```text
model_input_base
```

This dataset combines operational load information with cluster assignments and expected flow indicators.

---

### 5. Calendar Feature Engineering

Input:

```text
model_input_base
```

Output:

```text
model_input_features_base
```

Features include:

* Hour of day.
* Day of week.
* Month.
* Weekend indicator.
* Holiday indicator.
* Holiday eve indicator.
* Fortnight indicator.
* Vacation indicators.
* Peak-hour indicators.
* Day-type classification.

---

### 6. SARIMA Baseline Forecast

Input:

```text
model_input_features_base
```

Output:

```text
sarima_predictions
```

The SARIMA model generates the baseline hourly forecast.

Model persistence:

```text
data/06_models/sarima_model.pkl
```

Behavior:

* Load existing model if available.
* Train and save model if it does not exist.
* Retraining can be forced through configuration.

---

### 7. Residual Computation

Inputs:

```text
model_input_features_base
sarima_predictions
```

Output:

```text
sarima_residuals
```

Residual definition:

```text
Residual = Actual Hourly Load − SARIMA Prediction
```

---

### 8. Residual Feature Engineering

Input:

```text
sarima_residuals
```

Output:

```text
residual_features
```

Features include:

* Multiple lagged residuals.
* Rolling averages.
* Momentum features.
* Historical hour/day residual averages.

---

### 9. LightGBM Modeling Dataset

Inputs:

```text
model_input_features_base
sarima_predictions
residual_features
sarima_residuals
```

Output:

```text
lightgbm_input_table
```

This dataset contains all explanatory variables required to predict SARIMA residuals.

---

### 10. LightGBM Residual Prediction

Input:

```text
lightgbm_input_table
```

Output:

```text
lightgbm_predictions
```

Target:

```text
sarima_residual
```

Model persistence:

```text
data/06_models/lightgbm_model.pkl
```

Behavior:

* Load existing model if available.
* Train and save model if it does not exist.
* Retraining can be forced through configuration.

---

### 11. Final Forecast

Input:

```text
lightgbm_predictions
```

Output:

```text
final_predictions
```

Final prediction:

```text
Final Forecast =
    SARIMA Prediction
    +
    Predicted Residual
```

---

## Running the Pipeline

Execute the full workflow:

```bash
kedro run --pipeline prediction_input
```

Visualize the DAG:

```bash
kedro viz
```

---

## Model Persistence

Models are stored in:

```text
data/06_models/
```

Configuration:

```yaml
models:
  retrain: false
```

Behavior:

* `false`: load existing models.
* `true`: retrain and overwrite existing models.

---

## Outputs

The final artifact generated by the pipeline is:

```text
data/07_model_output/final_predictions.parquet
```

containing hourly front-desk load forecasts.
