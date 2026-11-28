# Multi-Horizon Bike-Sharing Demand Forecasting

DSC5001 Statistical Machine Learning course project, team "Machine Not Learning".

Members: BAI Yingdong, SUN Haixiang, YAO Zixuan, ZHAI Junsong.

## Overview

We forecast system-wide hourly demand for Capital Bikeshare (Washington, D.C.) using the 2025 public trip records. Trips are aggregated into an hourly series (8,760 hours), and we forecast 1, 3, 6 and 24 hours ahead. The models are compared against a seasonal baseline that uses the ride count from the same hour one week earlier.

Research questions:

1. How do different regression models (OLS, Ridge, Lasso, spline regression) compare in predicting hourly demand?
2. Do historical usage features and weather information improve predictions beyond calendar information alone?
3. How does accuracy change when forecasting further ahead?
4. Under what conditions do predictions become less accurate?

Setup in brief:

- **Target:** hourly ride count for the whole system.
- **Features:** calendar variables (hour x weekend, day of week, day-of-year cycle, public holiday), lagged and rolling usage (only information available at the forecast origin), and hourly weather.
- **Validation:** data from 2025-01-08 to 2025-09-30 is used for training and 5-fold rolling-origin cross-validation. The last quarter (2025-10-01 to 2025-12-31) is held out as the final test set. Preprocessing is fitted inside each training window.
- **Metrics:** MAE and RMSE in rides per hour.
- **Weather assumption:** weather at the target hour is used as if it were a perfect forecast, so the results are an upper bound for what a real weather forecast would give.

## Main results

Test MAE / RMSE on the held-out last quarter, using the log(1 + y) target with the full feature set (Ridge):

| Horizon | Seasonal baseline | Ridge (log1p) |
| :---: | :---: | :---: |
| 1 h | 142.77 / 240.77 | 57.93 / 92.06 |
| 3 h | 142.77 / 240.77 | 95.60 / 149.21 |
| 6 h | 142.77 / 240.77 | 111.48 / 172.40 |
| 24 h | 142.77 / 240.77 | 112.80 / 178.18 |

The full comparison of all models and horizons is in `outputs/metrics/summary_model_comparison.csv`. Figures are in `outputs/figures/`.

## Data

### 1. Capital Bikeshare trip data (manual download)

The trip data are not included in this repository because of their size (about 1.2 GB of CSV files).

1. Go to the official data page: <https://capitalbikeshare.com/system-data>. The files are hosted at <https://s3.amazonaws.com/capitalbikeshare-data/index.html>.
2. Download the 12 monthly files for 2025, `202501-capitalbikeshare-tripdata.zip` to `202512-capitalbikeshare-tripdata.zip`. For example:
   `https://s3.amazonaws.com/capitalbikeshare-data/202501-capitalbikeshare-tripdata.zip`
3. Unzip them and put the CSV files in a folder called `dataset/` at the project root, so that the layout is:

```
dataset/
  202501-capitalbikeshare-tripdata.csv
  202502-capitalbikeshare-tripdata.csv
  ...
  202512-capitalbikeshare-tripdata.csv
```

The cleaning script reads every file matching `2025??-capitalbikeshare-tripdata.csv` in this folder. Please check the data license on the Capital Bikeshare page before reusing the data.

### 2. Weather data (downloaded by the code)

Hourly weather for Washington, D.C. (2 m temperature, apparent temperature, humidity, precipitation, snowfall, wind speed) comes from the free [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis). No API key is needed. `step2b_fetch_weather.py` downloads it, so an internet connection is required for that step.

### 3. Generated data

`data_processed/` (hourly series, weather table, feature tables per horizon) is created by the scripts and is not tracked in git.

## Requirements

- Python 3
- numpy, pandas, matplotlib
- scikit-learn 1.4 or newer (the code uses `root_mean_squared_error`)
- holidays

```bash
pip install numpy pandas matplotlib "scikit-learn>=1.4" holidays
```

## How to run

Run the scripts from the project root in this order. Paths, dates, horizons and the train/test split are set in `config.py`.

```bash
python 01_data_cleaning/step1_clean_and_aggregate.py
python 01_data_cleaning/step2_eda_basic.py
python 01_data_cleaning/step2b_fetch_weather.py
python 02_feature_engineering/step3_build_features.py
python 03_modeling/step4_seasonal_baseline.py
python 03_modeling/step5_ridge_rolling_cv.py
python 03_modeling/step5b_ridge_log1p_rolling_cv.py
python 03_modeling/step5c_model_comparison_ols_lasso_spline.py
python 03_modeling/step5d_subgroup_modeling.py
python 04_evaluation/step6_evaluate_and_plot.py
python 04_evaluation/step6b_compare_raw_vs_log1p.py
python 04_evaluation/step6c_plot_model_comparison.py
python 04_evaluation/step6d_error_detective_and_buffer.py
```

## Repository structure

| Path | Content |
| :--- | :--- |
| `config.py` | Shared paths, date range, horizons, split date, CV settings |
| `01_data_cleaning/` | Cleaning and hourly aggregation (step 1), EDA (step 2), weather download (step 2b) |
| `02_feature_engineering/` | Calendar, lag and weather features for each horizon (step 3) |
| `03_modeling/` | Seasonal baseline (4), Ridge with rolling CV (5), log1p target (5b), OLS / Ridge / Lasso / spline comparison (5c), member vs. casual and e-bike analysis (5d) |
| `04_evaluation/` | Result tables and figures (6, 6b, 6c), error analysis and safety buffer (6d) |
| `outputs/metrics/` | Metric tables and test-set predictions (CSV) |
| `outputs/figures/` | Figures 01-14 |

## Notes

- Early scripts were first written for a January-March subset, so some docstrings and printed messages still mention that period. The code itself uses the full-year settings in `config.py`.
- Results are for one city and one year. Weather is treated as known at forecast time (see above).
