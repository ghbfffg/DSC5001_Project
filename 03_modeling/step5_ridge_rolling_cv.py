"""
Step 5: Ridge Regression with Rolling-Origin Cross-Validation.

This script trains and evaluates L2-regularized linear regression (Ridge) across
multiple forecasting horizons (h = 1, 3, 6, 24 hours) under progressive feature sets:
  1. ridge_calendar              : Calendar features only.
  2. ridge_calendar_weather      : Calendar + Weather features (if weather columns exist).
  3. ridge_calendar_lags         : Calendar + horizon-safe historical lags & rolling stats.
  4. ridge_calendar_lags_weather : Calendar + Historical lags + Weather features.

All preprocessing (OneHotEncoder for categorical features and StandardScaler for
numerical features) is encapsulated inside a scikit-learn Pipeline and fitted
strictly within each training window to prevent data leakage. Hyperparameter
alpha is tuned via TimeSeriesSplit rolling-origin CV, then refitted on the full
Train/CV pool and evaluated on the held-out final test set (predictions clipped
at zero for non-negative ride counts).

Input:
    data_processed/features_by_horizon/features_h{1,3,6,24}.csv
Output:
    outputs/metrics/ridge_metrics.csv
    outputs/metrics/ridge_test_predictions.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

CALENDAR_CAT_COLS = ["hour_x_weekend", "day_of_week"]
CALENDAR_NUM_COLS = ["is_holiday", "doy_sin", "doy_cos"]
LAG_NUM_COLS = [
    "lag_h",
    "lag_h_plus_1",
    "lag_24",
    "lag_168",
    "roll_mean_3h",
    "roll_mean_24h",
    "roll_std_24h",
]
WEATHER_NUM_COLS = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "precipitation",
    "snowfall",
    "wind_speed_10m",
    "is_raining",
    "is_snowing",
]


def get_feature_sets(df: pd.DataFrame) -> dict[str, tuple[list[str], list[str]]]:
    """Return available feature sets based on whether weather columns are present."""
    sets = {
        "ridge_calendar": (CALENDAR_CAT_COLS, CALENDAR_NUM_COLS),
        "ridge_calendar_lags": (CALENDAR_CAT_COLS, CALENDAR_NUM_COLS + LAG_NUM_COLS),
    }
    if all(col in df.columns for col in WEATHER_NUM_COLS):
        sets["ridge_calendar_weather"] = (
            CALENDAR_CAT_COLS,
            CALENDAR_NUM_COLS + WEATHER_NUM_COLS,
        )
        sets["ridge_calendar_lags_weather"] = (
            CALENDAR_CAT_COLS,
            CALENDAR_NUM_COLS + LAG_NUM_COLS + WEATHER_NUM_COLS,
        )
    return sets


def build_ridge_pipeline(cat_cols: list[str], num_cols: list[str], alpha: float) -> Pipeline:
    """Create a leakage-safe preprocessing + Ridge regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def tune_and_evaluate_ridge(
    df: pd.DataFrame,
    model_name: str,
    cat_cols: list[str],
    num_cols: list[str],
    horizon: int,
) -> tuple[dict, pd.DataFrame]:
    """Tune Ridge alpha via rolling-origin CV and evaluate on the held-out test set."""
    test_cutoff = pd.Timestamp(config.TEST_START_DATE)
    train_cv_df = df[df["timestamp"] < test_cutoff].reset_index(drop=True)
    test_df = df[df["timestamp"] >= test_cutoff].reset_index(drop=True)

    feature_cols = cat_cols + num_cols
    X_train_cv = train_cv_df[feature_cols]
    y_train_cv = train_cv_df["ride_count"].to_numpy()

    X_test = test_df[feature_cols]
    y_test = test_df["ride_count"].to_numpy()

    tscv = TimeSeriesSplit(n_splits=config.N_CV_SPLITS)

    best_alpha = None
    best_cv_rmse = np.inf
    best_stats = {}

    for alpha in config.RIDGE_ALPHAS:
        fold_maes = []
        fold_rmses = []

        for train_idx, val_idx in tscv.split(X_train_cv):
            pipe = build_ridge_pipeline(cat_cols, num_cols, alpha=alpha)
            pipe.fit(X_train_cv.iloc[train_idx], y_train_cv[train_idx])

            y_pred_val = np.clip(pipe.predict(X_train_cv.iloc[val_idx]), 0.0, None)
            fold_maes.append(mean_absolute_error(y_train_cv[val_idx], y_pred_val))
            fold_rmses.append(root_mean_squared_error(y_train_cv[val_idx], y_pred_val))

        mean_rmse = float(np.mean(fold_rmses))
        if mean_rmse < best_cv_rmse:
            best_cv_rmse = mean_rmse
            best_alpha = alpha
            best_stats = {
                "cv_mae_mean": float(np.mean(fold_maes)),
                "cv_mae_std": float(np.std(fold_maes)),
                "cv_rmse_mean": mean_rmse,
                "cv_rmse_std": float(np.std(fold_rmses)),
            }

    # Refit best pipeline on the entire Train/CV pool and evaluate on Final Test
    final_pipe = build_ridge_pipeline(cat_cols, num_cols, alpha=best_alpha)
    final_pipe.fit(X_train_cv, y_train_cv)
    y_pred_test = np.clip(final_pipe.predict(X_test), 0.0, None)

    test_mae = float(mean_absolute_error(y_test, y_pred_test))
    test_rmse = float(root_mean_squared_error(y_test, y_pred_test))

    metrics = {
        "model": model_name,
        "horizon": horizon,
        "best_alpha": best_alpha,
        **best_stats,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
    }

    preds_df = pd.DataFrame(
        {
            "timestamp": test_df["timestamp"],
            "model": model_name,
            "horizon": horizon,
            "y_true": y_test,
            "y_pred": y_pred_test,
        }
    )
    return metrics, preds_df


def main() -> None:
    config.ensure_directories()

    all_metrics = []
    all_preds = []

    for h in config.HORIZONS:
        feat_path = config.FEATURES_DIR / f"features_h{h}.csv"
        if not feat_path.exists():
            raise FileNotFoundError(
                f"Feature file not found: {feat_path}. Please run step3_build_features.py first."
            )
        df = pd.read_csv(feat_path, parse_dates=["timestamp"])
        feature_sets = get_feature_sets(df)

        for model_name, (cat_cols, num_cols) in feature_sets.items():
            metrics, preds_df = tune_and_evaluate_ridge(
                df=df,
                model_name=model_name,
                cat_cols=cat_cols,
                num_cols=num_cols,
                horizon=h,
            )
            all_metrics.append(metrics)
            all_preds.append(preds_df)
            print(
                f"[{model_name:<27} | h={h:>2}h | alpha={metrics['best_alpha']:<6}] "
                f"CV MAE: {metrics['cv_mae_mean']:.2f} +/- {metrics['cv_mae_std']:.2f} | "
                f"CV RMSE: {metrics['cv_rmse_mean']:.2f} +/- {metrics['cv_rmse_std']:.2f} | "
                f"Test MAE: {metrics['test_mae']:.2f} | Test RMSE: {metrics['test_rmse']:.2f}"
            )

    metrics_df = pd.DataFrame(all_metrics)
    preds_all_df = pd.concat(all_preds, ignore_index=True)

    metrics_path = config.METRICS_DIR / "ridge_metrics.csv"
    preds_path = config.METRICS_DIR / "ridge_test_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)
    preds_all_df.to_csv(preds_path, index=False)

    print(f"Saved Ridge metrics to: {metrics_path}")
    print(f"Saved Ridge test predictions to: {preds_path}")


if __name__ == "__main__":
    main()
