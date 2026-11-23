"""
Step 5b: Log-Transformed Ridge Regression (log1p target) with Rolling-Origin CV.

This script addresses the additive scale mismatch and heteroscedasticity observed
in raw-scale Ridge regression (e.g., over-predicting 0-5 AM demand and under-
predicting evening peaks when weather/seasonal shifts occur). It fits Ridge
regression on z = log(1 + y) across all horizons (h = 1, 3, 6, 24) and all four
feature sets:
  1. ridge_log1p_calendar
  2. ridge_log1p_calendar_weather
  3. ridge_log1p_calendar_lags
  4. ridge_log1p_calendar_lags_weather

For lag-based models, historical count features are also log1p-transformed inside
the preprocessing Pipeline so that lag relationships remain log-linear (multiplicative
elasticity) rather than exponential. Predictions are mapped back to the original
ride-count scale via expm1(z_hat) before computing MAE and RMSE, ensuring an exact
apples-to-apples comparison with Step 4 and Step 5.

Input:
    data_processed/features_by_horizon/features_h{1,3,6,24}.csv
Output:
    outputs/metrics/ridge_log1p_metrics.csv
    outputs/metrics/ridge_log1p_test_predictions.csv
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
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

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


def get_feature_sets(df: pd.DataFrame) -> dict[str, tuple[list[str], list[str], list[str]]]:
    """
    Return feature sets as (cat_cols, linear_num_cols, log_num_cols).
    Historical count/rolling lag features are placed in log_num_cols so they are
    log1p-transformed prior to standardization.
    """
    sets = {
        "ridge_log1p_calendar": (CALENDAR_CAT_COLS, CALENDAR_NUM_COLS, []),
        "ridge_log1p_calendar_lags": (CALENDAR_CAT_COLS, CALENDAR_NUM_COLS, LAG_NUM_COLS),
    }
    if all(col in df.columns for col in WEATHER_NUM_COLS):
        sets["ridge_log1p_calendar_weather"] = (
            CALENDAR_CAT_COLS,
            CALENDAR_NUM_COLS + WEATHER_NUM_COLS,
            [],
        )
        sets["ridge_log1p_calendar_lags_weather"] = (
            CALENDAR_CAT_COLS,
            CALENDAR_NUM_COLS + WEATHER_NUM_COLS,
            LAG_NUM_COLS,
        )
    return sets


def build_log1p_ridge_pipeline(
    cat_cols: list[str],
    linear_num_cols: list[str],
    log_num_cols: list[str],
    alpha: float,
) -> Pipeline:
    """Create a leakage-safe preprocessing + Ridge pipeline for log1p(y) modeling."""
    transformers = [
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), linear_num_cols),
    ]
    if log_num_cols:
        log_pipe = Pipeline(
            steps=[
                ("log1p", FunctionTransformer(np.log1p, validate=False)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("log_lags", log_pipe, log_num_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def tune_and_evaluate_log1p_ridge(
    df: pd.DataFrame,
    model_name: str,
    cat_cols: list[str],
    linear_num_cols: list[str],
    log_num_cols: list[str],
    horizon: int,
) -> tuple[dict, pd.DataFrame]:
    """Tune Ridge alpha on log1p(y) via rolling CV; evaluate metrics on original scale."""
    test_cutoff = pd.Timestamp(config.TEST_START_DATE)
    train_cv_df = df[df["timestamp"] < test_cutoff].reset_index(drop=True)
    test_df = df[df["timestamp"] >= test_cutoff].reset_index(drop=True)

    feature_cols = cat_cols + linear_num_cols + log_num_cols
    X_train_cv = train_cv_df[feature_cols]
    y_train_cv = train_cv_df["ride_count"].to_numpy()
    z_train_cv = np.log1p(y_train_cv)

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
            pipe = build_log1p_ridge_pipeline(
                cat_cols, linear_num_cols, log_num_cols, alpha=alpha
            )
            pipe.fit(X_train_cv.iloc[train_idx], z_train_cv[train_idx])

            # Map log-scale predictions back to original ride-count scale
            z_pred_val = pipe.predict(X_train_cv.iloc[val_idx])
            y_pred_val = np.clip(np.expm1(z_pred_val), 0.0, None)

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

    # Refit best pipeline on full Train/CV pool and evaluate on held-out Test set
    final_pipe = build_log1p_ridge_pipeline(
        cat_cols, linear_num_cols, log_num_cols, alpha=best_alpha
    )
    final_pipe.fit(X_train_cv, z_train_cv)
    z_pred_test = final_pipe.predict(X_test)
    y_pred_test = np.clip(np.expm1(z_pred_test), 0.0, None)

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

        for model_name, (cat_cols, linear_num_cols, log_num_cols) in feature_sets.items():
            metrics, preds_df = tune_and_evaluate_log1p_ridge(
                df=df,
                model_name=model_name,
                cat_cols=cat_cols,
                linear_num_cols=linear_num_cols,
                log_num_cols=log_num_cols,
                horizon=h,
            )
            all_metrics.append(metrics)
            all_preds.append(preds_df)
            print(
                f"[{model_name:<33} | h={h:>2}h | alpha={metrics['best_alpha']:<6}] "
                f"CV MAE: {metrics['cv_mae_mean']:.2f} +/- {metrics['cv_mae_std']:.2f} | "
                f"CV RMSE: {metrics['cv_rmse_mean']:.2f} +/- {metrics['cv_rmse_std']:.2f} | "
                f"Test MAE: {metrics['test_mae']:.2f} | Test RMSE: {metrics['test_rmse']:.2f}"
            )

    metrics_df = pd.DataFrame(all_metrics)
    preds_all_df = pd.concat(all_preds, ignore_index=True)

    metrics_path = config.METRICS_DIR / "ridge_log1p_metrics.csv"
    preds_path = config.METRICS_DIR / "ridge_log1p_test_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)
    preds_all_df.to_csv(preds_path, index=False)

    print(f"Saved log1p Ridge metrics to: {metrics_path}")
    print(f"Saved log1p Ridge test predictions to: {preds_path}")


if __name__ == "__main__":
    main()
