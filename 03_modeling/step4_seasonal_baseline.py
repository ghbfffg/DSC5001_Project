"""
Step 4: Seasonal Naive Baseline Evaluation (Rolling CV + Final Test Set).

This script evaluates the Seasonal Naive benchmark, which predicts hourly demand
at timestamp t using the observed ride count from the same hour of the previous
week: y_hat(t) = y(t - 168). To guarantee an apples-to-apples benchmark against
regression models, metrics (MAE and RMSE) are computed on the exact same
TimeSeriesSplit rolling-origin CV folds and the held-out final test set.

Input:
    data_processed/features_by_horizon/features_h{1,3,6,24}.csv
Output:
    outputs/metrics/baseline_metrics.csv
    outputs/metrics/baseline_test_predictions.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def evaluate_baseline_for_horizon(horizon: int) -> tuple[dict, pd.DataFrame]:
    """Compute Rolling CV and Final Test MAE/RMSE for the seasonal baseline."""
    feat_path = config.FEATURES_DIR / f"features_h{horizon}.csv"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {feat_path}. Please run step3_build_features.py first."
        )

    df = pd.read_csv(feat_path, parse_dates=["timestamp"])
    test_cutoff = pd.Timestamp(config.TEST_START_DATE)

    train_cv_df = df[df["timestamp"] < test_cutoff].reset_index(drop=True)
    test_df = df[df["timestamp"] >= test_cutoff].reset_index(drop=True)

    # Rolling-origin (expanding window) CV on the Train/CV pool
    tscv = TimeSeriesSplit(n_splits=config.N_CV_SPLITS)
    fold_maes = []
    fold_rmses = []

    for _, val_idx in tscv.split(train_cv_df):
        val_slice = train_cv_df.iloc[val_idx]
        y_val = val_slice["ride_count"].to_numpy()
        y_pred_val = val_slice["lag_168"].to_numpy()

        fold_maes.append(mean_absolute_error(y_val, y_pred_val))
        fold_rmses.append(root_mean_squared_error(y_val, y_pred_val))

    # Held-out Final Test set evaluation
    y_test = test_df["ride_count"].to_numpy()
    y_pred_test = test_df["lag_168"].to_numpy()
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_rmse = root_mean_squared_error(y_test, y_pred_test)

    metrics = {
        "model": "seasonal_baseline",
        "horizon": horizon,
        "best_alpha": np.nan,
        "cv_mae_mean": float(np.mean(fold_maes)),
        "cv_mae_std": float(np.std(fold_maes)),
        "cv_rmse_mean": float(np.mean(fold_rmses)),
        "cv_rmse_std": float(np.std(fold_rmses)),
        "test_mae": float(test_mae),
        "test_rmse": float(test_rmse),
    }

    preds_df = pd.DataFrame(
        {
            "timestamp": test_df["timestamp"],
            "model": "seasonal_baseline",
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
        metrics, preds_df = evaluate_baseline_for_horizon(horizon=h)
        all_metrics.append(metrics)
        all_preds.append(preds_df)
        print(
            f"[Seasonal Baseline | h={h:>2}h] "
            f"CV MAE: {metrics['cv_mae_mean']:.2f} +/- {metrics['cv_mae_std']:.2f} | "
            f"CV RMSE: {metrics['cv_rmse_mean']:.2f} +/- {metrics['cv_rmse_std']:.2f} | "
            f"Test MAE: {metrics['test_mae']:.2f} | Test RMSE: {metrics['test_rmse']:.2f}"
        )

    metrics_df = pd.DataFrame(all_metrics)
    preds_all_df = pd.concat(all_preds, ignore_index=True)

    metrics_path = config.METRICS_DIR / "baseline_metrics.csv"
    preds_path = config.METRICS_DIR / "baseline_test_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)
    preds_all_df.to_csv(preds_path, index=False)

    print(f"Saved baseline metrics to: {metrics_path}")
    print(f"Saved baseline test predictions to: {preds_path}")


if __name__ == "__main__":
    main()
