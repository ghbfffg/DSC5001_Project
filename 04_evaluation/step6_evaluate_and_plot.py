"""
Step 6: Model Comparison, Error Diagnostics, and Visualization.

This script aggregates evaluation metrics and test-set predictions from the
Seasonal Baseline (Step 4) and Ridge Regression models (Step 5), computes
relative error reductions over the baseline, prints a unified summary table,
and saves diagnostic figures to outputs/figures/:
  1. Test MAE and RMSE across forecasting horizons (h = 1, 3, 6, 24).
  2. Actual vs. Predicted hourly demand over a 7-day test window (h = 1).
  3. Mean Absolute Error by hour of day (0-23) on the test set (h = 1).

Input:
    outputs/metrics/baseline_metrics.csv
    outputs/metrics/ridge_metrics.csv
    outputs/metrics/baseline_test_predictions.csv
    outputs/metrics/ridge_test_predictions.csv
Output:
    outputs/metrics/summary_comparison.csv
    outputs/figures/03_mae_rmse_by_horizon.png
    outputs/figures/04_forecast_vs_actual_h1.png
    outputs/figures/05_error_by_hour_h1.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

MODEL_LABELS = {
    "seasonal_baseline": "Seasonal Baseline (t-168)",
    "ridge_calendar": "Ridge (Calendar Only)",
    "ridge_calendar_weather": "Ridge (Calendar + Weather)",
    "ridge_calendar_lags": "Ridge (Calendar + Lags)",
    "ridge_calendar_lags_weather": "Ridge (Calendar + Lags + Weather)",
}

MODEL_COLORS = {
    "seasonal_baseline": "#7f7f7f",
    "ridge_calendar": "#ff7f0e",
    "ridge_calendar_weather": "#9467bd",
    "ridge_calendar_lags": "#1f77b4",
    "ridge_calendar_lags_weather": "#2ca02c",
}

MODEL_ORDER = [
    "seasonal_baseline",
    "ridge_calendar",
    "ridge_calendar_weather",
    "ridge_calendar_lags",
    "ridge_calendar_lags_weather",
]


def load_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and combine baseline and Ridge metrics and test predictions."""
    base_m = config.METRICS_DIR / "baseline_metrics.csv"
    ridge_m = config.METRICS_DIR / "ridge_metrics.csv"
    base_p = config.METRICS_DIR / "baseline_test_predictions.csv"
    ridge_p = config.METRICS_DIR / "ridge_test_predictions.csv"

    for p in [base_m, ridge_m, base_p, ridge_p]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing required result file: {p}. "
                "Please run step4_seasonal_baseline.py and step5_ridge_rolling_cv.py first."
            )

    metrics = pd.concat([pd.read_csv(base_m), pd.read_csv(ridge_m)], ignore_index=True)
    preds = pd.concat(
        [
            pd.read_csv(base_p, parse_dates=["timestamp"]),
            pd.read_csv(ridge_p, parse_dates=["timestamp"]),
        ],
        ignore_index=True,
    )
    return metrics, preds


def add_baseline_improvement(metrics: pd.DataFrame) -> pd.DataFrame:
    """Compute percentage reduction in Test MAE and RMSE relative to Seasonal Baseline."""
    base_ref = (
        metrics[metrics["model"] == "seasonal_baseline"][
            ["horizon", "test_mae", "test_rmse"]
        ]
        .rename(columns={"test_mae": "base_mae", "test_rmse": "base_rmse"})
    )
    merged = metrics.merge(base_ref, on="horizon", how="left")
    merged["test_mae_improv_pct"] = (
        100.0 * (merged["base_mae"] - merged["test_mae"]) / merged["base_mae"]
    )
    merged["test_rmse_improv_pct"] = (
        100.0 * (merged["base_rmse"] - merged["test_rmse"]) / merged["base_rmse"]
    )
    return merged.drop(columns=["base_mae", "base_rmse"]).sort_values(
        ["horizon", "test_mae"]
    )


def plot_metrics_by_horizon(summary: pd.DataFrame) -> None:
    """Plot Test MAE and Test RMSE across horizons for each model."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)

    for model_key in MODEL_ORDER:
        sub = summary[summary["model"] == model_key].sort_values("horizon")
        if sub.empty:
            continue
        label = MODEL_LABELS[model_key]
        color = MODEL_COLORS[model_key]
        linestyle = "--" if model_key == "seasonal_baseline" else "-"

        axes[0].plot(
            sub["horizon"],
            sub["test_mae"],
            marker="o",
            linewidth=2,
            linestyle=linestyle,
            color=color,
            label=label,
        )
        axes[1].plot(
            sub["horizon"],
            sub["test_rmse"],
            marker="s",
            linewidth=2,
            linestyle=linestyle,
            color=color,
            label=label,
        )

    axes[0].set_title("Test MAE Across Forecast Horizons", fontsize=12)
    axes[0].set_xlabel("Forecast Horizon (hours ahead)")
    axes[0].set_ylabel("MAE (rides / hour)")
    axes[0].set_xticks(config.HORIZONS)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Test RMSE Across Forecast Horizons", fontsize=12)
    axes[1].set_xlabel("Forecast Horizon (hours ahead)")
    axes[1].set_ylabel("RMSE (rides / hour)")
    axes[1].set_xticks(config.HORIZONS)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_path = config.FIGURES_DIR / "03_mae_rmse_by_horizon.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_forecast_vs_actual_h1(preds: pd.DataFrame) -> None:
    """Plot a 7-day sample of actual vs. predicted hourly rides on the test set (h=1)."""
    sub = preds[preds["horizon"] == 1].copy()
    start_ts = sub["timestamp"].min()
    end_ts = start_ts + pd.Timedelta(days=7)
    sub = sub[(sub["timestamp"] >= start_ts) & (sub["timestamp"] < end_ts)]

    actual = (
        sub[sub["model"] == "ridge_calendar_lags"]
        .sort_values("timestamp")[["timestamp", "y_true"]]
    )

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(
        actual["timestamp"],
        actual["y_true"],
        color="#222222",
        linewidth=1.8,
        label="Actual",
    )

    best_ridge_key = (
        "ridge_calendar_lags_weather"
        if "ridge_calendar_lags_weather" in sub["model"].unique()
        else "ridge_calendar_lags"
    )

    for model_key in ["seasonal_baseline", best_ridge_key]:
        m_sub = sub[sub["model"] == model_key].sort_values("timestamp")
        linestyle = "--" if model_key == "seasonal_baseline" else "-"
        alpha = 0.75 if model_key == "seasonal_baseline" else 0.9
        ax.plot(
            m_sub["timestamp"],
            m_sub["y_pred"],
            color=MODEL_COLORS[model_key],
            linestyle=linestyle,
            linewidth=1.5,
            alpha=alpha,
            label=MODEL_LABELS[model_key],
        )

    ax.set_title("1-Hour-Ahead Forecast vs. Actual (First 7 Days of Test Set)", fontsize=13)
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Hourly Ride Count")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_path = config.FIGURES_DIR / "04_forecast_vs_actual_h1.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_error_by_hour_h1(preds: pd.DataFrame) -> None:
    """Plot Test MAE by hour of day (0-23) for 1-hour-ahead forecasts."""
    sub = preds[preds["horizon"] == 1].copy()
    sub["hour"] = sub["timestamp"].dt.hour
    sub["abs_error"] = (sub["y_true"] - sub["y_pred"]).abs()

    hourly_mae = sub.groupby(["model", "hour"])["abs_error"].mean().unstack(level=0)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for model_key in MODEL_ORDER:
        if model_key in hourly_mae.columns:
            linestyle = "--" if model_key == "seasonal_baseline" else "-"
            ax.plot(
                hourly_mae.index,
                hourly_mae[model_key],
                marker="o",
                linewidth=2,
                linestyle=linestyle,
                color=MODEL_COLORS[model_key],
                label=MODEL_LABELS[model_key],
            )

    ax.set_title("Test MAE by Hour of Day (h = 1 Hour Ahead)", fontsize=13)
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Mean Absolute Error (rides / hour)")
    ax.set_xticks(range(0, 24))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_path = config.FIGURES_DIR / "05_error_by_hour_h1.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main() -> None:
    config.ensure_directories()
    metrics, preds = load_results()
    summary = add_baseline_improvement(metrics)

    summary_path = config.METRICS_DIR / "summary_comparison.csv"
    summary.to_csv(summary_path, index=False)

    print("=== Minimal Closed-Loop Evaluation Summary (Jan-Mar 2025) ===")
    display_cols = [
        "horizon",
        "model",
        "best_alpha",
        "cv_mae_mean",
        "cv_rmse_mean",
        "test_mae",
        "test_rmse",
        "test_mae_improv_pct",
    ]
    print(summary[display_cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nSaved summary table to: {summary_path}")

    plot_metrics_by_horizon(summary)
    plot_forecast_vs_actual_h1(preds)
    plot_error_by_hour_h1(preds)


if __name__ == "__main__":
    main()
