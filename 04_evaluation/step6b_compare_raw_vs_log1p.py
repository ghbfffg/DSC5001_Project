"""
Step 6b: Raw-Scale vs. Log1p-Scale Ridge Comparison and Diagnostic Plots.

This script compares raw-target Ridge regression (Step 5) against log1p-target
Ridge regression (Step 5b) alongside the Seasonal Baseline (Step 4). It saves
a unified comparison table and produces two presentation-ready figures:
  1. Hourly Test MAE comparison (0-23h) showing how log(1 + y) resolves both
     the 0-5 AM additive overestimation and evening peak underprediction.
  2. Multi-horizon Test MAE & RMSE comparison (h = 1, 3, 6, 24) between raw
     and log1p Ridge models.

Input:
    outputs/metrics/baseline_metrics.csv
    outputs/metrics/ridge_metrics.csv
    outputs/metrics/ridge_log1p_metrics.csv
    outputs/metrics/baseline_test_predictions.csv
    outputs/metrics/ridge_test_predictions.csv
    outputs/metrics/ridge_log1p_test_predictions.csv
Output:
    outputs/metrics/summary_raw_vs_log1p.csv
    outputs/figures/06_raw_vs_log1p_by_hour_h1.png
    outputs/figures/07_raw_vs_log1p_by_horizon.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def load_all_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load baseline, raw Ridge, and log1p Ridge metrics and test predictions."""
    metric_files = [
        config.METRICS_DIR / "baseline_metrics.csv",
        config.METRICS_DIR / "ridge_metrics.csv",
        config.METRICS_DIR / "ridge_log1p_metrics.csv",
    ]
    pred_files = [
        config.METRICS_DIR / "baseline_test_predictions.csv",
        config.METRICS_DIR / "ridge_test_predictions.csv",
        config.METRICS_DIR / "ridge_log1p_test_predictions.csv",
    ]

    for p in metric_files + pred_files:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing file: {p}. Please run steps 4, 5, and 5b first."
            )

    metrics = pd.concat([pd.read_csv(p) for p in metric_files], ignore_index=True)
    preds = pd.concat(
        [pd.read_csv(p, parse_dates=["timestamp"]) for p in pred_files],
        ignore_index=True,
    )
    return metrics, preds


def add_baseline_improvement(metrics: pd.DataFrame) -> pd.DataFrame:
    """Compute percentage improvement in Test MAE and RMSE over Seasonal Baseline."""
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


def plot_hourly_raw_vs_log1p(preds: pd.DataFrame) -> None:
    """Plot hourly Test MAE (0-23h) comparing Raw vs. Log1p Ridge for h=1."""
    sub = preds[preds["horizon"] == 1].copy()
    sub["hour"] = sub["timestamp"].dt.hour
    sub["abs_error"] = (sub["y_true"] - sub["y_pred"]).abs()
    hourly_mae = sub.groupby(["model", "hour"])["abs_error"].mean().unstack(level=0)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharex=True)

    # Panel A: Calendar + Weather (highlights the 0-5 AM additive artifact & fix)
    panel_a_models = [
        ("ridge_calendar", "Raw Ridge (Calendar Only)", "#ff7f0e", ":"),
        ("ridge_calendar_weather", "Raw Ridge (Calendar + Weather)", "#9467bd", "-"),
        ("ridge_log1p_calendar_weather", "Log1p Ridge (Calendar + Weather)", "#17becf", "-"),
    ]
    for key, label, color, ls in panel_a_models:
        if key in hourly_mae.columns:
            axes[0].plot(
                hourly_mae.index,
                hourly_mae[key],
                marker="o",
                markersize=4,
                linewidth=2,
                linestyle=ls,
                color=color,
                label=label,
            )
    axes[0].axvspan(0, 5, color="#f2f2f2", alpha=0.8, zorder=0)
    axes[0].text(2.5, axes[0].get_ylim()[1] * 0.90, "0-5 AM\n(Fixed!)", ha="center", fontsize=9, color="#444444")
    axes[0].set_title("Effect of log(1 + y) Without Lags (Calendar + Weather)", fontsize=11.5)
    axes[0].set_xlabel("Hour of Day (0-23)")
    axes[0].set_ylabel("Mean Absolute Error (rides / hour)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.8)

    # Panel B: Full Model (Calendar + Lags + Weather)
    panel_b_models = [
        ("seasonal_baseline", "Seasonal Baseline (t-168)", "#7f7f7f", "--"),
        ("ridge_calendar_lags_weather", "Raw Ridge (Cal + Lags + Weather)", "#2ca02c", "-"),
        ("ridge_log1p_calendar_lags_weather", "Log1p Ridge (Cal + Lags + Weather)", "#d62728", "-"),
    ]
    for key, label, color, ls in panel_b_models:
        if key in hourly_mae.columns:
            axes[1].plot(
                hourly_mae.index,
                hourly_mae[key],
                marker="o",
                markersize=4,
                linewidth=2,
                linestyle=ls,
                color=color,
                label=label,
            )
    axes[1].set_title("Effect of log(1 + y) on Full Model (h = 1 Hour Ahead)", fontsize=11.5)
    axes[1].set_xlabel("Hour of Day (0-23)")
    axes[1].set_ylabel("Mean Absolute Error (rides / hour)")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.8)

    fig.tight_layout()
    out_path = config.FIGURES_DIR / "06_raw_vs_log1p_by_hour_h1.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_horizon_raw_vs_log1p(summary: pd.DataFrame) -> None:
    """Plot Test MAE and RMSE across horizons comparing Raw vs. Log1p Ridge."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharex=True)

    series_spec = [
        ("seasonal_baseline", "Seasonal Baseline (t-168)", "#7f7f7f", "--"),
        ("ridge_calendar_weather", "Raw Ridge (Cal + Weather)", "#9467bd", ":"),
        ("ridge_log1p_calendar_weather", "Log1p Ridge (Cal + Weather)", "#17becf", "-."),
        ("ridge_calendar_lags_weather", "Raw Ridge (Cal + Lags + Weather)", "#2ca02c", "-"),
        ("ridge_log1p_calendar_lags_weather", "Log1p Ridge (Cal + Lags + Weather)", "#d62728", "-"),
    ]

    for key, label, color, ls in series_spec:
        sub = summary[summary["model"] == key].sort_values("horizon")
        if sub.empty:
            continue
        axes[0].plot(
            sub["horizon"],
            sub["test_mae"],
            marker="o",
            linewidth=2,
            linestyle=ls,
            color=color,
            label=label,
        )
        axes[1].plot(
            sub["horizon"],
            sub["test_rmse"],
            marker="s",
            linewidth=2,
            linestyle=ls,
            color=color,
            label=label,
        )

    axes[0].set_title("Test MAE: Raw Scale vs. log(1 + y) Scale", fontsize=12)
    axes[0].set_xlabel("Forecast Horizon (hours ahead)")
    axes[0].set_ylabel("MAE (rides / hour)")
    axes[0].set_xticks(config.HORIZONS)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Test RMSE: Raw Scale vs. log(1 + y) Scale", fontsize=12)
    axes[1].set_xlabel("Forecast Horizon (hours ahead)")
    axes[1].set_ylabel("RMSE (rides / hour)")
    axes[1].set_xticks(config.HORIZONS)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    out_path = config.FIGURES_DIR / "07_raw_vs_log1p_by_horizon.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main() -> None:
    config.ensure_directories()
    metrics, preds = load_all_results()
    summary = add_baseline_improvement(metrics)

    out_csv = config.METRICS_DIR / "summary_raw_vs_log1p.csv"
    summary.to_csv(out_csv, index=False)

    print("=== Raw-Scale vs. Log1p-Scale Ridge Comparison (Jan-Mar 2025) ===")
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
    print(f"\nSaved unified comparison table to: {out_csv}")

    plot_hourly_raw_vs_log1p(preds)
    plot_horizon_raw_vs_log1p(summary)


if __name__ == "__main__":
    main()
