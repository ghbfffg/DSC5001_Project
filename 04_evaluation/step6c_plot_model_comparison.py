"""
Step 6c: Full Model Family Comparison & Interpretability Plots.

This script summarizes and visualizes the complete model family comparison
(Seasonal Baseline vs. OLS, Ridge, Lasso, and Cubic Spline + Ridge on log(1 + y))
and produces three presentation-ready figures:
  1. Test MAE & RMSE across horizons (h = 1, 3, 6, 24) for all model families.
  2. Top standardized Lasso coefficients at h = 1h vs. h = 24h (illustrating
     how feature importance shifts from lag momentum to weather/calendar).
  3. Partial effect of temperature on predicted hourly rides (Weekday 17:00),
     comparing Linear Ridge vs. Cubic Spline + Ridge.

Input:
    outputs/metrics/baseline_metrics.csv
    outputs/metrics/model_comparison_metrics.csv
    outputs/metrics/lasso_coefficients_h1_h24.csv
    outputs/metrics/spline_temp_effect.csv
Output:
    outputs/metrics/summary_model_comparison.csv
    outputs/figures/08_model_comparison_by_horizon.png
    outputs/figures/09_lasso_feature_selection.png
    outputs/figures/10_spline_temperature_effect.png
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
    "ols_log1p": "OLS (log1p)",
    "ridge_log1p": "Ridge (log1p)",
    "lasso_log1p": "Lasso (log1p)",
    "spline_ridge_log1p": "Spline + Ridge (log1p)",
}

MODEL_COLORS = {
    "seasonal_baseline": "#7f7f7f",
    "ols_log1p": "#ff7f0e",
    "ridge_log1p": "#1f77b4",
    "lasso_log1p": "#9467bd",
    "spline_ridge_log1p": "#2ca02c",
}

MODEL_ORDER = [
    "seasonal_baseline",
    "ols_log1p",
    "ridge_log1p",
    "lasso_log1p",
    "spline_ridge_log1p",
]


def load_summary() -> pd.DataFrame:
    """Combine Seasonal Baseline and Phase-1 model family metrics."""
    base_path = config.METRICS_DIR / "baseline_metrics.csv"
    comp_path = config.METRICS_DIR / "model_comparison_metrics.csv"

    for p in [base_path, comp_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing required metrics file: {p}. Please run step4 and step5c first."
            )

    base_df = pd.read_csv(base_path)
    base_df["best_params"] = "none"
    comp_df = pd.read_csv(comp_path)

    common_cols = [
        "model",
        "horizon",
        "best_params",
        "cv_mae_mean",
        "cv_mae_std",
        "cv_rmse_mean",
        "cv_rmse_std",
        "test_mae",
        "test_rmse",
    ]
    combined = pd.concat([base_df[common_cols], comp_df[common_cols]], ignore_index=True)

    base_ref = (
        combined[combined["model"] == "seasonal_baseline"][
            ["horizon", "test_mae", "test_rmse"]
        ]
        .rename(columns={"test_mae": "base_mae", "test_rmse": "base_rmse"})
    )
    summary = combined.merge(base_ref, on="horizon", how="left")
    summary["test_mae_improv_pct"] = (
        100.0 * (summary["base_mae"] - summary["test_mae"]) / summary["base_mae"]
    )
    summary["test_rmse_improv_pct"] = (
        100.0 * (summary["base_rmse"] - summary["test_rmse"]) / summary["base_rmse"]
    )
    return summary.drop(columns=["base_mae", "base_rmse"]).sort_values(
        ["horizon", "test_mae"]
    )


def plot_model_comparison_by_horizon(summary: pd.DataFrame) -> None:
    """Plot Test MAE and RMSE across horizons for all model families."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharex=True)

    for key in MODEL_ORDER:
        sub = summary[summary["model"] == key].sort_values("horizon")
        if sub.empty:
            continue
        ls = "--" if key == "seasonal_baseline" else "-"
        lw = 2.4 if key == "spline_ridge_log1p" else 1.8
        axes[0].plot(
            sub["horizon"],
            sub["test_mae"],
            marker="o",
            linewidth=lw,
            linestyle=ls,
            color=MODEL_COLORS[key],
            label=MODEL_LABELS[key],
        )
        axes[1].plot(
            sub["horizon"],
            sub["test_rmse"],
            marker="s",
            linewidth=lw,
            linestyle=ls,
            color=MODEL_COLORS[key],
            label=MODEL_LABELS[key],
        )

    axes[0].set_title("Model Family Comparison: Test MAE by Horizon", fontsize=12)
    axes[0].set_xlabel("Forecast Horizon (hours ahead)")
    axes[0].set_ylabel("Test MAE (rides / hour)")
    axes[0].set_xticks(config.HORIZONS)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.8)

    axes[1].set_title("Model Family Comparison: Test RMSE by Horizon", fontsize=12)
    axes[1].set_xlabel("Forecast Horizon (hours ahead)")
    axes[1].set_ylabel("Test RMSE (rides / hour)")
    axes[1].set_xticks(config.HORIZONS)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.8)

    fig.tight_layout()
    out_path = config.FIGURES_DIR / "08_model_comparison_by_horizon.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_lasso_feature_selection() -> None:
    """Plot Top-12 Lasso standardized coefficients for h=1h vs. h=24h."""
    lasso_path = config.METRICS_DIR / "lasso_coefficients_h1_h24.csv"
    if not lasso_path.exists():
        raise FileNotFoundError(f"Missing Lasso coefficients file: {lasso_path}")

    df = pd.read_csv(lasso_path)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    for ax, h in zip(axes, [1, 24]):
        sub = df[df["horizon"] == h]
        n_zero = int((sub["abs_coef"] < 1e-8).sum())
        n_total = len(sub)
        top = sub.head(12).iloc[::-1]

        colors = ["#1f77b4" if c >= 0 else "#d62728" for c in top["coef"]]
        ax.barh(top["feature"], top["coef"], color=colors, alpha=0.88)
        ax.axvline(0, color="#333333", linewidth=0.9)
        ax.set_title(
            f"Lasso Top-12 Features (h = {h}h)\nZeroed out: {n_zero}/{n_total} features",
            fontsize=11.5,
        )
        ax.set_xlabel("Standardized Coefficient (on log(1 + y) scale)")
        ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out_path = config.FIGURES_DIR / "09_lasso_feature_selection.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_spline_temperature_effect() -> None:
    """Plot nonlinear temperature partial effect: Linear Ridge vs. Cubic Spline + Ridge."""
    spline_path = config.METRICS_DIR / "spline_temp_effect.csv"
    if not spline_path.exists():
        raise FileNotFoundError(f"Missing Spline temperature file: {spline_path}")

    df = pd.read_csv(spline_path)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(
        df["temperature_2m"],
        df["linear_ridge_pred"],
        linestyle="--",
        linewidth=2,
        color="#1f77b4",
        label="Linear Ridge (log1p)",
    )
    ax.plot(
        df["temperature_2m"],
        df["spline_ridge_pred"],
        linestyle="-",
        linewidth=2.5,
        color="#2ca02c",
        label="Cubic Spline + Ridge (log1p)",
    )
    ax.axvline(0, color="#888888", linestyle=":", linewidth=1.2, label="Freezing point (0°C)")
    ax.set_title(
        "Partial Effect of Temperature on Predicted Demand (Full Year 2025)\n"
        "(Reference: Weekday 17:00, Dry Weather, Median Season, Wind & Humidity)",
        fontsize=12,
    )
    ax.set_xlabel("Temperature at 2m (°C)")
    ax.set_ylabel("Predicted Hourly Ride Count")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_path = config.FIGURES_DIR / "10_spline_temperature_effect.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main() -> None:
    config.ensure_directories()
    summary = load_summary()

    out_csv = config.METRICS_DIR / "summary_model_comparison.csv"
    summary.to_csv(out_csv, index=False)

    print("=== Phase 1: Full Model Family Comparison (log1p, Full Features) ===")
    display_cols = [
        "horizon",
        "model",
        "best_params",
        "cv_mae_mean",
        "cv_rmse_mean",
        "test_mae",
        "test_rmse",
        "test_mae_improv_pct",
    ]
    print(summary[display_cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nSaved model comparison summary to: {out_csv}")

    plot_model_comparison_by_horizon(summary)
    plot_lasso_feature_selection()
    plot_spline_temperature_effect()


if __name__ == "__main__":
    main()
