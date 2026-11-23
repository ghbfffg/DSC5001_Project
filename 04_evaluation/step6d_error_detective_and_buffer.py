"""
Step 6d (Bonus 2): Error Detective Analysis & Operational Safety Buffer (RQ4).

This script conducts a deep, structured error analysis on the full-year 2025
Q4 held-out test set (Oct 1 - Dec 31, 2025) to answer RQ4 ("Under what
conditions do predictions become less accurate?") and connect model outputs
to bike-sharing fleet rebalancing decisions:
  1. Conditional Error Profiling: Computes MAE, RMSE, mean bias, and relative
     MAE across day types (Weekday, Weekend, Holiday), weather conditions
     (Dry vs. Rain/Snow), and demand intensity (Normal vs. Top-10% Peak hours)
     for h = 1h (ridge_log1p) and h = 24h (spline_ridge_log1p).
  2. Top-10 Largest Error Hours: Identifies the 10 worst-predicted test hours
     for both h = 1h and h = 24h with full calendar and weather context,
     distinguishing underprediction (bike shortage risk) from overprediction.
  3. Asymmetric Operational Safety Buffer (Split Conformal Upper Bound):
     Calibrates the empirical 90th-percentile positive residual (shortage
     buffer) on October 2025 and evaluates out-of-sample coverage (shortage
     rate) on November-December 2025.

Input:
    outputs/metrics/model_comparison_test_predictions.csv
    data_processed/features_by_horizon/features_h1.csv
Output:
    outputs/metrics/error_by_condition.csv
    outputs/metrics/top10_error_hours.csv
    outputs/metrics/operational_buffer_summary.csv
    outputs/figures/13_error_by_condition.png
    outputs/figures/14_operational_buffer_band.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

DAY_NAMES = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}


def load_test_with_context() -> pd.DataFrame:
    """Merge Q4 test predictions with calendar and weather context."""
    preds_path = config.METRICS_DIR / "model_comparison_test_predictions.csv"
    feat_path = config.FEATURES_DIR / "features_h1.csv"

    for p in [preds_path, feat_path]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing file: {p}. Please run step3 and step5c first."
            )

    preds = pd.read_csv(preds_path, parse_dates=["timestamp"])
    ctx_cols = [
        "timestamp",
        "hour",
        "day_of_week",
        "is_weekend",
        "is_holiday",
        "temperature_2m",
        "precipitation",
        "snowfall",
        "wind_speed_10m",
        "is_raining",
        "is_snowing",
    ]
    ctx = pd.read_csv(feat_path, parse_dates=["timestamp"])[ctx_cols]
    merged = preds.merge(ctx, on="timestamp", how="left")
    merged["residual"] = merged["y_true"] - merged["y_pred"]  # >0 means underprediction
    merged["abs_error"] = merged["residual"].abs()
    merged["day_name"] = merged["day_of_week"].map(DAY_NAMES)
    return merged


def compute_conditional_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Compute MAE, RMSE, Bias, and Relative MAE across operating conditions."""
    model_by_h = [(1, "ridge_log1p"), (24, "spline_ridge_log1p")]
    rows = []

    for h, model_name in model_by_h:
        sub = df[(df["horizon"] == h) & (df["model"] == model_name)].copy()
        peak_thresh = float(sub["y_true"].quantile(0.90))

        conditions = [
            ("Day Type", "Weekday (Non-Holiday)", (sub["is_weekend"] == 0) & (sub["is_holiday"] == 0)),
            ("Day Type", "Weekend (Non-Holiday)", (sub["is_weekend"] == 1) & (sub["is_holiday"] == 0)),
            ("Day Type", "Public Holiday", sub["is_holiday"] == 1),
            ("Weather", "Dry (Precip = 0)", sub["precipitation"] == 0),
            ("Weather", "Rain / Snow (Precip > 0)", sub["precipitation"] > 0),
            ("Demand Level", "Normal (Bottom 90%)", sub["y_true"] < peak_thresh),
            ("Demand Level", f"High-Usage Peak (Top 10%, >={int(peak_thresh)})", sub["y_true"] >= peak_thresh),
        ]

        for group, label, mask in conditions:
            s = sub[mask]
            if s.empty:
                continue
            mae = float(mean_absolute_error(s["y_true"], s["y_pred"]))
            rmse = float(root_mean_squared_error(s["y_true"], s["y_pred"]))
            mean_true = float(s["y_true"].mean())
            bias = float(s["residual"].mean())
            rows.append(
                {
                    "horizon": h,
                    "model": model_name,
                    "group": group,
                    "condition": label,
                    "n_hours": len(s),
                    "mean_actual": mean_true,
                    "mae": mae,
                    "rmse": rmse,
                    "rel_mae_pct": 100.0 * mae / mean_true if mean_true > 0 else np.nan,
                    "mean_bias_true_minus_pred": bias,
                }
            )

    res = pd.DataFrame(rows)
    out_path = config.METRICS_DIR / "error_by_condition.csv"
    res.to_csv(out_path, index=False)
    print("=== Conditional Error Profiling (Q4 2025 Test Set) ===")
    print(res[["horizon", "condition", "n_hours", "mean_actual", "mae", "rel_mae_pct", "mean_bias_true_minus_pred"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"Saved conditional error table to: {out_path}\n")
    return res


def extract_top10_error_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Identify Top-10 worst-predicted Q4 hours for h=1h and h=24h."""
    tables = []
    for h, model_name in [(1, "ridge_log1p"), (24, "spline_ridge_log1p")]:
        sub = df[(df["horizon"] == h) & (df["model"] == model_name)].copy()
        top10 = sub.nlargest(10, "abs_error")[
            [
                "horizon",
                "model",
                "timestamp",
                "day_name",
                "y_true",
                "y_pred",
                "residual",
                "abs_error",
                "temperature_2m",
                "precipitation",
                "is_weekend",
                "is_holiday",
            ]
        ].copy()
        top10["error_type"] = np.where(
            top10["residual"] > 0,
            "Underprediction (Shortage Risk)",
            "Overprediction",
        )
        tables.append(top10)

        print(f"=== Top-10 Largest Error Hours (h = {h}h | {model_name}) ===")
        print(
            top10[
                ["timestamp", "day_name", "y_true", "y_pred", "residual", "temperature_2m", "precipitation", "is_holiday", "error_type"]
            ].to_string(index=False, float_format=lambda x: f"{x:.1f}")
        )
        print()

    combined = pd.concat(tables, ignore_index=True)
    out_path = config.METRICS_DIR / "top10_error_hours.csv"
    combined.to_csv(out_path, index=False)
    print(f"Saved Top-10 error hours to: {out_path}\n")
    return combined


def evaluate_operational_buffer(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calibrate a Split-Conformal 90th-percentile underprediction safety buffer on
    October 2025 (first month of Q4) and verify out-of-sample shortage rate on
    November-December 2025.
    """
    calib_cutoff = pd.Timestamp("2025-11-01 00:00:00")
    summary_rows = []
    nov_dec_h1_df = None

    for h, model_name in [(1, "ridge_log1p"), (24, "spline_ridge_log1p")]:
        sub = df[(df["horizon"] == h) & (df["model"] == model_name)].copy()
        # Define daytime peak window (7:00-20:00) vs. off-peak (21:00-6:00)
        sub["period"] = np.where(
            (sub["hour"] >= 7) & (sub["hour"] <= 20), "Daytime (7-20h)", "Night/Off-Peak (21-6h)"
        )

        calib = sub[sub["timestamp"] < calib_cutoff]
        eval_df = sub[sub["timestamp"] >= calib_cutoff].copy()

        # Calibrate 90th-percentile positive residual (shortage buffer) per period
        buffers = {}
        for period, grp in calib.groupby("period"):
            pos_resid = np.maximum(grp["residual"].to_numpy(), 0.0)
            buffers[period] = float(np.quantile(pos_resid, 0.90))

        eval_df["buffer_90"] = eval_df["period"].map(buffers)
        eval_df["upper_bound_90"] = eval_df["y_pred"] + eval_df["buffer_90"]

        # Shortage rates before vs. after adding buffer
        for period in ["Daytime (7-20h)", "Night/Off-Peak (21-6h)", "All Hours"]:
            s = eval_df if period == "All Hours" else eval_df[eval_df["period"] == period]
            raw_shortage_pct = 100.0 * float((s["y_true"] > s["y_pred"]).mean())
            buf_shortage_pct = 100.0 * float((s["y_true"] > s["upper_bound_90"]).mean())
            buf_val = buffers[period] if period in buffers else float(s["buffer_90"].mean())
            mean_demand = float(s["y_true"].mean())

            summary_rows.append(
                {
                    "horizon": h,
                    "model": model_name,
                    "period": period,
                    "buffer_90_bikes": buf_val,
                    "buffer_pct_of_mean_demand": 100.0 * buf_val / mean_demand,
                    "raw_shortage_rate_pct": raw_shortage_pct,
                    "buffered_shortage_rate_pct": buf_shortage_pct,
                    "empirical_coverage_pct": 100.0 - buf_shortage_pct,
                }
            )

        if h == 1:
            nov_dec_h1_df = eval_df

    buf_df = pd.DataFrame(summary_rows)
    out_path = config.METRICS_DIR / "operational_buffer_summary.csv"
    buf_df.to_csv(out_path, index=False)
    print("=== Operational 90% Safety Buffer Evaluation (Calib: Oct -> Eval: Nov-Dec 2025) ===")
    print(buf_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"Saved buffer summary to: {out_path}\n")
    return buf_df, nov_dec_h1_df


def plot_error_by_condition(cond_df: pd.DataFrame) -> None:
    """Plot Test MAE and Relative MAE across conditions for h=1h and h=24h."""
    h1 = cond_df[cond_df["horizon"] == 1].reset_index(drop=True)
    h24 = cond_df[cond_df["horizon"] == 24].reset_index(drop=True)

    short_labels = [
        "Weekday",
        "Weekend",
        "Holiday",
        "Dry",
        "Rain / Snow",
        "Normal (90%)",
        "Peak (Top 10%)",
    ]
    x = np.arange(len(short_labels))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Absolute MAE
    axes[0].bar(x - width / 2, h1["mae"], width, label="h = 1h (Ridge log1p)", color="#1f77b4", alpha=0.9)
    axes[0].bar(x + width / 2, h24["mae"], width, label="h = 24h (Spline+Ridge log1p)", color="#2ca02c", alpha=0.9)
    axes[0].set_title("Q4 Test MAE Across Operating Conditions", fontsize=12)
    axes[0].set_ylabel("MAE (rides / hour)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, rotation=20, ha="right")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=9)

    # Panel B: Relative MAE (% of mean actual demand)
    axes[1].bar(x - width / 2, h1["rel_mae_pct"], width, label="h = 1h (Ridge log1p)", color="#1f77b4", alpha=0.9)
    axes[1].bar(x + width / 2, h24["rel_mae_pct"], width, label="h = 24h (Spline+Ridge log1p)", color="#2ca02c", alpha=0.9)
    axes[1].set_title("Q4 Relative MAE (% of Mean Demand) Across Conditions", fontsize=12)
    axes[1].set_ylabel("Relative MAE (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, rotation=20, ha="right")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    out_path = config.FIGURES_DIR / "13_error_by_condition.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_operational_buffer_band(nov_dec_h1_df: pd.DataFrame) -> None:
    """Plot a 7-day sample in Nov 2025 showing point forecast + 90% safety buffer band."""
    start_ts = pd.Timestamp("2025-11-03 00:00:00")  # Full Mon-Sun week in Nov 2025
    end_ts = start_ts + pd.Timedelta(days=7)
    sub = nov_dec_h1_df[
        (nov_dec_h1_df["timestamp"] >= start_ts) & (nov_dec_h1_df["timestamp"] < end_ts)
    ].sort_values("timestamp")

    shortages = sub[sub["y_true"] > sub["upper_bound_90"]]

    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.plot(sub["timestamp"], sub["y_true"], color="#222222", linewidth=1.7, label="Actual Demand")
    ax.plot(sub["timestamp"], sub["y_pred"], color="#1f77b4", linewidth=1.4, linestyle="--", label="Point Forecast (h=1h Ridge log1p)")
    ax.fill_between(
        sub["timestamp"],
        sub["y_pred"],
        sub["upper_bound_90"],
        color="#1f77b4",
        alpha=0.22,
        label="+90% Operational Safety Buffer (Calibrated on Oct)",
    )
    if not shortages.empty:
        ax.scatter(
            shortages["timestamp"],
            shortages["y_true"],
            color="#d62728",
            s=32,
            zorder=5,
            label=f"Exceeds 90% Buffer ({len(shortages)} hrs / 168 hrs)",
        )

    ax.set_title("Operational Fleet Rebalancing Band: Point Forecast + 90% Safety Buffer (Nov 3-9, 2025)", fontsize=12)
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Hourly Ride Count")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()

    out_path = config.FIGURES_DIR / "14_operational_buffer_band.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main() -> None:
    config.ensure_directories()
    df = load_test_with_context()
    cond_df = compute_conditional_errors(df)
    extract_top10_error_hours(df)
    _, nov_dec_h1_df = evaluate_operational_buffer(df)

    plot_error_by_condition(cond_df)
    plot_operational_buffer_band(nov_dec_h1_df)


if __name__ == "__main__":
    main()
