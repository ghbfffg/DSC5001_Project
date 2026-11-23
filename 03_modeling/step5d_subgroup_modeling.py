"""
Step 5d (Bonus 1): Subgroup Modeling (Member vs. Casual) and E-Bike Weather Analysis.

This script investigates user-group heterogeneity in the full-year 2025 Capital
Bikeshare dataset (6.51M trips, Q1-Q3 Train/CV, Q4 Hold-out Test):
  1. Bottom-Up vs. Direct Forecasting: Trains separate leakage-free log1p Ridge
     models for `member_count` and `casual_count`, sums their predictions
     (y_hat_total = y_hat_member + y_hat_casual), and compares Q4 Test MAE/RMSE
     against direct total-demand forecasting across h = 1, 3, 6, 24 hours.
  2. Behavioral & Weather Sensitivity (Member vs. Casual): Compares hourly
     weekday/weekend profiles, normalized Cubic Spline temperature elasticity
     curves, and rainy-hour demand drops between commuters and casual riders.
  3. E-Bike Adoption Under Weather Stress: Examines how the electric-bike share
     varies across temperature regimes (from freezing to >30°C heat), wind
     speeds, and precipitation.

Input:
    data_processed/hourly_rides_2025_full.csv
    data_processed/weather_hourly_2025_full.csv
Output:
    outputs/metrics/subgroup_bottom_up_comparison.csv
    outputs/metrics/ebike_weather_share.csv
    outputs/figures/11_subgroup_behavior_and_temp.png
    outputs/figures/12_ebike_weather_share.png
"""

import sys
from pathlib import Path

import holidays
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

CALENDAR_CAT_COLS = ["hour_x_weekend", "day_of_week"]
LINEAR_NUM_COLS = [
    "is_holiday",
    "doy_sin",
    "doy_cos",
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "precipitation",
    "snowfall",
    "wind_speed_10m",
    "is_raining",
    "is_snowing",
]
LAG_NUM_COLS = [
    "lag_h",
    "lag_h_plus_1",
    "lag_24",
    "lag_168",
    "roll_mean_3h",
    "roll_mean_24h",
    "roll_std_24h",
]


def load_merged_hourly() -> pd.DataFrame:
    """Load full-year hourly ride counts and merge hourly weather + calendar features."""
    if not config.HOURLY_DATA_PATH.exists() or not config.WEATHER_DATA_PATH.exists():
        raise FileNotFoundError(
            "Missing full-year hourly rides or weather CSV. "
            "Please run step1_clean_and_aggregate.py and step2b_fetch_weather.py first."
        )

    rides = pd.read_csv(config.HOURLY_DATA_PATH, parse_dates=["timestamp"])
    weather = pd.read_csv(config.WEATHER_DATA_PATH, parse_dates=["timestamp"])
    df = rides.merge(weather, on="timestamp", how="left").sort_values("timestamp").reset_index(drop=True)

    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    us_dc_holidays = holidays.US(subdiv="DC", years=[2025])
    df["is_holiday"] = ts.dt.date.isin(us_dc_holidays).astype(int)
    df["hour_x_weekend"] = df["hour"].astype(str) + "_" + df["is_weekend"].astype(str)

    day_of_year = ts.dt.day_of_year
    df["doy_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)

    df["is_raining"] = (df["precipitation"] > 0).astype(int)
    df["is_snowing"] = (df["snowfall"] > 0).astype(int)
    return df


def build_target_horizon_df(df: pd.DataFrame, target_col: str, horizon: int) -> pd.DataFrame:
    """Build leakage-free lag features for a specific target series and horizon."""
    out = df[
        ["timestamp", target_col, "hour", "is_weekend"]
        + CALENDAR_CAT_COLS
        + LINEAR_NUM_COLS
    ].copy()
    y = out[target_col]

    out["lag_h"] = y.shift(horizon)
    out["lag_h_plus_1"] = y.shift(horizon + 1)
    out["lag_24"] = y.shift(24)
    out["lag_168"] = y.shift(168)

    origin = y.shift(horizon)
    out["roll_mean_3h"] = origin.rolling(window=3).mean()
    out["roll_mean_24h"] = origin.rolling(window=24).mean()
    out["roll_std_24h"] = origin.rolling(window=24).std()

    warmup_cutoff = pd.Timestamp(config.START_DATE) + pd.Timedelta(hours=168)
    out = out[out["timestamp"] >= warmup_cutoff].reset_index(drop=True)
    return out


def build_log1p_ridge(alpha: float) -> Pipeline:
    """Leakage-safe log1p Ridge pipeline with log1p-transformed count lags."""
    log_lag_pipe = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, validate=False)),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CALENDAR_CAT_COLS),
            ("num", StandardScaler(), LINEAR_NUM_COLS),
            ("log_lags", log_lag_pipe, LAG_NUM_COLS),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", Ridge(alpha=alpha))])


def fit_predict_log1p_ridge(
    df_h: pd.DataFrame, target_col: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """Tune alpha via 5-fold rolling CV on Q1-Q3 and predict on Q4 Test set."""
    test_cutoff = pd.Timestamp(config.TEST_START_DATE)
    train_df = df_h[df_h["timestamp"] < test_cutoff].reset_index(drop=True)
    test_df = df_h[df_h["timestamp"] >= test_cutoff].reset_index(drop=True)

    feat_cols = CALENDAR_CAT_COLS + LINEAR_NUM_COLS + LAG_NUM_COLS
    X_train = train_df[feat_cols]
    y_train = train_df[target_col].to_numpy()
    z_train = np.log1p(y_train)

    X_test = test_df[feat_cols]
    y_test = test_df[target_col].to_numpy()

    tscv = TimeSeriesSplit(n_splits=config.N_CV_SPLITS)
    best_alpha = None
    best_cv_rmse = np.inf

    for alpha in config.RIDGE_ALPHAS:
        rmses = []
        for tr_idx, va_idx in tscv.split(X_train):
            pipe = build_log1p_ridge(alpha=alpha)
            pipe.fit(X_train.iloc[tr_idx], z_train[tr_idx])
            y_val_pred = np.clip(np.expm1(pipe.predict(X_train.iloc[va_idx])), 0.0, None)
            rmses.append(root_mean_squared_error(y_train[va_idx], y_val_pred))
        mean_rmse = float(np.mean(rmses))
        if mean_rmse < best_cv_rmse:
            best_cv_rmse = mean_rmse
            best_alpha = alpha

    final_pipe = build_log1p_ridge(alpha=best_alpha)
    final_pipe.fit(X_train, z_train)
    y_test_pred = np.clip(np.expm1(final_pipe.predict(X_test)), 0.0, None)
    return y_test, y_test_pred, best_alpha


def run_bottom_up_experiment(df: pd.DataFrame) -> pd.DataFrame:
    """Compare Direct Total vs. Bottom-Up (Member + Casual) across all horizons."""
    rows = []
    for h in config.HORIZONS:
        df_total = build_target_horizon_df(df, "ride_count", h)
        df_mem = build_target_horizon_df(df, "member_count", h)
        df_cas = build_target_horizon_df(df, "casual_count", h)

        y_true_tot, y_pred_direct, alpha_tot = fit_predict_log1p_ridge(df_total, "ride_count")
        y_true_mem, y_pred_mem, alpha_mem = fit_predict_log1p_ridge(df_mem, "member_count")
        y_true_cas, y_pred_cas, alpha_cas = fit_predict_log1p_ridge(df_cas, "casual_count")

        y_pred_bottom_up = y_pred_mem + y_pred_cas

        direct_mae = float(mean_absolute_error(y_true_tot, y_pred_direct))
        direct_rmse = float(root_mean_squared_error(y_true_tot, y_pred_direct))
        bu_mae = float(mean_absolute_error(y_true_tot, y_pred_bottom_up))
        bu_rmse = float(root_mean_squared_error(y_true_tot, y_pred_bottom_up))

        mem_mae = float(mean_absolute_error(y_true_mem, y_pred_mem))
        cas_mae = float(mean_absolute_error(y_true_cas, y_pred_cas))
        mem_rel_mae = 100.0 * mem_mae / float(np.mean(y_true_mem))
        cas_rel_mae = 100.0 * cas_mae / float(np.mean(y_true_cas))

        rows.append(
            {
                "horizon": h,
                "direct_total_mae": direct_mae,
                "bottom_up_mae": bu_mae,
                "mae_diff_bu_minus_direct": bu_mae - direct_mae,
                "direct_total_rmse": direct_rmse,
                "bottom_up_rmse": bu_rmse,
                "rmse_diff_bu_minus_direct": bu_rmse - direct_rmse,
                "member_mae": mem_mae,
                "member_rel_mae_pct": mem_rel_mae,
                "casual_mae": cas_mae,
                "casual_rel_mae_pct": cas_rel_mae,
                "alpha_direct": alpha_tot,
                "alpha_member": alpha_mem,
                "alpha_casual": alpha_cas,
            }
        )
        print(
            f"[h={h:>2}h] Direct MAE: {direct_mae:.2f} (RMSE {direct_rmse:.2f}) | "
            f"Bottom-Up MAE: {bu_mae:.2f} (RMSE {bu_rmse:.2f}) | "
            f"Rel MAE -> Member: {mem_rel_mae:.1f}%, Casual: {cas_rel_mae:.1f}%"
        )

    res_df = pd.DataFrame(rows)
    out_path = config.METRICS_DIR / "subgroup_bottom_up_comparison.csv"
    res_df.to_csv(out_path, index=False)
    print(f"Saved subgroup comparison to: {out_path}")
    return res_df


def fit_subgroup_temp_spline(train_df: pd.DataFrame, target_col: str, temp_grid: np.ndarray) -> np.ndarray:
    """Fit a Calendar + Weather Spline-Ridge model and return normalized temperature response."""
    spline_cols = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]
    other_num = ["is_holiday", "doy_sin", "doy_cos", "is_raining", "is_snowing", "snowfall"]

    pipe = Pipeline(
        steps=[
            (
                "preprocess",
                ColumnTransformer(
                    transformers=[
                        ("cat", OneHotEncoder(handle_unknown="ignore"), CALENDAR_CAT_COLS),
                        (
                            "spline",
                            Pipeline(
                                steps=[
                                    (
                                        "bs",
                                        SplineTransformer(
                                            n_knots=5,
                                            degree=3,
                                            knots="quantile",
                                            extrapolation="linear",
                                            include_bias=False,
                                        ),
                                    ),
                                    ("sc", StandardScaler()),
                                ]
                            ),
                            spline_cols,
                        ),
                        ("num", StandardScaler(), other_num),
                    ],
                    remainder="drop",
                ),
            ),
            ("model", Ridge(alpha=10.0)),
        ]
    )

    feat_cols = CALENDAR_CAT_COLS + spline_cols + other_num
    pipe.fit(train_df[feat_cols], np.log1p(train_df[target_col].to_numpy()))

    grid_df = pd.DataFrame(
        {
            "hour_x_weekend": "15_0",  # Weekday 15:00 reference
            "day_of_week": 2,
            "is_holiday": 0,
            "doy_sin": float(train_df["doy_sin"].median()),
            "doy_cos": float(train_df["doy_cos"].median()),
            "is_raining": 0,
            "is_snowing": 0,
            "snowfall": 0.0,
            "temperature_2m": temp_grid,
            "relative_humidity_2m": float(train_df["relative_humidity_2m"].median()),
            "wind_speed_10m": float(train_df["wind_speed_10m"].median()),
            "precipitation": 0.0,
        }
    )
    preds = np.clip(np.expm1(pipe.predict(grid_df)), 0.0, None)
    # Normalize relative to 15°C baseline (= 100%) to compare elasticity directly
    ref_idx = int(np.argmin(np.abs(temp_grid - 15.0)))
    return 100.0 * preds / preds[ref_idx]


def plot_subgroup_behavior_and_temp(df: pd.DataFrame) -> None:
    """Plot Member vs. Casual hourly profiles and normalized temperature elasticity curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Panel A: Hourly Weekday vs. Weekend profiles for Member vs. Casual
    for is_wknd, ls, suffix in [(0, "-", "Weekday"), (1, "--", "Weekend")]:
        sub = df[df["is_weekend"] == is_wknd].groupby("hour")[["member_count", "casual_count"]].mean()
        axes[0].plot(
            sub.index,
            sub["member_count"],
            color="#1f77b4",
            linestyle=ls,
            linewidth=2.0,
            label=f"Member ({suffix})",
        )
        axes[0].plot(
            sub.index,
            sub["casual_count"],
            color="#ff7f0e",
            linestyle=ls,
            linewidth=2.0,
            label=f"Casual ({suffix})",
        )

    axes[0].set_title("Hourly Demand Profile: Member vs. Casual (Full Year 2025)", fontsize=11.5)
    axes[0].set_xlabel("Hour of Day (0-23)")
    axes[0].set_ylabel("Average Hourly Rides")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.8)

    # Panel B: Normalized Temperature Spline Elasticity (15°C = 100%)
    train_df = df[df["timestamp"] < pd.Timestamp(config.TEST_START_DATE)].copy()
    t_min = float(train_df["temperature_2m"].quantile(0.01))
    t_max = float(train_df["temperature_2m"].quantile(0.99))
    temp_grid = np.linspace(t_min, t_max, 80)

    mem_curve = fit_subgroup_temp_spline(train_df, "member_count", temp_grid)
    cas_curve = fit_subgroup_temp_spline(train_df, "casual_count", temp_grid)

    axes[1].plot(temp_grid, mem_curve, color="#1f77b4", linewidth=2.4, label="Member (Commuters)")
    axes[1].plot(temp_grid, cas_curve, color="#ff7f0e", linewidth=2.4, label="Casual (Leisure/Tourists)")
    axes[1].axhline(100.0, color="#888888", linestyle=":", linewidth=1.1, label="15°C Baseline (100%)")
    axes[1].axvline(0.0, color="#bbbbbb", linestyle="--", linewidth=1.0)
    axes[1].set_title("Temperature Elasticity: Member vs. Casual (Spline-Ridge)", fontsize=11.5)
    axes[1].set_xlabel("Temperature at 2m (°C)")
    axes[1].set_ylabel("Relative Demand (% of 15°C Baseline)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)

    fig.tight_layout()
    out_path = config.FIGURES_DIR / "11_subgroup_behavior_and_temp.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")

    # Also print rainy-hour demand drop for Member vs. Casual (daytime 7-21h)
    day_df = df[(df["hour"] >= 7) & (df["hour"] <= 21)]
    dry = day_df[day_df["is_raining"] == 0]
    rain = day_df[day_df["is_raining"] == 1]
    mem_drop = 100.0 * (1.0 - rain["member_count"].mean() / dry["member_count"].mean())
    cas_drop = 100.0 * (1.0 - rain["casual_count"].mean() / dry["casual_count"].mean())
    print(
        f"Daytime (7-21h) Rainy-Hour Demand Drop -> "
        f"Member: -{mem_drop:.1f}% | Casual: -{cas_drop:.1f}%"
    )


def analyze_ebike_weather_share(df: pd.DataFrame) -> None:
    """Analyze how E-bike share varies with temperature, wind speed, and rain."""
    active = df[df["ride_count"] > 0].copy()
    overall_ebike_pct = 100.0 * active["electric_count"].sum() / active["ride_count"].sum()
    print(f"\nOverall 2025 E-Bike Share: {overall_ebike_pct:.2f}% of all trips")

    # Temperature bins
    temp_bins = [-20, 0, 10, 20, 30, 50]
    temp_labels = ["< 0°C\n(Freezing)", "0–10°C\n(Cold)", "10–20°C\n(Mild)", "20–30°C\n(Warm)", "> 30°C\n(Hot)"]
    active["temp_bin"] = pd.cut(active["temperature_2m"], bins=temp_bins, labels=temp_labels)
    temp_summary = active.groupby("temp_bin", observed=False)[["electric_count", "ride_count"]].sum()
    temp_summary["ebike_share_pct"] = 100.0 * temp_summary["electric_count"] / temp_summary["ride_count"]

    # Wind speed bins
    wind_bins = [-1, 8, 14, 20, 100]
    wind_labels = ["< 8 km/h\n(Calm)", "8–14 km/h\n(Light)", "14–20 km/h\n(Moderate)", "> 20 km/h\n(Windy)"]
    active["wind_bin"] = pd.cut(active["wind_speed_10m"], bins=wind_bins, labels=wind_labels)
    wind_summary = active.groupby("wind_bin", observed=False)[["electric_count", "ride_count"]].sum()
    wind_summary["ebike_share_pct"] = 100.0 * wind_summary["electric_count"] / wind_summary["ride_count"]

    # Save summary table
    summary_rows = []
    for label, row in temp_summary.iterrows():
        summary_rows.append({"dimension": "temperature", "bin": label.replace("\n", " "), "ebike_share_pct": row["ebike_share_pct"], "total_rides": int(row["ride_count"])})
    for label, row in wind_summary.iterrows():
        summary_rows.append({"dimension": "wind_speed", "bin": label.replace("\n", " "), "ebike_share_pct": row["ebike_share_pct"], "total_rides": int(row["ride_count"])})

    summary_df = pd.DataFrame(summary_rows)
    out_csv = config.METRICS_DIR / "ebike_weather_share.csv"
    summary_df.to_csv(out_csv, index=False)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # Plot 2-panel E-bike share chart
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    bars0 = axes[0].bar(
        temp_summary.index.astype(str),
        temp_summary["ebike_share_pct"],
        color=["#4c78a8", "#72b7b2", "#54a24b", "#f58518", "#e45756"],
        alpha=0.9,
    )
    axes[0].axhline(overall_ebike_pct, color="#333333", linestyle="--", linewidth=1.2, label=f"Annual Avg ({overall_ebike_pct:.1f}%)")
    axes[0].set_ylim(max(0, temp_summary["ebike_share_pct"].min() - 6), temp_summary["ebike_share_pct"].max() + 5)
    axes[0].set_title("E-Bike Share by Temperature Regime (2025)", fontsize=11.5)
    axes[0].set_ylabel("E-Bike Share (% of Trips)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=9)
    for bar in bars0:
        h_val = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h_val + 0.5, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=9)

    bars1 = axes[1].bar(
        wind_summary.index.astype(str),
        wind_summary["ebike_share_pct"],
        color=["#72b7b2", "#54a24b", "#f58518", "#e45756"],
        alpha=0.9,
    )
    axes[1].axhline(overall_ebike_pct, color="#333333", linestyle="--", linewidth=1.2, label=f"Annual Avg ({overall_ebike_pct:.1f}%)")
    axes[1].set_ylim(max(0, wind_summary["ebike_share_pct"].min() - 6), wind_summary["ebike_share_pct"].max() + 5)
    axes[1].set_title("E-Bike Share by Wind Speed Regime (2025)", fontsize=11.5)
    axes[1].set_ylabel("E-Bike Share (% of Trips)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=9)
    for bar in bars1:
        h_val = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h_val + 0.5, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_path = config.FIGURES_DIR / "12_ebike_weather_share.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main() -> None:
    config.ensure_directories()
    df = load_merged_hourly()

    print("=== Bonus 1A: Bottom-Up (Member + Casual) vs. Direct Total Forecasting ===")
    run_bottom_up_experiment(df)

    print("\n=== Bonus 1B: Member vs. Casual Behavioral & Weather Sensitivity ===")
    plot_subgroup_behavior_and_temp(df)

    print("\n=== Bonus 1C: E-Bike Weather Substitution Analysis ===")
    analyze_ebike_weather_share(df)


if __name__ == "__main__":
    main()
