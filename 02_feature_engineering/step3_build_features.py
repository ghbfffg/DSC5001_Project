"""
Step 3: Feature Engineering (Calendar + Historical Lags + Weather).

This script constructs horizon-specific supervised datasets for direct multi-horizon
forecasting (h = 1, 3, 6, 24 hours ahead). For each target timestamp t:
  - Calendar features are derived from timestamp t (known in advance), including
    hour, day of week, weekend flag, a smooth day-of-year cycle (sine/cosine),
    US/DC public holiday flag, and an hour-by-weekend interaction indicator.
  - Historical usage features strictly use observations available at or before
    forecast origin (t - h) to prevent data leakage.
  - Weather features (when data_processed/weather_hourly_2025_full.csv exists) are
    merged by target timestamp t (serving as an oracle weather-forecast proxy),
    along with binary precipitation/snowfall indicators.
All horizons are aligned to the exact same evaluation period (starting after the
168-hour seasonal lag warm-up) for fair cross-horizon comparison.

Input:
    data_processed/hourly_rides_2025_full.csv
    data_processed/weather_hourly_2025_full.csv (optional, merged if present)
Output:
    data_processed/features_by_horizon/features_h1.csv
    data_processed/features_by_horizon/features_h3.csv
    data_processed/features_by_horizon/features_h6.csv
    data_processed/features_by_horizon/features_h24.csv
"""

import sys
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features known ahead of time for each target hour."""
    out = df.copy()
    ts = out["timestamp"]

    out["hour"] = ts.dt.hour
    out["day_of_week"] = ts.dt.day_of_week
    out["month"] = ts.dt.month
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    # Smooth annual cyclical seasonality (avoids unseen-month issues in Q4 hold-out)
    day_of_year = ts.dt.dayofyear
    out["doy_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)

    # US federal + Washington, D.C. local holidays in 2025
    us_dc_holidays = holidays.US(subdiv="DC", years=[2025])
    out["is_holiday"] = ts.dt.date.isin(us_dc_holidays).astype(int)

    # Explicit categorical key for Hour x Weekend interaction (encoded inside CV pipeline)
    out["hour_x_weekend"] = (
        out["hour"].astype(str) + "_" + out["is_weekend"].astype(str)
    )
    return out


def build_horizon_dataset(
    df: pd.DataFrame, horizon: int, weather_df: pd.DataFrame | None = None
) -> pd.DataFrame:
    """
    Build a leakage-free feature table for forecasting ride_count at time t
    using only historical observations available at or before (t - horizon),
    plus optional target-hour weather features.
    """
    if horizon > 24:
        raise ValueError("Only horizons up to 24 hours are supported.")

    out = add_calendar_features(df[["timestamp", "ride_count"]])
    y = out["ride_count"]

    # Historical lag features strictly <= (t - horizon)
    out["lag_h"] = y.shift(horizon)
    out["lag_h_plus_1"] = y.shift(horizon + 1)
    out["lag_24"] = y.shift(24)
    out["lag_168"] = y.shift(168)

    # Rolling statistics ending at forecast origin (t - horizon)
    origin_series = y.shift(horizon)
    out["roll_mean_3h"] = origin_series.rolling(window=3).mean()
    out["roll_mean_24h"] = origin_series.rolling(window=24).mean()
    out["roll_std_24h"] = origin_series.rolling(window=24).std()

    # Merge weather features if available
    if weather_df is not None:
        out = out.merge(weather_df, on="timestamp", how="left")
        out["is_raining"] = (out["precipitation"] > 0).astype(int)
        out["is_snowing"] = (out["snowfall"] > 0).astype(int)

    # Align all horizons to start after the 168-hour warm-up (2025-01-08 00:00:00)
    warmup_cutoff = pd.Timestamp(config.START_DATE) + pd.Timedelta(hours=168)
    out = out[out["timestamp"] >= warmup_cutoff].copy()

    # Sanity check: ensure no NaNs remain
    if out.isna().any().any():
        missing_cols = out.columns[out.isna().any()].tolist()
        raise ValueError(
            f"Unexpected NaN values found for horizon h={horizon} in columns: {missing_cols}"
        )

    return out.reset_index(drop=True)


def main() -> None:
    config.ensure_directories()

    if not config.HOURLY_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Hourly dataset not found at {config.HOURLY_DATA_PATH}. "
            "Please run step1_clean_and_aggregate.py first."
        )

    hourly_df = pd.read_csv(config.HOURLY_DATA_PATH, parse_dates=["timestamp"])
    hourly_df = hourly_df.sort_values("timestamp").reset_index(drop=True)

    weather_df = None
    if config.WEATHER_DATA_PATH.exists():
        weather_df = pd.read_csv(config.WEATHER_DATA_PATH, parse_dates=["timestamp"])
        print(f"Loaded weather dataset: {config.WEATHER_DATA_PATH.name} ({len(weather_df):,} rows)")
    else:
        print("Weather dataset not found; building Calendar + Lags features only.")

    for h in config.HORIZONS:
        feat_df = build_horizon_dataset(hourly_df, horizon=h, weather_df=weather_df)
        out_path = config.FEATURES_DIR / f"features_h{h}.csv"
        feat_df.to_csv(out_path, index=False)
        print(
            f"Saved horizon h={h:>2}h dataset: {len(feat_df):,} rows, {feat_df.shape[1]} cols "
            f"({feat_df['timestamp'].min()} -> {feat_df['timestamp'].max()}) -> {out_path.name}"
        )


if __name__ == "__main__":
    main()
