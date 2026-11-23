"""
Step 1: Raw Trip Data Cleaning and Hourly Aggregation.

This script loads the monthly Capital Bikeshare trip CSV files (Jan-Mar 2025),
removes invalid or anomalous trip records (missing timestamps, duplicate ride IDs,
and implausible trip durations), filters trips to the target Q1 2025 window, and
aggregates individual trips into a continuous hourly time series with zero-filled
gaps. It also preserves subgroup counts (member vs. casual, classic vs. electric)
for future extensions.

Input:
    dataset/20250[1-3]-capitalbikeshare-tripdata.csv
Output:
    data_processed/hourly_rides_2025_q1.csv
"""

import sys
from pathlib import Path

import pandas as pd

# Allow importing config.py from the project root regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def load_raw_trips(raw_dir: Path) -> pd.DataFrame:
    """Load all 2025 monthly Capital Bikeshare CSV files."""
    csv_files = sorted(raw_dir.glob("2025[0-1][0-9]-capitalbikeshare-tripdata.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No 2025 trip CSV files found in {raw_dir}"
        )

    usecols = ["ride_id", "rideable_type", "started_at", "ended_at", "member_casual"]
    dfs = []
    for file_path in csv_files:
        print(f"Loading {file_path.name} ...")
        df = pd.read_csv(file_path, usecols=usecols)
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Total raw rows loaded: {len(combined):,}")
    return combined


def clean_trips(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw trip records and filter to the target Q1 2025 time window."""
    n_start = len(df)

    # 1. Remove duplicate ride IDs
    df = df.drop_duplicates(subset=["ride_id"]).copy()
    print(f"After deduplicating ride_id: {len(df):,} (dropped {n_start - len(df):,})")

    # 2. Parse timestamps (mixed format handles fractional and whole seconds)
    df["started_at"] = pd.to_datetime(df["started_at"], format="mixed", errors="coerce")
    df["ended_at"] = pd.to_datetime(df["ended_at"], format="mixed", errors="coerce")

    n_before_na = len(df)
    df = df.dropna(subset=["started_at", "ended_at"])
    print(f"After dropping invalid timestamps: {len(df):,} (dropped {n_before_na - len(df):,})")

    # 3. Filter strictly within target window [START_DATE, END_DATE + 59m59s]
    window_start = pd.Timestamp(config.START_DATE)
    window_end = pd.Timestamp(config.END_DATE) + pd.Timedelta(hours=1)
    n_before_window = len(df)
    df = df[(df["started_at"] >= window_start) & (df["started_at"] < window_end)]
    print(
        f"After filtering to [{window_start}, {window_end}): "
        f"{len(df):,} (dropped {n_before_window - len(df):,})"
    )

    # 4. Filter implausible trip durations
    duration_sec = (df["ended_at"] - df["started_at"]).dt.total_seconds()
    valid_duration = (duration_sec >= config.MIN_DURATION_SEC) & (
        duration_sec <= config.MAX_DURATION_SEC
    )
    n_before_dur = len(df)
    df = df[valid_duration].copy()
    print(
        f"After filtering duration in [{config.MIN_DURATION_SEC}s, {config.MAX_DURATION_SEC}s]: "
        f"{len(df):,} (dropped {n_before_dur - len(df):,})"
    )

    kept_pct = 100.0 * len(df) / n_start
    print(f"Final cleaned trips: {len(df):,} ({kept_pct:.2f}% of raw records retained)")
    return df


def aggregate_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned trips into a continuous hourly time series."""
    df["hour_ts"] = df["started_at"].dt.floor("h")

    # Total hourly ride count
    total_counts = df.groupby("hour_ts").size().rename("ride_count")

    # Subgroup counts (useful for EDA and later subgroup modeling)
    member_counts = (
        df[df["member_casual"] == "member"]
        .groupby("hour_ts")
        .size()
        .rename("member_count")
    )
    casual_counts = (
        df[df["member_casual"] == "casual"]
        .groupby("hour_ts")
        .size()
        .rename("casual_count")
    )
    classic_counts = (
        df[df["rideable_type"] == "classic_bike"]
        .groupby("hour_ts")
        .size()
        .rename("classic_count")
    )
    electric_counts = (
        df[df["rideable_type"] == "electric_bike"]
        .groupby("hour_ts")
        .size()
        .rename("electric_count")
    )

    # Create a complete, gap-free hourly index so lag shifts remain aligned
    # Note: 2025-03-09 02:00:00 (US Daylight Saving spring-forward) will have 0 rides.
    full_index = pd.date_range(start=config.START_DATE, end=config.END_DATE, freq="h")
    hourly = pd.DataFrame(index=full_index)
    hourly.index.name = "timestamp"

    for series in [
        total_counts,
        member_counts,
        casual_counts,
        classic_counts,
        electric_counts,
    ]:
        hourly = hourly.join(series, how="left")

    hourly = hourly.fillna(0).astype(int).reset_index()

    n_zero_hours = int((hourly["ride_count"] == 0).sum())
    print(
        f"Hourly series constructed: {len(hourly):,} hours "
        f"({n_zero_hours} zero-ride hours filled)"
    )
    return hourly


def main() -> None:
    config.ensure_directories()
    raw_df = load_raw_trips(config.RAW_DATA_DIR)
    cleaned_df = clean_trips(raw_df)
    hourly_df = aggregate_hourly(cleaned_df)

    hourly_df.to_csv(config.HOURLY_DATA_PATH, index=False)
    print(f"Saved hourly dataset to: {config.HOURLY_DATA_PATH}")


if __name__ == "__main__":
    main()
