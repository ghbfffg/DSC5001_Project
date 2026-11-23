"""
Step 2: Basic Exploratory Data Analysis (EDA).

This script inspects the cleaned hourly Capital Bikeshare dataset (Jan-Mar 2025),
prints summary statistics, and generates foundational EDA figures:
  1. Daily total ride count trend over Jan-Mar 2025.
  2. Average hourly demand profile comparing weekdays vs. weekends.

Input:
    data_processed/hourly_rides_2025_q1.csv
Output:
    outputs/figures/01_eda_daily_trend.png
    outputs/figures/02_eda_hourly_weekday_vs_weekend.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def main() -> None:
    config.ensure_directories()

    if not config.HOURLY_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Hourly dataset not found at {config.HOURLY_DATA_PATH}. "
            "Please run step1_clean_and_aggregate.py first."
        )

    df = pd.read_csv(config.HOURLY_DATA_PATH, parse_dates=["timestamp"])
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["is_weekend"] = df["timestamp"].dt.day_of_week >= 5

    print("=== Hourly Ride Count Summary (Full Year 2025) ===")
    print(df[["ride_count", "member_count", "casual_count"]].describe().round(2))

    # 1. Daily total ride count trend
    daily = df.groupby("date", as_index=False)["ride_count"].sum()
    daily["date"] = pd.to_datetime(daily["date"])

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(daily["date"], daily["ride_count"], color="#1f77b4", linewidth=1.4)
    ax.axvline(
        pd.Timestamp(config.TEST_START_DATE),
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=f"Q4 Test split ({config.TEST_START_DATE[:10]})",
    )
    ax.set_title("Capital Bikeshare Daily Total Rides (Full Year 2025)", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Ride Count")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig1_path = config.FIGURES_DIR / "01_eda_daily_trend.png"
    fig.savefig(fig1_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {fig1_path}")

    # 2. Average hourly profile: Weekday vs. Weekend
    hourly_profile = (
        df.groupby(["is_weekend", "hour"])["ride_count"]
        .mean()
        .unstack(level=0)
        .rename(columns={False: "Weekday", True: "Weekend"})
    )

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.plot(
        hourly_profile.index,
        hourly_profile["Weekday"],
        marker="o",
        linewidth=2,
        label="Weekday",
        color="#1f77b4",
    )
    ax.plot(
        hourly_profile.index,
        hourly_profile["Weekend"],
        marker="s",
        linewidth=2,
        label="Weekend",
        color="#ff7f0e",
    )
    ax.set_title("Average Hourly Ride Demand: Weekday vs. Weekend (Full Year 2025)", fontsize=13)
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("Average Hourly Rides")
    ax.set_xticks(range(0, 24))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    fig2_path = config.FIGURES_DIR / "02_eda_hourly_weekday_vs_weekend.png"
    fig.savefig(fig2_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {fig2_path}")


if __name__ == "__main__":
    main()
