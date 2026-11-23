"""
Step 2b: Fetch Hourly Historical Weather Data for Washington, D.C. (Open-Meteo API).

This script downloads hourly historical weather observations for Washington, D.C.
covering the target Q1 2025 window (Jan 1 - Mar 31, 2025) from the free Open-Meteo
Archive API (ERA5 reanalysis). It aligns the weather series onto the exact
continuous hourly timestamp index used by the bike-sharing dataset and saves it
for downstream feature engineering.

Input:
    Open-Meteo Historical Weather API (https://archive-api.open-meteo.com/v1/archive)
Output:
    data_processed/weather_hourly_2025_q1.csv
"""

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

HOURLY_VARIABLES = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "precipitation",
    "snowfall",
    "wind_speed_10m",
]


def fetch_open_meteo_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """Query Open-Meteo Archive API and return an hourly weather DataFrame."""
    params = {
        "latitude": config.DC_LATITUDE,
        "longitude": config.DC_LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": config.DC_TIMEZONE,
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
    print(f"Fetching hourly weather from Open-Meteo ({start_date} to {end_date}) ...")

    with urllib.request.urlopen(url, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))

    if "hourly" not in payload:
        raise RuntimeError(f"Unexpected Open-Meteo response: {payload}")

    weather_df = pd.DataFrame(payload["hourly"])
    weather_df = weather_df.rename(columns={"time": "timestamp"})
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"])

    # Deduplicate any repeated timestamp (e.g., fall-back DST) by averaging
    weather_df = weather_df.groupby("timestamp", as_index=False).mean(numeric_only=True)

    # Align strictly to the continuous hourly grid used in Step 1
    full_index = pd.date_range(start=config.START_DATE, end=config.END_DATE, freq="h")
    aligned = (
        pd.DataFrame({"timestamp": full_index})
        .merge(weather_df, on="timestamp", how="left")
    )

    # Interpolate any single missing DST spring-forward hour (2025-03-09 02:00)
    n_missing = int(aligned[HOURLY_VARIABLES].isna().any(axis=1).sum())
    if n_missing > 0:
        aligned[HOURLY_VARIABLES] = aligned[HOURLY_VARIABLES].interpolate(
            method="linear"
        ).bfill().ffill()
        print(f"Interpolated {n_missing} missing hour(s) (e.g., DST transition).")

    return aligned


def main() -> None:
    config.ensure_directories()
    start_str = config.START_DATE[:10]
    end_str = config.END_DATE[:10]

    weather_df = fetch_open_meteo_weather(start_str, end_str)
    weather_df.to_csv(config.WEATHER_DATA_PATH, index=False)

    print(f"Saved hourly weather dataset ({len(weather_df):,} rows) to: {config.WEATHER_DATA_PATH}")
    print("\n=== Weather Summary (Jan-Mar 2025) ===")
    print(weather_df[HOURLY_VARIABLES].describe().round(2))


if __name__ == "__main__":
    main()
