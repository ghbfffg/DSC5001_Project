"""
Shared configuration for the Capital Bikeshare demand forecasting minimal closed loop
(Jan-Mar 2025). Defines directory paths, data filtering rules, forecasting horizons,
and chronological train/test split boundaries.
"""

from pathlib import Path

# Root project directory (automatically resolved from this file's location)
PROJECT_ROOT = Path(__file__).resolve().parent

# Input raw data directory (monthly Capital Bikeshare CSV files)
RAW_DATA_DIR = PROJECT_ROOT / "dataset"

# Intermediate processed data directory
PROCESSED_DATA_DIR = PROJECT_ROOT / "data_processed"

# Output directories for evaluation metrics, predictions, and figures
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Key intermediate file paths
HOURLY_DATA_PATH = PROCESSED_DATA_DIR / "hourly_rides_2025_full.csv"
WEATHER_DATA_PATH = PROCESSED_DATA_DIR / "weather_hourly_2025_full.csv"
FEATURES_DIR = PROCESSED_DATA_DIR / "features_by_horizon"

# Washington, D.C. coordinates for Open-Meteo historical weather API
DC_LATITUDE = 38.8951
DC_LONGITUDE = -77.0364
DC_TIMEZONE = "America/New_York"

# Full-year 2025 time window (Jan 1 - Dec 31, 2025)
START_DATE = "2025-01-01 00:00:00"
END_DATE = "2025-12-31 23:00:00"

# Trip duration cleaning bounds (in seconds)
MIN_DURATION_SEC = 60          # Drop trips shorter than 1 minute (likely false starts)
MAX_DURATION_SEC = 24 * 3600   # Drop trips longer than 24 hours (likely unreturned bikes)

# Multi-horizon forecasting targets (hours ahead)
HORIZONS = [1, 3, 6, 24]

# Chronological split: Q1-Q3 Train/CV pool vs. Q4 held-out Final Test set
# Train/CV: Jan 8 (after 168h lag warm-up) through Sep 30, 2025 (~75%)
# Final Test: Oct 1 through Dec 31, 2025 (~25%)
TEST_START_DATE = "2025-10-01 00:00:00"

# Rolling-origin (expanding window) cross-validation folds inside Train/CV pool
N_CV_SPLITS = 5

# Ridge regularization hyperparameter grid (log-spaced)
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]


def ensure_directories() -> None:
    """Create processed data and output directories if they do not exist."""
    for directory in [PROCESSED_DATA_DIR, FEATURES_DIR, METRICS_DIR, FIGURES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
