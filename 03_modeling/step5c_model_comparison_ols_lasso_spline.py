"""
Step 5c: Full Model Family Comparison (OLS, Ridge, Lasso, Spline + Ridge) on log(1 + y).

This script compares all statistical machine learning regression models proposed
in the project under a consistent, leakage-free experimental setup:
  - Target scale : z = log(1 + y), mapped back via expm1(z_hat) for MAE/RMSE
  - Feature set  : Full features (Calendar + horizon-safe log1p Lags + Weather)
  - Validation   : 5-fold TimeSeriesSplit rolling-origin CV + held-out Final Test
  - Horizons     : h = 1, 3, 6, 24 hours ahead

Models compared:
  1. ols_log1p          : Unregularized Multiple Linear Regression (OLS)
  2. ridge_log1p        : L2-regularized Ridge Regression (alpha tuned via CV)
  3. lasso_log1p        : L1-regularized Lasso Regression (alpha tuned via CV)
  4. spline_ridge_log1p : Cubic B-Spline basis expansion on continuous weather
                          features + Ridge regularization (n_knots & alpha tuned)

Additionally, this script exports:
  - Standardized Lasso coefficients for h=1 and h=24 (for feature selection plots).
  - Partial effect curves of temperature_2m comparing Linear Ridge vs. Spline-Ridge
    (fitted on Calendar + Weather so lag inertia does not mask temperature response).

Input:
    data_processed/features_by_horizon/features_h{1,3,6,24}.csv
Output:
    outputs/metrics/model_comparison_metrics.csv
    outputs/metrics/model_comparison_test_predictions.csv
    outputs/metrics/lasso_coefficients_h1_h24.csv
    outputs/metrics/spline_temp_effect.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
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
BINARY_NUM_COLS = ["is_holiday", "doy_sin", "doy_cos", "is_raining", "is_snowing"]
CONTINUOUS_WEATHER_COLS = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "precipitation",
    "snowfall",
    "wind_speed_10m",
]
SPLINE_WEATHER_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
]
OTHER_WEATHER_COLS = ["apparent_temperature", "snowfall"]
LAG_NUM_COLS = [
    "lag_h",
    "lag_h_plus_1",
    "lag_24",
    "lag_168",
    "roll_mean_3h",
    "roll_mean_24h",
    "roll_std_24h",
]

LASSO_ALPHAS = [1e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
SPLINE_KNOTS_GRID = [4, 5, 6]


def build_standard_preprocessor(include_lags: bool = True) -> ColumnTransformer:
    """Preprocessor for OLS, Ridge, and Lasso on log1p(y)."""
    transformers = [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CALENDAR_CAT_COLS),
        ("num", StandardScaler(), BINARY_NUM_COLS + CONTINUOUS_WEATHER_COLS),
    ]
    if include_lags:
        log_lag_pipe = Pipeline(
            steps=[
                ("log1p", FunctionTransformer(np.log1p, validate=False, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("log_lags", log_lag_pipe, LAG_NUM_COLS))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_spline_preprocessor(n_knots: int, include_lags: bool = True) -> ColumnTransformer:
    """Preprocessor applying cubic B-splines to continuous weather predictors."""
    spline_pipe = Pipeline(
        steps=[
            (
                "spline",
                SplineTransformer(
                    n_knots=n_knots,
                    degree=3,
                    knots="quantile",
                    extrapolation="linear",
                    include_bias=False,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    transformers = [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CALENDAR_CAT_COLS),
        ("spline_weather", spline_pipe, SPLINE_WEATHER_COLS),
        ("num", StandardScaler(), BINARY_NUM_COLS + OTHER_WEATHER_COLS),
    ]
    if include_lags:
        log_lag_pipe = Pipeline(
            steps=[
                ("log1p", FunctionTransformer(np.log1p, validate=False, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("log_lags", log_lag_pipe, LAG_NUM_COLS))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def evaluate_pipeline_cv_and_test(
    train_cv_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    candidate_builders: list[tuple[str, callable]],
    model_name: str,
    horizon: int,
) -> tuple[dict, pd.DataFrame, Pipeline]:
    """Select best hyperparameter via Rolling CV and evaluate refitted model on Test."""
    X_train_cv = train_cv_df[feature_cols]
    y_train_cv = train_cv_df["ride_count"].to_numpy()
    z_train_cv = np.log1p(y_train_cv)

    X_test = test_df[feature_cols]
    y_test = test_df["ride_count"].to_numpy()

    tscv = TimeSeriesSplit(n_splits=config.N_CV_SPLITS)

    best_param_label = None
    best_builder = None
    best_cv_rmse = np.inf
    best_stats = {}

    for param_label, builder in candidate_builders:
        fold_maes = []
        fold_rmses = []

        for train_idx, val_idx in tscv.split(X_train_cv):
            pipe = builder()
            pipe.fit(X_train_cv.iloc[train_idx], z_train_cv[train_idx])

            z_pred_val = pipe.predict(X_train_cv.iloc[val_idx])
            y_pred_val = np.clip(np.expm1(z_pred_val), 0.0, None)

            fold_maes.append(mean_absolute_error(y_train_cv[val_idx], y_pred_val))
            fold_rmses.append(root_mean_squared_error(y_train_cv[val_idx], y_pred_val))

        mean_rmse = float(np.mean(fold_rmses))
        if mean_rmse < best_cv_rmse:
            best_cv_rmse = mean_rmse
            best_param_label = param_label
            best_builder = builder
            best_stats = {
                "cv_mae_mean": float(np.mean(fold_maes)),
                "cv_mae_std": float(np.std(fold_maes)),
                "cv_rmse_mean": mean_rmse,
                "cv_rmse_std": float(np.std(fold_rmses)),
            }

    final_pipe = best_builder()
    final_pipe.fit(X_train_cv, z_train_cv)
    z_pred_test = final_pipe.predict(X_test)
    y_pred_test = np.clip(np.expm1(z_pred_test), 0.0, None)

    metrics = {
        "model": model_name,
        "horizon": horizon,
        "best_params": best_param_label,
        **best_stats,
        "test_mae": float(mean_absolute_error(y_test, y_pred_test)),
        "test_rmse": float(root_mean_squared_error(y_test, y_pred_test)),
    }

    preds_df = pd.DataFrame(
        {
            "timestamp": test_df["timestamp"],
            "model": model_name,
            "horizon": horizon,
            "y_true": y_test,
            "y_pred": y_pred_test,
        }
    )
    return metrics, preds_df, final_pipe


def extract_lasso_coefficients(pipe: Pipeline, horizon: int) -> pd.DataFrame:
    """Extract feature names and coefficients from a fitted Lasso Pipeline."""
    feature_names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_
    df = pd.DataFrame(
        {
            "horizon": horizon,
            "feature": [name.split("__", 1)[-1] for name in feature_names],
            "coef": coefs,
            "abs_coef": np.abs(coefs),
        }
    )
    return df.sort_values("abs_coef", ascending=False).reset_index(drop=True)


def compute_temperature_partial_effect(train_cv_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fit Linear Ridge vs. Spline-Ridge on Calendar + Weather (excluding lags so
    lag inertia does not mask the temperature response) and evaluate predicted
    demand across the observed temperature range for a fixed reference context:
    Wednesday 17:00 (evening commute), median day of year, non-holiday, dry
    weather, median humidity and wind speed.
    """
    feature_cols = CALENDAR_CAT_COLS + BINARY_NUM_COLS + CONTINUOUS_WEATHER_COLS
    X_train = train_cv_df[feature_cols]
    z_train = np.log1p(train_cv_df["ride_count"].to_numpy())

    # Fit Linear Ridge (Calendar + Weather)
    linear_pipe = Pipeline(
        steps=[
            ("preprocess", build_standard_preprocessor(include_lags=False)),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    linear_pipe.fit(X_train, z_train)

    # Fit Spline-Ridge (Calendar + Weather, using temperature_2m spline without
    # apparent_temperature collinearity so temperature sweep is clean and interpretable)
    spline_only_cols = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]
    spline_pipe_clean = Pipeline(
        steps=[
            (
                "preprocess",
                ColumnTransformer(
                    transformers=[
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            CALENDAR_CAT_COLS,
                        ),
                        (
                            "spline_weather",
                            Pipeline(
                                steps=[
                                    (
                                        "spline",
                                        SplineTransformer(
                                            n_knots=5,
                                            degree=3,
                                            knots="quantile",
                                            extrapolation="linear",
                                            include_bias=False,
                                        ),
                                    ),
                                    ("scaler", StandardScaler()),
                                ]
                            ),
                            spline_only_cols,
                        ),
                        ("num", StandardScaler(), BINARY_NUM_COLS + ["snowfall"]),
                    ],
                    remainder="drop",
                ),
            ),
            ("model", Ridge(alpha=10.0)),
        ]
    )
    spline_pipe_clean.fit(X_train, z_train)

    # Construct temperature grid from 1st to 99th percentile of observed temperature_2m
    t_min = float(train_cv_df["temperature_2m"].quantile(0.01))
    t_max = float(train_cv_df["temperature_2m"].quantile(0.99))
    temp_grid = np.linspace(t_min, t_max, 80)

    # Approximate apparent temperature shift relative to temperature_2m
    median_temp_gap = float(
        (train_cv_df["apparent_temperature"] - train_cv_df["temperature_2m"]).median()
    )

    grid_df = pd.DataFrame(
        {
            "hour_x_weekend": "17_0",   # Weekday 17:00 commute peak
            "day_of_week": 2,           # Wednesday
            "is_holiday": 0,
            "doy_sin": float(train_cv_df["doy_sin"].median()),
            "doy_cos": float(train_cv_df["doy_cos"].median()),
            "is_raining": 0,
            "is_snowing": 0,
            "temperature_2m": temp_grid,
            "apparent_temperature": temp_grid + median_temp_gap,
            "relative_humidity_2m": float(train_cv_df["relative_humidity_2m"].median()),
            "precipitation": 0.0,
            "snowfall": 0.0,
            "wind_speed_10m": float(train_cv_df["wind_speed_10m"].median()),
        }
    )

    linear_pred = np.clip(np.expm1(linear_pipe.predict(grid_df)), 0.0, None)
    spline_pred = np.clip(np.expm1(spline_pipe_clean.predict(grid_df)), 0.0, None)

    return pd.DataFrame(
        {
            "temperature_2m": temp_grid,
            "linear_ridge_pred": linear_pred,
            "spline_ridge_pred": spline_pred,
        }
    )


def main() -> None:
    config.ensure_directories()
    feature_cols = (
        CALENDAR_CAT_COLS + BINARY_NUM_COLS + CONTINUOUS_WEATHER_COLS + LAG_NUM_COLS
    )

    all_metrics = []
    all_preds = []
    lasso_coef_tables = []
    temp_effect_df = None

    for h in config.HORIZONS:
        feat_path = config.FEATURES_DIR / f"features_h{h}.csv"
        if not feat_path.exists():
            raise FileNotFoundError(
                f"Feature file not found: {feat_path}. Please run step3_build_features.py first."
            )

        df = pd.read_csv(feat_path, parse_dates=["timestamp"])
        test_cutoff = pd.Timestamp(config.TEST_START_DATE)
        train_cv_df = df[df["timestamp"] < test_cutoff].reset_index(drop=True)
        test_df = df[df["timestamp"] >= test_cutoff].reset_index(drop=True)

        if temp_effect_df is None:
            temp_effect_df = compute_temperature_partial_effect(train_cv_df)

        # 1. OLS (unregularized)
        ols_builders = [
            (
                "none",
                lambda: Pipeline(
                    steps=[
                        ("preprocess", build_standard_preprocessor(include_lags=True)),
                        ("model", LinearRegression()),
                    ]
                ),
            )
        ]

        # 2. Ridge (L2)
        ridge_builders = [
            (
                f"alpha={a}",
                (lambda alpha=a: Pipeline(
                    steps=[
                        ("preprocess", build_standard_preprocessor(include_lags=True)),
                        ("model", Ridge(alpha=alpha)),
                    ]
                )),
            )
            for a in config.RIDGE_ALPHAS
        ]

        # 3. Lasso (L1)
        lasso_builders = [
            (
                f"alpha={a}",
                (lambda alpha=a: Pipeline(
                    steps=[
                        ("preprocess", build_standard_preprocessor(include_lags=True)),
                        ("model", Lasso(alpha=alpha, max_iter=30000, tol=1e-3)),
                    ]
                )),
            )
            for a in LASSO_ALPHAS
        ]

        # 4. Spline + Ridge (cubic B-spline on continuous weather + L2)
        spline_builders = [
            (
                f"knots={k},alpha={a}",
                (lambda knots=k, alpha=a: Pipeline(
                    steps=[
                        ("preprocess", build_spline_preprocessor(n_knots=knots, include_lags=True)),
                        ("model", Ridge(alpha=alpha)),
                    ]
                )),
            )
            for k in SPLINE_KNOTS_GRID
            for a in config.RIDGE_ALPHAS
        ]

        model_specs = [
            ("ols_log1p", ols_builders),
            ("ridge_log1p", ridge_builders),
            ("lasso_log1p", lasso_builders),
            ("spline_ridge_log1p", spline_builders),
        ]

        for model_name, builders in model_specs:
            metrics, preds_df, fitted_pipe = evaluate_pipeline_cv_and_test(
                train_cv_df=train_cv_df,
                test_df=test_df,
                feature_cols=feature_cols,
                candidate_builders=builders,
                model_name=model_name,
                horizon=h,
            )
            all_metrics.append(metrics)
            all_preds.append(preds_df)

            if model_name == "lasso_log1p" and h in (1, 24):
                coef_df = extract_lasso_coefficients(fitted_pipe, horizon=h)
                n_zero = int((coef_df["abs_coef"] < 1e-8).sum())
                n_total = len(coef_df)
                print(
                    f"  -> Lasso (h={h}h) zeroed out {n_zero}/{n_total} features "
                    f"(kept {n_total - n_zero})"
                )
                lasso_coef_tables.append(coef_df)

            print(
                f"[{model_name:<18} | h={h:>2}h | {metrics['best_params']:<18}] "
                f"CV MAE: {metrics['cv_mae_mean']:.2f} | CV RMSE: {metrics['cv_rmse_mean']:.2f} | "
                f"Test MAE: {metrics['test_mae']:.2f} | Test RMSE: {metrics['test_rmse']:.2f}"
            )

    metrics_df = pd.DataFrame(all_metrics)
    preds_all_df = pd.concat(all_preds, ignore_index=True)
    lasso_coefs_df = pd.concat(lasso_coef_tables, ignore_index=True)

    metrics_path = config.METRICS_DIR / "model_comparison_metrics.csv"
    preds_path = config.METRICS_DIR / "model_comparison_test_predictions.csv"
    lasso_path = config.METRICS_DIR / "lasso_coefficients_h1_h24.csv"
    spline_path = config.METRICS_DIR / "spline_temp_effect.csv"

    metrics_df.to_csv(metrics_path, index=False)
    preds_all_df.to_csv(preds_path, index=False)
    lasso_coefs_df.to_csv(lasso_path, index=False)
    temp_effect_df.to_csv(spline_path, index=False)

    print(f"\nSaved model comparison metrics to: {metrics_path}")
    print(f"Saved model comparison predictions to: {preds_path}")
    print(f"Saved Lasso coefficients to: {lasso_path}")
    print(f"Saved Spline temperature partial effect to: {spline_path}")


if __name__ == "__main__":
    main()
