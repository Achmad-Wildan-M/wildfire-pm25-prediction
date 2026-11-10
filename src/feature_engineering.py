"""
Feature engineering utilities for Wildfire PM2.5 Prediction.
Handles temporal cyclics, atmospheric physics features,
exogenous lag features (t-1 to t-7), rolling statistics,
and 3D GRU sequence generation.
"""

import numpy as np
import pandas as pd


def compute_temporal_features(df):
    """Computes calendar and cyclical time representations."""
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    df["year"] = df["timestamp"].dt.year
    df["month"] = df["timestamp"].dt.month
    df["day"] = df["timestamp"].dt.day
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    df["dayofyear"] = df["timestamp"].dt.dayofyear

    # Cyclical sin/cos encodings
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0).round(4)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0).round(4)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12.0).round(4)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12.0).round(4)

    return df


def compute_meteorological_features(df):
    """Computes wind magnitude, wind direction, and thermal dryness index."""
    df = df.copy()
    df["wind_speed"] = np.sqrt(df["wind_u"]**2 + df["wind_v"]**2).round(2)
    df["wind_direction"] = np.arctan2(df["wind_v"], df["wind_u"]).round(4)
    df["thermal_index"] = (
        df["temperature_2m"] - 0.55 * (1 - 0.01 * df["relative_humidity_2m"]) * (df["temperature_2m"] - 14.5)
    ).round(2)
    return df


def compute_lag_features(df, lag_vars=None, lags=(1, 2, 3, 4, 5, 6, 7)):
    """
    Computes exogenous lag features per geographic grid cell.
    STRICT NOTICE: Exogenous predictors only. NEVER apply to target PM2.5!
    """
    df = df.sort_values(["latitude", "longitude", "timestamp"]).copy()
    if lag_vars is None:
        lag_vars = ["hotspot_count", "avg_frp", "temperature_2m", "relative_humidity_2m", "wind_speed"]

    # Verify no target in lag variables
    assert "pm25" not in lag_vars, "Target leakage detected: PM2.5 must not be lagged!"

    for var in lag_vars:
        for lag in lags:
            df[f"{var}_lag{lag}"] = df.groupby(["latitude", "longitude"])[var].shift(lag)

    # Rolling 24h aggregates (8 time steps)
    for var in ["hotspot_count", "avg_frp", "wind_speed"]:
        df[f"{var}_rolling_24h_mean"] = df.groupby(["latitude", "longitude"])[var].transform(
            lambda s: s.rolling(window=8, min_periods=1).mean().round(2)
        )
    df["hotspot_count_rolling_24h_sum"] = df.groupby(["latitude", "longitude"])["hotspot_count"].transform(
        lambda s: s.rolling(window=8, min_periods=1).sum().astype(int)
    )

    return df.dropna().reset_index(drop=True)


def create_gru_sliding_windows(df, feature_cols, target_col="pm25", window_size=8):
    """
    Constructs 3D tensors (samples, window_size, features) for Recurrent Neural Networks.
    Sequences are built per grid location to preserve spatial independence.
    """
    X_seqs = []
    y_seqs = []
    meta = []

    for (lat, lon), group in df.groupby(["latitude", "longitude"]):
        group = group.sort_values("timestamp").reset_index(drop=True)
        feats = group[feature_cols].values
        targets = group[target_col].values
        times = group["timestamp"].values
        years = group["year"].values

        n_samples = len(group) - window_size + 1
        for i in range(n_samples):
            X_seqs.append(feats[i : i + window_size])
            y_seqs.append(targets[i + window_size - 1])
            meta.append({
                "timestamp": times[i + window_size - 1],
                "year": years[i + window_size - 1],
                "latitude": lat,
                "longitude": lon
            })

    return np.array(X_seqs, dtype=np.float32), np.array(y_seqs, dtype=np.float32), pd.DataFrame(meta)
