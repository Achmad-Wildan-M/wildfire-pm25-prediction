"""
Data Preprocessing, Spatiotemporal Integration, Feature Engineering,
and Chronological Splitting pipeline for Wildfire PM2.5 Prediction.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import StandardScaler


def load_raw_data(raw_dir="data/raw"):
    """Loads raw FIRMS (MODIS) and Open-Meteo CAMS + ERA5 datasets."""
    firms_path = os.path.join(raw_dir, "california_firms_hotspots_real.csv")
    cams_path = os.path.join(raw_dir, "california_cams_era5_real.csv")

    print(f"Loading raw FIRMS data from: {firms_path}")
    df_firms = pd.read_csv(firms_path)
    print(f"Loading raw CAMS data from: {cams_path}")
    df_cams = pd.read_csv(cams_path)

    return df_firms, df_cams


def clean_raw_data(df_firms, df_cams):
    """
    Performs data cleaning:
    - Datetime conversions and validation
    - Missing value audit and handling
    - Duplicate detection and removal
    - Physical coordinate boundary checks (California bounding box)
    - Value range validation
    """
    print("\n--- 1. Data Cleaning ---")
    # Clean CAMS
    cams_initial_len = len(df_cams)
    df_cams = df_cams.drop_duplicates(subset=["timestamp", "latitude", "longitude"]).copy()
    print(f"CAMS duplicates removed: {cams_initial_len - len(df_cams)}")

    df_cams["timestamp"] = pd.to_datetime(df_cams["timestamp"])
    
    # Check boundaries for California
    ca_lat_min, ca_lat_max = 32.5, 42.5
    ca_lon_min, ca_lon_max = -125.0, -114.0
    valid_cams_coords = (
        (df_cams["latitude"] >= ca_lat_min) & (df_cams["latitude"] <= ca_lat_max) &
        (df_cams["longitude"] >= ca_lon_min) & (df_cams["longitude"] <= ca_lon_max)
    )
    df_cams = df_cams[valid_cams_coords].copy()

    # Outlier clipping / sanity check on atmospheric parameters
    df_cams["pm25"] = df_cams["pm25"].clip(lower=0.1, upper=1000.0)
    df_cams["relative_humidity_2m"] = df_cams["relative_humidity_2m"].clip(lower=1.0, upper=100.0)

    # Clean FIRMS
    firms_initial_len = len(df_firms)
    df_firms = df_firms.dropna(subset=["latitude", "longitude", "acq_date", "acq_time", "frp"]).copy()
    print(f"FIRMS rows with missing values dropped: {firms_initial_len - len(df_firms)}")

    # Coordinate validation for FIRMS
    valid_firms_coords = (
        (df_firms["latitude"] >= ca_lat_min) & (df_firms["latitude"] <= ca_lat_max) &
        (df_firms["longitude"] >= ca_lon_min) & (df_firms["longitude"] <= ca_lon_max)
    )
    df_firms = df_firms[valid_firms_coords].copy()
    
    # Parse acquisition time and datetime
    time_str = df_firms["acq_time"].astype(str).str.zfill(4)
    df_firms["datetime"] = pd.to_datetime(df_firms["acq_date"] + " " + time_str.str[:2] + ":" + time_str.str[2:], format="%Y-%m-%d %H:%M")
    df_firms["frp"] = df_firms["frp"].clip(lower=0.1)

    print(f"Cleaned FIRMS records: {len(df_firms):,}")
    print(f"Cleaned CAMS records: {len(df_cams):,}")

    return df_firms, df_cams


def spatiotemporal_integration(df_firms, df_cams):
    """
    Integrates point-based FIRMS hotspots into the continuous 3-hour CAMS/ERA5 grid:
    1. Spatial matching: Map each hotspot to the closest CAMS grid cell.
    2. Temporal matching: Round/bucket detection timestamp into 3-hour intervals.
    3. Aggregate: Compute hotspot_count and avg_frp per (timestamp, grid).
    4. Left join onto the complete master CAMS grid.
    """
    print("\n--- 2. Spatiotemporal Integration ---")
    grid_points = df_cams[["latitude", "longitude"]].drop_duplicates().values

    # Find nearest grid for each FIRMS hotspot
    def find_nearest_grid(lat, lon):
        dists = np.sqrt((grid_points[:, 0] - lat)**2 + (grid_points[:, 1] - lon)**2)
        idx = np.argmin(dists)
        return grid_points[idx, 0], grid_points[idx, 1]

    # Map hotspots to closest CAMS grid
    print("Mapping FIRMS hotspots to nearest CAMS grid cells...")
    firms_mapped_lats = []
    firms_mapped_lons = []
    for lat, lon in zip(df_firms["latitude"].values, df_firms["longitude"].values):
        glat, glon = find_nearest_grid(lat, lon)
        firms_mapped_lats.append(glat)
        firms_mapped_lons.append(glon)

    df_firms["grid_lat"] = firms_mapped_lats
    df_firms["grid_lon"] = firms_mapped_lons

    # Round hotspot detection time to nearest 3-hour timestamp
    df_firms["timestamp_3h"] = df_firms["datetime"].dt.round("3h")

    # Aggregate hotspots per grid cell and 3-hour window
    fire_agg = df_firms.groupby(["timestamp_3h", "grid_lat", "grid_lon"]).agg(
        hotspot_count=("frp", "count"),
        avg_frp=("frp", "mean"),
        max_frp=("frp", "max")
    ).reset_index()

    fire_agg.rename(columns={
        "timestamp_3h": "timestamp",
        "grid_lat": "latitude",
        "grid_lon": "longitude"
    }, inplace=True)

    # Master left join with continuous CAMS grid
    df_merged = pd.merge(df_cams, fire_agg, on=["timestamp", "latitude", "longitude"], how="left")
    df_merged["hotspot_count"] = df_merged["hotspot_count"].fillna(0).astype(int)
    df_merged["avg_frp"] = df_merged["avg_frp"].fillna(0.0).round(2)
    df_merged["max_frp"] = df_merged["max_frp"].fillna(0.0).round(2)

    print(f"Merged dataset shape: {df_merged.shape}")
    print(f"Periods with active hotspots in grid: {(df_merged['hotspot_count'] > 0).sum():,} / {len(df_merged):,} ({(df_merged['hotspot_count'] > 0).mean()*100:.2f}%)")

    return df_merged


def feature_engineering(df):
    """
    Generates temporal, spatial, meteorological, and lag features.
    Strictly prevents target leakage: NEVER uses previous PM2.5 as input!
    """
    print("\n--- 3. Feature Engineering ---")
    df = df.sort_values(["latitude", "longitude", "timestamp"]).reset_index(drop=True)

    # 1. Temporal features
    df["year"] = df["timestamp"].dt.year
    df["month"] = df["timestamp"].dt.month
    df["hour"] = df["timestamp"].dt.hour

    # Cyclical encodings
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0).round(4)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0).round(4)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12.0).round(4)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12.0).round(4)

    # 2. Meteorological features
    df["wind_speed"] = np.sqrt(df["wind_u"]**2 + df["wind_v"]**2).round(2)
    df["wind_direction"] = np.arctan2(df["wind_v"], df["wind_u"]).round(4)
    # Vapor pressure / thermal dryness index
    df["thermal_index"] = (df["temperature_2m"] - 0.55 * (1 - 0.01 * df["relative_humidity_2m"]) * (df["temperature_2m"] - 14.5)).round(2)

    # 3. Lag features (t-1 to t-7, representing 3h to 21h prior history)
    # CRITICAL: Lags applied to fire activity and meteorology ONLY, NEVER on target pm25!
    lag_variables = ["hotspot_count", "avg_frp", "temperature_2m", "relative_humidity_2m", "wind_speed"]
    lag_steps = [1, 2, 3, 4, 5, 6, 7]

    print("Generating lag features (t-1 to t-7) per grid location...")
    for var in lag_variables:
        for lag in lag_steps:
            df[f"{var}_lag{lag}"] = df.groupby(["latitude", "longitude"])[var].shift(lag)

    # Rolling 24-hour window features (8 steps of 3 hours)
    for var in ["hotspot_count", "avg_frp", "wind_speed"]:
        df[f"{var}_rolling_24h_mean"] = df.groupby(["latitude", "longitude"])[var].transform(
            lambda s: s.rolling(window=8, min_periods=1).mean().round(2)
        )
    df["hotspot_count_rolling_24h_sum"] = df.groupby(["latitude", "longitude"])["hotspot_count"].transform(
        lambda s: s.rolling(window=8, min_periods=1).sum().astype(int)
    )

    # Drop rows where lag features are NaN (first 7 steps per grid)
    initial_rows = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"Dropped {initial_rows - len(df)} initial lag warmup rows. Remaining: {len(df):,}")

    return df


def prepare_gru_sequences(df, feature_cols, target_col="pm25", window_size=8):
    """
    Structures 3D sliding window sequences (samples, window_size, features) for GRU.
    Sequences are built per continuous grid time-series.
    """
    print(f"\n--- 4. Sequence Preparation for GRU (window={window_size}) ---")
    X_seqs = []
    y_seqs = []
    meta_seqs = []

    # Group by grid cell to preserve temporal sequence continuity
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
            meta_seqs.append({
                "timestamp": str(times[i + window_size - 1]),
                "year": int(years[i + window_size - 1]),
                "latitude": lat,
                "longitude": lon
            })

    X_seqs = np.array(X_seqs, dtype=np.float32)
    y_seqs = np.array(y_seqs, dtype=np.float32)
    print(f"GRU Sequences shape: X={X_seqs.shape}, y={y_seqs.shape}")

    return X_seqs, y_seqs, meta_seqs


def chronological_split_and_scale(df, tabular_feature_cols, gru_feature_cols, output_dir="data/processed"):
    """
    Chronological splitting (bukan random split):
    - Train: 2022-09 sampai 2023-12
    - Validation: 2024
    - Test: 2025

    StandardScaler di-fit hanya pada data Train supaya tidak ada data leakage.
    """
    print("\n--- 4. Chronological Splitting & Scaling ---")
    os.makedirs(output_dir, exist_ok=True)

    train_df = df[df["year"] <= 2023].copy().reset_index(drop=True)
    val_df = df[df["year"] == 2024].copy().reset_index(drop=True)
    test_df = df[df["year"] == 2025].copy().reset_index(drop=True)

    print(f"Train split (2022-09..2023): {len(train_df):,} samples ({len(train_df)/len(df)*100:.2f}%)")
    print(f"Val split (2024):            {len(val_df):,} samples ({len(val_df)/len(df)*100:.2f}%)")
    print(f"Test split (2025):           {len(test_df):,} samples ({len(test_df)/len(df)*100:.2f}%)")

    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

    # Scaler tabular dan scaler GRU, keduanya di-fit hanya pada data train
    tabular_scaler = StandardScaler().fit(train_df[tabular_feature_cols])
    gru_scaler = StandardScaler().fit(train_df[gru_feature_cols].astype(float))
    joblib.dump(tabular_scaler, os.path.join(output_dir, "tabular_scaler.joblib"))
    joblib.dump(gru_scaler, os.path.join(output_dir, "gru_scaler.joblib"))

    metadata = {
        "project": "Wildfire PM2.5 Prediction (Real Data)",
        "data_sources": [
            "NASA FIRMS MODIS (2022-09 to 2025-12, California)",
            "Open-Meteo CAMS Air Quality & ERA5 Historical Weather (2022-09 to 2025-12, 10 CA grid points)",
        ],
        "target_variable": "pm25",
        "target_unit": "ug/m3",
        "temporal_resolution": "3-hour",
        "spatial_resolution": "10 representative California grid points",
        "region": "California",
        "time_coverage": {
            "full_range": f"{df['timestamp'].min()} to {df['timestamp'].max()}",
            "train_years": "2022-09-01 to 2023-12-31",
            "val_year": "2024",
            "test_year": "2025",
        },
        "sample_counts": {
            "total_tabular": len(df),
            "train_tabular": len(train_df),
            "val_tabular": len(val_df),
            "test_tabular": len(test_df),
        },
        "num_features": len(tabular_feature_cols),
        "tabular_feature_names": tabular_feature_cols,
        "gru_feature_names": gru_feature_cols,
        "gru_window_size": 8,
        "planned_models": {
            "baseline": "Decision Tree Regressor",
            "advanced": "XGBoost Regressor",
            "deep_learning": "GRU",
        },
        "target_leakage_prevention": "PM2.5 lag features were strictly excluded; models receive fire activity & weather inputs only.",
        "scaling_protocol": "StandardScaler fit strictly on Train set (2022-09 to 2023-12); GRU sequences are built in the deep learning notebooks.",
    }
    with open(os.path.join(output_dir, "feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to: {os.path.join(output_dir, 'feature_names.json')}")
    return metadata


def run_pipeline(raw_dir="data/raw", output_dir="data/processed"):
    """Runs complete end-to-end data preparation."""
    df_firms, df_cams = load_raw_data(raw_dir)
    df_firms, df_cams = clean_raw_data(df_firms, df_cams)
    df_merged = spatiotemporal_integration(df_firms, df_cams)
    df_features = feature_engineering(df_merged)

    # Define feature subsets
    lag_cols = [c for c in df_features.columns if "_lag" in c or "_rolling" in c]
    base_tabular_cols = [
        "latitude", "longitude",
        "hotspot_count", "avg_frp", "max_frp",
        "temperature_2m", "relative_humidity_2m", "wind_u", "wind_v", "wind_speed", "wind_direction", "thermal_index",
        "hour_sin", "hour_cos", "month_sin", "month_cos"
    ]
    tabular_feature_cols = base_tabular_cols + lag_cols

    gru_feature_cols = [
        "hotspot_count", "avg_frp", "max_frp",
        "temperature_2m", "relative_humidity_2m", "wind_u", "wind_v", "wind_speed",
        "hour_sin", "hour_cos", "month_sin", "month_cos",
        "latitude", "longitude"
    ]

    print(f"\nTabular feature count: {len(tabular_feature_cols)}")
    print(f"GRU sequential feature count: {len(gru_feature_cols)}")

    metadata = chronological_split_and_scale(df_features, tabular_feature_cols, gru_feature_cols, output_dir)
    print("\n--- Preprocessing Pipeline Completed Successfully! ---")
    return metadata


if __name__ == "__main__":
    run_pipeline()
