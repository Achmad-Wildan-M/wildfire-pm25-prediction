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
    """Loads raw FIRMS and CAMS datasets."""
    firms_path = os.path.join(raw_dir, "california_firms_hotspots_2018_2023.csv")
    cams_path = os.path.join(raw_dir, "california_cams_eac4_2018_2023.csv")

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
    Integrates point-based FIRMS hotspots into the continuous 3-hour CAMS EAC4 grid:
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
    df["day"] = df["timestamp"].dt.day
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    df["dayofyear"] = df["timestamp"].dt.dayofyear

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
    Chronological splitting:
    - Train: 2018 - 2021
    - Validation: 2022
    - Test: 2023
    
    Fits scaler strictly on Train split to prevent data leakage.
    Saves processed tabular datasets, GRU sequences, scaler, and metadata.
    """
    print("\n--- 5. Chronological Splitting & Scaling ---")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Tabular split
    train_df = df[df["year"] <= 2021].copy().reset_index(drop=True)
    val_df = df[df["year"] == 2022].copy().reset_index(drop=True)
    test_df = df[df["year"] == 2023].copy().reset_index(drop=True)

    print(f"Train split (2018-2021): {len(train_df):,} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Val split (2022):       {len(val_df):,} samples ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Test split (2023):      {len(test_df):,} samples ({len(test_df)/len(df)*100:.1f}%)")

    # Fit Scaler strictly on Train tabular features
    tabular_scaler = StandardScaler()
    tabular_scaler.fit(train_df[tabular_feature_cols])

    # Save tabular datasets
    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "val.csv")
    test_path = os.path.join(output_dir, "test.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Saved tabular datasets to: {train_path}, {val_path}, {test_path}")

    # 2. Scaled Tabular Feature Matrices for models
    X_train_tab = tabular_scaler.transform(train_df[tabular_feature_cols])
    X_val_tab = tabular_scaler.transform(val_df[tabular_feature_cols])
    X_test_tab = tabular_scaler.transform(test_df[tabular_feature_cols])
    y_train = train_df["pm25"].values
    y_val = val_df["pm25"].values
    y_test = test_df["pm25"].values

    # 3. GRU Sequences preparation
    # Scale GRU sequential features using a scaler fit strictly on train sequences
    gru_scaler = StandardScaler()
    gru_scaler.fit(train_df[gru_feature_cols])

    df_gru_scaled = df.copy()
    df_gru_scaled[gru_feature_cols] = gru_scaler.transform(df[gru_feature_cols])

    X_seqs, y_seqs, meta_seqs = prepare_gru_sequences(df_gru_scaled, gru_feature_cols, "pm25", window_size=8)

    meta_df = pd.DataFrame(meta_seqs)
    train_mask = (meta_df["year"] <= 2021).values
    val_mask = (meta_df["year"] == 2022).values
    test_mask = (meta_df["year"] == 2023).values

    X_train_gru, y_train_gru = X_seqs[train_mask], y_seqs[train_mask]
    X_val_gru, y_val_gru = X_seqs[val_mask], y_seqs[val_mask]
    X_test_gru, y_test_gru = X_seqs[test_mask], y_seqs[test_mask]

    print(f"GRU Train shape: X={X_train_gru.shape}, y={y_train_gru.shape}")
    print(f"GRU Val shape:   X={X_val_gru.shape}, y={y_val_gru.shape}")
    print(f"GRU Test shape:  X={X_test_gru.shape}, y={y_test_gru.shape}")

    # Save GRU npz datasets
    np.savez_compressed(os.path.join(output_dir, "gru_train.npz"), X=X_train_gru, y=y_train_gru)
    np.savez_compressed(os.path.join(output_dir, "gru_val.npz"), X=X_val_gru, y=y_val_gru)
    np.savez_compressed(os.path.join(output_dir, "gru_test.npz"), X=X_test_gru, y=y_test_gru)

    # Save Scalers
    joblib.dump(tabular_scaler, os.path.join(output_dir, "tabular_scaler.joblib"))
    joblib.dump(gru_scaler, os.path.join(output_dir, "gru_scaler.joblib"))

    # Save feature names & metadata JSON
    metadata = {
        "project": "Wildfire PM2.5 Prediction",
        "target_variable": "pm25",
        "target_unit": "ug/m3",
        "temporal_resolution": "3-hour",
        "spatial_resolution": "0.75 degree CAMS EAC4 grid",
        "region": "California",
        "time_coverage": {
            "full_range": f"{df['timestamp'].min()} to {df['timestamp'].max()}",
            "train_years": "2018-2021",
            "val_year": "2022",
            "test_year": "2023"
        },
        "sample_counts": {
            "total_tabular": len(df),
            "train_tabular": len(train_df),
            "val_tabular": len(val_df),
            "test_tabular": len(test_df),
            "train_gru": int(len(X_train_gru)),
            "val_gru": int(len(X_val_gru)),
            "test_gru": int(len(X_test_gru))
        },
        "tabular_feature_names": tabular_feature_cols,
        "gru_feature_names": gru_feature_cols,
        "gru_window_size": 8,
        "target_leakage_prevention": "PM2.5 lag features were strictly excluded; models receive fire activity & weather inputs only.",
        "scaling_protocol": "Fit strictly on Train set (2018-2021), applied to Val and Test"
    }

    metadata_path = os.path.join(output_dir, "feature_names.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to: {metadata_path}")
    return metadata


def run_pipeline():
    """Runs complete end-to-end data preparation."""
    df_firms, df_cams = load_raw_data()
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

    metadata = chronological_split_and_scale(df_features, tabular_feature_cols, gru_feature_cols)
    print("\n--- Preprocessing Pipeline Completed Successfully! ---")
    return metadata


if __name__ == "__main__":
    run_pipeline()
