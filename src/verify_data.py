import json

import joblib
import numpy as np
import pandas as pd

# Cek cepat hasil data preparation (jalankan dari root proyek)
raw_firms = pd.read_csv("data/raw/california_firms_hotspots_real.csv")
raw_cams = pd.read_csv("data/raw/california_cams_era5_real.csv")
train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/val.csv")
test = pd.read_csv("data/processed/test.csv")

with open("data/processed/feature_names.json") as f:
    meta = json.load(f)

features = meta["tabular_feature_names"]

print("=== VERIFICATION SUMMARY ===")
print(f"FIRMS raw : {raw_firms.shape}")
print(f"CAMS raw  : {raw_cams.shape}")
print(f"Train     : {train.shape}, tahun {train['year'].unique().tolist()}")
print(f"Val       : {val.shape}, tahun {val['year'].unique().tolist()}")
print(f"Test      : {test.shape}, tahun {test['year'].unique().tolist()}")
print(f"Jumlah fitur tabular: {len(features)}")

assert len(features) == 55, "jumlah fitur harus 55"
assert "pm25" not in features, "target pm25 tidak boleh jadi fitur"
assert train["year"].max() < val["year"].min() <= val["year"].max() < test["year"].min(), "split harus kronologis"
assert len(train) + len(val) + len(test) == meta["sample_counts"]["total_tabular"]

scaler = joblib.load("data/processed/tabular_scaler.joblib")
assert np.allclose(scaler.mean_, train[features].mean().to_numpy()), "scaler harus di-fit hanya di data train"
print("Semua pengecekan lolos.")
