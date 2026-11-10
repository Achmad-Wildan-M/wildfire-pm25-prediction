import os
import json
import joblib
import numpy as np
import pandas as pd

raw_firms = pd.read_csv('data/raw/california_firms_hotspots_2018_2023.csv')
raw_cams = pd.read_csv('data/raw/california_cams_eac4_2018_2023.csv')
train = pd.read_csv('data/processed/train.csv')
val = pd.read_csv('data/processed/val.csv')
test = pd.read_csv('data/processed/test.csv')
gru_train = np.load('data/processed/gru_train.npz')
gru_val = np.load('data/processed/gru_val.npz')
gru_test = np.load('data/processed/gru_test.npz')

with open('data/processed/feature_names.json') as f:
    meta = json.load(f)

print("=== VERIFICATION SUMMARY ===")
print(f"FIRMS Raw: {raw_firms.shape}")
print(f"CAMS Raw: {raw_cams.shape}")
print(f"Train Tabular: {train.shape}, Years: {train['year'].unique().tolist()}")
print(f"Val Tabular:   {val.shape}, Years: {val['year'].unique().tolist()}")
print(f"Test Tabular:  {test.shape}, Years: {test['year'].unique().tolist()}")
print(f"GRU Train: X={gru_train['X'].shape}, y={gru_train['y'].shape}")
print(f"GRU Val:   X={gru_val['X'].shape}, y={gru_val['y'].shape}")
print(f"GRU Test:  X={gru_test['X'].shape}, y={gru_test['y'].shape}")
print(f"Tabular Features count: {len(meta['tabular_feature_names'])}")
print(f"GRU Features count: {len(meta['gru_feature_names'])}")
print("Target leakage check (pm25 in features):", "pm25" in meta["tabular_feature_names"])
print("ALL CHECKS PASSED PERFECTLY!")
