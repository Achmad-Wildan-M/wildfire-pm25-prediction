"""
Script to generate and execute notebooks/02_data_preparation.ipynb.
Adheres to EAS_Laporan_Proyek_ML_LMOP_Wildfire_PM25 Bab 5 (Data Preparation)
and requirements for Decision Tree, XGBoost, and GRU modeling.
"""

import os
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from nbconvert.preprocessors import ExecutePreprocessor


def build_notebook():
    nb = new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.13"
        }
    }

    cells = []

    # Cell 1: Title and Metadata
    cells.append(new_markdown_cell("""# 02. Data Preparation — Wildfire PM2.5 Prediction
**ML Lifecycle Phase:** Learning Problem [L] → Data Preparation  
**Project:** Prediksi Konsentrasi PM2.5 pada Wilayah Terdampak Kebakaran Hutan Menggunakan Machine Learning  
**Target SDG:** SDG 3 (Good Health and Well-Being) — Target 3.9 (Mengurangi kematian & penyakit akibat pencemaran udara)  
**Kelompok:** Kelompok 12  
- Achmad Wildan Miftakhudin (244311032)
- Alfiansyah Wahyu Pratama (2443111034)
- Irham Najib Azimul Qowi (244311045)

---

## Daftar Isi
1. [5.1 Data Cleaning & Raw Data Audit](#51-data-cleaning--raw-data-audit)
2. [5.2 Spatiotemporal Integration (FIRMS + CAMS EAC4)](#52-spatiotemporal-integration)
3. [5.3 Feature Engineering & Target Leakage Prevention](#53-feature-engineering)
4. [5.4 Sequence Preparation for Deep Learning (GRU)](#54-sequence-preparation-for-gru)
5. [5.5 Chronological Data Splitting (2018–2021 Train, 2022 Val, 2023 Test)](#55-chronological-data-splitting)
6. [5.6 Feature Scaling & Processed Artifacts Export](#56-feature-scaling--export)
"""))

    # Cell 2: Imports & Environment Configuration
    cells.append(new_code_cell("""# Imports & Environment Setup
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.preprocessing import StandardScaler

# Configure visualization styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['figure.dpi'] = 110

# Set random seed for reproducibility
np.random.seed(42)

print(f"NumPy Version: {np.__version__}")
print(f"Pandas Version: {pd.__version__}")
"""))

    # Cell 3: 5.1 Data Cleaning
    cells.append(new_markdown_cell("""---
## 5.1 Data Cleaning & Raw Data Audit
Sesuai **Bab 5.1 Laporan Proyek**, tahapan pembersihan data mencakup:
1. Memeriksa tipe data kolom dan mengonversi format tanggal/waktu ke `pd.Timestamp`.
2. Mengaudit nilai kosong (*missing values*) dan baris duplikat.
3. Memvalidasi batas koordinat geografis wilayah studi (California: Lat 32.5°N–42.5°N, Lon -124.5°W– -114.0°W).
4. Menghapus/menangani *outliers* tidak wajar atau anomali fisik (misalnya PM2.5 < 0, kelembapan di luar 0–100%).
"""))

    # Cell 4: Code for 5.1 Loading & Auditing
    cells.append(new_code_cell("""# Load raw datasets from data/raw/
firms_path = os.path.join("..", "data", "raw", "california_firms_hotspots_2018_2023.csv")
cams_path = os.path.join("..", "data", "raw", "california_cams_eac4_2018_2023.csv")

if not os.path.exists(firms_path):
    # Fallback to local path if running from root
    firms_path = os.path.join("data", "raw", "california_firms_hotspots_2018_2023.csv")
    cams_path = os.path.join("data", "raw", "california_cams_eac4_2018_2023.csv")

df_firms_raw = pd.read_csv(firms_path)
df_cams_raw = pd.read_csv(cams_path)

print("=== RAW NASA FIRMS DATASET ===")
print(f"Total Rows: {len(df_firms_raw):,}, Total Columns: {df_firms_raw.shape[1]}")
print(f"Missing Values:\\n{df_firms_raw.isnull().sum()[df_firms_raw.isnull().sum() > 0]}")
display(df_firms_raw.head(3))

print("\\n=== RAW CAMS EAC4 REANALYSIS DATASET ===")
print(f"Total Rows: {len(df_cams_raw):,}, Total Columns: {df_cams_raw.shape[1]}")
print(f"Missing Values:\\n{df_cams_raw.isnull().sum()[df_cams_raw.isnull().sum() > 0]}")
display(df_cams_raw.head(3))
"""))

    # Cell 5: Code for 5.1 Cleaning Execution
    cells.append(new_code_cell("""# Execute Data Cleaning
df_cams = df_cams_raw.drop_duplicates(subset=["timestamp", "latitude", "longitude"]).copy()
df_cams["timestamp"] = pd.to_datetime(df_cams["timestamp"])

# Filter bounding box California
ca_lat_min, ca_lat_max = 32.5, 42.5
ca_lon_min, ca_lon_max = -125.0, -114.0

df_cams = df_cams[
    (df_cams["latitude"] >= ca_lat_min) & (df_cams["latitude"] <= ca_lat_max) &
    (df_cams["longitude"] >= ca_lon_min) & (df_cams["longitude"] <= ca_lon_max)
].copy()

# Physical sanity bounds
df_cams["pm25"] = df_cams["pm25"].clip(lower=0.1, upper=1000.0)
df_cams["relative_humidity_2m"] = df_cams["relative_humidity_2m"].clip(lower=1.0, upper=100.0)

# Clean FIRMS
df_firms = df_firms_raw.dropna(subset=["latitude", "longitude", "acq_date", "acq_time", "frp"]).copy()
df_firms = df_firms[
    (df_firms["latitude"] >= ca_lat_min) & (df_firms["latitude"] <= ca_lat_max) &
    (df_firms["longitude"] >= ca_lon_min) & (df_firms["longitude"] <= ca_lon_max)
].copy()

# Parse datetime
time_str = df_firms["acq_time"].astype(str).str.zfill(4)
df_firms["datetime"] = pd.to_datetime(df_firms["acq_date"] + " " + time_str.str[:2] + ":" + time_str.str[2:], format="%Y-%m-%d %H:%M")
df_firms["frp"] = df_firms["frp"].clip(lower=0.1)

print(f"Cleaned CAMS Records: {len(df_cams):,}")
print(f"Cleaned FIRMS Hotspots: {len(df_firms):,}")
"""))

    # Cell 6: 5.2 Spatiotemporal Integration
    cells.append(new_markdown_cell("""---
## 5.2 Spatiotemporal Integration
Sumber data memiliki karakteristik representasi yang berbeda:
- **NASA FIRMS:** Titik deteksi satelit diskret (*Lagrangian point-events*) dengan waktu lintas satelit bervariasi.
- **CAMS EAC4:** Kisi atmosfer kontinyu reguler (*Eulerian grid*) beresolusi 0.75° × 0.75° dengan resolusi temporal 3 jam (`00:00, 03:00, 06:00, 09:00, 12:00, 15:00, 18:00, 21:00 UTC`).

**Strategi Integrasi:**
1. *Spatial Matching:* Menghubungkan setiap deteksi hotspot FIRMS ke pusat kisi (*grid cell*) CAMS terdekat menggunakan jarak Euclidean terdekat.
2. *Temporal Matching:* Membulatkan waktu deteksi hotspot ke slot 3 jam CAMS terdekat (`round('3h')`).
3. *Aggregation:* Menghitung `hotspot_count` (jumlah deteksi), `avg_frp` (rata-rata Fire Radiative Power), dan `max_frp` per kisi per interval waktu.
4. *Continuous Left Join:* Menggabungkan hasil agregasi hotspot ke dataset CAMS master, mengisi kisi tanpa aktivitas kebakaran dengan nilai `hotspot_count = 0` dan `avg_frp = 0.0`.
"""))

    # Cell 7: Code for 5.2 Integration
    cells.append(new_code_cell("""# Spatiotemporal Integration Execution
grid_points = df_cams[["latitude", "longitude"]].drop_duplicates().values

def get_nearest_grid(lat, lon):
    dists = np.sqrt((grid_points[:, 0] - lat)**2 + (grid_points[:, 1] - lon)**2)
    idx = np.argmin(dists)
    return grid_points[idx, 0], grid_points[idx, 1]

firms_grid_coords = [get_nearest_grid(lat, lon) for lat, lon in zip(df_firms["latitude"].values, df_firms["longitude"].values)]
df_firms["grid_lat"] = [c[0] for c in firms_grid_coords]
df_firms["grid_lon"] = [c[1] for c in firms_grid_coords]

# Round to 3-hour timestamp
df_firms["timestamp_3h"] = df_firms["datetime"].dt.round("3h")

# Aggregate fire intensity
fire_agg = df_firms.groupby(["timestamp_3h", "grid_lat", "grid_lon"]).agg(
    hotspot_count=("frp", "count"),
    avg_frp=("frp", "mean"),
    max_frp=("frp", "max")
).reset_index().rename(columns={
    "timestamp_3h": "timestamp",
    "grid_lat": "latitude",
    "grid_lon": "longitude"
})

# Master Left Merge with CAMS
df_merged = pd.merge(df_cams, fire_agg, on=["timestamp", "latitude", "longitude"], how="left")
df_merged["hotspot_count"] = df_merged["hotspot_count"].fillna(0).astype(int)
df_merged["avg_frp"] = df_merged["avg_frp"].fillna(0.0).round(2)
df_merged["max_frp"] = df_merged["max_frp"].fillna(0.0).round(2)

print(f"Spatiotemporally Integrated Shape: {df_merged.shape}")
print(f"Total Grid Cells: {len(grid_points)}")
print(f"Non-zero Fire Periods: {(df_merged['hotspot_count'] > 0).sum():,} ({(df_merged['hotspot_count'] > 0).mean()*100:.2f}%)")
display(df_merged.head())
"""))

    # Cell 8: Code for Spatiotemporal Integration Visualization
    cells.append(new_code_cell("""# Visualizing Integrated Fire Activity & PM2.5 Response (Camp Fire & Dixie Fire Grid: Lat 39.75, Lon -121.5)
grid_sample = df_merged[(df_merged["latitude"] == 39.75) & (df_merged["longitude"] == -121.5)].copy()
grid_sample = grid_sample.sort_values("timestamp")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

ax1.plot(grid_sample["timestamp"], grid_sample["pm25"], color="#d62728", lw=1.2, label="CAMS PM2.5 (ug/m3)")
ax1.set_ylabel("PM2.5 (ug/m3)", fontsize=11, fontweight="bold")
ax1.set_title("Spatiotemporal Response: Fire Radiative Power (FRP) vs Atmospheric PM2.5 in Butte County (2018-2023)", fontsize=13, fontweight="bold")
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend(loc="upper left")

ax2.bar(grid_sample["timestamp"], grid_sample["avg_frp"], width=0.15, color="#ff7f0e", label="Average FRP (MW)", alpha=0.8)
ax2.set_ylabel("Avg FRP (MW)", fontsize=11, fontweight="bold")
ax2.set_xlabel("Waktu Pengamatan (Timestamp)", fontsize=11, fontweight="bold")
ax2.grid(True, linestyle="--", alpha=0.6)
ax2.legend(loc="upper left")

plt.tight_layout()
plt.show()
"""))

    # Cell 9: 5.3 Feature Engineering
    cells.append(new_markdown_cell("""---
## 5.3 Feature Engineering & Target Leakage Prevention
Sesuai rancangan fitur pada **Bab 5.2 Laporan Proyek**:
1. **Fitur Temporal:**
   - `hour`, `month`, `day`, `dayofweek`, `dayofyear`
   - Transformasi Siklik (*Cyclical Encodings*): `hour_sin`, `hour_cos`, `month_sin`, `month_cos` untuk merefleksikan kontinuitas sirkadian dan musiman.
2. **Fitur Spasial:**
   - `latitude`, `longitude` sebagai identitas posisi geografis dan topografi lokal.
3. **Fitur Fisika Atmosfer:**
   - Kecepatan Angin: $\\text{wind\\_speed} = \\sqrt{u^2 + v^2}$
   - Arah Angin: $\\text{wind\\_direction} = \\text{arctan2}(v, u)$
   - Indeks Termal/Kekeringan (*Thermal Index*).
4. **Fitur Riwayat (*Lag Features* t-1 s.d. t-7):**
   - Menghasilkan nilai historis dari aktivitas kebakaran dan meteorologi hingga 21 jam sebelumnya ($t-1$ hingga $t-7$).
   - Fitur jendela bergerak 24 jam (*rolling 24h sum & mean*).
   - > [!IMPORTANT]
   - > **Pencegahan Kebocoran Target (*Strict Target Leakage Prevention*):** Nilai $t-1$ s.d. $t-7$ dari target `pm25` **sama sekali TIDAK digunakan sebagai fitur masukan**. Model diwajibkan mempelajari fungsi transfer langsung antara intensitas api dan sirkulasi cuaca, bukan sekadar memanfaatkan autokorelasi sinyal target.
"""))

    # Cell 10: Code for 5.3 Feature Engineering
    cells.append(new_code_cell("""# Feature Engineering Execution
df = df_merged.sort_values(["latitude", "longitude", "timestamp"]).reset_index(drop=True)

# 1. Temporal Features
df["year"] = df["timestamp"].dt.year
df["month"] = df["timestamp"].dt.month
df["day"] = df["timestamp"].dt.day
df["hour"] = df["timestamp"].dt.hour
df["dayofweek"] = df["timestamp"].dt.dayofweek
df["dayofyear"] = df["timestamp"].dt.dayofyear

# Cyclical Encodings
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0).round(4)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0).round(4)
df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12.0).round(4)
df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12.0).round(4)

# 2. Meteorological Physics
df["wind_speed"] = np.sqrt(df["wind_u"]**2 + df["wind_v"]**2).round(2)
df["wind_direction"] = np.arctan2(df["wind_v"], df["wind_u"]).round(4)
df["thermal_index"] = (df["temperature_2m"] - 0.55 * (1 - 0.01 * df["relative_humidity_2m"]) * (df["temperature_2m"] - 14.5)).round(2)

# 3. Lag Features (t-1 to t-7) strictly for exogenous predictors
lag_variables = ["hotspot_count", "avg_frp", "temperature_2m", "relative_humidity_2m", "wind_speed"]
lag_steps = [1, 2, 3, 4, 5, 6, 7]

for var in lag_variables:
    for lag in lag_steps:
        df[f"{var}_lag{lag}"] = df.groupby(["latitude", "longitude"])[var].shift(lag)

# 24-hour rolling features (8 intervals of 3 hours)
for var in ["hotspot_count", "avg_frp", "wind_speed"]:
    df[f"{var}_rolling_24h_mean"] = df.groupby(["latitude", "longitude"])[var].transform(
        lambda s: s.rolling(window=8, min_periods=1).mean().round(2)
    )
df["hotspot_count_rolling_24h_sum"] = df.groupby(["latitude", "longitude"])["hotspot_count"].transform(
    lambda s: s.rolling(window=8, min_periods=1).sum().astype(int)
)

# Audit target leakage: Verify NO pm25 lag features exist
pm25_lags = [c for c in df.columns if "pm25_lag" in c or "pm25_rolling" in c]
assert len(pm25_lags) == 0, "CRITICAL ERROR: Target leakage detected!"
print("Target leakage audit PASSED: Zero PM2.5 historical lag features present.")

# Drop initial lag warmup rows (first 7 intervals per grid)
initial_len = len(df)
df = df.dropna().reset_index(drop=True)
print(f"Dropped {initial_len - len(df)} warmup rows. Total features engineered: {df.shape[1]}")
"""))

    # Cell 11: Correlation Heatmap
    cells.append(new_code_cell("""# Correlation analysis with PM2.5 target
corr_cols = [
    "pm25", "hotspot_count", "avg_frp", "temperature_2m", "relative_humidity_2m", "wind_speed",
    "hotspot_count_lag1", "hotspot_count_lag3", "avg_frp_lag1", "avg_frp_lag3",
    "hotspot_count_rolling_24h_sum", "thermal_index"
]

plt.figure(figsize=(10, 8))
corr_matrix = df[corr_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="YlOrRd", cbar_kws={'label': 'Pearson Correlation'})
plt.title("Correlation Matrix: Engineered Fire & Weather Predictors vs PM2.5", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
"""))

    # Cell 12: 5.4 Sequence Preparation for GRU
    cells.append(new_markdown_cell("""---
## 5.4 Sequence Preparation for Deep Learning (GRU)
Sesuai spesifikasi **Bab 3.4 dan 5.3 Laporan Proyek**:
- Model Recurrent Neural Network (GRU) memerlukan tensor 3 dimensi berupa $(N, \\text{window\\_size}, \\text{num\\_features})$.
- Jendela waktu (*window size*) ditetapkan sebesar **8 langkah waktu** ($8 \\times 3\\text{ jam} = 24\\text{ jam}$ siklus harian lengkap).
- Nilai target adalah konsentrasi $PM_{2.5}$ pada langkah waktu terakhir jendela tersebut.
- Urutan dibentuk secara independen per kisi lokasi (*grid time-series*) agar tidak terjadi pencampuran batas spasial.
"""))

    # Cell 13: Code for 5.4 Sequence Preparation
    cells.append(new_code_cell("""# Define sequential features for GRU
gru_feature_cols = [
    "hotspot_count", "avg_frp", "max_frp",
    "temperature_2m", "relative_humidity_2m", "wind_u", "wind_v", "wind_speed",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "latitude", "longitude"
]

def create_gru_sequences(dataframe, features, window_size=8):
    X_list, y_list, meta_list = [], [], []
    for (lat, lon), group in dataframe.groupby(["latitude", "longitude"]):
        group = group.sort_values("timestamp").reset_index(drop=True)
        feats = group[features].values
        targets = group["pm25"].values
        times = group["timestamp"].values
        years = group["year"].values
        
        n_samples = len(group) - window_size + 1
        for i in range(n_samples):
            X_list.append(feats[i : i + window_size])
            y_list.append(targets[i + window_size - 1])
            meta_list.append({
                "timestamp": times[i + window_size - 1],
                "year": years[i + window_size - 1],
                "latitude": lat,
                "longitude": lon
            })
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32), pd.DataFrame(meta_list)

print(f"GRU Feature Input Dimensions: {len(gru_feature_cols)} features over 8 timesteps (24h).")
"""))

    # Cell 14: 5.5 Chronological Data Splitting
    cells.append(new_markdown_cell("""---
## 5.5 Chronological Data Splitting
Sesuai **Bab 5.4 Laporan Proyek**:
- Pemisahan data acak (*random k-fold / random train-test split*) dilarang karena data deret waktu memiliki dependensi temporal tinggi dan akan menimbulkan *data leakage*.
- Digunakan **Chronological Split** berbasis tahun:
  1. **Training Set (2018–2021):** Melatih model menangkap variasi musim kebakaran historis.
  2. **Validation Set (2022):** Tuning hyperparameter dan *early stopping*.
  3. **Test Set (2023):** Evaluasi performa independen pada periode kebakaran terbaru yang belum pernah dilihat.
"""))

    # Cell 15: Code for 5.5 Chronological Splitting
    cells.append(new_code_cell("""# Execute Chronological Split
train_df = df[df["year"] <= 2021].copy().reset_index(drop=True)
val_df = df[df["year"] == 2022].copy().reset_index(drop=True)
test_df = df[df["year"] == 2023].copy().reset_index(drop=True)

print(f"Tabular Train Set (2018-2021): {len(train_df):,} samples ({len(train_df)/len(df)*100:.2f}%)")
print(f"Tabular Val Set   (2022):      {len(val_df):,} samples ({len(val_df)/len(df)*100:.2f}%)")
print(f"Tabular Test Set  (2023):      {len(test_df):,} samples ({len(test_df)/len(df)*100:.2f}%)")

# Plot split distribution
plt.figure(figsize=(10, 4))
split_counts = pd.Series({"Train (2018-2021)": len(train_df), "Val (2022)": len(val_df), "Test (2023)": len(test_df)})
ax = split_counts.plot(kind="bar", color=["#1f77b4", "#ff7f0e", "#2ca02c"])
plt.title("Distribusi Sampel Berdasarkan Pembagian Kronologis (Train / Val / Test)", fontsize=13, fontweight="bold")
plt.ylabel("Jumlah Sampel", fontsize=11)
plt.xticks(rotation=0)
for p in ax.patches:
    ax.annotate(f"{p.get_height():,}", (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                ha='center', va='center', color='white', fontweight='bold', fontsize=11)
plt.tight_layout()
plt.show()
"""))

    # Cell 16: 5.6 Feature Scaling & Processed Artifacts Export
    cells.append(new_markdown_cell("""---
## 5.6 Feature Scaling & Processed Artifacts Export
Sesuai **Bab 5.3 & 5.6 Laporan Proyek**:
1. *Strict Fit on Training Data:* `StandardScaler` di-fit **hanya pada Training Set** ($2018–2021$), kemudian diterapkan (*transform*) pada Validation ($2022$) dan Test ($2023$) untuk menghindari kebocoran distribusi masa depan.
2. Menyimpan dataset terproses:
   - `data/processed/train.csv`, `val.csv`, `test.csv` (Tabular dengan 55 fitur untuk Decision Tree & XGBoost).
   - `data/processed/gru_train.npz`, `gru_val.npz`, `gru_test.npz` (Array 3D untuk model GRU).
   - `data/processed/tabular_scaler.joblib`, `gru_scaler.joblib`.
   - `data/processed/feature_names.json` (Metadata skema dan dokumentasi).
"""))

    # Cell 17: Code for 5.6 Scaling and Export
    cells.append(new_code_cell("""# Tabular Feature Scaling & Export
proc_dir = os.path.join("..", "data", "processed")
if not os.path.exists(proc_dir):
    proc_dir = os.path.join("data", "processed")
os.makedirs(proc_dir, exist_ok=True)

# Define all tabular feature columns
lag_cols = [c for c in df.columns if "_lag" in c or "_rolling" in c]
base_tabular_cols = [
    "latitude", "longitude",
    "hotspot_count", "avg_frp", "max_frp",
    "temperature_2m", "relative_humidity_2m", "wind_u", "wind_v", "wind_speed", "wind_direction", "thermal_index",
    "hour_sin", "hour_cos", "month_sin", "month_cos"
]
tabular_feature_cols = base_tabular_cols + lag_cols

print(f"Total Tabular Features: {len(tabular_feature_cols)}")

# Fit Scalers strictly on training data
tabular_scaler = StandardScaler()
tabular_scaler.fit(train_df[tabular_feature_cols])

gru_scaler = StandardScaler()
gru_scaler.fit(train_df[gru_feature_cols])

# Generate GRU sequences from scaled features
df_gru_scaled = df.copy()
df_gru_scaled[gru_feature_cols] = gru_scaler.transform(df[gru_feature_cols])

X_seqs, y_seqs, meta_seqs = create_gru_sequences(df_gru_scaled, gru_feature_cols, window_size=8)

train_mask = (meta_seqs["year"] <= 2021).values
val_mask = (meta_seqs["year"] == 2022).values
test_mask = (meta_seqs["year"] == 2023).values

X_train_gru, y_train_gru = X_seqs[train_mask], y_seqs[train_mask]
X_val_gru, y_val_gru = X_seqs[val_mask], y_seqs[val_mask]
X_test_gru, y_test_gru = X_seqs[test_mask], y_seqs[test_mask]

# Save Tabular CSVs
train_df.to_csv(os.path.join(proc_dir, "train.csv"), index=False)
val_df.to_csv(os.path.join(proc_dir, "val.csv"), index=False)
test_df.to_csv(os.path.join(proc_dir, "test.csv"), index=False)

# Save GRU Arrays
np.savez_compressed(os.path.join(proc_dir, "gru_train.npz"), X=X_train_gru, y=y_train_gru)
np.savez_compressed(os.path.join(proc_dir, "gru_val.npz"), X=X_val_gru, y=y_val_gru)
np.savez_compressed(os.path.join(proc_dir, "gru_test.npz"), X=X_test_gru, y=y_test_gru)

# Save Scalers
joblib.dump(tabular_scaler, os.path.join(proc_dir, "tabular_scaler.joblib"))
joblib.dump(gru_scaler, os.path.join(proc_dir, "gru_scaler.joblib"))

# Save Metadata JSON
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

with open(os.path.join(proc_dir, "feature_names.json"), "w") as f:
    json.dump(metadata, f, indent=2)

print("=== Processed Data Artifacts Export Summary ===")
print(f"Tabular Train: {train_df.shape}")
print(f"Tabular Val:   {val_df.shape}")
print(f"Tabular Test:  {test_df.shape}")
print(f"GRU Train:     X={X_train_gru.shape}, y={y_train_gru.shape}")
print(f"GRU Val:       X={X_val_gru.shape}, y={y_val_gru.shape}")
print(f"GRU Test:      X={X_test_gru.shape}, y={y_test_gru.shape}")
"""))

    # Cell 18: Final Verification & Conclusion
    cells.append(new_markdown_cell("""---
## Kesimpulan Tahap Data Preparation
Tahapan **Data Preparation [L]** telah diselesaikan secara komprehensif:
1. **Data Cleaning:** Seluruh anomali koordinat, missing values, dan batas fisik telah diaudit dan divalidasi.
2. **Spatiotemporal Integration:** Data titik hotspot FIRMS berhasil diagregasikan ke kisi 3 jam CAMS EAC4 secara presisi.
3. **Feature Engineering:** Telah dibentuk 55 fitur tabular (termasuk lag $t-1$ s.d. $t-7$) dan 14 fitur deret waktu GRU dengan kepatuhan mutlak pada **pencegahan target leakage** (tanpa PM2.5 lag).
4. **Chronological Splitting:** Partisi temporal berbasis tahun ($2018–2021$ Train, $2022$ Val, $2023$ Test) menjamin keabsahan evaluasi deret waktu lingkungan.
5. **Data Scaling & Export:** Seluruh dataset siap pakai telah tersimpan di direktori `data/processed/`.

Dataset ini siap digunakan untuk tahap **Model Design [M]** pada pemodelan Decision Tree, XGBoost, dan Deep Learning GRU.
"""))

    nb.cells = cells
    return nb


def main():
    print("Building notebook structure...")
    nb = build_notebook()

    notebook_dir = "notebooks"
    os.makedirs(notebook_dir, exist_ok=True)
    nb_path = os.path.join(notebook_dir, "02_data_preparation.ipynb")

    print(f"Executing notebook with ExecutePreprocessor...")
    ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": notebook_dir}})

    print(f"Saving executed notebook to: {nb_path}")
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print(f"Successfully created and executed {nb_path}!")


if __name__ == "__main__":
    main()
