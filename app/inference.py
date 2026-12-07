"""Fungsi inferensi untuk demo: membangun fitur dari 8 langkah riwayat lalu memprediksi PM2.5.

Satu input (window 8 langkah x 3 jam = 24 jam terakhir di satu titik grid) dipakai
oleh ketiga model:
- GRU (model terbaik) membaca langsung 8 langkah x 14 fitur,
- Decision Tree dan XGBoost memakai 55 fitur tabular (lag dan rolling dihitung dari window yang sama).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 8
STEP_HOURS = 3
EDITABLE = ["hotspot_count", "avg_frp", "max_frp", "temperature_2m", "relative_humidity_2m", "wind_u", "wind_v"]
GRU_FEATURES = [
    "hotspot_count", "avg_frp", "max_frp", "temperature_2m", "relative_humidity_2m",
    "wind_u", "wind_v", "wind_speed", "hour_sin", "hour_cos", "month_sin", "month_cos",
    "latitude", "longitude",
]
AQI_BINS = [(12.0, "Baik", "#2e9e4f"), (35.4, "Sedang", "#d9b300"),
            (55.4, "Tidak sehat bagi kelompok sensitif", "#f28c28"),
            (150.4, "Tidak sehat", "#d64545"), (float("inf"), "Sangat tidak sehat", "#7a2d8c")]


def aqi_category(pm25):
    for limit, name, color in AQI_BINS:
        if pm25 <= limit:
            return name, color
    return AQI_BINS[-1][1], AQI_BINS[-1][2]


def load_meta():
    return json.load(open(ROOT / "data" / "processed" / "feature_names.json", encoding="utf-8"))


# ---------------------------------------------------------------- fitur
def time_features(ts):
    hour, month = ts.hour, ts.month
    return {
        "hour_sin": round(float(np.sin(2 * np.pi * hour / 24.0)), 4),
        "hour_cos": round(float(np.cos(2 * np.pi * hour / 24.0)), 4),
        "month_sin": round(float(np.sin(2 * np.pi * (month - 1) / 12.0)), 4),
        "month_cos": round(float(np.cos(2 * np.pi * (month - 1) / 12.0)), 4),
    }


def complete_window(hist, lat, lon, ts_last):
    """hist: DataFrame 8 baris (urut waktu) berisi kolom EDITABLE. Mengembalikan window lengkap + fitur turunan."""
    w = hist[EDITABLE].astype(float).reset_index(drop=True).copy()
    w["wind_speed"] = np.sqrt(w["wind_u"] ** 2 + w["wind_v"] ** 2).round(2)
    w["wind_direction"] = np.arctan2(w["wind_v"], w["wind_u"]).round(4)
    w["thermal_index"] = (w["temperature_2m"] - 0.55 * (1 - 0.01 * w["relative_humidity_2m"]) * (w["temperature_2m"] - 14.5)).round(2)
    stamps = [ts_last - pd.Timedelta(hours=STEP_HOURS * (WINDOW - 1 - i)) for i in range(WINDOW)]
    tf = pd.DataFrame([time_features(t) for t in stamps])
    w = pd.concat([w, tf], axis=1)
    w["latitude"], w["longitude"] = lat, lon
    return w


def tabular_features(w, feature_names):
    """55 fitur tabular (sama dengan notebook 01) dari window lengkap."""
    t = WINDOW - 1
    row = {c: float(w.loc[t, c]) for c in [
        "latitude", "longitude", "hotspot_count", "avg_frp", "max_frp", "temperature_2m", "relative_humidity_2m",
        "wind_u", "wind_v", "wind_speed", "wind_direction", "thermal_index", "hour_sin", "hour_cos", "month_sin", "month_cos"]}
    for var in ["hotspot_count", "avg_frp", "temperature_2m", "relative_humidity_2m", "wind_speed"]:
        for lag in range(1, 8):
            row[f"{var}_lag{lag}"] = float(w.loc[t - lag, var])
    for var in ["hotspot_count", "avg_frp", "wind_speed"]:
        row[f"{var}_rolling_24h_mean"] = round(float(w[var].mean()), 2)
    row["hotspot_count_rolling_24h_sum"] = float(int(w["hotspot_count"].sum()))
    return pd.DataFrame([row])[feature_names]


# ---------------------------------------------------------------- GRU (numpy)
class NumpyGRU:
    """Implementasi forward GRU final memakai numpy (setara dengan nn.GRU PyTorch)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.w_ih, self.w_hh, self.b_ih, self.b_hh = z["w_ih"], z["w_hh"], z["b_ih"], z["b_hh"]
        self.fc1_w, self.fc1_b, self.fc2_w, self.fc2_b = z["fc1_w"], z["fc1_b"], z["fc2_w"], z["fc2_b"]
        self.mean, self.scale = z["scaler_mean"], z["scaler_scale"]
        self.features = [str(x) for x in z["features"]]
        self.h = self.w_hh.shape[1]

    @staticmethod
    def _sig(x):
        return 1.0 / (1.0 + np.exp(-x))

    def predict(self, windows):
        """windows: array (n, 8, 14) belum di-scaling, urutan fitur = GRU_FEATURES."""
        x = (np.asarray(windows, dtype=np.float64) - self.mean) / self.scale
        n, steps, _ = x.shape
        h = np.zeros((n, self.h))
        H = self.h
        for s in range(steps):
            gi = x[:, s] @ self.w_ih.T + self.b_ih
            gh = h @ self.w_hh.T + self.b_hh
            r = self._sig(gi[:, :H] + gh[:, :H])
            z = self._sig(gi[:, H:2 * H] + gh[:, H:2 * H])
            c = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
            h = (1 - z) * c + z * h
        out = np.maximum(h @ self.fc1_w.T + self.fc1_b, 0.0)
        return (out @ self.fc2_w.T + self.fc2_b).ravel()


# ---------------------------------------------------------------- model loader
def load_models():
    """Memuat tiga model. Decision Tree dilatih ulang dari data train bila file joblib tidak cocok dengan versi sklearn."""
    from xgboost import XGBRegressor

    meta = load_meta()
    F = meta["tabular_feature_names"]
    gru = NumpyGRU(ROOT / "models" / "gru_final_weights.npz")
    xgb = XGBRegressor()
    xgb.load_model(str(ROOT / "models" / "advanced_xgboost_tuned.json"))
    try:
        dt = joblib.load(ROOT / "models" / "baseline_decision_tree_tuned.joblib")
        dt.predict(pd.DataFrame(np.zeros((1, len(F))), columns=F))
    except Exception:
        from sklearn.tree import DecisionTreeRegressor
        bp = json.load(open(ROOT / "results" / "metrics" / "baseline_tuning_metrics.json", encoding="utf-8"))["best_params"]
        tr = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
        dt = DecisionTreeRegressor(random_state=42, **bp).fit(tr[F], tr["pm25"])
    return {"GRU": gru, "XGBoost": xgb, "Decision Tree": dt, "features": F}


def predict_all(models, w, feature_names):
    gru_in = w[GRU_FEATURES].to_numpy(dtype=np.float64)[None, :, :]
    X = tabular_features(w, feature_names)
    return {
        "GRU": float(models["GRU"].predict(gru_in)[0]),
        "XGBoost": float(models["XGBoost"].predict(X)[0]),
        "Decision Tree": float(models["Decision Tree"].predict(X)[0]),
    }
