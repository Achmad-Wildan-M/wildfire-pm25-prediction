"""Ekspor bobot GRU final (PyTorch) ke format numpy (.npz).

Tujuannya supaya aplikasi demo (Streamlit) bisa menjalankan GRU tanpa harus
memasang PyTorch. Jalankan dari root proyek:

    python src/export_gru_numpy.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ck = torch.load(ROOT / "models" / "gru_deep_learning_final.pt", map_location="cpu", weights_only=False)
sd = {k: v.numpy().astype(np.float32) for k, v in ck["model_state_dict"].items()}
scaler = joblib.load(ROOT / "data" / "processed" / "gru_scaler.joblib")

np.savez(
    ROOT / "models" / "gru_final_weights.npz",
    w_ih=sd["gru.weight_ih_l0"], w_hh=sd["gru.weight_hh_l0"],
    b_ih=sd["gru.bias_ih_l0"], b_hh=sd["gru.bias_hh_l0"],
    fc1_w=sd["fc1.weight"], fc1_b=sd["fc1.bias"],
    fc2_w=sd["fc2.weight"], fc2_b=sd["fc2.bias"],
    scaler_mean=scaler.mean_.astype(np.float64), scaler_scale=scaler.scale_.astype(np.float64),
    features=np.array(ck["features"]), window=np.array(ck["config"]["window"]),
)
print("tersimpan: models/gru_final_weights.npz", {k: v.shape for k, v in sd.items()})
