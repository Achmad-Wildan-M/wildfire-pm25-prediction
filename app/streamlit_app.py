import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import inference as inf  # noqa: E402

ROOT = inf.ROOT
st.set_page_config(page_title="Prediksi PM2.5 Kebakaran Hutan", page_icon="🔥", layout="wide")

AREA = {
    (34.0, -118.25): "sekitar Los Angeles", (34.75, -120.0): "sekitar Santa Barbara / Central Coast",
    (36.25, -120.0): "sekitar Central Valley (Fresno barat)", (37.0, -119.25): "sekitar kaki Sierra Nevada (Fresno)",
    (37.75, -122.25): "sekitar San Francisco Bay Area", (38.5, -121.5): "sekitar Sacramento",
    (39.0, -120.0): "sekitar Lake Tahoe", (39.25, -123.0): "sekitar Mendocino", (39.75, -121.5): "sekitar Chico / Butte",
    (40.5, -122.25): "sekitar Redding",
}
SCENARIOS = [
    "Tanpa perubahan (data asli)",
    "Aktivitas api naik (hotspot ×3, FRP ×2)",
    "Tidak ada aktivitas api",
    "Angin tenang (kecepatan angin ×0,3)",
    "Cuaca panas dan kering (suhu +5 °C, kelembapan −20)",
]


# ------------------------------------------------------------------ data & model
@st.cache_resource(show_spinner="Memuat model...")
def get_models():
    return inf.load_models()


@st.cache_data(show_spinner="Memuat data contoh...")
def get_pool():
    cols = ["timestamp", "latitude", "longitude", "pm25"] + inf.EDITABLE
    df = pd.read_csv(ROOT / "data" / "processed" / "test.csv", usecols=cols, parse_dates=["timestamp"])
    df = df.sort_values(["latitude", "longitude", "timestamp"]).reset_index(drop=True)
    df["pos"] = df.groupby(["latitude", "longitude"]).cumcount()
    return df


@st.cache_data
def get_metrics():
    m = ROOT / "results" / "metrics"
    test = json.load(open(m / "final_test_evaluation.json", encoding="utf-8"))
    gru = json.load(open(m / "gru_final_training.json", encoding="utf-8"))
    dt = json.load(open(m / "baseline_tuning_metrics.json", encoding="utf-8"))["after"]["validation"]
    xg = json.load(open(m / "advanced_tuning_metrics.json", encoding="utf-8"))
    return test, gru, dt, xg


def example_cases(pool):
    ok = pool[pool["pos"] >= 7]
    cases = {}
    i = ok["pm25"].idxmax()
    cases["Puncak PM2.5 tertinggi di data test (Los Angeles, Januari 2025)"] = i
    sb = ok[(ok.latitude == 34.75) & (ok.longitude == -120.0)]
    cases["Episode asap Agustus 2025 (sekitar Santa Barbara)"] = sb["pm25"].idxmax()
    rng = np.random.default_rng(7)
    mid = ok[(ok["pm25"] > 20) & (ok["pm25"] < 30)]
    cases["Kualitas udara sedang (PM2.5 sekitar 25)"] = int(rng.choice(mid.index))
    api = ok[ok["hotspot_count"] > 0]
    cases["Ada hotspot aktif (jumlah hotspot terbanyak)"] = api["hotspot_count"].idxmax()
    clean = ok[ok["pm25"] < 4]
    cases["Hari bersih (PM2.5 rendah)"] = int(rng.choice(clean.index))
    return cases


def apply_scenario(hist, scenario):
    h = hist.copy()
    if scenario == SCENARIOS[1]:
        # api naik: hotspot x3, dan minimal ada api aktif di 4 langkah terakhir
        h["hotspot_count"] = h["hotspot_count"] * 3
        h["avg_frp"] = h["avg_frp"] * 2
        h["max_frp"] = h["max_frp"] * 2
        last = h.index[-4:]
        h.loc[last, "hotspot_count"] = h.loc[last, "hotspot_count"].clip(lower=5)
        h.loc[last, "avg_frp"] = h.loc[last, "avg_frp"].clip(lower=20)
        h.loc[last, "max_frp"] = h.loc[last, "max_frp"].clip(lower=40)
    elif scenario == SCENARIOS[2]:
        h[["hotspot_count", "avg_frp", "max_frp"]] = 0.0
    elif scenario == SCENARIOS[3]:
        h["wind_u"] = h["wind_u"] * 0.3
        h["wind_v"] = h["wind_v"] * 0.3
    elif scenario == SCENARIOS[4]:
        h["temperature_2m"] = h["temperature_2m"] + 5
        h["relative_humidity_2m"] = (h["relative_humidity_2m"] - 20).clip(lower=5)
    return h


def badge(pm25):
    name, color = inf.aqi_category(pm25)
    return f'<span style="background:{color};color:white;padding:3px 10px;border-radius:12px;font-size:0.85rem">{name}</span>'


# ------------------------------------------------------------------ halaman
st.title("🔥 Prediksi PM2.5 di Wilayah Terdampak Kebakaran Hutan")
st.caption("Demo proyek Data Science (Kelompok 12, Politeknik Negeri Madiun). SDG 3 Target 3.9 · Data California 2022–2025")

tab_demo, tab_why, tab_about = st.tabs(["Demo prediksi", "Kenapa model GRU?", "Tentang data dan model"])

# ------------------------------------------------------------------ TAB DEMO
with tab_demo:
    models = get_models()
    pool = get_pool()
    F = models["features"]

    st.markdown(
        "Pilih satu kasus, lihat riwayat 24 jam terakhirnya, lalu (kalau mau) ubah nilainya untuk mencoba skenario **what-if**. "
        "Model terbaik (**GRU**) memprediksi PM2.5 di langkah waktu terakhir, dan hasilnya dibandingkan dengan XGBoost dan Decision Tree."
    )

    c1, c2 = st.columns([1.1, 1])
    with c1:
        mode = st.radio("Sumber kasus", ["Contoh siap pakai", "Pilih sendiri (titik grid + waktu)"], horizontal=True)
        if mode == "Contoh siap pakai":
            cases = example_cases(pool)
            label = st.selectbox("Contoh kasus (dari data test 2025)", list(cases.keys()))
            idx = int(cases[label])
        else:
            grids = sorted(AREA.keys())
            g = st.selectbox("Titik grid", grids, format_func=lambda x: f"({x[0]:.2f}, {x[1]:.2f}) {AREA[x]}")
            sub = pool[(pool.latitude == g[0]) & (pool.longitude == g[1]) & (pool.pos >= 7)]
            dmin, dmax = sub["timestamp"].min().date(), sub["timestamp"].max().date()
            d = st.date_input("Tanggal (UTC)", value=pd.Timestamp("2025-08-05").date(), min_value=dmin, max_value=dmax)
            hours = sorted(sub[sub["timestamp"].dt.date == d]["timestamp"].dt.hour.unique())
            hr = st.selectbox("Jam (UTC)", hours if hours else [0], index=min(3, max(len(hours) - 1, 0)))
            hit = sub[(sub["timestamp"].dt.date == d) & (sub["timestamp"].dt.hour == hr)]
            if hit.empty:
                st.error("Data untuk waktu itu tidak tersedia. Pilih tanggal atau jam lain.")
                st.stop()
            idx = int(hit.index[0])
    with c2:
        scenario = st.selectbox("Skenario cepat (what-if)", SCENARIOS)
        edit = st.checkbox("Ubah nilai riwayat secara manual", value=False)

    row = pool.loc[idx]
    lat, lon, ts_last = float(row["latitude"]), float(row["longitude"]), row["timestamp"]
    base_hist = pool.loc[idx - 7: idx, inf.EDITABLE].reset_index(drop=True)
    stamps = [ts_last - pd.Timedelta(hours=3 * (7 - i)) for i in range(8)]
    hist = apply_scenario(base_hist, scenario)
    hist.insert(0, "waktu (UTC)", [t.strftime("%Y-%m-%d %H:%M") for t in stamps])

    st.markdown(f"**Lokasi:** ({lat:.2f}, {lon:.2f}) {AREA.get((lat, lon), '')} · **Prediksi untuk:** {ts_last:%d %b %Y %H:%M} UTC")
    st.markdown("**Riwayat 24 jam terakhir (8 langkah × 3 jam).** Baris terakhir adalah waktu yang diprediksi.")
    edited = st.data_editor(
        hist, disabled=(not edit) or ["waktu (UTC)"], hide_index=True, width="stretch", num_rows="fixed",
        key=f"ed_{idx}_{SCENARIOS.index(scenario)}_{edit}",
        column_config={
            "hotspot_count": st.column_config.NumberColumn("hotspot_count", min_value=0.0, step=1.0, help="Jumlah titik panas"),
            "avg_frp": st.column_config.NumberColumn("avg_frp (MW)", min_value=0.0, step=1.0),
            "max_frp": st.column_config.NumberColumn("max_frp (MW)", min_value=0.0, step=1.0),
            "temperature_2m": st.column_config.NumberColumn("suhu (°C)", step=0.5),
            "relative_humidity_2m": st.column_config.NumberColumn("kelembapan (%)", min_value=0.0, max_value=100.0, step=1.0),
            "wind_u": st.column_config.NumberColumn("angin u (m/s)", step=0.5),
            "wind_v": st.column_config.NumberColumn("angin v (m/s)", step=0.5),
        },
    )

    window = inf.complete_window(edited[inf.EDITABLE], lat, lon, ts_last)
    preds = inf.predict_all(models, window, F)
    unchanged = np.allclose(edited[inf.EDITABLE].to_numpy(float), base_hist.to_numpy(float))
    actual = float(row["pm25"]) if unchanged else None

    st.divider()
    st.subheader("Hasil prediksi PM2.5 (µg/m³)")
    cols = st.columns(3)
    order = ["GRU", "XGBoost", "Decision Tree"]
    for col, name in zip(cols, order):
        with col:
            title = "⭐ GRU (model terbaik)" if name == "GRU" else name
            st.metric(title, f"{max(preds[name], 0):.1f}", delta=None if actual is None else f"{preds[name] - actual:+.1f} vs aktual", delta_color="off")
            st.markdown(badge(max(preds[name], 0)), unsafe_allow_html=True)
    if actual is not None:
        st.markdown(f"**PM2.5 aktual (data test):** {actual:.1f} µg/m³ &nbsp; {badge(actual)}", unsafe_allow_html=True)
    else:
        st.info("Nilai riwayat sudah diubah, jadi tidak ada nilai aktual untuk dibandingkan. Ini simulasi model, bukan kejadian nyata.")

    chart = pd.DataFrame({"PM2.5 (µg/m³)": [max(preds[n], 0) for n in order] + ([actual] if actual is not None else [])},
                         index=["GRU", "XGBoost", "Decision Tree"] + (["Aktual"] if actual is not None else []))
    st.bar_chart(chart)

    if actual is not None and actual > 55.4:
        st.warning("Kasus ini PM2.5-nya sangat tinggi. Ketiga model cenderung menebak jauh lebih rendah pada episode ekstrem seperti ini (lihat tab \"Kenapa model GRU?\").")
    st.caption("Prediksi hanya untuk demonstrasi akademik, bukan pengukuran resmi dan bukan dasar keputusan kesehatan.")

# ------------------------------------------------------------------ TAB KENAPA GRU
with tab_why:
    test, gru, dt_val, xg = get_metrics()
    tm = test["test_metrics"]
    gv = gru["validation_at_best_epoch"]
    xv = xg["validation_after"]
    rows = []
    for name, v, t in [("GRU (Deep Learning)", gv, tm["GRU"]), ("XGBoost (tuned)", xv, tm["XGBoost"]), ("Decision Tree (tuned)", dt_val, tm["Decision Tree"])]:
        rows.append({"Model": name,
                     "MAE val": v["mae"] if "mae" in v else v["MAE"], "RMSE val": v["rmse"] if "rmse" in v else v["RMSE"], "R² val": v["r2"] if "r2" in v else v["R2"],
                     "MAE test": t["MAE"], "RMSE test": t["RMSE"], "R² test": t["R2"]})
    comp = pd.DataFrame(rows).set_index("Model")
    st.subheader("Model terbaik: GRU")
    st.dataframe(comp.style.format("{:.3f}").highlight_min(subset=["MAE val", "RMSE val", "MAE test", "RMSE test"], color="#cdeccd")
                 .highlight_max(subset=["R² val", "R² test"], color="#cdeccd"), width="stretch")
    st.markdown(f"""
**Alasan pemilihan:**
1. **Terbaik di validation 2024 dan di test 2025, pada ketiga metrik** (MAE, RMSE, R²). Konsisten di dua periode berbeda, jadi bukan kebetulan satu split.
2. **Dipilih tanpa melihat test.** GRU sudah menjadi yang terbaik di validation sebelum test set dibuka. Test hanya dipakai sekali untuk menilai, jadi tidak ada seleksi berdasarkan test.
3. **Sesuai sifat datanya.** PM2.5 bergantung pada api dan angin beberapa jam sebelumnya. GRU membaca urutan 24 jam langsung dan belajar polanya sendiri, tanpa fitur lag buatan manual.
4. **Paling baik di RMSE test** ({tm['GRU']['RMSE']:.2f} vs {tm['XGBoost']['RMSE']:.2f} untuk XGBoost), artinya paling sedikit meleset di kasus besar.

**Catatan jujur:**
- Selisih GRU dengan XGBoost kecil (MAE test {tm['GRU']['MAE']:.3f} vs {tm['XGBoost']['MAE']:.3f}).
- GRU jauh lebih mahal: training sekitar {test['waktu_training_detik']['GRU']:.0f} detik vs {test['waktu_training_detik']['XGBoost']:.1f} detik (XGBoost), inferensi sekitar 8 kali lebih lambat. Kalau butuh model ringan, XGBoost alternatif yang masuk akal.
- Ketiga model masih menebak jauh terlalu rendah saat PM2.5 sangat tinggi (di atas 55 µg/m³). Model ini belum layak sebagai sistem peringatan.
- Ablasi: fitur kebakaran (hotspot dan FRP) tidak terbukti menambah skor di data ini.
""")

# ------------------------------------------------------------------ TAB TENTANG
with tab_about:
    st.markdown("""
**Tugas:** regresi, memprediksi konsentrasi PM2.5 (µg/m³) per 3 jam di 10 titik grid California.

**Data:** NASA FIRMS MODIS (hotspot dan FRP) dan Open-Meteo CAMS + ERA5 (PM2.5 dan cuaca), 1 September 2022 sampai 31 Desember 2025.
Split kronologis: train 2022–2023, validation 2024, test 2025.

**Input model:** riwayat 8 langkah (24 jam) berisi jumlah hotspot, FRP, suhu, kelembapan, dan komponen angin, plus lokasi dan waktu.
Decision Tree dan XGBoost memakai 55 fitur tabular yang dihitung dari riwayat yang sama (lag 1–7 dan rata-rata 24 jam). GRU memakai 14 fitur per langkah.

**Model:**
- GRU (PyTorch, 1 layer 128 unit, 59.457 parameter). Di aplikasi ini dijalankan dengan numpy dari bobot yang sama.
- XGBoost hasil tuning (Random Search + cross-validation kronologis).
- Decision Tree hasil tuning.

**Keterbatasan:** hanya 10 titik grid di California dan sekitar 3,3 tahun data. PM2.5 berasal dari reanalysis (estimasi model), bukan sensor di lapangan.
Model belum bisa menangkap episode asap tebal. Hasil what-if adalah simulasi, bukan prediksi kejadian nyata.

Kode dan laporan lengkap: https://github.com/Achmad-Wildan-M/wildfire-pm25-prediction
""")
