import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import inference as inf  # noqa: E402

ROOT = inf.ROOT
FIG_DIR = ROOT / "results" / "figures"

st.set_page_config(page_title="Prediksi PM2.5 Kebakaran Hutan", page_icon=":material/air:", layout="wide")

# ---------------------------------------------------------------- konstanta tampilan
INK, MUTED, GRID = "#111827", "#6B7280", "#EEF0F3"
ACCENT, ACCENT_SOFT, GRAY, SLATE = "#C2410C", "#F3C7A9", "#B6BCC6", "#475569"
MODELS = ["GRU", "XGBoost", "Decision Tree"]
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

# (batas atas µg/m³, kategori, warna standar AQI EPA, pesan kesehatan singkat)
AQI = [
    (12.0, "Baik", "#00E400", "Kualitas udara baik. Aman untuk aktivitas di luar."),
    (35.4, "Sedang", "#FFFF00", "Masih dapat diterima. Orang yang sangat sensitif sebaiknya membatasi aktivitas berat di luar."),
    (55.4, "Tidak sehat untuk kelompok sensitif", "#FF7E00",
     "Anak, lansia, dan penderita penyakit jantung atau paru sebaiknya mengurangi aktivitas berat di luar."),
    (150.4, "Tidak sehat", "#FF0000", "Semua orang bisa terdampak. Kurangi aktivitas di luar ruangan."),
    (float("inf"), "Sangat tidak sehat", "#8F3F97", "Peringatan kesehatan. Hindari aktivitas di luar ruangan."),
]
AREA = {
    (34.0, -118.25): "Los Angeles", (34.75, -120.0): "Santa Barbara", (36.25, -120.0): "Central Valley",
    (37.0, -119.25): "Fresno", (37.75, -122.25): "San Francisco", (38.5, -121.5): "Sacramento",
    (39.0, -120.0): "Lake Tahoe", (39.25, -123.0): "Mendocino", (39.75, -121.5): "Chico", (40.5, -122.25): "Redding",
}
SCENARIOS = {
    "Data asli": "Riwayat dipakai apa adanya.",
    "Api membesar": "Hotspot ×3 dan FRP ×2, ada api aktif di 4 langkah terakhir.",
    "Tanpa api": "Semua hotspot dan FRP dibuat 0.",
    "Angin tenang": "Kecepatan angin ×0,3, asap sulit tersebar.",
    "Panas dan kering": "Suhu +5 °C, kelembapan −20 poin.",
}
SC = list(SCENARIOS.keys())

CSS = f"""
<style>
.block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1200px;}}
.kicker {{font-size: 0.88rem; color: {MUTED}; margin-bottom: 0.2rem;}}
.bignum {{font-size: 3rem; font-weight: 700; line-height: 1.05; color: {INK};}}
.bignum span {{font-size: 1rem; font-weight: 500; color: {MUTED}; margin-left: 0.35rem;}}
.cat {{display: flex; align-items: center; gap: 0.5rem; font-weight: 600; color: {INK}; margin-top: 0.5rem;}}
.sq {{width: 0.85rem; height: 0.85rem; border-radius: 2px; display: inline-block; border: 1px solid rgba(0,0,0,0.2);}}
.msg {{color: #374151; font-size: 0.95rem; margin-top: 0.3rem;}}
</style>
"""


def H(s: str):
    st.markdown(" ".join(line.strip() for line in s.strip().splitlines()), unsafe_allow_html=True)


def aqi(pm):
    pm = max(float(pm), 0.0)
    for limit, name, color, msg in AQI:
        if pm <= limit:
            return name, color, msg
    return AQI[-1][1:]


def fmt_time(ts):
    return f"{ts.day} {BULAN[ts.month - 1]} {ts.year}, {ts:%H:%M} UTC"


def base(fig, height, **kw):
    margin = kw.pop("margin", dict(l=8, r=8, t=8, b=8))
    fig.update_layout(height=height, template="simple_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=12), margin=margin,
                      showlegend=False, **kw)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------- data dan model
@st.cache_resource(show_spinner="Memuat model...")
def get_models():
    return inf.load_models()


@st.cache_data(show_spinner="Memuat data...")
def get_pool():
    cols = ["timestamp", "latitude", "longitude", "pm25"] + inf.EDITABLE
    df = pd.read_csv(ROOT / "data" / "processed" / "test.csv", usecols=cols, parse_dates=["timestamp"])
    df = df.sort_values(["latitude", "longitude", "timestamp"]).reset_index(drop=True)
    df["pos"] = df.groupby(["latitude", "longitude"]).cumcount()
    return df


@st.cache_data
def example_cases():
    pool = get_pool()
    ok = pool[pool["pos"] >= 7]

    def find(lat, lon, ts):
        hit = ok[(ok.latitude == lat) & (ok.longitude == lon) & (ok["timestamp"] == pd.Timestamp(ts))]
        return int(hit.index[0])

    sb = ok[(ok.latitude == 34.75) & (ok.longitude == -120.0)]
    return {
        "Udara bersih (Chico, Apr 2025)": find(39.75, -121.5, "2025-04-05 12:00"),
        "Udara sedang (Los Angeles, Jun 2025)": find(34.0, -118.25, "2025-06-13 06:00"),
        "Awal kebakaran (Los Angeles, Jan 2025)": find(34.0, -118.25, "2025-01-08 21:00"),
        "Asap tebal (Santa Barbara, Agu 2025)": int(sb["pm25"].idxmax()),
        "Puncak tertinggi (Los Angeles, Jan 2025)": int(ok["pm25"].idxmax()),
    }


@st.cache_data
def get_metrics():
    m = ROOT / "results" / "metrics"
    test = json.load(open(m / "final_test_evaluation.json", encoding="utf-8"))
    gru = json.load(open(m / "gru_final_training.json", encoding="utf-8"))
    dt = json.load(open(m / "baseline_tuning_metrics.json", encoding="utf-8"))["after"]["validation"]
    xg = json.load(open(m / "advanced_tuning_metrics.json", encoding="utf-8"))["validation_after"]
    g = gru["validation_at_best_epoch"]

    def pick(d, k):
        return d[k] if k in d else (d[k.lower()] if k.lower() in d else d[k.upper()])

    def pack(d):
        return {"MAE": pick(d, "MAE"), "RMSE": pick(d, "RMSE"), "R2": pick(d, "R2")}

    val = {"GRU": pack(g), "XGBoost": pack(xg), "Decision Tree": pack(dt)}
    return val, test["test_metrics"], test


def apply_scenario(hist, scenario):
    h = hist.copy()
    if scenario == SC[1]:
        h["hotspot_count"] = h["hotspot_count"] * 3
        h["avg_frp"] = h["avg_frp"] * 2
        h["max_frp"] = h["max_frp"] * 2
        last = h.index[-4:]
        h.loc[last, "hotspot_count"] = h.loc[last, "hotspot_count"].clip(lower=5)
        h.loc[last, "avg_frp"] = h.loc[last, "avg_frp"].clip(lower=20)
        h.loc[last, "max_frp"] = h.loc[last, "max_frp"].clip(lower=40)
    elif scenario == SC[2]:
        h[["hotspot_count", "avg_frp", "max_frp"]] = 0.0
    elif scenario == SC[3]:
        h["wind_u"] = h["wind_u"] * 0.3
        h["wind_v"] = h["wind_v"] * 0.3
    elif scenario == SC[4]:
        h["temperature_2m"] = h["temperature_2m"] + 5
        h["relative_humidity_2m"] = (h["relative_humidity_2m"] - 20).clip(lower=5)
    return h


# ---------------------------------------------------------------- grafik
def scale_fig(pred, actual):
    """Skala kategori AQI dengan posisi prediksi GRU (segitiga) dan aktual (garis hitam)."""
    vals = [max(pred, 0.0)] + ([actual] if actual is not None else [])
    top = float(min(max(60.0, np.ceil(max(vals) * 1.15 / 10) * 10), 350.0))
    fig = go.Figure()
    lo = 0.0
    for limit, _, color, _ in AQI:
        if lo >= top:
            break
        fig.add_shape(type="rect", x0=lo, x1=min(limit, top), y0=0, y1=1, fillcolor=color, opacity=0.85,
                      line=dict(width=2, color="#FFFFFF"), layer="below")
        lo = limit
    if actual is not None:
        a = min(actual, top)
        fig.add_shape(type="line", x0=a, x1=a, y0=-0.2, y1=1.2, line=dict(color=INK, width=3))
    p = min(max(pred, 0.0), top)
    fig.add_trace(go.Scatter(x=[p], y=[1.35], mode="markers+text", cliponaxis=False, hoverinfo="skip",
                             marker=dict(symbol="triangle-down", size=13, color=INK),
                             text=[f"GRU {pred:.1f}"], textposition="top center", textfont=dict(size=12)))
    ticks = [t for t in [0, 12, 35.4, 55.4, 150.4] if t <= top] + [top]
    fig.update_xaxes(range=[0, top], tickvals=ticks, ticktext=[f"{t:g}" for t in ticks], showline=False,
                     ticks="", tickfont=dict(size=11, color=MUTED))
    fig.update_yaxes(range=[-0.3, 2.4], visible=False)
    return base(fig, 105, margin=dict(l=4, r=12, t=4, b=4))


def compare_fig(preds, actual):
    order = MODELS[::-1]
    vals = [max(preds[m], 0.0) for m in order]
    fig = go.Figure(go.Bar(y=order, x=vals, orientation="h", width=0.55,
                           marker_color=[ACCENT if m == "GRU" else GRAY for m in order],
                           text=[f"{v:.1f}" for v in vals], textposition="outside", cliponaxis=False,
                           textfont=dict(size=13, color=INK), hovertemplate="%{y}: %{x:.1f} µg/m³<extra></extra>"))
    top = max(vals + ([actual] if actual is not None else [])) * 1.18 + 2
    if actual is not None:
        fig.add_vline(x=actual, line=dict(color=INK, width=1.5, dash="dash"))
        fig.add_annotation(x=actual, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                           text=f"Aktual {actual:.1f}", font=dict(size=12, color=INK))
    fig.update_xaxes(range=[0, top], title=dict(text="PM2.5 (µg/m³)", font=dict(size=11, color=MUTED)),
                     tickfont=dict(size=11, color=MUTED))
    fig.update_yaxes(showline=False, ticks="", tickfont=dict(size=13, color=INK))
    return base(fig, 215, margin=dict(l=8, r=28, t=26, b=8))


def mini_fig(x, y, title, color, kind="line"):
    y = [float(v) for v in y]
    fig = go.Figure()
    if kind == "bar":
        fig.add_trace(go.Bar(x=x, y=y, marker_color=[ACCENT_SOFT] * (len(y) - 1) + [color],
                             hovertemplate="%{x}: %{y:.0f}<extra></extra>"))
        fig.update_yaxes(rangemode="tozero")
    else:
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=2),
                                 hovertemplate="%{x}: %{y:.1f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[x[-1]], y=[y[-1]], mode="markers+text", marker=dict(color=color, size=8),
                                 text=[f"{y[-1]:.1f}"], textposition="top left", cliponaxis=False,
                                 textfont=dict(size=11, color=INK), hoverinfo="skip"))
    fig.update_xaxes(tickmode="array", tickvals=x[1::2], tickfont=dict(size=10, color=MUTED), showline=True,
                     linecolor=GRID, ticks="")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, showline=False, ticks="", tickfont=dict(size=10, color=MUTED))
    return base(fig, 190, title=dict(text=title, x=0, xanchor="left", font=dict(size=13, color=INK)),
                margin=dict(l=8, r=12, t=34, b=8))


def map_fig(lat, lon):
    pts = [p for p in AREA if p != (lat, lon)]
    trace = go.Scattermap if hasattr(go, "Scattermap") else go.Scattermapbox
    fig = go.Figure()
    fig.add_trace(trace(lat=[p[0] for p in pts], lon=[p[1] for p in pts], mode="markers", name="Titik grid lain",
                        marker=dict(size=9, color="#9CA3AF"), text=[AREA[p] for p in pts], hoverinfo="text"))
    fig.add_trace(trace(lat=[lat], lon=[lon], mode="markers", name="Lokasi kasus", marker=dict(size=16, color=ACCENT),
                        text=[AREA[(lat, lon)]], hoverinfo="text"))
    layout = dict(style="carto-positron", center=dict(lat=37.3, lon=-120.4), zoom=4.1)
    if hasattr(go, "Scattermap"):
        fig.update_layout(map=layout)
    else:
        fig.update_layout(mapbox=layout)
    return base(fig, 190, title=dict(text=f"Lokasi: {AREA[(lat, lon)]}", x=0, xanchor="left",
                                     font=dict(size=13, color=INK)), margin=dict(l=0, r=0, t=34, b=0))


def score_fig(val, test, key, title):
    xs = ["GRU", "XGBoost", "Dec. Tree"]
    v = [val[m][key] for m in MODELS]
    t = [test[m][key] for m in MODELS]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=xs, y=v, marker_color="#D9DDE3", text=[f"{a:.2f}" for a in v], textposition="outside",
                         cliponaxis=False, textfont=dict(size=11, color=MUTED), hovertemplate="Validation: %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Bar(x=xs, y=t, marker_color=[ACCENT, "#6B7280", "#6B7280"], text=[f"{a:.2f}" for a in t],
                         textposition="outside", cliponaxis=False, textfont=dict(size=11, color=INK),
                         hovertemplate="Test: %{y:.3f}<extra></extra>"))
    fig.update_yaxes(range=[0, max(v + t) * 1.25], visible=False)
    fig.update_xaxes(showline=True, linecolor=GRID, ticks="", tickfont=dict(size=12, color=INK))
    return base(fig, 250, barmode="group", bargap=0.35, bargroupgap=0.08,
                title=dict(text=title, x=0, xanchor="left", font=dict(size=14, color=INK)), margin=dict(l=8, r=8, t=36, b=8))


# ---------------------------------------------------------------- muat
models = get_models()
pool = get_pool()
F = models["features"]
val_m, test_m, test_full = get_metrics()
H(CSS)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Pengaturan")
    mode = st.radio("Sumber data", ["Contoh kasus", "Pilih sendiri"], horizontal=True)
    if mode == "Contoh kasus":
        cases = example_cases()
        label = st.selectbox("Kasus", list(cases.keys()))
        idx = int(cases[label])
    else:
        grids = sorted(AREA.keys())
        g = st.selectbox("Lokasi", grids, format_func=lambda x: AREA[x])
        sub = pool[(pool.latitude == g[0]) & (pool.longitude == g[1]) & (pool.pos >= 7)]
        dmin, dmax = sub["timestamp"].min().date(), sub["timestamp"].max().date()
        d = st.date_input("Tanggal (UTC)", value=pd.Timestamp("2025-08-05").date(), min_value=dmin, max_value=dmax)
        hours = sorted(sub[sub["timestamp"].dt.date == d]["timestamp"].dt.hour.unique())
        hr = st.selectbox("Jam (UTC)", hours if hours else [0], index=min(3, max(len(hours) - 1, 0)),
                          format_func=lambda h: f"{int(h):02d}:00")
        hit = sub[(sub["timestamp"].dt.date == d) & (sub["timestamp"].dt.hour == hr)]
        if hit.empty:
            st.error("Data untuk waktu itu tidak ada. Pilih tanggal atau jam lain.")
            st.stop()
        idx = int(hit.index[0])

    st.divider()
    scenario = st.selectbox("Skenario", SC)
    st.caption(SCENARIOS[scenario])
    edit = st.toggle("Edit data manual", value=False, help="Tabel riwayat di bawah halaman Demo bisa diubah.")
    st.divider()
    st.caption("Demo akademik, bukan alat peringatan resmi.")

# ---------------------------------------------------------------- judul
st.title("Prediksi PM2.5 Kebakaran Hutan")
st.caption(f"California, 2022–2025. Model utama GRU (MAE test {test_m['GRU']['MAE']:.2f} µg/m³), "
           "pembanding XGBoost dan Decision Tree.")

tab_demo, tab_model, tab_eval, tab_about = st.tabs(["Demo", "Perbandingan model", "Evaluasi", "Tentang"])

# ---------------------------------------------------------------- DEMO
with tab_demo:
    c_main, c_hist, c_edit = st.container(), st.container(), st.container()

    row = pool.loc[idx]
    lat, lon, ts_last = float(row["latitude"]), float(row["longitude"]), row["timestamp"]
    base_hist = pool.loc[idx - 7: idx, inf.EDITABLE].reset_index(drop=True)
    stamps = [ts_last - pd.Timedelta(hours=3 * (7 - i)) for i in range(8)]
    start = apply_scenario(base_hist, scenario)
    start.insert(0, "waktu (UTC)", [t.strftime("%Y-%m-%d %H:%M") for t in stamps])

    with c_edit:
        st.write("")
        with st.expander("Data riwayat 24 jam", expanded=edit):
            st.caption("8 langkah, 3 jam per langkah. Baris terakhir adalah waktu yang diprediksi. " +
                       ("Klik sel untuk mengubah nilai." if edit else "Nyalakan Edit data manual di sidebar untuk mengubah."))
            edited = st.data_editor(
                start, disabled=True if not edit else ["waktu (UTC)"], hide_index=True, width="stretch",
                num_rows="fixed", key=f"ed_{idx}_{SC.index(scenario)}_{edit}",
                column_config={
                    "hotspot_count": st.column_config.NumberColumn("Hotspot", min_value=0.0, step=1.0, format="%.0f"),
                    "avg_frp": st.column_config.NumberColumn("FRP rata-rata (MW)", min_value=0.0, step=1.0, format="%.1f"),
                    "max_frp": st.column_config.NumberColumn("FRP maks (MW)", min_value=0.0, step=1.0, format="%.1f"),
                    "temperature_2m": st.column_config.NumberColumn("Suhu (°C)", step=0.5, format="%.1f"),
                    "relative_humidity_2m": st.column_config.NumberColumn("Kelembapan (%)", min_value=0.0, max_value=100.0, step=1.0, format="%.0f"),
                    "wind_u": st.column_config.NumberColumn("Angin u (m/s)", step=0.5, format="%.1f"),
                    "wind_v": st.column_config.NumberColumn("Angin v (m/s)", step=0.5, format="%.1f"),
                })

    base_preds = inf.predict_all(models, inf.complete_window(base_hist, lat, lon, ts_last), F)
    preds = inf.predict_all(models, inf.complete_window(edited[inf.EDITABLE], lat, lon, ts_last), F)
    unchanged = bool(np.allclose(edited[inf.EDITABLE].to_numpy(float), base_hist.to_numpy(float)))
    actual = float(row["pm25"]) if unchanged else None
    if unchanged:
        status = "data asli"
    elif scenario != SC[0] and np.allclose(edited[inf.EDITABLE].to_numpy(float), start[inf.EDITABLE].to_numpy(float)):
        status = f"skenario: {scenario.lower()}"
    else:
        status = "diedit manual"

    with c_main:
        H(f'<div class="kicker"><b style="color:{INK}">{AREA.get((lat, lon), "-")}</b> · {fmt_time(ts_last)} · {status}</div>')
        left, right = st.columns([1, 1.25], gap="medium")
        with left:
            with st.container(border=True):
                g = max(preds["GRU"], 0.0)
                name, color, msg = aqi(g)
                H(f'<div class="kicker">Prediksi PM2.5 (GRU)</div><div class="bignum">{g:.1f}<span>µg/m³</span></div>'
                  f'<div class="cat"><span class="sq" style="background:{color}"></span>{name}</div><div class="msg">{msg}</div>')
                show(scale_fig(g, actual))
                st.caption("Segitiga: prediksi GRU. Garis hitam: nilai aktual." if actual is not None else
                           "Segitiga: prediksi GRU. Nilai aktual tidak ada karena data diubah.")
        with right:
            with st.container(border=True):
                H('<div class="kicker">Perbandingan tiga model</div>')
                show(compare_fig(preds, actual))
                if actual is not None:
                    st.caption("Selisih dengan aktual: " + ", ".join(f"{m} {preds[m] - actual:+.1f}" for m in MODELS) + " µg/m³.")
                else:
                    st.caption("Simulasi. Tidak ada nilai aktual untuk dibandingkan.")

        if not unchanged:
            dlt = preds["GRU"] - base_preds["GRU"]
            st.info(f"Prediksi GRU berubah dari {base_preds['GRU']:.1f} menjadi {preds['GRU']:.1f} µg/m³ ({dlt:+.1f}). "
                    "Ini hasil simulasi model, bukan kejadian nyata.")
        if max(max(preds[m] for m in MODELS), actual or 0) > 55.4:
            st.warning("PM2.5 di kasus ini sangat tinggi. Pada kondisi seperti ini semua model cenderung menebak "
                       "jauh lebih rendah dari kenyataan (lihat tab Evaluasi).")

    with c_hist:
        st.subheader("Riwayat 24 jam")
        st.caption("Data api dan cuaca yang dibaca model. Titik paling kanan adalah waktu yang diprediksi.")
        x = [s[-5:] for s in edited["waktu (UTC)"]]
        speed = np.sqrt(edited["wind_u"].astype(float) ** 2 + edited["wind_v"].astype(float) ** 2)
        r1 = st.columns(3, gap="small")
        with r1[0]:
            show(mini_fig(x, edited["hotspot_count"], "Hotspot (titik api)", ACCENT, "bar"))
        with r1[1]:
            show(mini_fig(x, edited["avg_frp"], "FRP rata-rata (MW)", ACCENT))
        with r1[2]:
            show(mini_fig(x, speed, "Kecepatan angin (m/s)", SLATE))
        r2 = st.columns(3, gap="small")
        with r2[0]:
            show(mini_fig(x, edited["temperature_2m"], "Suhu (°C)", SLATE))
        with r2[1]:
            show(mini_fig(x, edited["relative_humidity_2m"], "Kelembapan (%)", SLATE))
        with r2[2]:
            show(map_fig(lat, lon))

# ---------------------------------------------------------------- PERBANDINGAN MODEL
with tab_model:
    st.subheader("Kenapa GRU")
    st.markdown(
        f"1. **Terbaik di validation dan test** untuk MAE, RMSE, dan R².\n"
        f"2. **Dipilih sebelum test dibuka**, jadi pemilihan model tidak dipengaruhi data test.\n"
        f"3. **Membaca urutan 24 jam langsung.** Asap dipengaruhi api dan angin beberapa jam sebelumnya.\n"
        f"4. **Kesalahan besar paling sedikit:** RMSE test {test_m['GRU']['RMSE']:.2f}, XGBoost {test_m['XGBoost']['RMSE']:.2f}.")

    st.subheader("Skor")
    st.caption("Batang abu-abu muda: validation 2024. Batang gelap: test 2025. "
               "MAE dan RMSE makin kecil makin baik, R² makin besar makin baik.")
    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        show(score_fig(val_m, test_m, "MAE", "MAE (µg/m³)"))
    with g2:
        show(score_fig(val_m, test_m, "RMSE", "RMSE (µg/m³)"))
    with g3:
        show(score_fig(val_m, test_m, "R2", "R²"))
    with st.expander("Tabel skor"):
        tbl = pd.DataFrame({m: {"MAE val": val_m[m]["MAE"], "RMSE val": val_m[m]["RMSE"], "R² val": val_m[m]["R2"],
                                "MAE test": test_m[m]["MAE"], "RMSE test": test_m[m]["RMSE"], "R² test": test_m[m]["R2"]}
                            for m in MODELS}).T
        st.dataframe(tbl.round(3), width="stretch")

    tt, ti = test_full["waktu_training_detik"], test_full["waktu_inferensi_test_detik"]
    st.subheader("Catatan")
    st.markdown(
        f"- **GRU menang tipis.** MAE test {test_m['GRU']['MAE']:.3f} dibanding XGBoost {test_m['XGBoost']['MAE']:.3f}, "
        f"tetapi training {tt['GRU']:.0f} detik dibanding {tt['XGBoost']:.1f} detik dan inferensi sekitar "
        f"{ti['GRU'] / ti['XGBoost']:.0f}× lebih lambat. XGBoost pilihan masuk akal jika butuh model ringan.\n"
        "- **Semua model lemah di episode ekstrem.** Saat PM2.5 di atas 55 µg/m³, prediksi rata-rata kurang 74 sampai 85 µg/m³.\n"
        "- **Fitur api belum terbukti menambah skor** pada data ini (ablasi di laporan).")

# ---------------------------------------------------------------- EVALUASI
with tab_eval:
    st.subheader("Skor GRU di test 2025")
    st.caption("Test set dipakai sekali. Semua model dinilai pada baris yang sama.")
    e = st.columns(4, gap="small")
    e[0].metric("MAE", f"{test_m['GRU']['MAE']:.2f}", border=True, help="Rata-rata kesalahan absolut (µg/m³). Metrik utama.")
    e[1].metric("RMSE", f"{test_m['GRU']['RMSE']:.2f}", border=True, help="Lebih sensitif ke kesalahan besar (µg/m³).")
    e[2].metric("R²", f"{test_m['GRU']['R2']:.2f}", border=True, help="Proporsi variasi PM2.5 yang dijelaskan model.")
    e[3].metric("Baris uji", "29.130", border=True, help="10 titik grid, tahun 2025.")

    st.write("")
    s1, s2, s3, s4, s5 = st.tabs(["Prediksi vs aktual", "Kategori", "Episode puncak", "Kesalahan per tingkat", "Fitur penting"])
    with s1:
        st.caption("Titik dekat garis diagonal berarti akurat. Titik tinggi yang jatuh jauh di bawah garis adalah episode asap yang terlewat.")
        st.image(str(FIG_DIR / "test_actual_vs_predicted.png"), width="stretch")
    with s2:
        st.caption("Akurasi kategori sekitar 85%, tetapi didominasi kategori Baik. Kategori Sangat tidak sehat tidak pernah tertebak (0 dari 48).")
        st.image(str(FIG_DIR / "test_confusion_matrix_aqi.png"), width="stretch")
    with s3:
        st.caption("Puncak 328,8 µg/m³ di Los Angeles, 10 Januari 2025. Ketiga model menebak di bawah 40 µg/m³.")
        st.image(str(FIG_DIR / "test_peak_episode.png"), width="stretch")
    with s4:
        st.caption("Bias = rata-rata (prediksi − aktual). Negatif berarti menebak terlalu rendah. Makin tinggi PM2.5, makin besar kesalahannya.")
        bias = pd.DataFrame({
            "Baris": [22703, 5686, 493, 248],
            "MAE GRU": [2.75, 7.52, 17.64, 78.66], "MAE XGBoost": [3.06, 6.14, 19.66, 84.96], "MAE Decision Tree": [3.22, 7.61, 18.67, 75.94],
            "Bias GRU": [1.0, -3.2, -17.6, -78.7], "Bias XGBoost": [2.1, -3.5, -19.6, -85.0], "Bias Decision Tree": [1.8, -2.7, -16.9, -74.3],
        }, index=["≤ 12 (Baik)", "12–35,4 (Sedang)", "35,4–55,4 (Sensitif)", "> 55,4 (Tidak sehat)"])
        st.dataframe(bias, width="stretch")
    with s5:
        st.image(str(FIG_DIR / "test_feature_importance.png"), width="stretch")
        st.image(str(FIG_DIR / "test_model_comparison.png"), width="stretch")

# ---------------------------------------------------------------- TENTANG
with tab_about:
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.subheader("Alur proyek")
        st.markdown(
            "| Tahap | Isi |\n|---|---|\n"
            "| Data | NASA FIRMS (api) dan Open-Meteo CAMS/ERA5 (PM2.5, cuaca). 97.370 baris, 10 titik, tiap 3 jam. |\n"
            "| Fitur | 55 fitur api, cuaca, waktu, lag 1–7, dan rata-rata 24 jam. Tanpa PM2.5 masa lalu. |\n"
            "| Split | Kronologis: train 2022–2023, validation 2024, test 2025. |\n"
            "| Model | Decision Tree, XGBoost, GRU (128 unit), dituning di validation. |\n"
            "| Evaluasi | MAE, RMSE, R² di test 2025, lalu analisis kesalahan. |")
        st.subheader("Input model")
        st.markdown("- Riwayat 8 langkah (24 jam): hotspot, FRP rata-rata dan maksimum, suhu, kelembapan, angin u dan v.\n"
                    "- Konteks: lokasi dan waktu (jam, bulan).\n"
                    "- GRU membaca 14 fitur per langkah. XGBoost dan Decision Tree memakai 55 fitur tabular dari riwayat yang sama.\n"
                    "- Output: PM2.5 (µg/m³) di langkah terakhir.")
    with a2:
        st.subheader("Kategori kualitas udara")
        rows = "".join(
            f'<tr><td><span class="sq" style="background:{c}"></span></td><td>{n}</td>'
            f'<td style="text-align:right">{("≤ " + format(lim, "g")) if lim != float("inf") else "> 150,4"}</td></tr>'
            for lim, n, c, _ in AQI)
        H(f'<table style="width:100%;border-collapse:collapse"><tr><th></th><th style="text-align:left">Kategori</th>'
          f'<th style="text-align:right">PM2.5 (µg/m³)</th></tr>{rows}</table>')
        st.caption("Batas kategori mengikuti tabel AQI PM2.5 US EPA yang dipakai di laporan.")
        st.subheader("Keterbatasan")
        st.markdown("- Hanya 10 titik grid di California, sekitar 3,3 tahun data.\n"
                    "- PM2.5 berasal dari reanalysis (estimasi model), bukan sensor lapangan.\n"
                    "- Model menebak terlalu rendah saat asap tebal.\n"
                    "- Hasil skenario adalah simulasi, bukan prediksi kejadian nyata.")
        st.subheader("Tautan")
        st.markdown("[Kode dan laporan di GitHub](https://github.com/Achmad-Wildan-M/wildfire-pm25-prediction)  \n"
                    "Proyek Data Science, Kelompok 12, Politeknik Negeri Madiun.")

st.divider()
st.caption("Data: NASA FIRMS dan Open-Meteo (CAMS, ERA5), California 2022–2025. Untuk keperluan akademik.")
