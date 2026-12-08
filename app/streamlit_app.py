import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import inference as inf  # noqa: E402

ROOT = inf.ROOT
FIG_DIR = ROOT / "results" / "figures"

st.set_page_config(page_title="Prediksi PM2.5 saat Kebakaran Hutan", page_icon="🔥", layout="wide",
                   initial_sidebar_state="expanded")

# ====================================================================== konstanta tampilan
INK, MUTED, LINE = "#1F2937", "#6B7280", "#E5E7EB"
MODEL_COLOR = {"GRU": "#E8590C", "XGBoost": "#2563EB", "Decision Tree": "#64748B", "Aktual": "#111827"}
MODELS = ["GRU", "XGBoost", "Decision Tree"]
# (batas atas, nama, warna utama, warna teks di atas warna utama, warna pucat untuk latar)
AQI = [
    (12.0, "Baik", "#15803D", "#FFFFFF", "#DCFCE7"),
    (35.4, "Sedang", "#EAB308", "#1F2937", "#FEF9C3"),
    (55.4, "Tidak sehat (kelompok sensitif)", "#F97316", "#1F2937", "#FFEDD5"),
    (150.4, "Tidak sehat", "#DC2626", "#FFFFFF", "#FEE2E2"),
    (float("inf"), "Sangat tidak sehat", "#9333EA", "#FFFFFF", "#F3E8FF"),
]
AREA = {
    (34.0, -118.25): "Los Angeles", (34.75, -120.0): "Santa Barbara / Central Coast",
    (36.25, -120.0): "Central Valley (Fresno barat)", (37.0, -119.25): "Kaki Sierra Nevada (Fresno)",
    (37.75, -122.25): "San Francisco Bay Area", (38.5, -121.5): "Sacramento",
    (39.0, -120.0): "Lake Tahoe", (39.25, -123.0): "Mendocino", (39.75, -121.5): "Chico / Butte",
    (40.5, -122.25): "Redding",
}
SCENARIOS = {
    "Tanpa perubahan (data asli)": "Memakai data riwayat apa adanya.",
    "Aktivitas api naik": "Hotspot ×3 dan kekuatan api (FRP) ×2, minimal ada api aktif di 4 langkah terakhir.",
    "Tidak ada aktivitas api": "Semua hotspot dan FRP di riwayat dibuat 0.",
    "Angin tenang": "Kecepatan angin dikalikan 0,3, jadi asap tidak mudah tersebar.",
    "Cuaca panas dan kering": "Suhu naik 5 °C dan kelembapan turun 20 poin.",
}
SC = list(SCENARIOS.keys())

CSS = f"""
<style>
.block-container {{padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1280px;}}
header[data-testid="stHeader"] {{background: transparent;}}
html, body, [class*="st-"] {{color: {INK};}}
.hero {{background: linear-gradient(135deg, #7C2D12 0%, #9A3412 55%, #C2410C 100%); border-radius: 18px;
  padding: 26px 30px; margin-bottom: 18px; color: #FFFFFF;}}
.hero-title {{font-size: 2.0rem; font-weight: 800; line-height: 1.2; color: #FFFFFF;}}
.hero-sub {{font-size: 1.02rem; margin-top: 6px; color: #FFF7ED;}}
.chips {{margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px;}}
.chip {{background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.35); color: #FFFFFF;
  padding: 5px 12px; border-radius: 999px; font-size: 0.85rem; font-weight: 600;}}
.card {{background: #FFFFFF; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 1px 3px rgba(17,24,39,0.06); color: {INK}; height: 100%;}}
.card-title {{font-size: 0.78rem; letter-spacing: .04em; text-transform: uppercase; color: {MUTED}; font-weight: 700;}}
.card-value {{font-size: 1.55rem; font-weight: 800; color: {INK}; line-height: 1.25; margin-top: 2px;}}
.card-note {{font-size: 0.86rem; color: {MUTED}; margin-top: 4px;}}
.mcard {{background: #FFFFFF; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 18px; color: {INK};
  box-shadow: 0 1px 3px rgba(17,24,39,0.06);}}
.mname {{font-weight: 800; font-size: 1.0rem; color: {INK};}}
.mval {{font-size: 2.1rem; font-weight: 800; line-height: 1.15; color: {INK};}}
.munit {{font-size: 0.85rem; color: {MUTED}; font-weight: 500;}}
.badge {{display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.8rem; font-weight: 700;}}
.err {{font-size: 0.88rem; font-weight: 700; margin-top: 6px;}}
.note {{border-radius: 12px; padding: 12px 16px; font-size: 0.93rem; line-height: 1.55; color: {INK};}}
.note-info {{background: #EFF6FF; border: 1px solid #BFDBFE;}}
.note-warn {{background: #FFFBEB; border: 1px solid #FDE68A;}}
.note-bad {{background: #FEF2F2; border: 1px solid #FECACA;}}
.note-ok {{background: #F0FDF4; border: 1px solid #BBF7D0;}}
.sec {{font-size: 1.25rem; font-weight: 800; color: {INK}; margin: 22px 0 4px 0;}}
.sec-sub {{color: {MUTED}; font-size: 0.92rem; margin-bottom: 10px;}}
.step {{display:flex; gap:12px; align-items:flex-start;}}
.stepno {{background:#E8590C; color:#FFFFFF; width:28px; height:28px; border-radius:50%; display:flex;
  align-items:center; justify-content:center; font-weight:800; flex:none;}}
section[data-testid="stSidebar"] {{background: #F9FAFB; border-right: 1px solid {LINE};}}
section[data-testid="stSidebar"] * {{color: {INK};}}
div[data-testid="stTabs"] button p {{font-size: 1.0rem; font-weight: 700;}}
</style>
"""


def H(s: str):
    """Render HTML satu baris (tanpa spasi indent supaya tidak dianggap code block oleh markdown)."""
    st.markdown(" ".join(line.strip() for line in s.strip().splitlines()), unsafe_allow_html=True)


def aqi(pm):
    pm = max(float(pm), 0.0)
    for limit, name, color, txt, pale in AQI:
        if pm <= limit:
            return name, color, txt, pale
    return AQI[-1][1:5]


def badge(pm):
    name, color, txt, _ = aqi(pm)
    return f'<span class="badge" style="background:{color};color:{txt}">{name}</span>'


def plot_layout(fig, height, **kw):
    margin = kw.pop("margin", dict(l=10, r=10, t=36, b=10))
    fig.update_layout(height=height, template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      font=dict(color=INK, size=13), margin=margin, **kw)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ====================================================================== data dan model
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
def example_cases():
    pool = get_pool()
    ok = pool[pool["pos"] >= 7]

    def find(lat, lon, ts):
        hit = ok[(ok.latitude == lat) & (ok.longitude == lon) & (ok["timestamp"] == pd.Timestamp(ts))]
        return int(hit.index[0])

    sb = ok[(ok.latitude == 34.75) & (ok.longitude == -120.0)]
    return {
        "Hari bersih (PM2.5 rendah)": find(39.75, -121.5, "2025-04-05 12:00"),
        "Kualitas udara sedang (Los Angeles, Juni 2025)": find(34.0, -118.25, "2025-06-13 06:00"),
        "Kebakaran Los Angeles (Januari 2025, hotspot banyak)": find(34.0, -118.25, "2025-01-08 21:00"),
        "Episode asap Agustus 2025 (Santa Barbara)": int(sb["pm25"].idxmax()),
        "Puncak PM2.5 tertinggi di test (Los Angeles, Januari 2025)": int(ok["pm25"].idxmax()),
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


# ====================================================================== grafik
def gauge_fig(v):
    v = max(float(v), 0.0)
    axis_max = float(min(max(60.0, np.ceil(v * 1.25 / 10) * 10), 350.0))
    steps, lo = [], 0.0
    for limit, _, _, _, pale in AQI:
        if lo >= axis_max:
            break
        steps.append({"range": [lo, min(limit, axis_max)], "color": pale})
        lo = limit
    _, color, _, _ = aqi(v)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=v,
        number={"suffix": " µg/m³", "font": {"size": 40, "color": INK}, "valueformat": ".1f"},
        gauge={"axis": {"range": [0, axis_max], "tickcolor": MUTED, "tickfont": {"color": INK}},
               "bar": {"color": color, "thickness": 0.38}, "bgcolor": "#FFFFFF", "borderwidth": 0, "steps": steps}))
    return plot_layout(fig, 250, margin=dict(l=20, r=20, t=20, b=0))


def compare_fig(preds, actual):
    names = MODELS + (["Aktual"] if actual is not None else [])
    vals = [max(preds[n], 0) for n in MODELS] + ([actual] if actual is not None else [])
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[MODEL_COLOR[n] for n in names],
                           text=[f"{v:.1f}" for v in vals], textposition="outside", cliponaxis=False,
                           textfont=dict(size=14, color=INK), width=0.55))
    ymax = max(vals) * 1.3 + 4
    for thr, label in [(12, "Baik / Sedang"), (35.4, "Sedang / Sensitif"), (55.4, "Sensitif / Tidak sehat")]:
        if thr < ymax * 0.95:
            fig.add_hline(y=thr, line_dash="dot", line_color="#9CA3AF", line_width=1,
                          annotation_text=label, annotation_position="top right", annotation_font=dict(size=10, color=MUTED))
    fig.update_yaxes(title="PM2.5 (µg/m³)", range=[0, ymax], gridcolor="#F3F4F6")
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    return plot_layout(fig, 300, showlegend=False, title=dict(text="Perbandingan prediksi tiga model", font=dict(size=15)))


def history_fig(df):
    t = [s[-5:] for s in df["waktu (UTC)"]]
    fig = make_subplots(rows=1, cols=3, specs=[[{"secondary_y": True}] * 3], horizontal_spacing=0.09,
                        subplot_titles=("Aktivitas api", "Suhu dan kelembapan", "Angin"))
    fig.add_trace(go.Bar(x=t, y=df["hotspot_count"], name="Hotspot", marker_color="#EA580C"), 1, 1)
    fig.add_trace(go.Scatter(x=t, y=df["avg_frp"], name="FRP rata-rata (MW)", mode="lines+markers",
                             line=dict(color="#7C2D12", width=2)), 1, 1, secondary_y=True)
    fig.add_trace(go.Scatter(x=t, y=df["temperature_2m"], name="Suhu (°C)", mode="lines+markers",
                             line=dict(color="#DC2626", width=2)), 1, 2)
    fig.add_trace(go.Scatter(x=t, y=df["relative_humidity_2m"], name="Kelembapan (%)", mode="lines+markers",
                             line=dict(color="#2563EB", width=2)), 1, 2, secondary_y=True)
    speed = np.sqrt(df["wind_u"].astype(float) ** 2 + df["wind_v"].astype(float) ** 2)
    fig.add_trace(go.Scatter(x=t, y=speed, name="Kecepatan angin (m/s)", mode="lines+markers", fill="tozeroy",
                             line=dict(color="#0891B2", width=2), fillcolor="rgba(8,145,178,0.15)"), 1, 3)
    fig.update_xaxes(tickfont=dict(size=10, color=INK), gridcolor="#F3F4F6")
    fig.update_yaxes(gridcolor="#F3F4F6", tickfont=dict(size=10, color=INK))
    fig.update_annotations(font=dict(size=13, color=INK))
    plot_layout(fig, 300, legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=11)), margin=dict(l=10, r=10, t=36, b=10))
    return fig


def map_fig(lat, lon):
    pts = list(AREA.keys())
    other = [p for p in pts if p != (lat, lon)]
    trace = go.Scattermap if hasattr(go, "Scattermap") else go.Scattermapbox
    fig = go.Figure()
    fig.add_trace(trace(lat=[p[0] for p in other], lon=[p[1] for p in other], mode="markers",
                        marker=dict(size=11, color="#94A3B8"), text=[AREA[p] for p in other], hoverinfo="text", name="Titik grid lain"))
    fig.add_trace(trace(lat=[lat], lon=[lon], mode="markers", marker=dict(size=20, color="#E8590C"),
                        text=[AREA[(lat, lon)]], hoverinfo="text", name="Lokasi kasus"))
    layout = dict(style="carto-positron", center=dict(lat=37.4, lon=-120.4), zoom=4.5)
    fig.update_layout(map=layout) if hasattr(go, "Scattermap") else fig.update_layout(mapbox=layout)
    return plot_layout(fig, 300, showlegend=False, margin=dict(l=0, r=0, t=0, b=0))


def grouped_bars(val, test, key, title, better):
    short = {"GRU": "GRU", "XGBoost": "XGBoost", "Decision Tree": "Dec. Tree"}
    xs = [short[m] for m in MODELS]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Validation 2024", x=xs, y=[val[m][key] for m in MODELS], marker_color="#FDBA74",
                         text=[f"{val[m][key]:.2f}" for m in MODELS], textposition="outside", cliponaxis=False))
    fig.add_trace(go.Bar(name="Test 2025", x=xs, y=[test[m][key] for m in MODELS], marker_color="#C2410C",
                         text=[f"{test[m][key]:.2f}" for m in MODELS], textposition="outside", cliponaxis=False))
    top = max([val[m][key] for m in MODELS] + [test[m][key] for m in MODELS])
    fig.update_yaxes(range=[0, top * 1.25], gridcolor="#F3F4F6")
    fig.update_traces(textfont=dict(size=11, color=INK))
    return plot_layout(fig, 320, barmode="group", title=dict(text=f"<b>{title}</b><br><sup>{better}</sup>", font=dict(size=14)),
                       legend=dict(orientation="h", y=-0.2, x=0, font=dict(size=11)), margin=dict(l=10, r=10, t=64, b=10))


# ====================================================================== komponen html
def model_card(name, pred, actual):
    pred = max(pred, 0.0)
    color = MODEL_COLOR[name]
    star = "⭐ " if name == "GRU" else ""
    tag = " (model terbaik)" if name == "GRU" else ""
    err = ""
    if actual is not None:
        d = pred - actual
        ec = "#15803D" if abs(d) <= 5 else ("#B45309" if abs(d) <= 15 else "#B91C1C")
        err = f'<div class="err" style="color:{ec}">Selisih vs aktual: {d:+.1f} µg/m³</div>'
    H(f'<div class="mcard" style="border-top:5px solid {color}"><div class="mname">{star}{name}{tag}</div>'
      f'<div class="mval">{pred:.1f} <span class="munit">µg/m³</span></div>{badge(pred)}{err}</div>')


def info_card(title, value, note=""):
    H(f'<div class="card"><div class="card-title">{title}</div><div class="card-value">{value}</div>'
      f'<div class="card-note">{note}</div></div>')


def note(kind, html):
    H(f'<div class="note note-{kind}">{html}</div>')


def section(title, sub=""):
    H(f'<div class="sec">{title}</div>' + (f'<div class="sec-sub">{sub}</div>' if sub else ""))


# ====================================================================== muat model dan data
models = get_models()
pool = get_pool()
F = models["features"]
val_m, test_m, test_full = get_metrics()
H(CSS)

# ====================================================================== sidebar: panel kontrol
with st.sidebar:
    st.markdown("## 🎛️ Panel kontrol")
    st.markdown("**Langkah 1 · Pilih kasus**")
    mode = st.radio("Sumber kasus", ["Contoh siap pakai", "Pilih sendiri"], label_visibility="collapsed")
    if mode == "Contoh siap pakai":
        cases = example_cases()
        label = st.selectbox("Contoh kasus (data test 2025)", list(cases.keys()))
        idx = int(cases[label])
    else:
        grids = sorted(AREA.keys())
        g = st.selectbox("Titik grid", grids, format_func=lambda x: f"{AREA[x]} ({x[0]:.2f}, {x[1]:.2f})")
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

    st.markdown("**Langkah 2 · Coba skenario (opsional)**")
    scenario = st.selectbox("Skenario cepat", SC, label_visibility="collapsed")
    st.caption(SCENARIOS[scenario])
    edit = st.toggle("Ubah nilai riwayat secara manual", value=False,
                     help="Tabel data muncul di bagian bawah halaman Demo dan bisa diedit.")
    if edit:
        st.info("Edit tabel di bagian bawah halaman Demo. Hasil diperbarui otomatis.")
    st.divider()
    with st.expander("Cara pakai (3 langkah)", expanded=False):
        st.markdown("1. Pilih kasus di atas.\n2. Lihat prediksi dan grafik riwayat 24 jam.\n3. Coba skenario atau ubah data, lalu lihat perubahannya.")
    st.caption("Demo akademik. Bukan alat peringatan resmi.")

# ====================================================================== hero
H(f"""<div class="hero"><div class="hero-title">🔥 Prediksi PM2.5 saat Kebakaran Hutan</div>
<div class="hero-sub">Berapa konsentrasi partikel halus (PM2.5) di udara California, dilihat dari api dan cuaca 24 jam terakhir?</div>
<div class="chips"><span class="chip">⭐ Model terbaik: GRU</span><span class="chip">MAE test {test_m['GRU']['MAE']:.2f} µg/m³</span>
<span class="chip">R² test {test_m['GRU']['R2']:.2f}</span><span class="chip">10 titik grid · 2022–2025</span><span class="chip">SDG 3 · Target 3.9</span></div></div>""")

tab_demo, tab_why, tab_eval, tab_about = st.tabs(["🎯 Demo prediksi", "⭐ Kenapa GRU?", "📊 Hasil evaluasi", "ℹ️ Tentang"])

# ====================================================================== TAB DEMO
with tab_demo:
    c_ctx, c_res, c_hist, c_edit = st.container(), st.container(), st.container(), st.container()

    row = pool.loc[idx]
    lat, lon, ts_last = float(row["latitude"]), float(row["longitude"]), row["timestamp"]
    base_hist = pool.loc[idx - 7: idx, inf.EDITABLE].reset_index(drop=True)
    stamps = [ts_last - pd.Timedelta(hours=3 * (7 - i)) for i in range(8)]
    start = apply_scenario(base_hist, scenario)
    start.insert(0, "waktu (UTC)", [t.strftime("%Y-%m-%d %H:%M") for t in stamps])

    with c_edit:
        with st.expander("✏️ Tabel data riwayat 24 jam (klik untuk melihat atau mengubah)", expanded=edit):
            st.caption("Delapan langkah × 3 jam. Baris terakhir adalah waktu yang diprediksi. " +
                       ("Sel bisa diedit." if edit else "Aktifkan \"Ubah nilai riwayat secara manual\" di panel kiri untuk mengedit."))
            edited = st.data_editor(
                start, disabled=True if not edit else ["waktu (UTC)"], hide_index=True, width="stretch", num_rows="fixed",
                key=f"ed_{idx}_{SC.index(scenario)}_{edit}",
                column_config={
                    "hotspot_count": st.column_config.NumberColumn("Hotspot", min_value=0.0, step=1.0, format="%.0f"),
                    "avg_frp": st.column_config.NumberColumn("FRP rata-rata (MW)", min_value=0.0, step=1.0, format="%.1f"),
                    "max_frp": st.column_config.NumberColumn("FRP maks (MW)", min_value=0.0, step=1.0, format="%.1f"),
                    "temperature_2m": st.column_config.NumberColumn("Suhu (°C)", step=0.5, format="%.1f"),
                    "relative_humidity_2m": st.column_config.NumberColumn("Kelembapan (%)", min_value=0.0, max_value=100.0, step=1.0, format="%.0f"),
                    "wind_u": st.column_config.NumberColumn("Angin u (m/s)", step=0.5, format="%.1f"),
                    "wind_v": st.column_config.NumberColumn("Angin v (m/s)", step=0.5, format="%.1f"),
                })

    # ---- hitung prediksi
    base_preds = inf.predict_all(models, inf.complete_window(base_hist, lat, lon, ts_last), F)
    window = inf.complete_window(edited[inf.EDITABLE], lat, lon, ts_last)
    preds = inf.predict_all(models, window, F)
    unchanged = bool(np.allclose(edited[inf.EDITABLE].to_numpy(float), base_hist.to_numpy(float)))
    actual = float(row["pm25"]) if unchanged else None
    if unchanged:
        status, status_note = "Data asli", "Riwayat dari data test 2025"
    elif np.allclose(edited[inf.EDITABLE].to_numpy(float), start[inf.EDITABLE].to_numpy(float)) and scenario != SC[0]:
        status, status_note = "Skenario what-if", scenario
    else:
        status, status_note = "Diubah manual", "Nilai riwayat sudah diedit"

    # ---- konteks
    with c_ctx:
        a, b, c, d_ = st.columns(4)
        with a:
            info_card("Lokasi", AREA.get((lat, lon), "-"), f"({lat:.2f}, {lon:.2f})")
        with b:
            info_card("Waktu yang diprediksi", f"{ts_last:%d %b %Y}", f"{ts_last:%H:%M} UTC")
        with c:
            info_card("Status data", status, status_note)
        with d_:
            if actual is not None:
                info_card("PM2.5 aktual", f"{actual:.1f} µg/m³", f"Kategori: {aqi(actual)[0]}")
            else:
                info_card("PM2.5 aktual", "—", "Tidak ada, karena data diubah (simulasi)")

    # ---- hasil
    with c_res:
        section("Hasil prediksi", "GRU adalah model terbaik. XGBoost dan Decision Tree jadi pembanding.")
        left, right = st.columns([1, 1.3], gap="large")
        with left:
            H('<div class="card-title">⭐ Prediksi GRU (model terbaik)</div>')
            show(gauge_fig(preds["GRU"]))
            H(f'<div style="text-align:center;margin-top:-6px">{badge(preds["GRU"])}</div>')
        with right:
            show(compare_fig(preds, actual))
        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            model_card("GRU", preds["GRU"], actual)
        with m2:
            model_card("XGBoost", preds["XGBoost"], actual)
        with m3:
            model_card("Decision Tree", preds["Decision Tree"], actual)

        st.write("")
        top = max(max(preds[m] for m in MODELS), actual or 0)
        lines = []
        if not unchanged:
            dlt = preds["GRU"] - base_preds["GRU"]
            lines.append(f"<b>Efek perubahan:</b> prediksi GRU berubah dari <b>{base_preds['GRU']:.1f}</b> menjadi <b>{preds['GRU']:.1f}</b> µg/m³ "
                         f"(<b>{dlt:+.1f}</b>). Ini simulasi model, bukan kejadian nyata.")
        else:
            spread = max(preds[m] for m in MODELS) - min(preds[m] for m in MODELS)
            lines.append(f"GRU memprediksi <b>{preds['GRU']:.1f}</b> µg/m³ (<b>{aqi(preds['GRU'])[0]}</b>), aktualnya <b>{actual:.1f}</b> "
                         f"(selisih <b>{preds['GRU'] - actual:+.1f}</b>). Beda antar tiga model sampai <b>{spread:.1f}</b> µg/m³.")
        if top > 55.4:
            note("bad", "<b>Perhatian:</b> kasus ini PM2.5-nya sangat tinggi. Pada episode ekstrem seperti ini ketiga model cenderung menebak "
                        "<b>jauh lebih rendah</b> dari kenyataan (rata-rata kurang 74 sampai 85 µg/m³). Ini keterbatasan model yang dibahas di tab Hasil evaluasi.")
        note("info", "<br>".join(lines))

    # ---- riwayat
    with c_hist:
        section("Kenapa hasilnya begini? Riwayat 24 jam terakhir",
                "Model membaca delapan langkah (3 jam per langkah) data api dan cuaca di lokasi ini.")
        show(history_fig(edited))
        gm, gx = st.columns([1.1, 1], gap="large")
        with gm:
            H('<div class="card-title">Lokasi di peta (titik oranye = lokasi kasus ini)</div>')
            show(map_fig(lat, lon))
        with gx:
            H('<div class="card-title">Cara membaca grafik</div>')
            note("info",
                 "<b>Aktivitas api:</b> batang oranye = jumlah hotspot satelit, garis cokelat = kekuatan api (FRP).<br>"
                 "<b>Suhu dan kelembapan:</b> udara panas dan kering membuat api mudah menyebar.<br>"
                 "<b>Angin:</b> angin kencang menyebarkan asap, angin tenang membuat asap menumpuk.<br>"
                 "<b>Langkah terakhir (paling kanan)</b> adalah waktu yang diprediksi. Model membaca ke-8 langkah ini sekaligus.")

# ====================================================================== TAB KENAPA GRU
with tab_why:
    section("Kenapa GRU dipilih sebagai model terbaik?", "Empat alasan, lalu catatan jujur di bawahnya.")
    r1, r2, r3, r4 = st.columns(4, gap="medium")
    reasons = [
        ("🏆", "Terbaik di dua periode", "Skor terbaik di validation 2024 <b>dan</b> test 2025 pada MAE, RMSE, dan R². Konsisten, bukan kebetulan satu split."),
        ("🔒", "Dipilih tanpa melihat test", "GRU sudah unggul di validation sebelum test dibuka. Test hanya dipakai sekali untuk menilai."),
        ("⏱️", "Cocok dengan datanya", "PM2.5 dipengaruhi api dan angin beberapa jam sebelumnya. GRU membaca urutan 24 jam langsung."),
        ("🎯", "Paling sedikit meleset besar", f"RMSE test terendah ({test_m['GRU']['RMSE']:.2f} vs {test_m['XGBoost']['RMSE']:.2f} XGBoost), jadi kesalahan besar paling kecil."),
    ]
    for col, (ic, ttl, body) in zip([r1, r2, r3, r4], reasons):
        with col:
            H(f'<div class="card"><div style="font-size:1.6rem">{ic}</div><div class="mname" style="margin:4px 0">{ttl}</div>'
              f'<div class="card-note" style="color:{INK}">{body}</div></div>')

    section("Perbandingan skor", "Validation 2024 dibanding Test 2025. MAE dan RMSE: makin kecil makin baik. R²: makin besar makin baik.")
    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        show(grouped_bars(val_m, test_m, "MAE", "MAE (µg/m³)", "kecil lebih baik"))
    with g2:
        show(grouped_bars(val_m, test_m, "RMSE", "RMSE (µg/m³)", "kecil lebih baik"))
    with g3:
        show(grouped_bars(val_m, test_m, "R2", "R²", "besar lebih baik"))

    tbl = pd.DataFrame({m: {"MAE val": val_m[m]["MAE"], "RMSE val": val_m[m]["RMSE"], "R² val": val_m[m]["R2"],
                            "MAE test": test_m[m]["MAE"], "RMSE test": test_m[m]["RMSE"], "R² test": test_m[m]["R2"]} for m in MODELS}).T
    st.dataframe(tbl.round(3), width="stretch")

    tt = test_full["waktu_training_detik"]
    ti = test_full["waktu_inferensi_test_detik"]
    section("Biaya dan catatan jujur")
    k1, k2 = st.columns(2, gap="medium")
    with k1:
        note("warn", f"<b>GRU menang tipis.</b> MAE test GRU {test_m['GRU']['MAE']:.3f} vs XGBoost {test_m['XGBoost']['MAE']:.3f}. "
                     f"GRU juga jauh lebih mahal: training {tt['GRU']:.0f} detik vs {tt['XGBoost']:.1f} detik (XGBoost), dan inferensi sekitar "
                     f"{ti['GRU'] / ti['XGBoost']:.0f} kali lebih lambat. Kalau butuh model ringan, XGBoost alternatif yang masuk akal.")
    with k2:
        note("bad", "<b>Semua model masih lemah di episode ekstrem.</b> Saat PM2.5 di atas 55 µg/m³, prediksi rata-rata kurang 74 sampai 85 µg/m³. "
                    "Fitur kebakaran (hotspot dan FRP) juga tidak terbukti menambah skor pada data ini (ablasi di laporan). Model belum layak sebagai sistem peringatan.")

# ====================================================================== TAB EVALUASI
with tab_eval:
    section("Hasil evaluasi di test set 2025", "Test set dipakai sekali. Semua model dinilai pada 29.130 baris yang sama.")
    e1, e2, e3, e4 = st.columns(4, gap="medium")
    with e1:
        info_card("MAE GRU", f"{test_m['GRU']['MAE']:.2f}", "µg/m³ · metrik utama")
    with e2:
        info_card("RMSE GRU", f"{test_m['GRU']['RMSE']:.2f}", "µg/m³ · sensitif ke lonjakan")
    with e3:
        info_card("R² GRU", f"{test_m['GRU']['R2']:.2f}", "variasi yang dijelaskan")
    with e4:
        info_card("Data uji", "29.130", "baris, 10 titik grid, 2025")

    st.write("")
    sub1, sub2, sub3, sub4, sub5 = st.tabs(["Prediksi vs aktual", "Confusion matrix", "Episode puncak", "Kesalahan per tingkat PM2.5", "Fitur dan model"])
    with sub1:
        st.markdown("Titik di dekat garis merah artinya prediksi akurat. Titik dengan nilai aktual tinggi yang jatuh jauh di bawah garis adalah episode asap yang dilewatkan model.")
        st.image(str(FIG_DIR / "test_actual_vs_predicted.png"), width="stretch")
    with sub2:
        note("info", "Nilai PM2.5 dikelompokkan ke kategori kualitas udara. Akurasi kategori sekitar 85%, tetapi hampir semuanya dari kategori Baik. "
                     "Kategori Sangat tidak sehat tidak pernah tertebak benar (0 dari 48).")
        st.image(str(FIG_DIR / "test_confusion_matrix_aqi.png"), width="stretch")
    with sub3:
        note("bad", "Pada puncak 328,8 µg/m³ (Los Angeles, 10 Januari 2025) ketiga model hanya menebak di bawah 40 µg/m³.")
        st.image(str(FIG_DIR / "test_peak_episode.png"), width="stretch")
    with sub4:
        st.markdown("Rata-rata (prediksi − aktual). Angka negatif berarti model menebak terlalu rendah. Makin tinggi PM2.5, makin besar kesalahannya.")
        bias = pd.DataFrame({
            "Jumlah baris": [22703, 5686, 493, 248],
            "MAE GRU": [2.75, 7.52, 17.64, 78.66], "MAE XGBoost": [3.06, 6.14, 19.66, 84.96], "MAE Decision Tree": [3.22, 7.61, 18.67, 75.94],
            "Bias GRU": [1.0, -3.2, -17.6, -78.7], "Bias XGBoost": [2.1, -3.5, -19.6, -85.0], "Bias Decision Tree": [1.8, -2.7, -16.9, -74.3],
        }, index=["≤ 12 (Baik)", "12 – 35,4 (Sedang)", "35,4 – 55,4 (Sensitif)", "> 55,4 (Tidak sehat)"])
        st.dataframe(bias, width="stretch")
    with sub5:
        st.markdown("**Perbandingan tiga model** (skor, waktu training, dan waktu inferensi) dan **fitur terpenting**.")
        st.image(str(FIG_DIR / "test_model_comparison.png"), width="stretch")
        st.image(str(FIG_DIR / "test_feature_importance.png"), width="stretch")

# ====================================================================== TAB TENTANG
with tab_about:
    section("Alur proyek", "Dari data mentah sampai demo ini.")
    p = st.columns(5, gap="small")
    flow = [("1 · Data", "NASA FIRMS (api) + Open-Meteo CAMS/ERA5 (PM2.5, cuaca). 97.370 baris, 10 titik, 3 jam sekali."),
            ("2 · Fitur", "55 fitur: api, cuaca, jam, bulan, lag 1–7, rata-rata 24 jam. Tanpa PM2.5 masa lalu."),
            ("3 · Split", "Kronologis: train 2022–2023, validation 2024, test 2025."),
            ("4 · Model", "Decision Tree, XGBoost, GRU (128 unit, 59.457 parameter), dituning di validation."),
            ("5 · Evaluasi", "MAE, RMSE, R² di test 2025, lalu analisis kesalahan dan satu iterasi.")]
    for col, (t, b) in zip(p, flow):
        with col:
            H(f'<div class="card"><div class="mname" style="color:#C2410C">{t}</div><div class="card-note" style="color:{INK};margin-top:6px">{b}</div></div>')

    st.write("")
    a1, a2 = st.columns(2, gap="large")
    with a1:
        section("Input model")
        st.markdown("- **Riwayat 8 langkah (24 jam):** jumlah hotspot, FRP rata-rata dan maksimum, suhu, kelembapan, komponen angin (u dan v).\n"
                    "- **Konteks:** lokasi (lintang, bujur) dan waktu (jam, bulan).\n"
                    "- **GRU** membaca 14 fitur per langkah. **XGBoost dan Decision Tree** memakai 55 fitur tabular yang dihitung dari riwayat yang sama.\n"
                    "- **Output:** PM2.5 (µg/m³) di langkah terakhir.")
        section("Kategori kualitas udara")
        rows = "".join(f'<div style="display:flex;align-items:center;gap:10px;margin:4px 0"><span class="badge" style="background:{c};color:{t};min-width:200px;text-align:center">{n}</span>'
                        f'<span style="color:{INK}">{("≤ " + str(l)) if l != float("inf") else "> 150,4"} µg/m³</span></div>'
                        for l, n, c, t, _ in AQI)
        H(f'<div>{rows}</div>')
    with a2:
        section("Keterbatasan")
        st.markdown("- Hanya **10 titik grid** di California dan sekitar 3,3 tahun data.\n"
                    "- PM2.5 berasal dari **reanalysis** (estimasi model), bukan sensor di lapangan.\n"
                    "- Model **menebak terlalu rendah** pada episode asap tebal.\n"
                    "- Hasil **what-if** adalah simulasi model, bukan prediksi kejadian nyata.\n"
                    "- Ini demo akademik, **bukan** alat peringatan atau dasar keputusan kesehatan.")
        section("Tautan")
        st.markdown("- Kode dan laporan lengkap: [GitHub](https://github.com/Achmad-Wildan-M/wildfire-pm25-prediction)\n"
                    "- Proyek mata kuliah Data Science, Kelompok 12, Politeknik Negeri Madiun.")

st.caption("Prediksi hanya untuk demonstrasi akademik. Data: NASA FIRMS dan Open-Meteo (CAMS + ERA5), California 2022–2025.")
