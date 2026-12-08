"""
Dashboard Prediksi Hotspot Kalimantan — Streamlit
===================================================
Jalankan: streamlit run app.py
"""

import os
import tempfile
import numpy as np
import pandas as pd
import requests
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from xgboost import XGBClassifier, XGBRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

st.set_page_config(
    page_title="Prediksi Hotspot Kalimantan",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# STYLING
# ---------------------------------------------------------------------------

st.markdown("""
<style>
.main-header {
    background: linear-gradient(120deg, #7f1d1d 0%, #c2410c 50%, #ea580c 100%);
    padding: 1.75rem 2rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 24px rgba(194, 65, 12, 0.25);
}
.main-header h1 { margin: 0; font-size: 1.9rem; }
.main-header p { margin: 0.25rem 0 0 0; opacity: 0.9; font-size: 0.95rem; }

.metric-card {
    background: var(--background-color, #1e1e1e0d);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    border-left: 5px solid #ea580c;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.metric-card h3 { margin: 0; font-size: 0.85rem; opacity: 0.75; font-weight: 600; }
.metric-card .value { font-size: 1.8rem; font-weight: 700; margin: 0.15rem 0; }
.metric-card .badge {
    display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px;
    font-size: 0.75rem; font-weight: 700; color: white;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>🔥 Dashboard Prediksi Hotspot Kalimantan</h1>
    <p>Prediksi jumlah titik panas HARI INI per provinsi — XGBoost · LightGBM · CatBoost (Hurdle Model Ensemble)</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# KONSTANTA
# ---------------------------------------------------------------------------

PROVINSI_CENTROIDS = {
    "Kalimantan Barat": (-0.5, 109.5),
    "Kalimantan Tengah": (-1.8, 113.4),
    "Kalimantan Selatan": (-3.0, 115.3),
    "Kalimantan Timur": (0.5, 116.5),
    "Kalimantan Utara": (3.1, 116.9),
}

BASE_FEATURE_COLS = [
    "temp_max", "humidity_mean", "rain_sum", "wind_max",
    "hotspot_lag_1", "hotspot_lag_2", "hotspot_lag_3", "hotspot_lag_7",
    "hotspot_roll_mean_7", "rain_roll_sum_7", "rain_roll_sum_14", "rain_roll_sum_30",
    "cdd", "temp_roll_mean_7", "humidity_roll_mean_7", "ffmc_approx", "dryness_score",
    "month", "day_of_year",
]
# "oni" SELALU disertakan karena model kamu dilatih dengan fitur ONI (sudah dikonfirmasi
# dari error "expected oni in input data" sebelumnya). Nilainya diambil LIVE dari oni.csv
# lewat get_latest_oni(), bukan dari kolom di dataset histori -- jadi tidak perlu dicek
# apakah kolom 'oni' ada di df_history atau tidak.


def get_feature_cols(df_history: pd.DataFrame):
    feature_cols = BASE_FEATURE_COLS + ["oni"]
    return feature_cols, feature_cols + ["provinsi"]


def risk_level(value: float):
    """Label & warna level risiko berdasarkan prediksi jumlah hotspot."""
    if value < 3:
        return "Rendah", "#22c55e"
    elif value < 10:
        return "Sedang", "#eab308"
    elif value < 25:
        return "Tinggi", "#f97316"
    else:
        return "Ekstrem", "#ef4444"


ONI_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oni.csv")

GEOJSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gadm41_IDN_1.json")

KALIMANTAN_PROVINCES = set(PROVINSI_CENTROIDS.keys())

# Beberapa nama field yang umum dipakai GADM/shapefile Indonesia untuk nama provinsi
CANDIDATE_NAME_KEYS = ["NAME_1", "Provinsi", "PROVINSI", "provinsi", "nama_provi", "WADMPR"]


@st.cache_data
def load_kalimantan_geojson(path: str, _mtime: float):
    """
    Load GeoJSON GADM Level 1 (seluruh Indonesia), filter ke 5 provinsi Kalimantan,
    dan deteksi otomatis field nama provinsinya. Return (geojson_dict, name_key) atau
    (None, None) kalau file tidak ada / format tidak dikenali.

    Parameter `_mtime` (waktu modifikasi file) ikut jadi bagian cache key, supaya kalau
    file ditambah/diganti, Streamlit otomatis re-load alih-alih pakai cache lama
    (st.cache_data men-cache berdasarkan argumen fungsi, bukan isi file di disk).
    """
    import json

    with open(path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    if "features" not in gj or not gj["features"]:
        return None, None

    sample_props = gj["features"][0].get("properties", {})
    name_key = next((k for k in CANDIDATE_NAME_KEYS if k in sample_props), None)
    if name_key is None:
        return None, None

    # GADM kadang menulis nama provinsi TANPA SPASI (mis. "KalimantanBarat"), beda
    # dengan nama yang dipakai di dataset ("Kalimantan Barat"). Normalisasi: hilangkan
    # spasi + lowercase sebelum dibandingkan, lalu timpa nilainya dengan nama kanonik
    # kita supaya cocok dengan kolom "provinsi" di pred_df.
    def _normalize(s):
        return str(s).replace(" ", "").lower()

    norm_to_canonical = {_normalize(p): p for p in KALIMANTAN_PROVINCES}

    filtered_features = []
    for feat in gj["features"]:
        raw_name = feat.get("properties", {}).get(name_key)
        canonical = norm_to_canonical.get(_normalize(raw_name))
        if canonical is not None:
            feat["properties"][name_key] = canonical  # timpa dgn nama kanonik (dgn spasi)
            filtered_features.append(feat)

    if not filtered_features:
        return None, None

    filtered_gj = {"type": "FeatureCollection", "features": filtered_features}
    return filtered_gj, name_key



@st.cache_data
def get_latest_oni(oni_path: str, target_date: pd.Timestamp):
    """
    Membaca oni.csv langsung dari disk dan mengambil nilai ONI untuk bulan
    target_date (atau nilai terbaru yang tersedia jika bulan berjalan belum ada).
    Mendukung beberapa format umum oni.csv:
      - Kolom tanggal ('tanggal'/'date') + 'oni'/'anom'/'value'
      - Kolom 'year'/'yr' & 'month'/'mon'/'seas' + 'oni'/'anom'
    """
    if not os.path.exists(oni_path):
        return None, None

    df_oni = pd.read_csv(oni_path)
    cols_lower = {c.lower().strip(): c for c in df_oni.columns}

    val_col = None
    for candidate in ["oni", "anom", "oni_value", "value", "total"]:
        if candidate in cols_lower:
            val_col = cols_lower[candidate]
            break
    if val_col is None:
        num_cols = df_oni.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            return None, None
        val_col = num_cols[-1]

    df_oni[val_col] = pd.to_numeric(df_oni[val_col], errors="coerce")
    df_oni = df_oni.dropna(subset=[val_col]).copy()

    date_col = None
    for candidate in ["tanggal", "date", "time", "period"]:
        if candidate in cols_lower:
            date_col = cols_lower[candidate]
            break

    if date_col is not None:
        df_oni["_dt"] = pd.to_datetime(df_oni[date_col], errors="coerce")
        df_oni = df_oni.dropna(subset=["_dt"]).sort_values("_dt")
        match = df_oni[
            (df_oni["_dt"].dt.year == target_date.year)
            & (df_oni["_dt"].dt.month == target_date.month)
        ]
        if not match.empty:
            row = match.iloc[-1]
            return float(row[val_col]), row["_dt"].strftime("%Y-%m")
        row = df_oni.iloc[-1]
        return float(row[val_col]), row["_dt"].strftime("%Y-%m")

    year_col = next((cols_lower[c] for c in ["year", "yr"] if c in cols_lower), None)
    month_col = next((cols_lower[c] for c in ["month", "mon"] if c in cols_lower), None)

    if year_col and month_col:
        df_oni["_yr"] = pd.to_numeric(df_oni[year_col], errors="coerce")
        df_oni["_mo"] = pd.to_numeric(df_oni[month_col], errors="coerce")
        df_oni = df_oni.dropna(subset=["_yr", "_mo"]).sort_values(["_yr", "_mo"])
        match = df_oni[
            (df_oni["_yr"] == target_date.year) & (df_oni["_mo"] == target_date.month)
        ]
        if not match.empty:
            row = match.iloc[-1]
            return float(row[val_col]), f"{int(row['_yr'])}-{int(row['_mo']):02d}"
        row = df_oni.iloc[-1]
        return float(row[val_col]), f"{int(row['_yr'])}-{int(row['_mo']):02d}"

    return float(df_oni[val_col].iloc[-1]), "baris terakhir"


# ---------------------------------------------------------------------------
# FEATURE ENGINEERING (sama seperti di notebook training)
# ---------------------------------------------------------------------------

def ffmc_approx(temp, rh, rain, wind, ffmc_prev=85.0):
    mo = 147.2 * (101.0 - ffmc_prev) / (59.5 + ffmc_prev)
    if rain > 0.5:
        rf = rain - 0.5
        if rf > 0:
            mo = mo + 42.5 * rf * np.exp(-100.0 / (251.0 - mo)) * (1 - np.exp(-6.93 / rf))
        mo = min(mo, 250.0)
    ed = 0.942 * (rh ** 0.679) + 11.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1 - np.exp(-0.115 * rh))
    ew = 0.618 * (rh ** 0.753) + 10.0 * np.exp((rh - 100.0) / 10.0) + 0.18 * (21.1 - temp) * (1 - np.exp(-0.115 * rh))
    if mo > ed:
        ko = 0.424 * (1 - (rh / 100.0) ** 1.7) + 0.0694 * (wind ** 0.5) * (1 - (rh / 100.0) ** 8)
        kd = ko * 0.581 * np.exp(0.0365 * temp)
        m = ed + (mo - ed) * (10 ** (-kd))
    elif mo < ew:
        k1 = 0.424 * (1 - ((100.0 - rh) / 100.0) ** 1.7) + 0.0694 * (wind ** 0.5) * (1 - ((100.0 - rh) / 100.0) ** 8)
        kw = k1 * 0.581 * np.exp(0.0365 * temp)
        m = ew - (ew - mo) * (10 ** (-kw))
    else:
        m = mo
    ffmc = 59.5 * (250.0 - m) / (147.2 + m)
    return float(np.clip(ffmc, 0, 101))


def compute_ffmc_series(temps, rhs, rains, winds):
    out = []
    prev = 85.0
    for t, rh, r, w in zip(temps, rhs, rains, winds):
        val = ffmc_approx(t, rh, r, w, prev)
        out.append(val)
        prev = val
    return out


def add_engineered_features(g: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan CDD, rolling 14/30, FFMC approx, dryness score ke satu provinsi."""
    g = g.sort_values("tanggal").copy()

    is_dry = (g["rain_sum"] < 1.0).astype(int)
    cdd = np.zeros(len(g), dtype=int)
    streak = 0
    for i, dry in enumerate(is_dry.values):
        streak = streak + 1 if dry else 0
        cdd[i] = streak
    g["cdd"] = cdd

    g["rain_roll_sum_14"] = g["rain_sum"].rolling(14, min_periods=1).sum()
    g["rain_roll_sum_30"] = g["rain_sum"].rolling(30, min_periods=1).sum()
    g["temp_roll_mean_7"] = g["temp_max"].rolling(7, min_periods=1).mean()
    g["humidity_roll_mean_7"] = g["humidity_mean"].rolling(7, min_periods=1).mean()

    g["ffmc_approx"] = compute_ffmc_series(
        g["temp_max"].values, g["humidity_mean"].values, g["rain_sum"].values, g["wind_max"].values
    )
    g["dryness_score"] = (g["ffmc_approx"] / 100.0) * (1 + np.log1p(g["cdd"]))
    return g


@st.cache_data
def load_and_prepare_history(file) -> pd.DataFrame:
    df = pd.read_csv(file, parse_dates=["tanggal"])
    df = df.sort_values(["provinsi", "tanggal"]).reset_index(drop=True)

    required_engineered = ["cdd", "rain_roll_sum_14", "rain_roll_sum_30",
                            "temp_roll_mean_7", "humidity_roll_mean_7",
                            "ffmc_approx", "dryness_score"]
    if not all(c in df.columns for c in required_engineered):
        parts = []
        for prov, g in df.groupby("provinsi"):
            g = add_engineered_features(g)
            g["provinsi"] = prov  # pastikan kolom provinsi tidak hilang (perilaku pandas baru)
            parts.append(g)
        df = pd.concat(parts, ignore_index=True)

    return df


def get_today_forecast(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max",
        "timezone": "Asia/Jakarta",
        "forecast_days": 1,
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    d = r.json()["daily"]
    return {
        "temp_max": d["temperature_2m_max"][0],
        "humidity_mean": d["relative_humidity_2m_mean"][0],
        "rain_sum": d["precipitation_sum"][0],
        "wind_max": d["wind_speed_10m_max"][0],
    }


def build_today_features(df_history: pd.DataFrame, oni_value=None) -> pd.DataFrame:
    today = pd.Timestamp.now(tz="Asia/Jakarta").normalize().tz_localize(None)
    rows = []
    for provinsi, (lat, lon) in PROVINSI_CENTROIDS.items():
        g = df_history[df_history["provinsi"] == provinsi].sort_values("tanggal")
        if g.empty:
            st.warning(f"Tidak ada histori untuk {provinsi}, dilewati.")
            continue
        last = g.iloc[-1]
        weather_today = get_today_forecast(lat, lon)

        row = {
            "provinsi": provinsi,
            "temp_max": weather_today["temp_max"],
            "humidity_mean": weather_today["humidity_mean"],
            "rain_sum": weather_today["rain_sum"],
            "wind_max": weather_today["wind_max"],
            "hotspot_lag_1": last["hotspot_count"],
            "hotspot_lag_2": g.iloc[-2]["hotspot_count"] if len(g) >= 2 else 0.0,
            "hotspot_lag_3": g.iloc[-3]["hotspot_count"] if len(g) >= 3 else 0.0,
            "hotspot_lag_7": g.iloc[-7]["hotspot_count"] if len(g) >= 7 else 0.0,
            "hotspot_roll_mean_7": g["hotspot_count"].tail(7).mean(),
            "rain_roll_sum_7": g["rain_sum"].tail(6).sum() + weather_today["rain_sum"],
            "rain_roll_sum_14": g["rain_sum"].tail(13).sum() + weather_today["rain_sum"],
            "rain_roll_sum_30": g["rain_sum"].tail(29).sum() + weather_today["rain_sum"],
            "temp_roll_mean_7": (g["temp_max"].tail(6).sum() + weather_today["temp_max"]) / 7,
            "humidity_roll_mean_7": (g["humidity_mean"].tail(6).sum() + weather_today["humidity_mean"]) / 7,
            "month": today.month,
            "day_of_year": today.dayofyear,
        }
        recent_rain = list(g["rain_sum"].tail(30).values) + [weather_today["rain_sum"]]
        cdd = 0
        for r in reversed(recent_rain):
            if r < 1.0:
                cdd += 1
            else:
                break
        row["cdd"] = cdd
        prev_ffmc = g["ffmc_approx"].iloc[-1] if "ffmc_approx" in g.columns else 85.0
        row["ffmc_approx"] = ffmc_approx(
            weather_today["temp_max"], weather_today["humidity_mean"],
            weather_today["rain_sum"], weather_today["wind_max"], prev_ffmc,
        )
        row["dryness_score"] = (row["ffmc_approx"] / 100.0) * (1 + np.log1p(cdd))
        if oni_value is not None:
            row["oni"] = oni_value  # nilai ONI live dari oni.csv (lebih update daripada histori)
        elif "oni" in g.columns and g["oni"].notna().any():
            row["oni"] = g["oni"].dropna().iloc[-1]  # fallback: nilai ONI terakhir di histori
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Memuat model...")
def load_models(xgb_clf_bytes, xgb_reg_bytes, lgb_bytes, cb_clf_bytes, cb_reg_bytes):
    """
    Semua argumen adalah bytes mentah (bukan objek UploadedFile), supaya
    caching Streamlit stabil dan file bisa ditulis ulang ke disk tanpa
    masalah posisi pointer stream.

    XGBoost pakai format native JSON (save_model/load_model) -- BUKAN pickle --
    karena pickle XGBoost tidak portable lintas OS (Colab/Linux vs Windows).
    """
    xgb_clf_path = tempfile_from_bytes(xgb_clf_bytes, ".json")
    xgb_reg_path = tempfile_from_bytes(xgb_reg_bytes, ".json")
    clf_x = XGBClassifier()
    clf_x.load_model(xgb_clf_path)
    reg_x = XGBRegressor()
    reg_x.load_model(xgb_reg_path)

    lgb_bundle = joblib.load(tempfile_from_bytes(lgb_bytes, ".pkl"))

    cb_clf_path = tempfile_from_bytes(cb_clf_bytes, ".cbm")
    cb_reg_path = tempfile_from_bytes(cb_reg_bytes, ".cbm")
    clf_c = CatBoostClassifier()
    clf_c.load_model(cb_clf_path)
    reg_c = CatBoostRegressor()
    reg_c.load_model(cb_reg_path)

    return {
        "xgb_clf": clf_x, "xgb_reg": reg_x,
        "lgb_clf": lgb_bundle["clf"], "lgb_reg": lgb_bundle["reg"],
        "cb_clf": clf_c, "cb_reg": reg_c,
    }


def tempfile_from_bytes(data: bytes, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        return tmp.name


def predict_hurdle(clf, reg, X):
    p = clf.predict_proba(X)[:, 1]
    mag = np.clip(reg.predict(X), 0, None)
    return p * mag


def run_prediction(models, X_today, prov_categories, feature_cols_with_cat):
    X = X_today.copy()
    X["provinsi"] = X["provinsi"].astype(pd.CategoricalDtype(categories=prov_categories))
    X = X[feature_cols_with_cat]

    pred_xgb = predict_hurdle(models["xgb_clf"], models["xgb_reg"], X)
    pred_lgb = predict_hurdle(models["lgb_clf"], models["lgb_reg"], X)
    pred_cb = predict_hurdle(models["cb_clf"], models["cb_reg"], X)
    pred_ens = (pred_xgb + pred_lgb + pred_cb) / 3.0

    out = X_today[["provinsi"]].copy()
    out["pred_xgboost"] = pred_xgb
    out["pred_lightgbm"] = pred_lgb
    out["pred_catboost"] = pred_cb
    out["pred_ensemble"] = pred_ens
    out["lat"] = out["provinsi"].map(lambda p: PROVINSI_CENTROIDS[p][0])
    out["lon"] = out["provinsi"].map(lambda p: PROVINSI_CENTROIDS[p][1])
    return out


# ---------------------------------------------------------------------------
# UI — SIDEBAR
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("📂 1. Upload Model")
    xgb_clf_file = st.file_uploader("XGBoost Classifier (.json)", type=["json"])
    xgb_reg_file = st.file_uploader("XGBoost Regressor (.json)", type=["json"])
    lgb_file = st.file_uploader("Model LightGBM (.pkl)", type=["pkl"])
    cb_clf_file = st.file_uploader("CatBoost Classifier (.cbm)", type=["cbm"])
    cb_reg_file = st.file_uploader("CatBoost Regressor (.cbm)", type=["cbm"])

    st.header("📊 2. Upload Data Histori")
    st.caption("dataset_kalimantan_ready.csv (atau versi dengan fitur tambahan).")
    history_file = st.file_uploader("Dataset histori (.csv)", type=["csv"])

    st.divider()
    run_button = st.button("🔮 Prediksi Hari Ini", type="primary", use_container_width=True)

if not all([xgb_clf_file, xgb_reg_file, lgb_file, cb_clf_file, cb_reg_file, history_file]):
    st.info("⬅️ Upload semua file model dan dataset histori di sidebar untuk mulai.")
    st.stop()

df_history = load_and_prepare_history(history_file)
prov_categories = df_history["provinsi"].astype("category").cat.categories

tab1, tab2, tab3 = st.tabs(["📊 Prediksi Hari Ini", "🗺️ Peta Interaktif", "📈 Histori & Eksplorasi"])

# ---------------------------------------------------------------------------
# JALANKAN PREDIKSI (dipakai bersama oleh tab1 & tab2)
# ---------------------------------------------------------------------------

if run_button:
    with st.spinner("Mengambil forecast cuaca & menjalankan model..."):
        try:
            models = load_models(
                xgb_clf_file.getvalue(), xgb_reg_file.getvalue(),
                lgb_file.getvalue(),
                cb_clf_file.getvalue(), cb_reg_file.getvalue(),
            )
            today_ts = pd.Timestamp.now(tz="Asia/Jakarta").normalize().tz_localize(None)
            oni_value, oni_period = get_latest_oni(ONI_FILE_PATH, today_ts)
            X_today = build_today_features(df_history, oni_value)
            if X_today.empty:
                st.session_state["pred_df"] = None
                st.error("Tidak ada data histori yang valid untuk membangun fitur hari ini.")
            else:
                feature_cols, feature_cols_with_cat = get_feature_cols(df_history)
                pred_df = run_prediction(models, X_today, prov_categories, feature_cols_with_cat)
                st.session_state["pred_df"] = pred_df
                st.session_state["pred_date"] = pd.Timestamp.now(tz="Asia/Jakarta").strftime("%d %B %Y")
                st.session_state["oni_value"] = oni_value
                st.session_state["oni_period"] = oni_period
        except Exception as e:
            st.session_state["pred_df"] = None
            st.error(f"Terjadi error saat prediksi: {e}")
            st.exception(e)

pred_df = st.session_state.get("pred_df")
pred_date = st.session_state.get("pred_date")
oni_value = st.session_state.get("oni_value")
oni_period = st.session_state.get("oni_period")

# ---------------------------------------------------------------------------
# TAB 1 — PREDIKSI HARI INI
# ---------------------------------------------------------------------------

with tab1:
    if pred_df is None:
        st.write("Klik tombol **Prediksi Hari Ini** di sidebar untuk menjalankan.")
    else:
        oni_info = f" | ONI: **{oni_value:.2f}** (periode: {oni_period})" if oni_value is not None else ""
        st.success(f"Prediksi untuk **{pred_date}**{oni_info}")

        # --- Kartu metrik per provinsi ---
        cols = st.columns(len(pred_df))
        for col, (_, row) in zip(cols, pred_df.iterrows()):
            label, color = risk_level(row["pred_ensemble"])
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{row['provinsi']}</h3>
                    <div class="value">{row['pred_ensemble']:.1f}</div>
                    <span class="badge" style="background:{color};">{label}</span>
                </div>
                """, unsafe_allow_html=True)

        st.write("")
        col1, col2 = st.columns([2, 1])
        with col1:
            fig = px.bar(
                pred_df.sort_values("pred_ensemble", ascending=True),
                x="pred_ensemble", y="provinsi", orientation="h",
                title="Prediksi Jumlah Hotspot Hari Ini (Ensemble)",
                labels={"pred_ensemble": "Prediksi Hotspot", "provinsi": "Provinsi"},
                color="pred_ensemble", color_continuous_scale="OrRd", text_auto=".1f",
            )
            fig.update_layout(coloraxis_showscale=False, height=380)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            st.dataframe(
                pred_df[["provinsi", "pred_xgboost", "pred_lightgbm", "pred_catboost", "pred_ensemble"]].style.format({
                    "pred_xgboost": "{:.2f}", "pred_lightgbm": "{:.2f}",
                    "pred_catboost": "{:.2f}", "pred_ensemble": "{:.2f}",
                }),
                use_container_width=True, hide_index=True,
            )

# ---------------------------------------------------------------------------
# TAB 2 — PETA INTERAKTIF
# ---------------------------------------------------------------------------

with tab2:
    if pred_df is None:
        st.write("Jalankan prediksi dulu di tab **Prediksi Hari Ini** untuk melihat peta.")
    else:
        st.caption("Warna merepresentasikan prediksi jumlah hotspot (ensemble). Scroll untuk zoom, drag untuk geser, hover untuk detail.")

        plot_df = pred_df.copy()
        plot_df["risk_label"] = plot_df["pred_ensemble"].apply(lambda v: risk_level(v)[0])

        if os.path.exists(GEOJSON_PATH):
            geojson_kalimantan, geojson_name_key = load_kalimantan_geojson(
                GEOJSON_PATH, os.path.getmtime(GEOJSON_PATH)
            )
        else:
            geojson_kalimantan, geojson_name_key = None, None

        # Plotly >= 5.24 mengganti trace Mapbox -> trace Map (MapLibre, tanpa token).
        # Versi lebih baru lagi sudah membuang varian "_mapbox" sepenuhnya, jadi deteksi otomatis:
        use_new_map_api = hasattr(px, "choropleth_map")

        if geojson_kalimantan is not None:
            # --- CHOROPLETH: warna mengisi seluruh wilayah provinsi sesuai batas asli ---
            if use_new_map_api:
                choropleth_fn = px.choropleth_map
                style_kwarg = {"map_style": "open-street-map"}
            else:
                choropleth_fn = px.choropleth_mapbox
                style_kwarg = {"mapbox_style": "open-street-map"}

            fig_map = choropleth_fn(
                plot_df,
                geojson=geojson_kalimantan,
                locations="provinsi",
                featureidkey=f"properties.{geojson_name_key}",
                color="pred_ensemble",
                color_continuous_scale="OrRd",
                zoom=4.4,
                center={"lat": -0.5, "lon": 113.5},
                opacity=0.75,
                hover_name="provinsi",
                hover_data={
                    "pred_xgboost": ":.2f", "pred_lightgbm": ":.2f",
                    "pred_catboost": ":.2f", "pred_ensemble": ":.2f",
                    "risk_label": True,
                },
                height=560,
                **style_kwarg,
            )
            fig_map.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                coloraxis_colorbar=dict(title="Prediksi<br>Hotspot"),
            )
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            # --- FALLBACK: bubble map di titik tengah provinsi (tanpa file batas wilayah) ---
            if not os.path.exists(GEOJSON_PATH):
                st.info(
                    f"📍 File `{os.path.basename(GEOJSON_PATH)}` tidak ditemukan di `{os.path.dirname(GEOJSON_PATH)}`. "
                    "Download dari [gadm.org](https://gadm.org/download_country.html) "
                    "(Indonesia, level 1, format GeoJSON) dan taruh di folder yang sama dengan app.py. "
                    "Peta sementara pakai bubble di titik tengah provinsi."
                )
            else:
                # File ADA tapi gagal diproses -- kasih tau detail penyebabnya utk debugging
                import json as _json
                try:
                    with open(GEOJSON_PATH, "r", encoding="utf-8") as _f:
                        _gj_debug = _json.load(_f)
                    _sample_props = _gj_debug.get("features", [{}])[0].get("properties", {})
                    _available_keys = list(_sample_props.keys())
                    _available_names = sorted({
                        feat.get("properties", {}).get(k)
                        for feat in _gj_debug.get("features", [])
                        for k in CANDIDATE_NAME_KEYS if k in feat.get("properties", {})
                    })
                    st.warning(
                        f"📍 File `{os.path.basename(GEOJSON_PATH)}` ditemukan tapi tidak bisa dipakai. "
                        f"Field yang tersedia di properties: `{_available_keys}`. "
                        f"Field nama yang dicoba: `{CANDIDATE_NAME_KEYS}`. "
                        f"Nilai nama yang ketemu: `{_available_names[:10]}`. "
                        "Kabari saya daftar field & contoh nilainya ini supaya bisa saya sesuaikan."
                    )
                except Exception as _e:
                    st.warning(f"📍 File `{os.path.basename(GEOJSON_PATH)}` ditemukan tapi gagal dibaca: {_e}")
            plot_df["bubble_size"] = plot_df["pred_ensemble"].clip(lower=0) + 3

            if use_new_map_api:
                scatter_fn = px.scatter_map
                style_kwarg = {"map_style": "open-street-map"}
            else:
                scatter_fn = px.scatter_mapbox
                style_kwarg = {"mapbox_style": "open-street-map"}

            fig_map = scatter_fn(
                plot_df,
                lat="lat", lon="lon",
                size="bubble_size",
                color="pred_ensemble",
                color_continuous_scale="OrRd",
                size_max=55,
                zoom=4.4,
                center={"lat": -0.5, "lon": 113.5},
                hover_name="provinsi",
                hover_data={
                    "lat": False, "lon": False, "bubble_size": False,
                    "pred_xgboost": ":.2f", "pred_lightgbm": ":.2f",
                    "pred_catboost": ":.2f", "pred_ensemble": ":.2f",
                    "risk_label": True,
                },
                height=560,
                **style_kwarg,
            )
            fig_map.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                coloraxis_colorbar=dict(title="Prediksi<br>Hotspot"),
            )
            st.plotly_chart(fig_map, use_container_width=True)

        legend_cols = st.columns(4)
        for col, (label, color) in zip(legend_cols, [
            ("🟢 Rendah (<3)", "#22c55e"), ("🟡 Sedang (3-10)", "#eab308"),
            ("🟠 Tinggi (10-25)", "#f97316"), ("🔴 Ekstrem (>25)", "#ef4444"),
        ]):
            col.markdown(f"<span style='color:{color}; font-weight:700;'>{label}</span>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TAB 3 — HISTORI & EKSPLORASI
# ---------------------------------------------------------------------------

with tab3:
    st.subheader("Eksplorasi Data Historis")
    provinsi_pilihan = st.selectbox("Pilih provinsi", options=sorted(df_history["provinsi"].unique()))
    g = df_history[df_history["provinsi"] == provinsi_pilihan].sort_values("tanggal")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=g["tanggal"], y=g["hotspot_count"], name="Hotspot Harian",
        line=dict(color="#ea580c", width=1.5), fill="tozeroy", fillcolor="rgba(234,88,12,0.15)",
    ))
    fig2.update_layout(
        title=f"Histori Hotspot — {provinsi_pilihan}",
        xaxis_title="Tanggal", yaxis_title="Jumlah Hotspot",
        height=420, plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(g.tail(30), use_container_width=True)