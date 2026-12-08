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

st.set_page_config(page_title="Prediksi Hotspot Kalimantan", layout="wide")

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

FEATURE_COLS = [
    "temp_max", "humidity_mean", "rain_sum", "wind_max",
    "hotspot_lag_1", "hotspot_lag_2", "hotspot_lag_3", "hotspot_lag_7",
    "hotspot_roll_mean_7", "rain_roll_sum_7", "rain_roll_sum_14", "rain_roll_sum_30",
    "cdd", "temp_roll_mean_7", "humidity_roll_mean_7", "ffmc_approx", "dryness_score",
    "month", "day_of_year", "oni",
]
FEATURE_COLS_WITH_CAT = FEATURE_COLS + ["provinsi"]

ONI_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oni.csv")


# ---------------------------------------------------------------------------
# LOAD ONI (Oceanic Nino Index)
# ---------------------------------------------------------------------------

@st.cache_data
def get_latest_oni(oni_path: str, target_date: pd.Timestamp) -> tuple[float, str]:
    """
    Membaca oni.csv langsung dari disk dan mengambil nilai ONI untuk bulan
    target_date (atau nilai terbaru yang tersedia jika bulan berjalan belum ada).
    Mendukung beberapa format umum oni.csv:
      - Kolom tanggal ('tanggal'/'date') + 'oni'/'anom'/'value'
      - Kolom 'year'/'yr' & 'month'/'mon'/'seas' + 'oni'/'anom'
    """
    if not os.path.exists(oni_path):
        raise FileNotFoundError(
            f"File '{oni_path}' tidak ditemukan. Pastikan oni.csv berada di folder yang sama dengan app.py."
        )

    df_oni = pd.read_csv(oni_path)
    cols_lower = {c.lower().strip(): c for c in df_oni.columns}

    # Cari kolom nilai ONI
    val_col = None
    for candidate in ["oni", "anom", "oni_value", "value", "total"]:
        if candidate in cols_lower:
            val_col = cols_lower[candidate]
            break
    if val_col is None:
        # Fallback: ambil kolom numerik terakhir
        num_cols = df_oni.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            raise ValueError("Tidak ditemukan kolom numerik nilai ONI di oni.csv.")
        val_col = num_cols[-1]

    df_oni[val_col] = pd.to_numeric(df_oni[val_col], errors="coerce")
    df_oni = df_oni.dropna(subset=[val_col]).copy()

    # Kasus 1: ada kolom tanggal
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

    # Kasus 2: ada kolom tahun + bulan (misal Year/YR dan Month/MON)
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

    # Kasus 3: fallback ambil baris terakhir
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
            g["provinsi"] = prov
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


def build_today_features(df_history: pd.DataFrame, oni_value: float) -> pd.DataFrame:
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
            "oni": oni_value,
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
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Memuat model...")
def load_models(xgb_clf_bytes, xgb_reg_bytes, lgb_bytes, cb_clf_bytes, cb_reg_bytes):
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


def run_prediction(models, X_today, prov_categories):
    X = X_today.copy()
    X["provinsi"] = X["provinsi"].astype(pd.CategoricalDtype(categories=prov_categories))
    X = X[FEATURE_COLS_WITH_CAT]

    pred_xgb = predict_hurdle(models["xgb_clf"], models["xgb_reg"], X)
    pred_lgb = predict_hurdle(models["lgb_clf"], models["lgb_reg"], X)
    pred_cb = predict_hurdle(models["cb_clf"], models["cb_reg"], X)
    pred_ens = (pred_xgb + pred_lgb + pred_cb) / 3.0

    out = X_today[["provinsi"]].copy()
    out["pred_xgboost"] = pred_xgb
    out["pred_lightgbm"] = pred_lgb
    out["pred_catboost"] = pred_cb
    out["pred_ensemble"] = pred_ens
    return out


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("🔥 Dashboard Prediksi Hotspot Kalimantan (Hari Ini)")

with st.sidebar:
    st.header("1. Upload Model")
    xgb_clf_file = st.file_uploader("XGBoost Classifier (.json)", type=["json"])
    xgb_reg_file = st.file_uploader("XGBoost Regressor (.json)", type=["json"])
    lgb_file = st.file_uploader("Model LightGBM (.pkl)", type=["pkl"])
    cb_clf_file = st.file_uploader("CatBoost Classifier (.cbm)", type=["cbm"])
    cb_reg_file = st.file_uploader("CatBoost Regressor (.cbm)", type=["cbm"])

    st.header("2. Upload Data Histori")
    st.caption("dataset_kalimantan_ready.csv (atau versi dengan fitur tambahan).")
    history_file = st.file_uploader("Dataset histori (.csv)", type=["csv"])

    run_button = st.button("🔮 Prediksi Hari Ini", type="primary", use_container_width=True)

if not all([xgb_clf_file, xgb_reg_file, lgb_file, cb_clf_file, cb_reg_file, history_file]):
    st.info("⬅️ Upload semua file model dan dataset histori di sidebar untuk mulai.")
    st.stop()

df_history = load_and_prepare_history(history_file)
prov_categories = df_history["provinsi"].astype("category").cat.categories

tab1, tab2 = st.tabs(["📊 Prediksi Hari Ini", "📈 Histori & Eksplorasi"])

with tab1:
    if run_button:
        with st.spinner("Mengambil forecast cuaca, membaca oni.csv & menjalankan model..."):
            try:
                today = pd.Timestamp.now(tz="Asia/Jakarta").normalize().tz_localize(None)
                oni_value, oni_period = get_latest_oni(ONI_FILE_PATH, today)

                models = load_models(
                    xgb_clf_file.getvalue(), xgb_reg_file.getvalue(),
                    lgb_file.getvalue(),
                    cb_clf_file.getvalue(), cb_reg_file.getvalue(),
                )
                X_today = build_today_features(df_history, oni_value)
                if X_today.empty:
                    st.error("Tidak ada data histori yang valid untuk membangun fitur hari ini.")
                else:
                    pred_df = run_prediction(models, X_today, prov_categories)
                    st.success(
                        f"Prediksi untuk {today.strftime('%d %B %Y')} | "
                        f"ONI: **{oni_value:.2f}** (periode: {oni_period})"
                    )

                    col1, col2 = st.columns([2, 1])
                    with col1:
                        fig = px.bar(
                            pred_df, x="provinsi", y="pred_ensemble",
                            title="Prediksi Jumlah Hotspot Hari Ini (Ensemble)",
                            labels={"pred_ensemble": "Prediksi Hotspot", "provinsi": "Provinsi"},
                            color="pred_ensemble", color_continuous_scale="OrRd",
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    with col2:
                        st.dataframe(
                            pred_df.style.format({
                                "pred_xgboost": "{:.2f}", "pred_lightgbm": "{:.2f}",
                                "pred_catboost": "{:.2f}", "pred_ensemble": "{:.2f}",
                            }),
                            use_container_width=True, hide_index=True,
                        )
            except Exception as e:
                st.error(f"Terjadi error saat prediksi: {e}")
                st.exception(e)
    else:
        st.write("Klik tombol **Prediksi Hari Ini** di sidebar untuk menjalankan.")

with tab2:
    st.subheader("Eksplorasi Data Historis")
    provinsi_pilihan = st.selectbox("Pilih provinsi", options=sorted(df_history["provinsi"].unique()))
    g = df_history[df_history["provinsi"] == provinsi_pilihan].sort_values("tanggal")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=g["tanggal"], y=g["hotspot_count"], name="Hotspot Harian", line=dict(color="firebrick")))
    fig2.update_layout(title=f"Histori Hotspot — {provinsi_pilihan}", xaxis_title="Tanggal", yaxis_title="Jumlah Hotspot")
    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(g.tail(30), use_container_width=True)