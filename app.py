import streamlit as st
import pandas as pd
import numpy as np
import requests
import folium
from streamlit_folium import st_folium
from datetime import datetime, timedelta
import os

st.set_page_config(page_title="Kalimantan MODIS Hotspot EWS", layout="wide")
st.title("Sistem Pemantauan & Prediksi Hotspot MODIS — Pulau Kalimantan")
st.caption("Basis Data: NASA FIRMS MODIS (2020–2025) & Open-Meteo | Metodologi Temporal Lags & Rolling Weather")

# 1. Load Dataset Siap Latih dari Tim
@st.cache_data
def load_dataset():
    for path in ["data/dataset_kalimantan_ready.csv", "dataset_kalimantan_ready.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["tanggal"] = pd.to_datetime(df["tanggal"])
            return df
    return pd.DataFrame()

df_hist = load_dataset()

if df_hist.empty:
    st.error("File `dataset_kalimantan_ready.csv` tidak ditemukan. Letakkan di folder utama atau folder `data/`.")
    st.stop()

# Koordinat centroid 5 Provinsi Kalimantan (selaras dengan prepare_dataset.py)
prov_coords = {
    "Kalimantan Barat": (-0.13, 111.12),
    "Kalimantan Tengah": (-1.60, 113.42),
    "Kalimantan Selatan": (-2.99, 115.31),
    "Kalimantan Timur": (0.45, 116.42),
    "Kalimantan Utara": (2.89, 116.21),
}

# 2. Load Model XGBoost/LightGBM jika sudah di-upload oleh tim model
@st.cache_resource
def load_trained_model():
    for path in ["models/xgb_kalimantan.json", "xgb_kalimantan.json"]:
        if os.path.exists(path):
            import xgboost as xgb
            m = xgb.XGBRegressor()
            m.load_model(path)
            return m, True
    return None, False

model, is_model_ready = load_trained_model()

# --- SIDEBAR FILTER ---
st.sidebar.header("Kontrol Dashboard")
pilih_prov = st.sidebar.selectbox("Pilih Provinsi Fokus:", sorted(df_hist["provinsi"].unique().tolist()))
tahun_list = sorted(df_hist["tanggal"].dt.year.unique().tolist())
pilih_tahun = st.sidebar.multiselect("Filter Tahun Historis:", tahun_list, default=tahun_list)

if is_model_ready:
    st.sidebar.success("Model ML Aktif (`xgb_kalimantan.json`)")
else:
    st.sidebar.warning("Menunggu File Model: Menampilkan EDA Dataset + Estimasi Baseline")

# --- 3 TAB UTAMA ---
tab1, tab2, tab3 = st.tabs([
    "1. Peta & Tren Historis (2020–2025)",
    "2. Eksplorasi Cuaca & Lag",
    "3. Prediksi 7 Hari Mendatang (Live)"
])

# ==========================================
# TAB 1: PETA & STATISTIK HISTORIS
# ==========================================
with tab1:
    df_filtered = df_hist[df_hist["tanggal"].dt.year.isin(pilih_tahun)]
    
    # Ringkasan KPI seluruh Kalimantan
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Titik Panas (MODIS)", f"{int(df_filtered['hotspot_count'].sum()):,}")
    c2.metric("Puncak Harian Tertinggi", f"{int(df_filtered['hotspot_count'].max()):,} titik")
    c3.metric("Rata-rata Suhu Max", f"{df_filtered['temp_max'].mean():.1f} °C")
    c4.metric("Rata-rata Hujan Harian", f"{df_filtered['rain_sum'].mean():.1f} mm")

    col_map, col_chart = st.columns([1.2, 1.3])
    with col_map:
        st.subheader("Sebaran Total Hotspot per Provinsi")
        agg_prov = df_filtered.groupby("provinsi")["hotspot_count"].sum().reset_index()
        
        m = folium.Map(location=[-0.5, 114.0], zoom_start=5, tiles="OpenStreetMap")
        max_val = max(agg_prov["hotspot_count"].max(), 1)
        for _, r in agg_prov.iterrows():
            lat, lon = prov_coords.get(r["provinsi"], (-0.5, 114.0))
            ratio = r["hotspot_count"] / max_val
            color = "red" if ratio >= 0.6 else ("orange" if ratio >= 0.25 else "green")
            folium.CircleMarker(
                location=[lat, lon],
                radius=12 + ratio * 18,
                color=color,
                fill=True,
                fill_opacity=0.75,
                popup=f"<b>{r['provinsi']}</b><br>Total Hotspot: {int(r['hotspot_count']):,} titik"
            ).add_to(m)
        st_folium(m, width=520, height=400)

    with col_chart:
        st.subheader(f"Pola Musiman Bulanan — {pilih_prov}")
        df_prov_yr = df_filtered[df_filtered["provinsi"] == pilih_prov]
        monthly = df_prov_yr.groupby("month")["hotspot_count"].mean()
        st.bar_chart(monthly)
        st.caption("Rata-rata jumlah titik panas harian per bulan (1 = Januari, 12 = Desember). Puncak kemarau umumnya terlihat pada bulan Agustus–Oktober.")

# ==========================================
# TAB 2: EKSPLORASI DATA (EDA)
# ==========================================
with tab2:
    st.subheader(f"Sampel & Statistik Dataset Siap Latih ({pilih_prov})")
    df_p = df_hist[df_hist["provinsi"] == pilih_prov].sort_values("tanggal", ascending=False)
    
    col_eda1, col_eda2 = st.columns(2)
    with col_eda1:
        st.write("**Tren Historis Hotspot Harian**")
        st.line_chart(df_p.set_index("tanggal")["hotspot_count"])
    with col_eda2:
        st.write("**Akumulasi Curah Hujan 7 Hari (`rain_roll_sum_7`)**")
        st.line_chart(df_p.set_index("tanggal")["rain_roll_sum_7"])

    st.write("**10 Baris Data Terbaru dalam Dataset:**")
    st.dataframe(df_p.head(10), use_container_width=True, hide_index=True)

# ==========================================
# TAB 3: PREDIKSI 7 HARI KE DEPAN (OPEN-METEO)
# ==========================================
with tab3:
    st.subheader(f"Prakiraan Jumlah Hotspot 7 Hari ke Depan — {pilih_prov}")
    lat, lon = prov_coords[pilih_prov]

    @st.cache_data(ttl=3600)
    def get_forecast_weather(lat, lon):
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max",
            "timezone": "Asia/Bangkok", # Menyamakan timezone dengan prepare_dataset.py
            "past_days": 7,
            "forecast_days": 7
        }
        res = requests.get(url, params=params).json()["daily"]
        return pd.DataFrame({
            "tanggal": pd.to_datetime(res["time"]),
            "temp_max": res["temperature_2m_max"],
            "humidity_mean": res["relative_humidity_2m_mean"],
            "rain_sum": res["precipitation_sum"],
            "wind_max": res["wind_speed_10m_max"],
        }).ffill().bfill()

    w_14d = get_forecast_weather(lat, lon)
    
    # Ambil 7 hari terakhir hotspot aktual dari akhir dataset sebagai inisialisasi lag
    recent_hist = df_hist[df_hist["provinsi"] == pilih_prov].sort_values("tanggal").tail(7)
    hotspot_buffer = list(recent_hist["hotspot_count"])
    frp_default = float(recent_hist["frp_mean"].mean())

    # Urutan 14 fitur persis seperti dataset_kalimantan_ready.csv
    feature_cols = [
        "hotspot_count", "frp_mean", "temp_max", "humidity_mean", "rain_sum", "wind_max",
        "hotspot_lag_1", "hotspot_lag_2", "hotspot_lag_3", "hotspot_lag_7",
        "hotspot_roll_mean_7", "rain_roll_sum_7", "month", "day_of_year"
    ]

    preds = []
    # Prediksi rekursif untuk 7 hari ke depan (indeks 7 s.d. 13 pada w_14d)
    for i in range(7):
        idx = 7 + i
        row_w = w_14d.iloc[idx]
        
        curr_hotspot = hotspot_buffer[-1]
        lag1 = hotspot_buffer[-1]
        lag2 = hotspot_buffer[-2]
        lag3 = hotspot_buffer[-3]
        lag7 = hotspot_buffer[-7]
        roll_hs7 = np.mean(hotspot_buffer[-7:])
        rain_roll7 = w_14d["rain_sum"].iloc[idx-6:idx+1].sum()

        row_feat = pd.DataFrame([{
            "hotspot_count": curr_hotspot,
            "frp_mean": frp_default if curr_hotspot > 0 else 0.0,
            "temp_max": row_w["temp_max"],
            "humidity_mean": row_w["humidity_mean"],
            "rain_sum": row_w["rain_sum"],
            "wind_max": row_w["wind_max"],
            "hotspot_lag_1": lag1,
            "hotspot_lag_2": lag2,
            "hotspot_lag_3": lag3,
            "hotspot_lag_7": lag7,
            "hotspot_roll_mean_7": roll_hs7,
            "rain_roll_sum_7": rain_roll7,
            "month": row_w["tanggal"].month,
            "day_of_year": row_w["tanggal"].dayofyear,
        }])

        if is_model_ready:
            y_pred = max(0, round(float(model.predict(row_feat[feature_cols])[0])))
        else:
            # Estimasi baseline sementara sebelum model di-upload
            y_pred = max(0, int(round(0.6 * lag1 + 0.25 * roll_hs7 + max(0, (row_w["temp_max"] - 30) * 1.5) - row_w["rain_sum"] * 0.4)))

        hotspot_buffer.append(y_pred)
        preds.append({
            "Tanggal Prediksi": row_w["tanggal"].strftime("%Y-%m-%d"),
            "Prediksi Hotspot (H+1)": y_pred,
            "Suhu Max (°C)": round(row_w["temp_max"], 1),
            "Kelembapan (%)": round(row_w["humidity_mean"], 1),
            "Hujan Harian (mm)": round(row_w["rain_sum"], 1),
            "Akumulasi Hujan 7H (mm)": round(rain_roll7, 1)
        })

    df_pred = pd.DataFrame(preds)
    st.line_chart(df_pred.set_index("Tanggal Prediksi")["Prediksi Hotspot (H+1)"])
    st.dataframe(df_pred, use_container_width=True, hide_index=True)