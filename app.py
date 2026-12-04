import streamlit as st
import pandas as pd
import requests
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="Kalimantan Wildfire EWS (Init)", layout="wide")
st.title("Prototipe Peringatan Dini Karhutla — Pulau Kalimantan")
st.caption("Status: Tahap Inisiasi (Data Cuaca Live Open-Meteo + Placeholder Skor Risiko)")

# Titik sampel wilayah rawan karhutla di 5 Provinsi Kalimantan
kalimantan_points = pd.DataFrame([
    # Kalimantan Barat
    {"provinsi": "Kalimantan Barat", "wilayah": "Pontianak / Kubu Raya", "lat": -0.05, "lon": 109.35},
    {"provinsi": "Kalimantan Barat", "wilayah": "Ketapang", "lat": -1.83, "lon": 109.98},
    {"provinsi": "Kalimantan Barat", "wilayah": "Sintang", "lat": 0.07, "lon": 111.50},
    {"provinsi": "Kalimantan Barat", "wilayah": "Sambas", "lat": 1.35, "lon": 109.30},
    # Kalimantan Tengah
    {"provinsi": "Kalimantan Tengah", "wilayah": "Palangka Raya", "lat": -2.21, "lon": 113.92},
    {"provinsi": "Kalimantan Tengah", "wilayah": "Pulang Pisau", "lat": -2.75, "lon": 114.25},
    {"provinsi": "Kalimantan Tengah", "wilayah": "Kotawaringin Timur", "lat": -2.53, "lon": 112.95},
    {"provinsi": "Kalimantan Tengah", "wilayah": "Kapuas", "lat": -3.00, "lon": 114.38},
    # Kalimantan Selatan
    {"provinsi": "Kalimantan Selatan", "wilayah": "Banjarbaru / Banjarmasin", "lat": -3.44, "lon": 114.83},
    {"provinsi": "Kalimantan Selatan", "wilayah": "Barito Kuala", "lat": -3.08, "lon": 114.62},
    {"provinsi": "Kalimantan Selatan", "wilayah": "Tanah Bumbu", "lat": -3.45, "lon": 115.70},
    # Kalimantan Timur
    {"provinsi": "Kalimantan Timur", "wilayah": "Samarinda / Kutai Kartanegara", "lat": -0.50, "lon": 117.15},
    {"provinsi": "Kalimantan Timur", "wilayah": "Balikpapan / PPU", "lat": -1.24, "lon": 116.85},
    {"provinsi": "Kalimantan Timur", "wilayah": "Kutai Timur", "lat": 0.52, "lon": 117.53},
    {"provinsi": "Kalimantan Timur", "wilayah": "Berau", "lat": 2.15, "lon": 117.48},
    # Kalimantan Utara
    {"provinsi": "Kalimantan Utara", "wilayah": "Bulungan / Tanjung Selor", "lat": 2.84, "lon": 117.37},
    {"provinsi": "Kalimantan Utara", "wilayah": "Nunukan", "lat": 4.13, "lon": 117.65},
])

# Filter Sidebar berdasarkan Provinsi
st.sidebar.header("Filter Wilayah Kalimantan")
pilihan_prov = st.sidebar.multiselect(
    "Pilih Provinsi:",
    options=kalimantan_points["provinsi"].unique().tolist(),
    default=kalimantan_points["provinsi"].unique().tolist()
)

filtered_points = kalimantan_points[kalimantan_points["provinsi"].isin(pilihan_prov)].reset_index(drop=True)

@st.cache_data(ttl=3600)
def get_live_weather(df):
    if df.empty:
        return pd.DataFrame()
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": ",".join(df["lat"].astype(str)),
        "longitude": ",".join(df["lon"].astype(str)),
        "daily": "temperature_2m_max,relative_humidity_2m_min,precipitation_sum,wind_speed_10m_max",
        "timezone": "Asia/Makassar",
        "forecast_days": 1
    }
    res = requests.get(url, params=params).json()
    # Jika hanya 1 titik dipilih, Open-Meteo mengembalikan dict, bukan list
    if isinstance(res, dict):
        res = [res]

    rows = []
    for i, item in enumerate(res):
        d = item["daily"]
        t_max = d["temperature_2m_max"][0]
        rh_min = d["relative_humidity_2m_min"][0]
        rain = d["precipitation_sum"][0]
        wind = d["wind_speed_10m_max"][0]

        # Placeholder rumus skor awal sebelum model XGBoost/LightGBM Kalimantan siap
        dummy_risk = min(max((t_max - 28) * 0.1 + (65 - rh_min) * 0.01 - rain * 0.05, 0.05), 0.95)
        rows.append({
            "Provinsi": df.loc[i, "provinsi"],
            "Wilayah": df.loc[i, "wilayah"],
            "Lat": df.loc[i, "lat"],
            "Lon": df.loc[i, "lon"],
            "Suhu Max (°C)": t_max,
            "RH Min (%)": rh_min,
            "Angin Max (km/h)": wind,
            "Hujan (mm)": rain,
            "Skor Risiko (Dummy)": round(dummy_risk, 2)
        })
    return pd.DataFrame(rows)

if filtered_points.empty:
    st.warning("Pilih minimal satu provinsi pada sidebar.")
else:
    data = get_live_weather(filtered_points)

    col1, col2 = st.columns([1.35, 1])
    with col1:
        st.subheader("Peta Pemantauan Cuaca & Risiko Awal")
        # Pusat peta dan zoom disesuaikan agar seluruh Pulau Kalimantan terlihat utuh
        m = folium.Map(location=[-0.5, 114.0], zoom_start=5, tiles="CartoDB positron")
        for _, row in data.iterrows():
            risk = row["Skor Risiko (Dummy)"]
            color = "red" if risk >= 0.6 else ("orange" if risk >= 0.35 else "green")
            folium.CircleMarker(
                location=[row["Lat"], row["Lon"]],
                radius=11,
                color=color,
                fill=True,
                fill_opacity=0.75,
                popup=(
                    f"<b>{row['Wilayah']}</b> ({row['Provinsi']})<br>"
                    f"Suhu Max: {row['Suhu Max (°C)']}°C | RH Min: {row['RH Min (%)']}%<br>"
                    f"Skor Risiko: {risk:.0%}"
                )
            ).add_to(m)
        st_folium(m, width=720, height=480)

    with col2:
        st.subheader("Data Cuaca Harian Kalimantan (Live)")
        st.dataframe(
            data.sort_values(by="Skor Risiko (Dummy)", ascending=False),
            use_container_width=True,
            hide_index=True
        )