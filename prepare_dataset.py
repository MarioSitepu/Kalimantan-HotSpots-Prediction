import pandas as pd
import geopandas as gpd
import requests
import time

# ==========================================
# 1. LOAD & FILTER GEOJSON (5 PROVINSI KALIMANTAN)
# ==========================================
# Sesuaikan nama file GeoJSON GADM level 1 kamu
geojson_path = "data/gadm41_IDN_1.json" 
gdf_indo = gpd.read_file(geojson_path)

# Cek nama asli di file GADM (opsional, untuk memastikan)
print("Semua provinsi di GADM:", gdf_indo["NAME_1"].unique())

# Filter semua yang mengandung kata "Kalimantan" (aman untuk ejaan dengan/tanpa spasi)
gdf_kal = gdf_indo[gdf_indo["NAME_1"].str.contains("Kalimantan", case=False, na=False)][["NAME_1", "geometry"]].copy()
gdf_kal = gdf_kal.rename(columns={"NAME_1": "provinsi"}).to_crs("EPSG:4326")

# Rapikan nama provinsi agar seragam pakai spasi (misal: "KalimantanBarat" -> "Kalimantan Barat")
gdf_kal["provinsi"] = gdf_kal["provinsi"].str.replace(r"(?<!^)(?=[A-Z])", " ", regex=True).str.strip()

# Update daftar kalimantan_provs sesuai hasil yang ditemukan
kalimantan_provs = gdf_kal["provinsi"].tolist()

# Hitung titik tengah (centroid)
centroids = gdf_kal.to_crs(epsg=3857).geometry.centroid.to_crs(epsg=4326)
gdf_kal["centroid_lat"] = centroids.y
gdf_kal["centroid_lon"] = centroids.x

print("Provinsi ditemukan:", kalimantan_provs)

# ==========================================
# 2. LOAD & FILTER DATA MODIS (2020-2025)
# ==========================================
# Sesuaikan nama file CSV MODIS kamu
modis_path = "data/fire_archive_M-C61_860751.csv"
df_modis = pd.read_csv(modis_path)

# Filter standar: kebakaran vegetasi (type == 0) & confidence >= 30%
df_modis = df_modis[(df_modis["type"] == 0) & (df_modis["confidence"] >= 30)].copy()
df_modis["acq_date"] = pd.to_datetime(df_modis["acq_date"])

# Ubah menjadi GeoDataFrame untuk Spatial Join
gdf_fire = gpd.GeoDataFrame(
    df_modis,
    geometry=gpd.points_from_xy(df_modis["longitude"], df_modis["latitude"]),
    crs="EPSG:4326"
)

# ==========================================
# 3. SPATIAL JOIN & AGREGASI HARIAN
# ==========================================
# Potong titik api yang jatuh tepat di dalam poligon 5 provinsi Kalimantan
gdf_joined = gpd.sjoin(gdf_fire, gdf_kal[["provinsi", "geometry"]], how="inner", predicate="within")

# Hitung jumlah hotspot per hari per provinsi
daily_fire = (
    gdf_joined.groupby(["acq_date", "provinsi"])
    .agg(
        hotspot_count=("latitude", "count"),
        frp_mean=("frp", "mean")
    )
    .reset_index()
    .rename(columns={"acq_date": "tanggal"})
)

# Reindex agar deret tanggal lengkap (tidak ada tanggal bolong) & isi hari kosong dengan 0
start_date = daily_fire["tanggal"].min()
end_date = daily_fire["tanggal"].max()
all_dates = pd.date_range(start=start_date, end=end_date, freq="D")

# Buat kombinasi lengkap (semua tanggal x 5 provinsi)
multi_idx = pd.MultiIndex.from_product([all_dates, kalimantan_provs], names=["tanggal", "provinsi"])
df_full = (
    daily_fire.set_index(["tanggal", "provinsi"])
    .reindex(multi_idx, fill_value=0)
    .reset_index()
)

print(f"Total baris setelah reindex: {len(df_full)} ({start_date.date()} s/d {end_date.date()})")

# ==========================================
# 4. TARIK DATA CUACA HISTORIS (OPEN-METEO API)
# ==========================================
weather_list = []
start_str = start_date.strftime("%Y-%m-%d")
end_str = end_date.strftime("%Y-%m-%d")

print("Menarik data cuaca dari Open-Meteo...")
for _, row in gdf_kal.iterrows():
    prov = row["provinsi"]
    lat = row["centroid_lat"]
    lon = row["centroid_lon"]
    
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&start_date={start_str}&end_date={end_str}"
        f"&daily=temperature_2m_max,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max"
        f"&timezone=Asia%2FBangkok"
    )
    
    res = requests.get(url).json()
    df_w = pd.DataFrame({
        "tanggal": pd.to_datetime(res["daily"]["time"]),
        "provinsi": prov,
        "temp_max": res["daily"]["temperature_2m_max"],
        "humidity_mean": res["daily"]["relative_humidity_2m_mean"],
        "rain_sum": res["daily"]["precipitation_sum"],
        "wind_max": res["daily"]["wind_speed_10m_max"]
    })
    weather_list.append(df_w)
    print(f"  - Selesai: {prov}")
    time.sleep(1) # Jeda agar tidak terkena rate limit API

df_weather = pd.concat(weather_list, ignore_index=True)

# Gabungkan data hotspot dan data cuaca
df_merged = pd.merge(df_full, df_weather, on=["tanggal", "provinsi"], how="left")
df_merged = df_merged.sort_values(["provinsi", "tanggal"]).reset_index(drop=True)

# ==========================================
# 5. FEATURE ENGINEERING (LAG, ROLLING, TARGET)
# ==========================================
# Pastikan semua lag & rolling dihitung di dalam grup provinsi masing-masing
g = df_merged.groupby("provinsi")

# Lag features (jumlah hotspot 1, 2, 3, dan 7 hari sebelumnya)
for lag in [1, 2, 3, 7]:
    df_merged[f"hotspot_lag_{lag}"] = g["hotspot_count"].shift(lag)

# Rolling features (rata-rata api 7 hari terakhir & akumulasi hujan 7 hari terakhir)
df_merged["hotspot_roll_mean_7"] = g["hotspot_count"].transform(lambda x: x.rolling(7).mean())
df_merged["rain_roll_sum_7"] = g["rain_sum"].transform(lambda x: x.rolling(7).sum())

# Fitur temporal/musiman
df_merged["month"] = df_merged["tanggal"].dt.month
df_merged["day_of_year"] = df_merged["tanggal"].dt.dayofyear

# Target prediksi: Jumlah hotspot BESOK (H+1)
df_merged["target_hotspot_h1"] = g["hotspot_count"].shift(-1)

# Buang baris awal/akhir yang mengandung NaN akibat proses shift/rolling
df_ready = df_merged.dropna().reset_index(drop=True)

# Simpan hasil akhir
output_path = "dataset_kalimantan_ready.csv"
df_ready.to_csv(output_path, index=False)
print(f"\nSelesai! Dataset siap latih disimpan ke '{output_path}' dengan ukuran: {df_ready.shape}")