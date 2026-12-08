import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Pengaturan gaya visualisasi
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# ==========================================
# 1. LOAD DATASET & STATISTIK DASAR
# ==========================================
df = pd.read_csv("dataset_kalimantan_ready.csv")
df["tanggal"] = pd.to_datetime(df["tanggal"])

print("=== INFORMASI DATASET ===")
print(f"Ukuran data: {df.shape[0]} baris, {df.shape[1]} kolom")
print(f"Rentang tanggal: {df['tanggal'].min().date()} s/d {df['tanggal'].max().date()}")
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])

print("\n=== STATISTIK DESKRIPTIF (HOTSPOT & CUACA) ===")
cols_summary = ["hotspot_count", "frp_mean", "temp_max", "humidity_mean", "rain_sum", "wind_max"]
print(df[cols_summary].describe().round(2))

# Cek proporsi hari tanpa hotspot (Zero-Inflation) per provinsi
print("\n=== PROPORSI HARI DENGAN 0 HOTSPOT PER PROVINSI ===")
zero_prop = df.groupby("provinsi")["hotspot_count"].apply(lambda x: (x == 0).mean() * 100)
print(zero_prop.round(2).astype(str) + "%")

# ==========================================
# 2. TOTAL HOTSPOT PER PROVINSI (BAR CHART)
# ==========================================
plt.figure(figsize=(9, 5))
prov_totals = df.groupby("provinsi")["hotspot_count"].sum().sort_values(ascending=False)
sns.barplot(x=prov_totals.values, y=prov_totals.index, palette="YlOrRd_r", hue=prov_totals.index, legend=False)
plt.title("Total Titik Panas (Hotspot) per Provinsi di Kalimantan (2020-2025)")
plt.xlabel("Total Hotspot")
plt.ylabel("Provinsi")
plt.tight_layout()
plt.savefig("eda_1_total_per_provinsi.png")
plt.show()

# ==========================================
# 3. TREN BULANAN HOTSPOT (TIME-SERIES)
# ==========================================
df["bulan_tahun"] = df["tanggal"].dt.to_period("M").dt.to_timestamp()
monthly_df = df.groupby(["bulan_tahun", "provinsi"])["hotspot_count"].sum().reset_index()

plt.figure(figsize=(12, 5))
sns.lineplot(data=monthly_df, x="bulan_tahun", y="hotspot_count", hue="provinsi", linewidth=1.8)
plt.title("Tren Bulanan Titik Panas per Provinsi di Kalimantan")
plt.xlabel("Tahun - Bulan")
plt.ylabel("Jumlah Hotspot Bulanan")
plt.legend(title="Provinsi", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("eda_2_tren_bulanan.png")
plt.show()

# ==========================================
# 4. KORELASI FITUR CUACA & LAG TERHADAP TARGET
# ==========================================
corr_cols = [
    "target_hotspot_h1", "hotspot_count", "hotspot_lag_1", "hotspot_lag_7",
    "hotspot_roll_mean_7", "temp_max", "humidity_mean", "rain_sum", "rain_roll_sum_7", "wind_max"
]
corr_matrix = df[corr_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
plt.title("Matriks Korelasi Fitur terhadap Target Hotspot Besok (H+1)")
plt.tight_layout()
plt.savefig("eda_3_korelasi.png")
plt.show()

print("\nEDA selesai! 3 gambar grafik telah disimpan di folder proyek.")