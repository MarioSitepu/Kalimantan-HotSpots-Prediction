# Kalimantan HotSpots Prediction

Proyek prediksi jumlah titik panas (hotspot) harian untuk 5 provinsi di Pulau Kalimantan menggunakan pendekatan Two-Stage Hurdle Model (XGBoost, LightGBM, dan CatBoost) dengan data historis NASA FIRMS MODIS dan cuaca Open-Meteo, serta dashboard interaktif berbasis Streamlit.

## Struktur Direktori

```text
Kalimantan-HotSpots-Prediction/
├── app.py                              # Aplikasi dashboard Streamlit
├── prepare_dataset.py                  # Script persiapan & penggabungan dataset
├── EDA.py                              # Script eksplorasi data
├── dataset_kalimantan_ready.csv        # Dataset siap latih (2020–2025)
├── gadm41_IDN_1.json                   # Batas wilayah provinsi Indonesia (peta)
├── oni.csv                             # Data Oceanic Nino Index (ONI)
├── requirements.txt                    # Daftar dependensi Python
├── data/
│   └── fire_archive_M-C61_860751.csv   # Data mentah hotspot MODIS (NASA FIRMS)
├── model/
│   ├── catboost_kalimantan_classifier.cbm
│   ├── catboost_kalimantan_regressor.cbm
│   ├── catboost_kalimantan_metadata.json
│   ├── lgbm_kalimantan_classifier.pkl
│   ├── lgbm_kalimantan_regressor.pkl
│   ├── lgbm_kalimantan_metadata.json
│   ├── xgboost_kalimantan_classifier.json
│   ├── xgboost_kalimantan_regressor.json
│   ├── xgboost_kalimantan_metadata.json
│   └── xgboost_kalimantan_oof_test_predictions.csv
└── notebook/
    ├── catboost_kalimantan_hurdle.ipynb
    ├── lightgbm_kalimantan_hurdle.ipynb
    └── xgboost_kalimantan_hurdle.ipynb
```
