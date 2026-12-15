"""
Dashboard Prediksi Hotspot Kalimantan — Streamlit
===================================================
Mengikuti "Experiment Contract" Two-Stage Hurdle (LightGBM · XGBoost · CatBoost):

  - 15 fitur input (urutan mengikuti model), tanpa fitur rekayasa tambahan
  - Target h1  -> prediksi jumlah hotspot HARI BERIKUTNYA per provinsi
  - Hard gate  : jika P(hotspot) >= threshold -> max(0, regressor), selain itu 0
  - Threshold  : dibaca dari *_metadata.json masing-masing model

Jalankan : streamlit run app.py

Struktur folder yang diharapkan (semua opsional, bisa juga upload lewat sidebar):

    app.py
    dataset_kalimantan_ready.csv
    gadm41_IDN_1.json                      (opsional, untuk peta choropleth)
    models/
        xgboost_kalimantan_classifier.json
        xgboost_kalimantan_regressor.json
        xgboost_kalimantan_metadata.json
        lgbm_kalimantan_classifier.txt|.pkl
        lgbm_kalimantan_regressor.txt|.pkl
        lgbm_kalimantan_metadata.json
        catboost_kalimantan_classifier.cbm|.json
        catboost_kalimantan_regressor.cbm|.json
        catboost_kalimantan_metadata.json
"""

import io
import json
import os
import tempfile

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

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
    <p>Prediksi jumlah titik panas HARI BERIKUTNYA per provinsi — XGBoost · LightGBM · CatBoost (Two-Stage Hurdle, hard gate)</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# KONSTANTA
# ---------------------------------------------------------------------------

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(APP_DIR, "models")
DEFAULT_DATASET_PATH = os.path.join(APP_DIR, "dataset_kalimantan_ready.csv")
GEOJSON_PATH = os.path.join(APP_DIR, "gadm41_IDN_1.json")

PROVINSI_CENTROIDS = {
    "Kalimantan Barat": (-0.5, 109.5),
    "Kalimantan Tengah": (-1.8, 113.4),
    "Kalimantan Selatan": (-3.0, 115.3),
    "Kalimantan Timur": (0.5, 116.5),
    "Kalimantan Utara": (3.1, 116.9),
}

# 15 fitur sesuai kontrak eksperimen.
CONTRACT_FEATURES = [
    "provinsi", "hotspot_count", "frp_mean", "temp_max", "humidity_mean",
    "rain_sum", "wind_max", "hotspot_lag_1", "hotspot_lag_2", "hotspot_lag_3",
    "hotspot_lag_7", "hotspot_roll_mean_7", "rain_roll_sum_7", "month", "day_of_year",
]
NUMERIC_FEATURES = [c for c in CONTRACT_FEATURES if c != "provinsi"]

FAMILY_LABEL = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost"}
FAMILY_NAME_HINTS = {
    "xgboost": ["xgboost", "xgb"],
    "lightgbm": ["lgbm", "lightgbm", "lgb"],
    "catboost": ["catboost"],
}
ROLE_NAME_HINTS = [
    ("metadata", ["metadata", "meta"]),
    ("classifier", ["classifier", "clf"]),
    ("regressor", ["regressor", "reg"]),
]
# Jika ada beberapa file untuk peran yang sama, pilih ekstensi yang paling kiri.
EXT_PRIORITY = [".cbm", ".txt", ".pkl", ".json"]

BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]

KALIMANTAN_PROVINCES = set(PROVINSI_CENTROIDS.keys())
CANDIDATE_NAME_KEYS = ["NAME_1", "Provinsi", "PROVINSI", "provinsi", "nama_provi", "WADMPR"]


def fmt_date(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {BULAN[ts.month - 1]} {ts.year}"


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


# ---------------------------------------------------------------------------
# GEOJSON
# ---------------------------------------------------------------------------

@st.cache_data
def load_kalimantan_geojson(path: str, _mtime: float):
    """
    Load GeoJSON GADM Level 1 (seluruh Indonesia), filter ke 5 provinsi Kalimantan,
    dan deteksi otomatis field nama provinsinya. Return (geojson_dict, name_key) atau
    (None, None) kalau file tidak ada / format tidak dikenali.

    `_mtime` (waktu modifikasi file) ikut jadi cache key supaya kalau file diganti,
    Streamlit otomatis re-load.
    """
    with open(path, "r", encoding="utf-8") as f:
        gj = json.load(f)

    if "features" not in gj or not gj["features"]:
        return None, None

    sample_props = gj["features"][0].get("properties", {})
    name_key = next((k for k in CANDIDATE_NAME_KEYS if k in sample_props), None)
    if name_key is None:
        return None, None

    # GADM kadang menulis nama tanpa spasi ("KalimantanBarat"). Normalisasi lalu timpa
    # dengan nama kanonik supaya cocok dengan kolom "provinsi" di hasil prediksi.
    def _normalize(s):
        return str(s).replace(" ", "").lower()

    norm_to_canonical = {_normalize(p): p for p in KALIMANTAN_PROVINCES}

    filtered_features = []
    for feat in gj["features"]:
        raw_name = feat.get("properties", {}).get(name_key)
        canonical = norm_to_canonical.get(_normalize(raw_name))
        if canonical is not None:
            feat["properties"][name_key] = canonical
            filtered_features.append(feat)

    if not filtered_features:
        return None, None

    return {"type": "FeatureCollection", "features": filtered_features}, name_key


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------

@st.cache_data
def load_history(csv_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(csv_bytes), parse_dates=["tanggal"])
    df["provinsi"] = df["provinsi"].astype(str).str.strip()
    # Urutan baris sesuai kontrak: ["tanggal", "provinsi"] lalu reset_index.
    df = df.sort_values(["tanggal", "provinsi"]).reset_index(drop=True)
    return df


def read_dataset_bytes(uploaded):
    """Prioritas: file yang di-upload, lalu dataset_kalimantan_ready.csv di folder app."""
    if uploaded is not None:
        return uploaded.getvalue(), f"upload: {uploaded.name}"
    if os.path.exists(DEFAULT_DATASET_PATH):
        with open(DEFAULT_DATASET_PATH, "rb") as f:
            return f.read(), os.path.basename(DEFAULT_DATASET_PATH)
    return None, None


# ---------------------------------------------------------------------------
# FILE MODEL
# ---------------------------------------------------------------------------

def classify_filename(filename: str):
    """Tebak (family, role) dari nama file. Return None jika tidak dikenali."""
    name = os.path.basename(filename).lower()
    family = next(
        (fam for fam, hints in FAMILY_NAME_HINTS.items() if any(h in name for h in hints)),
        None,
    )
    role = next(
        (r for r, hints in ROLE_NAME_HINTS if any(h in name for h in hints)),
        None,
    )
    if family is None or role is None:
        return None
    return family, role


def _ext_rank(filename: str) -> int:
    ext = os.path.splitext(filename)[1].lower()
    return EXT_PRIORITY.index(ext) if ext in EXT_PRIORITY else len(EXT_PRIORITY)


def collect_model_files(uploaded_files):
    """
    Kumpulkan file model dari folder models/ lalu timpa dengan file yang di-upload.
    Return: (files, unrecognized)
      files[family][role] = (filename, bytes)
    """
    files = {fam: {} for fam in FAMILY_LABEL}
    unrecognized = []

    def _put(fname, data):
        key = classify_filename(fname)
        if key is None:
            unrecognized.append(fname)
            return
        fam, role = key
        current = files[fam].get(role)
        if current is None or _ext_rank(fname) < _ext_rank(current[0]):
            files[fam][role] = (os.path.basename(fname), data)

    if os.path.isdir(MODELS_DIR):
        for fname in sorted(os.listdir(MODELS_DIR)):
            fpath = os.path.join(MODELS_DIR, fname)
            if os.path.isfile(fpath):
                with open(fpath, "rb") as f:
                    _put(fname, f.read())

    # Upload menimpa file di disk untuk peran yang sama.
    uploaded_by_key = {}
    for uf in uploaded_files or []:
        key = classify_filename(uf.name)
        if key is None:
            unrecognized.append(uf.name)
            continue
        prev = uploaded_by_key.get(key)
        if prev is None or _ext_rank(uf.name) < _ext_rank(prev.name):
            uploaded_by_key[key] = uf
    for (fam, role), uf in uploaded_by_key.items():
        files[fam][role] = (uf.name, uf.getvalue())

    return files, unrecognized


def tempfile_from_bytes(data: bytes, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        return tmp.name


def _safe_remove(path: str):
    try:
        os.remove(path)
    except OSError:
        pass


def _load_single(family: str, role: str, filename: str, data: bytes):
    ext = os.path.splitext(filename)[1].lower()
    path = tempfile_from_bytes(data, ext)
    try:
        if family == "xgboost":
            from xgboost import XGBClassifier, XGBRegressor
            model = XGBClassifier() if role == "classifier" else XGBRegressor()
            model.load_model(path)
            return model

        if family == "lightgbm":
            if ext == ".txt":
                import lightgbm as lgb
                return lgb.Booster(model_file=path)
            obj = joblib.load(path)
            if isinstance(obj, dict):  # bundle {"clf":..., "reg":...}
                key = "clf" if role == "classifier" else "reg"
                obj = obj.get(key) or obj.get(role)
            if obj is None:
                raise ValueError(f"File {filename} tidak berisi model {role}.")
            return obj

        if family == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor
            model = CatBoostClassifier() if role == "classifier" else CatBoostRegressor()
            model.load_model(path, format="json" if ext == ".json" else "cbm")
            return model

        raise ValueError(f"Family tidak dikenal: {family}")
    finally:
        _safe_remove(path)


def _model_feature_names(family: str, model):
    """Nama fitur yang tersimpan di dalam model (urutan training). [] jika tidak ada."""
    try:
        if family == "xgboost":
            return list(model.get_booster().feature_names or [])
        if family == "lightgbm":
            import lightgbm as lgb
            if isinstance(model, lgb.Booster):
                return list(model.feature_name())
            return list(model.booster_.feature_name())
        if family == "catboost":
            return list(model.feature_names_ or [])
    except Exception:
        pass
    return []


def _check_features(label: str, names, role: str):
    # Isi dan urutan fitur sama-sama bagian dari Experiment Contract.
    names = list(names)
    if names != CONTRACT_FEATURES:
        missing = [c for c in CONTRACT_FEATURES if c not in names]
        extra = [c for c in names if c not in CONTRACT_FEATURES]
        order_mismatch = not missing and not extra
        detail = (
            f"Urutan fitur berbeda. Urutan wajib: {CONTRACT_FEATURES}"
            if order_mismatch
            else f"Fitur kurang: {missing or '-'} | Fitur berlebih: {extra or '-'}"
        )
        raise ValueError(
            f"Fitur {role} {label} tidak sesuai kontrak (15 fitur). "
            f"Model memakai {len(names)} fitur. {detail}. "
            "Latih ulang model sesuai kontrak lalu upload ulang."
        )


@st.cache_resource(show_spinner="Memuat model...")
def load_family(family, clf_name, clf_bytes, reg_name, reg_bytes, meta_bytes):
    """Muat classifier + regressor + metadata satu keluarga model dan validasi fiturnya."""
    label = FAMILY_LABEL[family]
    meta = json.loads(meta_bytes.decode("utf-8"))

    if "classifier_threshold" not in meta:
        raise ValueError(f"Metadata {label} tidak punya 'classifier_threshold'.")
    threshold = float(meta["classifier_threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold {label} harus berada pada rentang 0 sampai 1.")

    declared_family = meta.get("model_family")
    if declared_family and declared_family.lower() != family:
        raise ValueError(
            f"Metadata menyatakan model_family={declared_family!r}, "
            f"tetapi file dimuat sebagai {family!r}."
        )
    declared_type = meta.get("model_type")
    if declared_type and declared_type != "two_stage_hurdle":
        raise ValueError(f"model_type metadata tidak didukung: {declared_type!r}.")

    meta_feats = meta.get("feature_columns")
    if meta_feats:
        _check_features(label, list(meta_feats), "metadata")

    clf = _load_single(family, "classifier", clf_name, clf_bytes)
    reg = _load_single(family, "regressor", reg_name, reg_bytes)

    clf_cols = _model_feature_names(family, clf) or list(meta_feats or CONTRACT_FEATURES)
    reg_cols = _model_feature_names(family, reg) or list(meta_feats or CONTRACT_FEATURES)
    _check_features(label, clf_cols, "classifier")
    _check_features(label, reg_cols, "regressor")

    categories = list(meta.get("provinsi_categories") or [])
    if categories and len(categories) != len(set(categories)):
        raise ValueError(f"Metadata {label} memiliki provinsi_categories duplikat.")

    return {
        "family": family,
        "clf": clf, "reg": reg,
        "clf_cols": clf_cols, "reg_cols": reg_cols,
        "threshold": threshold,
        "categories": categories,
        "clf_file": clf_name, "reg_file": reg_name,
    }


# ---------------------------------------------------------------------------
# PREDIKSI
# ---------------------------------------------------------------------------

def prepare_X(family: str, feats: pd.DataFrame, cols, categories) -> pd.DataFrame:
    X = feats[cols].copy()
    X[[c for c in cols if c != "provinsi"]] = X[[c for c in cols if c != "provinsi"]].astype(float)
    if family == "catboost":
        X["provinsi"] = X["provinsi"].astype(str)
    else:
        X["provinsi"] = X["provinsi"].astype(pd.CategoricalDtype(categories=list(categories)))
    return X


def predict_proba_positive(family: str, clf, X) -> np.ndarray:
    if family == "lightgbm":
        import lightgbm as lgb
        if isinstance(clf, lgb.Booster):
            return np.asarray(clf.predict(X), dtype=float)
    return np.asarray(clf.predict_proba(X)[:, 1], dtype=float)


def run_prediction(loaded: dict, feats: pd.DataFrame, fallback_categories) -> pd.DataFrame:
    """Hard gate: p >= threshold -> max(0, regressor), selain itu 0. Ensemble = rata-rata."""
    feats = feats.reset_index(drop=True)
    out = feats[["provinsi"]].copy()

    for family, m in loaded.items():
        cats = m["categories"] or list(fallback_categories)
        p = predict_proba_positive(family, m["clf"], prepare_X(family, feats, m["clf_cols"], cats))
        mu = np.clip(np.asarray(m["reg"].predict(prepare_X(family, feats, m["reg_cols"], cats)), dtype=float), 0, None)
        out[f"prob_{family}"] = p
        out[f"reg_{family}"] = mu
        out[f"pred_{family}"] = np.where(p >= m["threshold"], mu, 0.0)

    pred_cols = [f"pred_{fam}" for fam in loaded]
    out["pred_ensemble"] = out[pred_cols].mean(axis=1)
    out["lat"] = out["provinsi"].map(lambda p: PROVINSI_CENTROIDS.get(p, (np.nan, np.nan))[0])
    out["lon"] = out["provinsi"].map(lambda p: PROVINSI_CENTROIDS.get(p, (np.nan, np.nan))[1])
    return out


# ---------------------------------------------------------------------------
# FITUR
# ---------------------------------------------------------------------------

def features_from_last_rows(df: pd.DataFrame):
    """
    Mode 1: pakai baris terakhir tiap provinsi di dataset (fitur persis seperti saat training).
    Targetnya adalah hari setelah tanggal terakhir dataset.
    """
    last = df.sort_values(["provinsi", "tanggal"]).groupby("provinsi").tail(1).reset_index(drop=True)
    data_date = last["tanggal"].max()
    notes = []
    if last["tanggal"].nunique() > 1:
        notes.append("Tanggal data terakhir tiap provinsi berbeda: " + ", ".join(
            f"{r.provinsi} ({r.tanggal.date()})" for r in last.itertuples()))
    today = pd.Timestamp.now(tz="Asia/Jakarta").normalize().tz_localize(None)
    if data_date < today - pd.Timedelta(days=1):
        notes.append(
            f"Dataset berakhir pada {fmt_date(data_date)}, jadi ini prediksi untuk hari setelah data terakhir, "
            "bukan untuk besok. Perbarui dataset atau pakai mode cuaca live."
        )
    info = {
        "mode": "Data terakhir dataset",
        "data_date": data_date,
        "target_date": data_date + pd.Timedelta(days=1),
        "notes": notes,
    }
    return last[["tanggal"] + CONTRACT_FEATURES], info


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


def _roll_diff(df, src, col, window, how, agg):
    """Rata-rata selisih absolut antara kolom rolling di dataset dan hitungan ulang."""
    diffs = []
    for _, g in df.groupby("provinsi"):
        g = g.sort_values("tanggal")
        s = g[src].shift(1) if how == "exclusive" else g[src]
        r = s.rolling(window, min_periods=window)
        r = r.mean() if agg == "mean" else r.sum()
        d = (r - g[col]).abs().iloc[window + 1:].dropna()
        diffs.append(d)
    d = pd.concat(diffs) if diffs else pd.Series(dtype=float)
    return float(d.mean()) if len(d) else float("inf")


@st.cache_data
def detect_conventions(df: pd.DataFrame):
    """
    Cek apakah kolom rolling di dataset sudah termasuk hari ini ("inclusive")
    atau hanya sampai kemarin ("exclusive"), supaya mode live menghitung dengan cara yang sama.
    """
    specs = [
        ("hotspot_roll_mean_7", "hotspot_count", "hotspot_roll_mean_7", "mean"),
        ("rain_roll_sum_7", "rain_sum", "rain_roll_sum_7", "sum"),
    ]
    out = {}
    for key, src, col, agg in specs:
        if col not in df.columns:
            out[key] = ("inclusive", float("inf"))
            continue
        d_inc = _roll_diff(df, src, col, 7, "inclusive", agg)
        d_exc = _roll_diff(df, src, col, 7, "exclusive", agg)
        out[key] = ("inclusive", d_inc) if d_inc <= d_exc else ("exclusive", d_exc)
    return out


def build_live_features(df: pd.DataFrame, manual: dict, conventions: dict):
    """
    Mode 2: cuaca hari ini dari Open-Meteo, hotspot_count & frp_mean hari ini diinput manual,
    lag & rolling dihitung dari histori berdasarkan TANGGAL (bukan posisi baris).
    Nilai yang tidak tersedia di histori dibiarkan NaN (model tree menanganinya secara native).
    """
    today = pd.Timestamp.now(tz="Asia/Jakarta").normalize().tz_localize(None)
    idx = pd.date_range(today - pd.Timedelta(days=14), today)
    rows, notes = [], []

    for prov, (lat, lon) in PROVINSI_CENTROIDS.items():
        g = df[df["provinsi"] == prov].sort_values("tanggal")
        if g.empty:
            notes.append(f"Tidak ada histori untuk {prov}, dilewati.")
            continue
        w = get_today_forecast(lat, lon)
        hc_today, frp_today = manual[prov]

        hc = g.drop_duplicates("tanggal").set_index("tanggal")["hotspot_count"].reindex(idx)
        rain = g.drop_duplicates("tanggal").set_index("tanggal")["rain_sum"].reindex(idx)
        hc.loc[today] = hc_today
        rain.loc[today] = w["rain_sum"]

        def _roll(series, how, agg):
            s = series.shift(1) if how == "exclusive" else series
            r = s.rolling(7, min_periods=7)
            return float((r.mean() if agg == "mean" else r.sum()).iloc[-1])

        rows.append({
            "tanggal": today,
            "provinsi": prov,
            "hotspot_count": float(hc_today),
            "frp_mean": float(frp_today),
            "temp_max": w["temp_max"],
            "humidity_mean": w["humidity_mean"],
            "rain_sum": w["rain_sum"],
            "wind_max": w["wind_max"],
            "hotspot_lag_1": hc.shift(1).iloc[-1],
            "hotspot_lag_2": hc.shift(2).iloc[-1],
            "hotspot_lag_3": hc.shift(3).iloc[-1],
            "hotspot_lag_7": hc.shift(7).iloc[-1],
            "hotspot_roll_mean_7": _roll(hc, conventions["hotspot_roll_mean_7"][0], "mean"),
            "rain_roll_sum_7": _roll(rain, conventions["rain_roll_sum_7"][0], "sum"),
            "month": today.month,
            "day_of_year": today.dayofyear,
        })

    feats = pd.DataFrame(rows)
    if feats.empty:
        return feats, {"mode": "Cuaca live", "data_date": None, "target_date": None, "notes": notes}

    data_end = df["tanggal"].max()
    if data_end < today - pd.Timedelta(days=1):
        notes.append(
            f"Dataset berakhir pada {fmt_date(data_end)}, sehingga fitur lag/rolling hotspot yang butuh "
            "data hari-hari terakhir dikosongkan (NaN). Hasil prediksi jadi tidak dapat diandalkan. "
            "Tambahkan data hotspot terbaru ke dataset."
        )
    n_nan = int(feats[CONTRACT_FEATURES].isna().sum().sum())
    if n_nan:
        notes.append(f"{n_nan} nilai fitur kosong (NaN) dikirim ke model.")

    info = {
        "mode": "Cuaca live (Open-Meteo)",
        "data_date": today,
        "target_date": today + pd.Timedelta(days=1),
        "notes": notes,
    }
    return feats[["tanggal"] + CONTRACT_FEATURES], info


# ---------------------------------------------------------------------------
# UI — SIDEBAR (upload)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("📂 1. Model")
    st.caption(
        "Otomatis membaca folder `models/` di samping `app.py`. "
        "Atau upload semua file sekaligus (classifier, regressor, dan metadata tiap model)."
    )
    uploaded_models = st.file_uploader(
        "File model & metadata", type=["json", "pkl", "txt", "cbm"], accept_multiple_files=True,
    )

    st.header("📊 2. Dataset histori")
    st.caption("`dataset_kalimantan_ready.csv` — otomatis dibaca dari folder app jika ada.")
    history_upload = st.file_uploader("Dataset histori (.csv)", type=["csv"])

# --- Dataset ---------------------------------------------------------------

csv_bytes, csv_source = read_dataset_bytes(history_upload)
if csv_bytes is None:
    st.info("⬅️ Taruh `dataset_kalimantan_ready.csv` di folder app atau upload lewat sidebar.")
    st.stop()

try:
    df_history = load_history(csv_bytes)
except Exception as e:
    st.error(f"Gagal membaca dataset: {e}")
    st.stop()

required_cols = ["tanggal"] + CONTRACT_FEATURES
missing_cols = [c for c in required_cols if c not in df_history.columns]
if missing_cols:
    st.error(f"Dataset tidak punya kolom yang dibutuhkan kontrak: {missing_cols}")
    st.stop()

fallback_categories = sorted(df_history["provinsi"].unique())

# --- Model -----------------------------------------------------------------

model_files, unrecognized_files = collect_model_files(uploaded_models)
loaded_models, load_errors, incomplete = {}, {}, {}

for fam, roles in model_files.items():
    if not roles:
        continue
    needed = ["classifier", "regressor", "metadata"]
    absent = [r for r in needed if r not in roles]
    if absent:
        incomplete[fam] = absent
        continue
    try:
        loaded_models[fam] = load_family(
            fam,
            roles["classifier"][0], roles["classifier"][1],
            roles["regressor"][0], roles["regressor"][1],
            roles["metadata"][1],
        )
    except Exception as e:
        load_errors[fam] = e

with st.sidebar:
    st.divider()
    st.subheader("Status")
    st.caption(f"Dataset: {csv_source} · {len(df_history):,} baris".replace(",", "."))
    for fam, label in FAMILY_LABEL.items():
        if fam in loaded_models:
            st.markdown(f"✅ **{label}** · threshold {loaded_models[fam]['threshold']:.4f}")
        elif fam in load_errors:
            st.markdown(f"❌ **{label}** · gagal dimuat")
        elif fam in incomplete:
            st.markdown(f"⚠️ **{label}** · file kurang: {', '.join(incomplete[fam])}")
        else:
            st.markdown(f"⚪ **{label}** · tidak ada file")
    if unrecognized_files:
        st.caption("Nama file tidak dikenali (diabaikan): " + ", ".join(sorted(set(unrecognized_files))))

for fam, err in load_errors.items():
    st.error(f"Model {FAMILY_LABEL[fam]} tidak bisa dipakai:\n\n{err}")

if not loaded_models:
    st.info(
        "⬅️ Belum ada model yang lengkap. Setiap model butuh 3 file: "
        "`*_classifier`, `*_regressor`, dan `*_metadata.json` "
        "(contoh: `xgboost_kalimantan_classifier.json`)."
    )
    st.stop()

# --- Mode & tombol ---------------------------------------------------------

MODE_LAST = "Data terakhir dataset"
MODE_LIVE = "Cuaca live (Open-Meteo)"

with st.sidebar:
    st.divider()
    st.header("🔮 3. Prediksi")
    mode = st.radio(
        "Sumber fitur",
        [MODE_LAST, MODE_LIVE],
        help=(
            "**Data terakhir dataset**: memakai baris terakhir tiap provinsi persis seperti saat training, "
            "memprediksi hari setelahnya.\n\n"
            "**Cuaca live**: cuaca hari ini dari Open-Meteo, hotspot hari ini diinput manual, "
            "lag & rolling dihitung dari dataset."
        ),
    )

    manual_inputs = {}
    if mode == MODE_LIVE:
        with st.expander("Hotspot hari ini (input manual)", expanded=True):
            st.caption("Nilai awal diambil dari baris terakhir dataset. Ganti dengan data hari ini.")
            last_rows = df_history.sort_values("tanggal").groupby("provinsi").tail(1).set_index("provinsi")
            for prov in PROVINSI_CENTROIDS:
                default_hc = float(np.nan_to_num(last_rows["hotspot_count"].get(prov, 0.0)))
                default_frp = float(np.nan_to_num(last_rows["frp_mean"].get(prov, 0.0)))
                st.markdown(f"**{prov}**")
                c1, c2 = st.columns(2)
                hc = c1.number_input("hotspot_count", min_value=0.0, value=default_hc, step=1.0,
                                     key=f"hc_{prov}")
                frp = c2.number_input("frp_mean", min_value=0.0, value=default_frp, step=1.0,
                                      key=f"frp_{prov}")
                manual_inputs[prov] = (hc, frp)

    run_button = st.button("🔮 Prediksi Hari Berikutnya", type="primary", use_container_width=True)

tab1, tab2, tab3 = st.tabs(["📊 Prediksi", "🗺️ Peta Interaktif", "📈 Histori & Eksplorasi"])

# ---------------------------------------------------------------------------
# JALANKAN PREDIKSI (dipakai bersama oleh tab1 & tab2)
# ---------------------------------------------------------------------------

if run_button:
    with st.spinner("Menyiapkan fitur & menjalankan model..."):
        try:
            if mode == MODE_LAST:
                feats, info = features_from_last_rows(df_history)
            else:
                feats, info = build_live_features(df_history, manual_inputs, detect_conventions(df_history))

            if feats.empty:
                st.session_state["pred_df"] = None
                st.error("Tidak ada data yang valid untuk membangun fitur.")
            else:
                pred_df = run_prediction(loaded_models, feats, fallback_categories)
                st.session_state["pred_df"] = pred_df
                st.session_state["pred_feats"] = feats
                st.session_state["pred_info"] = info
                st.session_state["pred_thresholds"] = {f: m["threshold"] for f, m in loaded_models.items()}
        except Exception as e:
            st.session_state["pred_df"] = None
            st.error(f"Terjadi error saat prediksi: {e}")
            st.exception(e)

pred_df = st.session_state.get("pred_df")
pred_info = st.session_state.get("pred_info")
pred_feats = st.session_state.get("pred_feats")
pred_thresholds = st.session_state.get("pred_thresholds", {})

model_cols = [c for c in (pred_df.columns if pred_df is not None else []) if c.startswith("pred_") and c != "pred_ensemble"]

# ---------------------------------------------------------------------------
# TAB 1 — PREDIKSI
# ---------------------------------------------------------------------------

with tab1:
    if pred_df is None:
        st.write("Klik tombol **Prediksi Hari Berikutnya** di sidebar untuk menjalankan.")
    else:
        st.success(
            f"Prediksi untuk **{fmt_date(pred_info['target_date'])}** · "
            f"sumber: {pred_info['mode']} · data s.d. {fmt_date(pred_info['data_date'])} · "
            f"{len(model_cols)} model aktif"
        )
        for note in pred_info["notes"]:
            st.warning(note)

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
                title="Prediksi Jumlah Hotspot Hari Berikutnya (Ensemble)",
                labels={"pred_ensemble": "Prediksi Hotspot", "provinsi": "Provinsi"},
                color="pred_ensemble", color_continuous_scale="OrRd", text_auto=".1f",
            )
            fig.update_layout(coloraxis_showscale=False, height=380)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            show_cols = ["provinsi"] + model_cols + ["pred_ensemble"]
            st.dataframe(
                pred_df[show_cols].style.format({c: "{:.2f}" for c in show_cols if c != "provinsi"}),
                use_container_width=True, hide_index=True,
            )

        with st.expander("Detail: probabilitas, threshold, dan fitur yang dikirim ke model"):
            st.caption(
                "Hard gate per model: jika probabilitas ≥ threshold maka prediksi = keluaran regressor "
                "(minimal 0), selain itu 0. Ensemble = rata-rata prediksi model yang aktif."
            )
            detail = pred_df[["provinsi"]].copy()
            for fam in loaded_models:
                detail[f"p_{fam}"] = pred_df[f"prob_{fam}"]
                detail[f"thr_{fam}"] = pred_thresholds.get(fam)
                detail[f"reg_{fam}"] = pred_df[f"reg_{fam}"]
                detail[f"lolos_gate_{fam}"] = pred_df[f"prob_{fam}"] >= pred_thresholds.get(fam, 1.0)
            st.dataframe(detail, use_container_width=True, hide_index=True)
            st.markdown("**Fitur input**")
            st.dataframe(pred_feats, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 2 — PETA INTERAKTIF
# ---------------------------------------------------------------------------

with tab2:
    if pred_df is None:
        st.write("Jalankan prediksi dulu untuk melihat peta.")
    else:
        st.caption("Warna merepresentasikan prediksi jumlah hotspot (ensemble). Scroll untuk zoom, drag untuk geser, hover untuk detail.")

        plot_df = pred_df.copy()
        # Gunakan kategori risiko untuk pewarnaan peta, bukan skala kontinu.
        # Dengan demikian nilai prediksi 0 selalu masuk kategori Rendah (hijau).
        plot_df["pred_ensemble"] = pd.to_numeric(plot_df["pred_ensemble"], errors="coerce").fillna(0).clip(lower=0)
        risk_order = ["Rendah", "Sedang", "Tinggi", "Ekstrem"]
        risk_colors = {
            "Rendah": "#22c55e",
            "Sedang": "#eab308",
            "Tinggi": "#f97316",
            "Ekstrem": "#ef4444",
        }
        plot_df["risk_label"] = pd.Categorical(
            plot_df["pred_ensemble"].apply(lambda v: risk_level(v)[0]),
            categories=risk_order,
            ordered=True,
        )

        hover_models = {c: ":.2f" for c in model_cols}
        hover_models["pred_ensemble"] = ":.2f"
        hover_models["risk_label"] = True

        if os.path.exists(GEOJSON_PATH):
            geojson_kalimantan, geojson_name_key = load_kalimantan_geojson(
                GEOJSON_PATH, os.path.getmtime(GEOJSON_PATH)
            )
        else:
            geojson_kalimantan, geojson_name_key = None, None

        # Plotly >= 5.24 mengganti trace Mapbox -> trace Map (MapLibre, tanpa token).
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
                color="risk_label",
                color_discrete_map=risk_colors,
                category_orders={"risk_label": risk_order},
                zoom=4.4,
                center={"lat": -0.5, "lon": 113.5},
                opacity=0.75,
                hover_name="provinsi",
                hover_data=hover_models,
                height=560,
                **style_kwarg,
            )
            fig_map.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                showlegend=False,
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
                try:
                    with open(GEOJSON_PATH, "r", encoding="utf-8") as _f:
                        _gj_debug = json.load(_f)
                    _sample_props = _gj_debug.get("features", [{}])[0].get("properties", {})
                    _available_names = sorted({
                        str(feat.get("properties", {}).get(k))
                        for feat in _gj_debug.get("features", [])
                        for k in CANDIDATE_NAME_KEYS if k in feat.get("properties", {})
                    })
                    st.warning(
                        f"📍 File `{os.path.basename(GEOJSON_PATH)}` ditemukan tapi tidak bisa dipakai. "
                        f"Field yang tersedia di properties: `{list(_sample_props.keys())}`. "
                        f"Field nama yang dicoba: `{CANDIDATE_NAME_KEYS}`. "
                        f"Nilai nama yang ketemu: `{_available_names[:10]}`."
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

            hover_bubble = {"lat": False, "lon": False, "bubble_size": False, **hover_models}
            fig_map = scatter_fn(
                plot_df,
                lat="lat", lon="lon",
                size="bubble_size",
                color="risk_label",
                color_discrete_map=risk_colors,
                category_orders={"risk_label": risk_order},
                size_max=55,
                zoom=4.4,
                center={"lat": -0.5, "lon": 113.5},
                hover_name="provinsi",
                hover_data=hover_bubble,
                height=560,
                **style_kwarg,
            )
            fig_map.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                showlegend=False,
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