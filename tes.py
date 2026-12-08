"""
Script diagnostik — jalankan langsung: python test_load.py
Letakkan di folder yang sama dengan file model kamu.
"""

import os
import joblib
from xgboost import XGBClassifier, XGBRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

FILES_TO_CHECK = [
    "model_xgboost_clf.json",
    "model_xgboost_reg.json",
    "model_lightgbm_hurdle.pkl",
    "model_catboost_clf.cbm",
    "model_catboost_reg.cbm",
]

print("=== Cek ukuran file ===")
for f in FILES_TO_CHECK:
    if os.path.exists(f):
        print(f"{f}: {os.path.getsize(f):,} bytes")
    else:
        print(f"{f}: TIDAK DITEMUKAN di folder ini!")

print("\n=== Coba load XGBoost classifier (JSON, native format) ===")
try:
    clf = XGBClassifier()
    clf.load_model("model_xgboost_clf.json")
    print("OK")
except Exception as e:
    print("GAGAL:", repr(e))

print("\n=== Coba load XGBoost regressor (JSON, native format) ===")
try:
    reg = XGBRegressor()
    reg.load_model("model_xgboost_reg.json")
    print("OK")
except Exception as e:
    print("GAGAL:", repr(e))

print("\n=== Coba load LightGBM bundle ===")
try:
    bundle = joblib.load("model_lightgbm_hurdle.pkl")
    print("OK — keys:", list(bundle.keys()))
except Exception as e:
    print("GAGAL:", repr(e))

print("\n=== Coba load CatBoost classifier ===")
try:
    clf = CatBoostClassifier()
    clf.load_model("model_catboost_clf.cbm")
    print("OK")
except Exception as e:
    print("GAGAL:", repr(e))

print("\n=== Coba load CatBoost regressor ===")
try:
    reg = CatBoostRegressor()
    reg.load_model("model_catboost_reg.cbm")
    print("OK")
except Exception as e:
    print("GAGAL:", repr(e))