import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix
)
from sklearn.utils.class_weight import compute_sample_weight

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    print("\n[INFO] Modul 'shap' tidak ditemukan. Melewati analisis SHAP.")

warnings.filterwarnings('ignore')

# ==========================================
# 1. PERSIAPAN DATA & FEATURE ENGINEERING
# ==========================================
file_path = "data/Data_BMKG_Jakarta_Pusat_2025.xlsx"
df = pd.read_excel(file_path, usecols="A:K")
df.columns = df.columns.str.strip()
df.rename(columns={'Kolom ID': 'DATE'}, inplace=True)
df['DATE'] = pd.to_datetime(df['DATE'])
df = df.sort_values("DATE").reset_index(drop=True)

df["TEMP_RANGE"] = df["TX"] - df["TN"]
df["TX_minus_TAVG"] = df["TX"] - df["TAVG"]
df["TAVG_minus_TN"] = df["TAVG"] - df["TN"]
df["IS_HOT_DAY"] = (df["TAVG"] > 30).astype(int)
df["RH_AVG"] = df["RH_AVG"]
df["TEMP_RH_PRODUCT"] = df["TAVG"] * df["RH_AVG"]
df["RH_HIGH"] = (df["RH_AVG"] > 80).astype(int)
df["RH_LOW"] = (df["RH_AVG"] < 60).astype(int)
df["RAIN_FLAG"] = (df["RR"] > 0).astype(int)
df["LOG_RR"] = np.log1p(df["RR"])
df["RR_3d_sum"] = df["RR"].rolling(window=3, min_periods=1).sum()
df["RR_7d_sum"] = df["RR"].rolling(window=7, min_periods=1).sum()
df["SS_NORM"] = df["SS"] / 24.0
df["CLOUDY_FLAG"] = (df["SS_NORM"] < 0.3).astype(int)

deg_to_rad = np.pi / 180.0
df["FF_X_U"] = df["FF_X"] * np.sin(df["DDD_X"] * deg_to_rad)
df["FF_X_V"] = df["FF_X"] * np.cos(df["DDD_X"] * deg_to_rad)
df["FF_AVG_U"] = df["FF_AVG"] * np.sin(df["DDD_CAR"] * deg_to_rad)
df["FF_AVG_V"] = df["FF_AVG"] * np.cos(df["DDD_CAR"] * deg_to_rad)
df["FF_DIFF"] = df["FF_X"] - df["FF_AVG"]
df["WIND_STRONG_FLAG"] = (df["FF_X"] >= 10).astype(int)
df['DAY_OF_YEAR'] = df['DATE'].dt.dayofyear
df['DOY_SIN'] = np.sin(2 * np.pi * df['DAY_OF_YEAR'] / 365)
df['DOY_COS'] = np.cos(2 * np.pi * df['DAY_OF_YEAR'] / 365)

def create_lag_features(dataframe, column_name, lags=[1, 2, 3]):
    for lag in lags:
        dataframe[f'{column_name}_lag_{lag}'] = dataframe[column_name].shift(lag)
    return dataframe

df = create_lag_features(df, 'RR')
df = create_lag_features(df, 'TAVG')
df = create_lag_features(df, 'RH_AVG')
df = create_lag_features(df, 'FF_AVG')

# Target (Curah Hujan > 0)
df['TARGET_BESOK_HUJAN'] = df['RAIN_FLAG'].shift(-1)
df = df.dropna().reset_index(drop=True)

features = [
    'TEMP_RANGE', 'TX_minus_TAVG', 'TAVG_minus_TN', 'IS_HOT_DAY',
    'RH_AVG', 'TEMP_RH_PRODUCT', 'RH_HIGH', 'RH_LOW',
    'LOG_RR', 'RR_3d_sum', 'RR_7d_sum', 'RAIN_FLAG',
    'SS_NORM', 'CLOUDY_FLAG',
    'FF_X_U', 'FF_X_V', 'FF_AVG_U', 'FF_AVG_V', 'FF_DIFF', 'WIND_STRONG_FLAG',
    'DOY_SIN', 'DOY_COS',
    'RR_lag_1', 'RR_lag_2', 'RR_lag_3',
    'TAVG_lag_1', 'TAVG_lag_2', 'TAVG_lag_3',
    'RH_AVG_lag_1', 'RH_AVG_lag_2', 'RH_AVG_lag_3',
    'FF_AVG_lag_1', 'FF_AVG_lag_2', 'FF_AVG_lag_3'
]

X = df[features]
y = df['TARGET_BESOK_HUJAN'].astype(int)

# ==========================================
# 2. DATA SPLIT (80% Train, 20% Test)
# ==========================================
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"📦 Train Data: {len(X_train)} baris | Test Data: {len(X_test)} baris\n")

# ==========================================
# 3. BASE MODELS (5 Algoritma Terbaik)
# ==========================================
spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
sw_train = compute_sample_weight(class_weight='balanced', y=y_train)

base_models = {
    'RF': RandomForestClassifier(n_estimators=200, max_depth=6, class_weight='balanced', random_state=42),
    'GB_Sklearn': GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
    'XGB': xgb.XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, random_state=42, verbosity=0),
    'LGBM': lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, min_child_samples=20, subsample=0.8, class_weight='balanced', random_state=42, verbose=-1),
    'CatBoost': CatBoostClassifier(iterations=100, learning_rate=0.05, depth=3, auto_class_weights='Balanced', random_state=42, verbose=0)
}

# ==========================================
# 4. TIME SERIES CV (OOF PREDICTIONS) & CV TRACKING
# ==========================================
print("🔄 Membuat OOF Stacking (5 Fold) & Menghitung CV Tiap Model...")
tscv = TimeSeriesSplit(n_splits=5)
oof_preds = np.zeros((len(X_train), len(base_models)))

# Dictionary untuk menyimpan riwayat skor CV F1 per model
cv_f1_scores = {name: [] for name in base_models.keys()}

for fold, (tr_idx, val_idx) in enumerate(tscv.split(X_train)):
    X_f_tr, y_f_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
    X_f_val, y_f_val = X_train.iloc[val_idx], y_train.iloc[val_idx] # Ambil nilai aktual validasi
    
    # Hitung bobot sampel untuk fold saat ini khusus untuk GB_Sklearn
    sw_fold = compute_sample_weight(class_weight='balanced', y=y_f_tr)

    for i, (name, model) in enumerate(base_models.items()):
        m = clone(model)
        if name == 'GB_Sklearn':
            m.fit(X_f_tr, y_f_tr, sample_weight=sw_fold)
        else:
            m.fit(X_f_tr, y_f_tr)
            
        # Prediksi probabilitas
        prob_val = m.predict_proba(X_f_val)[:, 1]
        oof_preds[val_idx, i] = prob_val
        
        # Hitung dan simpan F1-Score di fold ini (Threshold 0.5)
        pred_val = (prob_val >= 0.5).astype(int)
        cv_f1_scores[name].append(f1_score(y_f_val, pred_val))

# Ambil Rata-Rata F1-Score CV
mean_cv_f1 = {name: np.mean(scores) for name, scores in cv_f1_scores.items()}

# ==========================================
# 5. META MODEL: LASSO CV (Positive Constraint)
# ==========================================
print("\n⚡ Melatih Meta-Model LassoCV (Penyeleksi Model)...")
meta_model = LassoCV(
    alphas=np.logspace(-4, 1, 50), 
    cv=TimeSeriesSplit(n_splits=5), 
    positive=True, # Mencegah bobot minus secara absolut
    random_state=42
)
meta_model.fit(oof_preds, y_train)

print(f"   ✅ Best Alpha: {meta_model.alpha_:.5f}")
print("   ⚖️ Bobot Kombinasi Lasso (0.0000 berarti model tersebut diabaikan):")
for name, coef in zip(base_models.keys(), meta_model.coef_):
    print(f"      - {name:<12}: {coef:.4f}")

# Estimasi CV F1-Score untuk Stacking Lasso (Prediksi pada OOF Train)
oof_stack_prob = np.clip(meta_model.predict(oof_preds), 0, 1)
oof_stack_pred = (oof_stack_prob >= 0.5).astype(int)
stack_cv_f1 = f1_score(y_train, oof_stack_pred)

# ==========================================
# 6. TRAINING FINAL & PREDIKSI TEST SET
# ==========================================
print("\n🌳 Melatih ulang base models pada seluruh data Train...")
trained_base_models = {}
for name, model in base_models.items():
    if name == 'GB_Sklearn':
        model.fit(X_train, y_train, sample_weight=sw_train)
    else:
        model.fit(X_train, y_train)
    trained_base_models[name] = model

stacked_test = np.zeros((len(X_test), len(trained_base_models)))
for i, model in enumerate(trained_base_models.values()):
    stacked_test[:, i] = model.predict_proba(X_test)[:, 1]

# Prediksi Stacking Lasso
y_prob_stack = np.clip(meta_model.predict(stacked_test), 0, 1)
y_pred_stack = (y_prob_stack >= 0.5).astype(int)

# ==========================================
# 7. EVALUASI DAN PERBANDINGAN LENGKAP
# ==========================================
def get_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return [
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, zero_division=0),
        recall_score(y_true, y_pred),
        f1_score(y_true, y_pred),
        roc_auc_score(y_true, y_prob)
    ]

# Tambahkan CV F1-Score sebagai baris paling atas
df_metrics = pd.DataFrame(index=['CV F1-Score', 'Akurasi', 'Presisi', 'Recall', 'F1-Score', 'ROC-AUC'])

for i, (name, model) in enumerate(trained_base_models.items()):
    y_prob_base = stacked_test[:, i]
    # Masukkan nilai CV diikuti nilai Test Set
    df_metrics[name] = [mean_cv_f1[name]] + get_metrics(y_test, y_prob_base)

# Masukkan evaluasi Stacking
df_metrics['⭐ STACKING (Lasso)'] = [stack_cv_f1] + get_metrics(y_test, y_prob_stack)

print("\n--- 🏆 HASIL PERBANDINGAN MODEL PADA TEST SET 🏆 ---")
print(df_metrics.round(3).to_string())

# ==========================================
# 8. VISUALISASI CONFUSION MATRIX TERBAIK
# ==========================================
cm_best = confusion_matrix(y_test, y_pred_stack)

plt.figure(figsize=(6, 5))
labels = ['Tidak Hujan', 'Hujan']
sns.heatmap(cm_best, annot=True, fmt='d', cmap='Oranges', xticklabels=labels, yticklabels=labels)
plt.title('Confusion Matrix - Stacking Lasso', fontweight='bold')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.tight_layout()
plt.savefig('confusion_matrix_lasso.png', dpi=150)
print("\n[INFO] Confusion Matrix tersimpan sebagai 'confusion_matrix_lasso.png'")
# ==========================================
# 9. SHAP ANALYSIS KHUSUS LIGHTGBM (PEMENANG LASSO)
# ==========================================
if SHAP_OK:
    print("\n🔍 Membedah Logika Model Dominan dengan SHAP...")
    print("   [Alasan] Berdasarkan bobot LassoCV, model LightGBM terpilih sebagai penyumbang terbesar/tunggal.")
    print("   [Alasan] Oleh karena itu, kita melakukan analisis SHAP khusus pada LightGBM untuk memahami logika keputusannya.")
    
    lgbm_final = trained_base_models['LGBM']
    explainer = shap.TreeExplainer(lgbm_final)
    shap_values = explainer.shap_values(X_test)
    
    # Format output SHAP LightGBM bisa list atau matrix 3D tergantung versinya
    shap_values_pos = shap_values[1] if isinstance(shap_values, list) else shap_values

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_pos, X_test, show=False)
    plt.title("SHAP Summary - Mengapa LightGBM Memprediksi Hujan?\n", fontweight='bold')
    plt.tight_layout()
    plt.savefig('shap_lightgbm.png', dpi=150)
    print("   💾 Gambar SHAP tersimpan sebagai 'shap_lightgbm.png'")