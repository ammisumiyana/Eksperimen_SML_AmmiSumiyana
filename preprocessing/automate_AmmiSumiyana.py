"""
automate_NamaAnda.py
Konversi otomatis dari notebook Eksperimen_NamaAnda.ipynb
Menjalankan seluruh tahap preprocessing Heart Disease dataset secara otomatis.

Dataset: Heart Disease UCI / Kaggle Heart Disease Dataset
Target  : target (0 = tidak sakit jantung, 1 = sakit jantung)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import os
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────
# BAGIAN 3 — MEMUAT DATASET
# ─────────────────────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    """
    Memuat dataset Heart Disease dari file CSV.

    Parameters
    ----------
    filepath : str
        Path ke file CSV dataset mentah.

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(filepath)
    print(f'[LOAD] Dataset dimuat: {df.shape[0]:,} baris, {df.shape[1]} kolom')
    print(f'[LOAD] Kolom: {list(df.columns)}')
    return df


# ─────────────────────────────────────────────────────────────
# BAGIAN 5 — DATA PREPROCESSING
# ─────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Melakukan seluruh tahap preprocessing:
      5.1  Seleksi kolom relevan
      5.2  Penanganan missing values
      5.3  Penghapusan duplikat
      5.4  Encoding variabel kategorikal
      5.5  Penanganan outlier (IQR clipping)
      5.6  Standarisasi fitur numerik

    Parameters
    ----------
    df : pd.DataFrame  — DataFrame mentah hasil load_data()

    Returns
    -------
    pd.DataFrame — DataFrame yang sudah bersih dan siap dilatih
    """
    df_p = df.copy()

    # Pastikan nama kolom konsisten (lowercase, tanpa spasi)
    df_p.columns = df_p.columns.str.lower().str.strip().str.replace(' ', '_')

    # ── 5.1 Seleksi kolom (sesuaikan dengan dataset Anda) ──
    expected_cols = [
        'age', 'sex', 'cp', 'trestbps', 'chol',
        'fbs', 'restecg', 'thalach', 'exang',
        'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    # Ambil kolom yang ada saja
    available = [c for c in expected_cols if c in df_p.columns]
    df_p = df_p[available].copy()
    print(f'[PREP] Kolom yang digunakan: {available}')

    # Pisahkan fitur numerik & kategorikal
    num_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    num_features = [c for c in num_features if c in df_p.columns]

    cat_features = ['sex', 'cp', 'fbs', 'restecg',
                    'exang', 'slope', 'ca', 'thal']
    cat_features = [c for c in cat_features if c in df_p.columns]

    # ── 5.2 Missing Values ──
    if df_p.isnull().sum().sum() > 0:
        df_p[num_features] = SimpleImputer(
            strategy='median').fit_transform(df_p[num_features])
        if cat_features:
            df_p[cat_features] = SimpleImputer(
                strategy='most_frequent').fit_transform(df_p[cat_features])
        print('[PREP] Missing values ditangani.')
    else:
        print('[PREP] Tidak ada missing values.')

    # ── 5.3 Duplikat ──
    before = len(df_p)
    df_p.drop_duplicates(inplace=True)
    removed = before - len(df_p)
    df_p.reset_index(drop=True, inplace=True)
    print(f'[PREP] Duplikat dihapus: {removed} baris (sisa: {len(df_p)})')

    # ── 5.4 Encoding ──
    # Untuk kolom kategorikal yang bertipe object (string)
    obj_cols = df_p.select_dtypes(include='object').columns.tolist()
    obj_cols = [c for c in obj_cols if c != 'target']
    for col in obj_cols:
        df_p[col] = LabelEncoder().fit_transform(df_p[col].astype(str))
    print(f'[PREP] Encoding selesai untuk: {obj_cols if obj_cols else "tidak ada kolom object"}')

    # Pastikan seluruh kolom kategorikal bertipe int
    for col in cat_features:
        if col in df_p.columns:
            df_p[col] = df_p[col].astype(int)

    # ── 5.5 Outlier (IQR Clipping) ──
    for col in num_features:
        if col in df_p.columns:
            Q1 = df_p[col].quantile(0.25)
            Q3 = df_p[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df_p[col] = df_p[col].clip(lower, upper)
    print('[PREP] Outlier di-clip dengan metode IQR.')

    # ── 5.6 Standarisasi ──
    valid_num = [c for c in num_features if c in df_p.columns]
    df_p[valid_num] = StandardScaler().fit_transform(df_p[valid_num])
    print('[PREP] Standarisasi fitur numerik selesai.')

    return df_p


# ─────────────────────────────────────────────────────────────
# SPLIT & SAVE
# ─────────────────────────────────────────────────────────────
def split_and_save(
        df_p: pd.DataFrame,
        target_col: str = 'target',
        out_dir: str = 'heartdisease_preprocessing',
        test_size: float = 0.2,
        random_state: int = 42) -> tuple:
    """
    Melakukan train-test split stratifikasi dan menyimpan ke CSV.

    Parameters
    ----------
    df_p         : DataFrame hasil preprocess()
    target_col   : nama kolom target
    out_dir      : folder output
    test_size    : proporsi data test (default 0.2)
    random_state : seed

    Returns
    -------
    tuple : (X_train, X_test, y_train, y_test)
    """
    X = df_p.drop(target_col, axis=1)
    y = df_p[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    os.makedirs(out_dir, exist_ok=True)
    X_train.to_csv(f'{out_dir}/X_train.csv', index=False)
    X_test.to_csv(f'{out_dir}/X_test.csv',   index=False)
    y_train.to_csv(f'{out_dir}/y_train.csv', index=False)
    y_test.to_csv(f'{out_dir}/y_test.csv',   index=False)

    print(f'[SAVE] Data disimpan ke folder: {out_dir}/')
    print(f'       Train : {X_train.shape[0]} baris × {X_train.shape[1]} fitur')
    print(f'       Test  : {X_test.shape[0]} baris × {X_test.shape[1]} fitur')
    print(f'       Distribusi target train:\n{y_train.value_counts().to_string()}')

    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import sys

    filepath = (sys.argv[1]
                if len(sys.argv) > 1
                else '../heart_disease_dataset.csv')

    print('=' * 55)
    print('  AUTOMATE PREPROCESSING — HEART DISEASE DATASET')
    print('=' * 55)

    df   = load_data(filepath)
    df_p = preprocess(df)
    split_and_save(df_p)

    print('=' * 55)
    print('  PREPROCESSING SELESAI!')
    print('=' * 55)
