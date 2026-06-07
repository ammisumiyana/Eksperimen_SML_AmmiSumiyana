# Eksperimen_SML_NamaAnda — Heart Disease Prediction

Repository eksperimen untuk submission kelas **Membangun Sistem Machine Learning (SMSML)**.

## Dataset
**Heart Disease UCI** — Prediksi penyakit jantung berdasarkan fitur medis pasien.  
- **Target** : `target` (0 = tidak sakit jantung, 1 = sakit jantung)
- **Fitur** : `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`

## Struktur Folder

```
Eksperimen_SML_NamaAnda/
├── .github/
│   └── workflows/
│       └── preprocessing.yml         ← GitHub Actions (Advance)
├── heart_disease_dataset.csv         ← Dataset mentah
├── preprocessing/
│   ├── Eksperimen_NamaAnda.ipynb     ← Notebook eksperimen
│   ├── automate_NamaAnda.py          ← Script otomasi preprocessing
│   └── heartdisease_preprocessing/   ← Hasil preprocessing
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
└── README.md
```

## Cara Menjalankan

### Manual (notebook)
```bash
jupyter notebook preprocessing/Eksperimen_NamaAnda.ipynb
```

### Otomatis (script)
```bash
cd preprocessing
python automate_NamaAnda.py ../heart_disease_dataset.csv
```

### GitHub Actions
Workflow akan berjalan otomatis saat:
- Push ke branch `main` yang mengubah `heart_disease_dataset.csv` atau `automate_NamaAnda.py`
- Dipantik secara manual via *workflow_dispatch*
