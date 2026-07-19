# 🎮 Prediksi Penjualan Global Video Game

Mini Machine Learning project untuk memprediksi **Penjualan Global (Global Sales)** sebuah video game menggunakan Linear Regression & Random Forest.

Dataset: [Video Game Sales](https://www.kaggle.com/datasets/gregorut/videogamesales) (Kaggle) — 16.598 baris data.

- Dibuat oleh:
- Nama   : [Ilham Aditya Pratama]
- NIM    : [25.11.6407]

## 📊 Preview

![Dashboard](output/grafik_output.png)

## 🎯 Tentang Project

Model memprediksi `Global_Sales` berdasarkan tiga fitur:

- `NA_Sales` — penjualan di Amerika Utara
- `Year` — tahun rilis
- `Genre` — jenis game (di-*encode* jadi one-hot)

> **Catatan:** kolom `EU_Sales`, `JP_Sales`, dan `Other_Sales` **sengaja tidak dipakai** sebagai fitur, karena `Global_Sales` secara matematis adalah hasil penjumlahan kolom-kolom tersebut. Memakainya sebagai fitur akan menyebabkan *data leakage*.

## ⚙️ Alur Program

1. **Cleaning** — buang duplikat & nilai kosong, one-hot encoding `Genre`
2. **EDA** — korelasi antar kolom & distribusi genre
3. **Training** — bandingkan Linear Regression vs Random Forest pakai 5-fold cross-validation
4. **Evaluasi** — hitung MSE & R² di data test, simpan model terbaik
5. **Visualisasi** — dashboard 6 panel

## 🚀 Cara Menjalankan

```bash
git clone <link-repo-ini>
cd UAS_MachineLearning

pip install -r requirements.txt
python main.py
```

Hasil (grafik, laporan, model `.pkl`) otomatis tersimpan di folder `output/`.

## 📁 Struktur Project

```
UAS_MachineLearning/
├── Dataset/
│   └── dataset.csv
├── main.py              # menjalankan seluruh alur program
├── utils.py              # semua fungsi (cleaning, EDA, training, evaluasi, grafik)
├── requirements.txt
├── Readme.txt
└── output/               # dibuat otomatis setelah program dijalankan
    ├── eda_output.png
    ├── eda_summary.txt
    ├── grafik_output.png
    ├── hasil_analisis.txt
    └── model_terbaik.pkl
```

## 📈 Hasil

| Model | R² Cross-Validation | MSE (Test) | R² (Test) |
|---|---|---|---|
| Linear Regression | 0.8542 | 0.3364 | **0.9213** |
| Random Forest | **0.8937** | 1.0158 | 0.7622 |

## 🛠️ Tech Stack

`pandas` · `scikit-learn` · `matplotlib` · `joblib`
