====================================================================
UAS MACHINE LEARNING - PREDIKSI PENJUALAN GLOBAL VIDEO GAME
====================================================================

1. DESKRIPSI PROJECT
---------------------
Program ini membangun model Machine Learning untuk memprediksi
Penjualan Global (Global_Sales) sebuah video game berdasarkan:
- NA_Sales  (penjualan di Amerika Utara)
- Year      (tahun rilis)
- Genre     (jenis game, di-encode one-hot)

Dataset yang dipakai: Video Game Sales (Kaggle), 16.598 baris data.

Catatan penting soal desain fitur:
Global_Sales = NA_Sales + EU_Sales + JP_Sales + Other_Sales (identitas
matematis pada dataset ini). Karena itu EU_Sales, JP_Sales, dan
Other_Sales SENGAJA TIDAK dipakai sebagai fitur model, supaya model
benar-benar belajar pola bisnis, bukan sekadar menjumlahkan angka
(menghindari data leakage).

2. ALUR PROGRAM
----------------
1. Membaca & membersihkan data (buang duplikat & nilai kosong)
2. Exploratory Data Analysis (EDA): korelasi antar kolom, distribusi genre
3. Melatih & membandingkan 2 model: Linear Regression vs Random Forest
   (dievaluasi dengan 5-fold cross-validation)
4. Memilih model terbaik, mengevaluasi di data test (MSE & R2)
5. Menyimpan model terbaik (.pkl) dan laporan analisis (.txt)
6. Membuat dashboard visualisasi 6 panel (.png)

3. CARA MENJALANKAN
--------------------
a. Buat virtual environment (opsional tapi disarankan):
   python -m venv venv
   venv\Scripts\activate      (Windows)
   source venv/bin/activate   (Mac/Linux)

b. Install dependency:
   pip install -r requirements.txt

c. Jalankan program:
   python main.py

4. STRUKTUR FOLDER
-------------------
UAS_MachineLearning/
|-- Dataset/
|   `-- dataset.csv
|-- output/
|   |-- eda_output.png
|   |-- eda_summary.txt
|   |-- grafik_output.png
|   |-- hasil_analisis.txt
|   `-- model_terbaik.pkl
|-- main.py
|-- utils.py                 
|-- requirements.txt
`-- Readme.txt

5. HASIL SINGKAT
-----------------
Random Forest terbukti lebih unggul dibanding Linear Regression pada
cross-validation, sehingga dipilih sebagai model final. Detail lengkap
metrik (MSE, R2) ada di output/hasil_analisis.txt setelah program
dijalankan.
