import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Kolom yang TIDAK boleh dipakai sebagai fitur karena bocor (leakage):
# Global_Sales secara definisi = EU_Sales + JP_Sales + Other_Sales + NA_Sales,
# jadi kalau kolom-kolom itu diikutkan sebagai fitur, model "curang"
# (bukan belajar pola, cuma menjumlahkan). Kita sengaja hanya pakai NA_Sales,
# Year, dan Genre sebagai prediktor yang sah secara bisnis.
KOLOM_BOCOR = ['EU_Sales', 'JP_Sales', 'Other_Sales']


def siapkan_data(filepath):
    """Membaca, membersihkan, dan menyiapkan data untuk training.

    Langkah cleaning:
    1. Cek file ada / tidak (error handling)
    2. Buang baris duplikat
    3. Buang baris dengan nilai kosong (Year, Publisher, dll)
    4. Encoding kolom kategorikal (Genre) jadi one-hot
    5. Split train/test
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di '{filepath}'. "
            "Pastikan file dataset.csv ada di folder Dataset/."
        )

    df = pd.read_csv(filepath)

    jumlah_awal = len(df)
    df = df.drop_duplicates()
    df = df.dropna(subset=['Year', 'Genre', 'NA_Sales', 'Global_Sales'])
    df['Year'] = df['Year'].astype(int)
    jumlah_akhir = len(df)

    print(f"  -> Data awal: {jumlah_awal} baris, setelah cleaning: {jumlah_akhir} baris "
          f"({jumlah_awal - jumlah_akhir} baris dibuang karena duplikat/kosong)")

    # Fitur: NA_Sales (numerik) + Year (numerik) + Genre (kategorikal, di-one-hot)
    fitur_numerik = df[['NA_Sales', 'Year']]
    fitur_genre = pd.get_dummies(df['Genre'], prefix='Genre')
    X = pd.concat([fitur_numerik, fitur_genre], axis=1)
    y = df['Global_Sales']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, df


def eksplorasi_data(df):
    """Melakukan EDA singkat dan menyimpan ringkasannya sebagai grafik & teks."""
    if not os.path.exists('output'):
        os.makedirs('output')

    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    kolom_numerik = ['NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales', 'Global_Sales']
    korelasi = df[kolom_numerik].corr()
    im = axs[0].imshow(korelasi, cmap='coolwarm', vmin=-1, vmax=1)
    axs[0].set_xticks(range(len(kolom_numerik)))
    axs[0].set_yticks(range(len(kolom_numerik)))
    axs[0].set_xticklabels(kolom_numerik, rotation=45, ha='right')
    axs[0].set_yticklabels(kolom_numerik)
    axs[0].set_title('Korelasi Antar Kolom Penjualan')
    for i in range(len(kolom_numerik)):
        for j in range(len(kolom_numerik)):
            axs[0].text(j, i, f'{korelasi.iloc[i, j]:.2f}', ha='center', va='center', fontsize=8)
    fig.colorbar(im, ax=axs[0], fraction=0.046, pad=0.04)

    top_genre_count = df['Genre'].value_counts().head(8)
    axs[1].bar(top_genre_count.index, top_genre_count.values, color='cornflowerblue', edgecolor='black')
    axs[1].set_title('Jumlah Game per Genre (Top 8)')
    axs[1].tick_params(axis='x', rotation=45)
    axs[1].set_ylabel('Jumlah Game')

    plt.tight_layout()
    plt.savefig('output/eda_output.png', dpi=200)
    plt.close(fig)

    with open('output/eda_summary.txt', 'w') as f:
        f.write("=== RINGKASAN EXPLORATORY DATA ANALYSIS (EDA) ===\n\n")
        f.write(f"Jumlah baris setelah cleaning : {len(df)}\n")
        f.write(f"Jumlah kolom                  : {df.shape[1]}\n\n")
        f.write("Statistik deskriptif kolom penjualan:\n")
        f.write(df[kolom_numerik].describe().to_string())
        f.write("\n\nCatatan penting:\n")
        f.write("- Global_Sales = NA_Sales + EU_Sales + JP_Sales + Other_Sales (identitas matematis).\n")
        f.write("  Karena itu EU_Sales/JP_Sales/Other_Sales SENGAJA TIDAK dipakai sebagai fitur\n")
        f.write("  model (menghindari data leakage). Fitur yang dipakai: NA_Sales, Year, Genre.\n")

    print("  -> EDA disimpan ke output/eda_output.png dan output/eda_summary.txt")


def latih_model(X_train, y_train):
    """Melatih & membandingkan dua model: Linear Regression vs Random Forest.

    Menggunakan 5-fold cross-validation pada data training untuk memilih
    model yang lebih baik, bukan cuma mengandalkan satu kali split.
    """
    kandidat = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=200, random_state=42, max_depth=8),
    }

    hasil_cv = {}
    for nama, model in kandidat.items():
        skor = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        hasil_cv[nama] = skor.mean()
        print(f"  -> {nama}: rata-rata R2 cross-validation = {skor.mean():.4f}")
        model.fit(X_train, y_train)

    nama_terbaik = max(hasil_cv, key=hasil_cv.get)
    model_terbaik = kandidat[nama_terbaik]
    print(f"  -> Model terpilih (R2 CV tertinggi): {nama_terbaik}")

    return kandidat, hasil_cv, nama_terbaik, model_terbaik


def evaluasi_dan_simpan(kandidat, hasil_cv, nama_terbaik, model_terbaik, X_test, y_test, df):
    """Mengevaluasi semua model di data test, menyimpan laporan, dan menyimpan model terbaik."""
    if not os.path.exists('output'):
        os.makedirs('output')

    prediksi_semua = {}
    metrik_semua = {}
    for nama, model in kandidat.items():
        pred = model.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        prediksi_semua[nama] = pred
        metrik_semua[nama] = (mse, r2)

    prediksi_terbaik = prediksi_semua[nama_terbaik]
    mse_terbaik, r2_terbaik = metrik_semua[nama_terbaik]

    total_global = df['Global_Sales'].sum()
    total_na = df['NA_Sales'].sum()
    persentase_na = (total_na / total_global) * 100

    with open('output/hasil_analisis.txt', 'w') as f:
        f.write("=== LAPORAN ANALISIS KOMPREHENSIF MINI MACHINE LEARNING ===\n")
        f.write("Dataset : Video Game Sales (Kaggle)\n")
        f.write("Fitur   : NA_Sales, Year, Genre (one-hot)\n")
        f.write("Target  : Global_Sales\n")
        f.write("=" * 70 + "\n\n")

        f.write("[1] PERBANDINGAN MODEL (5-Fold Cross-Validation R2 di data training)\n")
        for nama, skor in hasil_cv.items():
            tanda = "  <-- terpilih" if nama == nama_terbaik else ""
            f.write(f"    - {nama:<20}: {skor:.4f}{tanda}\n")
        f.write("\n")

        f.write("[2] METRIK EVALUASI DI DATA TEST (semua model)\n")
        for nama, (mse, r2) in metrik_semua.items():
            f.write(f"    - {nama:<20}: MSE={mse:.4f}  |  R2={r2:.4f}\n")
        f.write(f"\n    Model terbaik: {nama_terbaik} (MSE={mse_terbaik:.4f}, R2={r2_terbaik:.4f})\n\n")

        f.write("[3] INTERPRETASI HASIL\n")
        f.write(f"    - Nilai R2 sebesar {r2_terbaik:.4f} mengindikasikan bahwa sekitar {r2_terbaik*100:.2f}%\n")
        f.write("      variasi Global_Sales dapat dijelaskan oleh NA_Sales, Year, dan Genre.\n")
        f.write("    - EU_Sales/JP_Sales/Other_Sales sengaja TIDAK dipakai sebagai fitur karena\n")
        f.write("      Global_Sales adalah hasil penjumlahannya (data leakage jika dipakai).\n\n")

        f.write("[4] INSIGHT DATA BISNIS\n")
        f.write(f"    - Pasar Amerika Utara menyumbang sekitar {persentase_na:.2f}% dari seluruh\n")
        f.write("      penjualan video game di dunia, sehingga NA_Sales jadi prediktor kuat.\n")

    joblib.dump(model_terbaik, 'output/model_terbaik.pkl')
    print(f"  -> Laporan disimpan ke output/hasil_analisis.txt")
    print(f"  -> Model terbaik ({nama_terbaik}) disimpan ke output/model_terbaik.pkl")

    return prediksi_terbaik, mse_terbaik, r2_terbaik, nama_terbaik, prediksi_semua


def buat_grafik(df, X_test, y_test, prediksi, mse, r2, nama_model):
    """Membuat dashboard visualisasi 4-panel + panel residual (jadi 6 panel total)."""

    fig, axs = plt.subplots(2, 3, figsize=(24, 12))
    fig.suptitle('Dashboard Analisis Komprehensif Penjualan Video Game', fontsize=20, fontweight='bold')

    ax1, ax2, ax5 = axs[0, 0], axs[0, 1], axs[0, 2]
    ax3, ax4, ax6 = axs[1, 0], axs[1, 1], axs[1, 2]

    ax1.scatter(X_test['NA_Sales'], y_test, color='royalblue', label='Data Uji (Aktual)', alpha=0.5, edgecolors='white', s=50)
    urutan = np.argsort(X_test['NA_Sales'].values)
    ax1.plot(X_test['NA_Sales'].values[urutan], prediksi[urutan], color='crimson', linewidth=2.5, label=f'Prediksi ({nama_model})')
    ax1.set_title('NA Sales vs Global Sales (+ Prediksi)', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Penjualan Amerika Utara (Juta Copy)')
    ax1.set_ylabel('Penjualan Global (Juta Copy)')
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle='--', alpha=0.6)

    textstr = '\n'.join((f'Model: {nama_model}', f'R2 Score: {r2:.3f}', f'MSE: {mse:.3f}'))
    props = dict(boxstyle='round,pad=0.6', facecolor='lightyellow', alpha=0.9, edgecolor='orange')
    ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=11, verticalalignment='top', bbox=props)

    top_10 = df.nlargest(10, 'Global_Sales').copy()
    top_10['Name_Year'] = top_10['Name'] + ' (' + top_10['Year'].astype(str) + ')'
    bars = ax2.barh(top_10['Name_Year'], top_10['Global_Sales'], color='mediumseagreen', edgecolor='black')
    ax2.invert_yaxis()
    ax2.set_title('Top 10 Game Terlaris Sepanjang Masa', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Total Penjualan Global (Juta Copy)')
    ax2.grid(axis='x', linestyle='--', alpha=0.6)
    for bar in bars:
        width = bar.get_width()
        ax2.text(width + 0.5, bar.get_y() + bar.get_height() / 2, f'{width:.2f} M',
                  ha='left', va='center', fontweight='bold', fontsize=9)

    sales_per_year = df.groupby('Year')['Global_Sales'].sum().reset_index()
    ax3.plot(sales_per_year['Year'], sales_per_year['Global_Sales'], marker='o', color='darkorange', linewidth=2)
    ax3.set_title('Tren Total Penjualan Game Global per Tahun', fontsize=13, fontweight='bold')
    ax3.set_xlabel('Tahun Rilis')
    ax3.set_ylabel('Total Penjualan Global (Juta Copy)')
    ax3.grid(True, linestyle='--', alpha=0.6)

    top_genres = df.groupby('Genre')['Global_Sales'].sum().nlargest(5)
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#c2c2f0']
    ax4.pie(top_genres, labels=top_genres.index, autopct='%1.1f%%', startangle=90, colors=colors, wedgeprops={'edgecolor': 'black'})
    ax4.set_title('Pangsa Pasar: Top 5 Genre Game Terlaris', fontsize=13, fontweight='bold')

    residual = y_test.values - prediksi
    ax5.scatter(prediksi, residual, alpha=0.5, color='mediumpurple', edgecolors='white', s=40)
    ax5.axhline(0, color='red', linestyle='--', linewidth=2)
    ax5.set_title('Plot Residual (Cek Kualitas Model)', fontsize=13, fontweight='bold')
    ax5.set_xlabel('Nilai Prediksi')
    ax5.set_ylabel('Residual (Aktual - Prediksi)')
    ax5.grid(True, linestyle='--', alpha=0.6)

    ax6.hist(residual, bins=30, color='slateblue', edgecolor='black', alpha=0.8)
    ax6.set_title('Distribusi Residual', fontsize=13, fontweight='bold')
    ax6.set_xlabel('Residual')
    ax6.set_ylabel('Frekuensi')
    ax6.grid(axis='y', linestyle='--', alpha=0.6)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('output/grafik_output.png', dpi=300)
    plt.close(fig)
    print("Dashboard visualisasi 6-Panel berhasil dibuat! Cek 'output/grafik_output.png'")
