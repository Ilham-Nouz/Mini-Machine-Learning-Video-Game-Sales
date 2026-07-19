from utils import siapkan_data, eksplorasi_data, latih_model, evaluasi_dan_simpan, buat_grafik

def main():
    print("Memulai program Machine Learning...")

    try:
        filepath = 'Dataset/dataset.csv'

        print("\n[1/5] Menyiapkan & membersihkan data...")
        X_train, X_test, y_train, y_test, df = siapkan_data(filepath)

        print("\n[2/5] Melakukan Exploratory Data Analysis (EDA)...")
        eksplorasi_data(df)

        print("\n[3/5] Melatih & membandingkan model (Linear Regression vs Random Forest)...")
        kandidat, hasil_cv, nama_terbaik, model_terbaik = latih_model(X_train, y_train)

        print("\n[4/5] Mengevaluasi model dan menyimpan hasil analisis mendalam...")
        prediksi, mse, r2, nama_terbaik, _ = evaluasi_dan_simpan(
            kandidat, hasil_cv, nama_terbaik, model_terbaik, X_test, y_test, df
        )

        print("\n[5/5] Membuat visualisasi grafik Dashboard...")
        buat_grafik(df, X_test, y_test, prediksi, mse, r2, nama_terbaik)

        print("\nProgram selesai. Semua hasil tersimpan di folder 'output/'.")

    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
    except KeyError as e:
        print(f"\n[ERROR] Kolom yang dibutuhkan tidak ditemukan di dataset: {e}")
    except Exception as e:
        print(f"\n[ERROR] Terjadi kesalahan tak terduga: {e}")


if __name__ == "__main__":
    main()
