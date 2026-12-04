# Prediksi Mahasiswa Berisiko dalam Keberhasilan Studi

Projek klasifikasi untuk memprediksi apakah seorang mahasiswa termasuk kategori **berisiko gagal menyelesaikan studi** berdasarkan karakteristik demografis, pola aktivitas pembelajaran online, dan partisipasi asesmen. Dibangun sebagai bagian dari portofolio data science.

## Daftar Isi

1. [Latar Belakang](#latar-belakang)
2. [Dataset](#dataset)
3. [Metodologi](#metodologi)
4. [Hasil](#hasil)
5. [Insight Utama](#insight-utama)
6. [Struktur File](#struktur-file)
7. [Cara Menjalankan](#cara-menjalankan)
8. [Keterbatasan](#keterbatasan)
9. [Tools dan Library](#tools-dan-library)

## Latar Belakang

Keberhasilan mahasiswa dalam menyelesaikan studi dipengaruhi banyak faktor, bukan cuma kemampuan akademik. Latar belakang pendidikan, beban studi, pola aktivitas belajar di sistem online, ketepatan mengumpulkan tugas, dan konsistensi keterlibatan dari minggu ke minggu semuanya ikut nentuin.

Dengan deteksi dini mahasiswa berisiko, pihak kampus bisa ngasih intervensi sebelum mahasiswa benar-benar putus di tengah jalan. Projek ini membangun model machine learning untuk memprediksi status risiko tersebut dengan metrik F1 score.

## Dataset

Sumber: [Data Science Club Olympiads Competition](https://www.kaggle.com/competitions/data-science-club-olympiads-competition/overview) di Kaggle.

| Properti | Nilai |
|---|---|
| Jumlah baris train | 26.086 |
| Jumlah baris test | 6.502 |
| Jumlah fitur | 63 |
| Target | `at_risk` (0 = aman, 1 = berisiko) |
| Proporsi target | 52,7% berisiko, 47,3% aman |
| Metrik evaluasi | F1 score |

Fitur mencakup data demografis (`age_band`, `gender`, `region`, `highest_education`, `imd_band`), beban studi (`code_module`, `studied_credits`, `num_of_prev_attempts`), pola interaksi (`interaction_volume`, `active_days`, `week1_interactions` sampai `week4_interactions`), dan partisipasi asesmen (`assessment_completion_rate`, `no_submission_by_cutoff`, `submission_delay_*`).

## Metodologi

Pipeline standar machine learning dengan prinsip **cek dulu, perbaiki seperlunya, jangan buang informasi yang masih bisa dipakai**.

1. **Data Pre-processing**
   Bersihkan nilai kosong tersamar (`-`, `?`) pada `highest_education` dan `imd_band`, seragamkan format `region` yang tidak konsisten, pertahankan sentinel `-1` di kolom delay submission karena itu sinyal "tidak pernah submit".

2. **Exploratory Data Analysis**
   Cek keseimbangan target, statistik deskriptif, korelasi dengan target, hubungan fitur kategorikal dengan target, dan sanity check distribusi train vs test (tidak ada distribution shift).

3. **Feature Engineering**
   Tambah 18 fitur baru: flag sentinel, agregat interaksi mingguan, rasio efisiensi (interaksi per hari, situs per hari), konsistensi skor, fitur interaksi antar variabel top (`engagement_score`), dan flag perilaku.

4. **Modeling**
   LightGBM dengan 5-fold StratifiedKFold. Objektif pelatihan pakai `binary_logloss` (halus untuk dioptimasi), F1 dioptimasi belakangan lewat threshold tuning. Kolom kategorikal ditangani native tanpa one-hot encoding.

5. **Threshold Tuning**
   Pencarian threshold terbaik dilakukan di prediksi out-of-fold, bukan di test, untuk menghindari leakage.

6. **Evaluasi**
   F1, Precision, Recall, Confusion Matrix, dan Feature Importance.

## Hasil

| Metrik | Nilai |
|---|---|
| F1 Score @ threshold 0.5 | 0,7596 |
| F1 Score @ threshold 0.385 (terbaik) | **0,7731** |
| Precision | 0,7342 |
| Recall | 0,8163 |

**Confusion Matrix (OOF):**

|  | Prediksi: Aman | Prediksi: Berisiko |
|---|---|---|
| Aktual: Aman | 8.269 | 4.064 |
| Aktual: Berisiko | 2.526 | 11.227 |

**Catatan:** Recall lebih tinggi dari Precision adalah konsekuensi disengaja dari threshold tuning. Model lebih "cepat curiga" untuk label berisiko, yang sesuai dengan konteks pencegahan dini (lebih baik over-flag daripada ngelewatin mahasiswa berisiko).

## Insight Utama

1. **`no_submission_by_cutoff` adalah sinyal paling kuat** (korelasi +0,438). Mahasiswa yang tidak submit tugas sampai batas waktu, 94% di antaranya berisiko.

2. **Perilaku lebih prediktif daripada nilai asesmen.** Fitur aktivitas (interaksi, hari aktif, completion rate) korelasinya lebih tinggi daripada skor asesmen itu sendiri.

3. **Faktor demografis monotonik dan masuk akal.** Pendidikan lebih tinggi, usia lebih tua, dan status ekonomi lebih baik berasosiasi dengan risiko lebih rendah. Mahasiswa `imd_band` 0 sampai 10% punya risiko ~65%, sedangkan 90 sampai 100% hanya ~40%.

4. **Modul kuliah membawa informasi nyata.** Selisih risiko antar modul mencapai 30 poin (M01 ~30% vs M03 ~60%), menunjukkan tingkat kesulitan atau profil peserta tiap modul berbeda signifikan.

5. **Discrepancy korelasi vs feature importance.** `no_submission_by_cutoff` punya korelasi tertinggi tapi tidak muncul di top feature importance LightGBM. Ini karena LightGBM default pakai metrik "split count" yang menguntungkan fitur kontinu (bisa dipakai dengan banyak threshold), sedangkan fitur biner hanya dipakai satu kali per path.

## Struktur File

```
.
├── README.md
├── prediksi_mahasiswa_berisiko.ipynb    # Notebook utama
├── data/
│   ├── train.csv                        # Data latih (perlu diunduh dari Kaggle)
│   ├── test.csv                         # Data uji (perlu diunduh dari Kaggle)
│   └── sample_submission.csv            # Format output
└── output/
    ├── prediksi_test.csv                # Prediksi threshold 0,385
    └── prediksi_test_050.csv            # Prediksi threshold 0,5 (cadangan)
```

## Cara Menjalankan

1. Clone repo ini.
2. Unduh dataset dari [link Kaggle](https://www.kaggle.com/competitions/data-science-club-olympiads-competition/data), taruh di folder `data/`.
3. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn lightgbm
   ```
4. Jalankan notebook dari atas ke bawah:
   ```bash
   jupyter notebook prediksi_mahasiswa_berisiko.ipynb
   ```
5. Hasil prediksi disimpan di `prediksi_test.csv`.

Semua hasil bisa direproduksi karena seed acak dikunci di `SEED = 42`.

## Keterbatasan

1. **Model mencapai ceiling di sekitar F1 0,77 sampai 0,78** dengan teknik standar (LGB tunggal, ensemble, stacking, target encoding). Mencapai 0,80 ke atas kemungkinan butuh data eksternal, pseudo-labeling, atau feature engineering berbasis domain expertise yang lebih dalam.

2. **Fitur bimodal 0/1 (`no_submission_by_cutoff`, `assessment_completion_rate`) sangat dekat ke definisi target.** Masih valid dipakai (bukan leakage masa depan), tapi jadi penjelasan utama kenapa model bisa dapat F1 tinggi dengan setup sederhana.

3. **Model bersifat prediktif, bukan kausal.** Fakta bahwa disabilitas berasosiasi dengan risiko tinggi bukan berarti disabilitas menyebabkan kegagalan studi, melainkan mungkin sistem belum cukup inklusif.

4. **Threshold tuning berdasarkan OOF** mungkin sedikit optimistik. Threshold 0,5 disiapin sebagai cadangan kalau performa di data baru ternyata lebih rendah dari estimasi lokal.

5. **Interpretasi feature importance** sebaiknya dilakukan dengan beberapa metode (split count, gain, SHAP) untuk kesimpulan yang lebih robust, bukan cuma default LightGBM.

## Tools dan Library

- Python 3.10+
- pandas, numpy (manipulasi data)
- matplotlib, seaborn (visualisasi)
- scikit-learn (cross validation, metrik)
- LightGBM (model utama)
- Jupyter Notebook
