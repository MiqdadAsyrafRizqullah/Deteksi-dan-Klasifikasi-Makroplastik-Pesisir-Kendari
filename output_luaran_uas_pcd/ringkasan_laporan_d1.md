# Ringkasan Angka Aktual Hasil Eksekusi (Rubrik D1)

- **Mode:** 10 kelas | `GABUNG_BOTOL=False` | `FILTER_C2PA=False`
- **Dataset:** 1711 file (1601 asli + 110 augmentasi train-only)
- **Split 80/20 Anti-Leakage:** Train = 1391 | Test = 320 (100% asli, 0 grup IMG_XXXX tumpang-tindih)
- **Sampel Tahap 1–3 (non-C2PA):** `AhaConvert_IMG_0882.jpg` (`01_botol_minuman`)
- **Baseline Bernoise:** PSNR = 23.375 dB | SSIM = 0.7828
- **Filter PSNR Tertinggi:** Bilateral Filter (d=5) -> PSNR = 27.515 dB, SSIM = 0.8993

## Evaluasi Akhir Model (20% Data Uji Asli)
                                                      Model  Akurasi  Presisi_Macro  Recall_Macro  F1_Macro
SVM Ciri PCD ({'C': 10, 'gamma': 'scale', 'kernel': 'rbf'})   0.6219         0.6327        0.5993    0.6091
                      CNN Pralatih (MobileNetV2 + SVM Head)   0.8688         0.8856        0.8524    0.8604

## Perbandingan Raw-Only vs +Augmented (Train-Only)
                 Model                     Skenario_Latih  Akurasi  F1_Macro
        SVM (Ciri PCD)               Raw-Only (1281 asli)   0.6219    0.6066
        SVM (Ciri PCD) +Augmented Train-Only (1391 total)   0.6219    0.6091
MobileNetV2 + SVM Head               Raw-Only (1281 asli)   0.8625    0.8441
MobileNetV2 + SVM Head +Augmented Train-Only (1391 total)   0.8688    0.8604

## Uji Ablasi Ciri SVM
                          Kombinasi_Ciri  Jumlah_Fitur  Akurasi_SVM  F1_Macro_SVM
                 1. Warna Saja (HSV+LAB)            40       0.5344        0.5173
         2. Tekstur Saja (GLCM+LBP+Edge)            24       0.4344        0.4256
               3. Bentuk Saja (Geometri)             7       0.3875        0.3943
                      4. Warna + Tekstur            64       0.6000        0.5852
5. Gabungan Semua (Warna+Tekstur+Bentuk)            71       0.6219        0.6091

## Top-5 Ciri ANOVA F-Score (Train Asli)
- `col_a_std`: 89.72
- `perim_area_ratio`: 88.07
- `largest_ratio`: 60.78
- `fg_ratio`: 59.38
- `col_S_std`: 57.51

## Top-5 Kekeliruan Prediksi
- 9 citra `04_bungkus_snack` → `05_sachet_kemasan`
- 6 citra `05_sachet_kemasan` → `04_bungkus_snack`
- 4 citra `10_botol_deterjen_sabun` → `01_botol_minuman`
- 2 citra `10_botol_deterjen_sabun` → `05_sachet_kemasan`
- 2 citra `04_bungkus_snack` → `02_gelas_cup`
