# PilahPesisir Kendari — Deteksi & Klasifikasi Makroplastik Pesisir

Aplikasi web interaktif (**Streamlit**) untuk Proyek UAS Pengolahan Citra Digital **Kelompok 1 (Topik 10)**, Jurusan Teknik Informatika, Fakultas Teknik, Universitas Halu Oleo.

## Anggota Kelompok 1
- **Miqdad Asyraf Rizqullah** (E1E124041)
- **Diva Pratiwi Sarmudin** (E1E124031)
- **Annisa Nurul Faizah** (E1E124057)
- **Dosen Pengampu:** Rizal Adi Saputra, S.T., M.Kom.

## Ringkasan Metode & Kinerja (1.711 Citra Pesisir Kendari)
- **Dataset:** 1.601 foto asli lapangan Kendari (Pantai Pulau Kelapa Bungutoko, Masjid Al-Alam, Bat-Bat) + 110 augmentasi *train-only*, pembagian **80/20 anti-data leakage** (`1.391` latih : `320` uji 100% asli).
- **Tahap 1 (Pra-proses):** CIELAB CLAHE (L*) + Bilateral Filter (`PSNR = 27,515 dB`, `SSIM = 0,8993`).
- **Tahap 2 & 3 (Segmentasi & Morfologi):** Hibrid HSV-LAB (*border prior* + peredam bayangan) + Otsu, Canny, Opening `5×5`, Closing `9×9`, `Binary Fill Holes`, CCL, dan simulasi `Watershed`.
- **Tahap 4 (Klasifikasi 10 Kelas):**
  - `SVM 71-Ciri Manual`: Akurasi **62,19%** (`F1 Macro = 0,6091`)
  - `MobileNetV2-SVM (+Aug)`: Akurasi **86,88%** (`F1 Macro = 0,8604`, Presisi `0,8856`, Recall `0,8524`)

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Pilih repository GitHub ini di [share.streamlit.io](https://share.streamlit.io).
2. Set **Main file path** ke `app.py`.
3. Klik **Deploy**.
