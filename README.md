# PilahPesisir Kendari — Deteksi dan Klasifikasi Makroplastik Pesisir Kendari

Aplikasi web interaktif (**Streamlit**) dan repositori kode untuk Proyek Akhir (UAS) Mata Kuliah **Pengolahan Citra Digital (`EEA65058`)** — **Kelompok 1 (Topik 10)**, Jurusan Teknik Informatika, Fakultas Teknik, Universitas Halu Oleo.

> **Judul Riset:** *Deteksi dan Klasifikasi Makroplastik Pesisir Kendari Berbasis Segmentasi HSV-LAB, Morfologi, dan MobileNetV2-SVM*

---

## 👥 Identitas Kelompok & Tautan Utama
- **Kelompok:** Kelompok 1 — Bank Topik No. 10 (*Deteksi Sampah Plastik di Pantai*)
- **Anggota Kelompok:**
  1. **Miqdad Asyraf Rizqullah** (`E1E124041`)
  2. **Diva Pratiwi Sarmudin** (`E1E124031`)
  3. **Annisa Nurul Faizah** (`E1E124057`)
- **Dosen Pengampu:** Prof. Dr. Ir. Laode Muhammad Golok Jaya, S.T., M.T.; Rizal Adi Saputra, S.T., M.Kom.
- **Aplikasi Web Live (Streamlit Cloud):** [Buka Aplikasi `PilahPesisir Kendari` (`k01-deteksi-dan-klasifikasi-makroplastik-pesisir-kendari.streamlit.app`)](https://k01-deteksi-dan-klasifikasi-makroplastik-pesisir-kendari.streamlit.app)
- **Notebook Eksperimen (Google Colab):** [Buka Notebook `K01_PCD_UAS_Makroplastik_Kendari.ipynb` di Google Colab](https://colab.research.google.com/drive/1400mF5TTj--e9jGMPc_ZNFFDNO_QPkM7?usp=sharing)
- **Sumber Dataset Asli (Google Drive):** [Folder `Dataset Sampah Plastik` (Google Drive)](https://drive.google.com/drive/folders/17OKWHuv89RfRYp7hfO3f2rz6R6E8sll_)
- **Repositori GitHub:** [MiqdadAsyrafRizqullah/Deteksi-dan-Klasifikasi-Makroplastik-Pesisir-Kendari](https://github.com/MiqdadAsyrafRizqullah/Deteksi-dan-Klasifikasi-Makroplastik-Pesisir-Kendari)
- **Daftar Rujukan Ilmiah (19 Referensi + DOI):** [`REFERENSI.md`](https://github.com/MiqdadAsyrafRizqullah/Deteksi-dan-Klasifikasi-Makroplastik-Pesisir-Kendari/blob/main/REFERENSI.md)

---

## 📦 Sumber Data, Izin Lokasi, & Protokol Anti-Leakage
- **Akuisisi Lapangan:** Pemotretan langsung menggunakan kamera ponsel oleh Kelompok 1 dan rekan pengumpul data pada **`26 November 2026`**, **`28 November 2026`**, **`4 Desember 2026`**, dan **`8 Desember 2026`** di **3 lokasi sekitar Kendari**:
  1. **Pantai Pulau Kelapa Bungutoko, Kendari** *(telah meminta izin warga sekitar lokasi)*.
  2. **Masjid Al-Alam Kendari** *(telah meminta izin penjaga Masjid Al-Alam)*.
  3. **Area Bat-Bat / Pintu 2 Masuk Masjid Al-Alam Kendari** *(telah meminta izin penjaga Masjid Al-Alam)*.
- **Privasi Data (UU No. 27 Tahun 2022 tentang PDP):** Seluruh foto hanya membidik sampah makroplastik serta permukaan pasir, batu tanggul, dan *paving block*, tanpa wajah maupun pelat nomor kendaraan.
- **Komposisi 10 Kelas (`1.711` Citra Total):**
  - **1.601 foto asli** pada 10 kelas (`01_botol_minuman` 154, `02_gelas_cup` 186, `03_kantong_kresek` 125 asli, `04_bungkus_snack` 173, `05_sachet_kemasan` 205, `06_styrofoam` 206, `07_sedotan_plastik` 157, `08_tutup_botol` 176, `09_sendok_garpu` 154, `10_botol_deterjen_sabun` 65 asli).
  - **110 citra augmentasi *train-only*** (`+25` untuk `03_kantong_kresek` → `150`, dan `+85` untuk `10_botol_deterjen_sabun` → `150`) melalui rotasi `±5°/±10°/±15°`, *horizontal flip* acak, dan variasi kecerahan/kontras/saturasi (`augmented_manifest.json`).
- **Pembagian 80/20 Anti-Data Leakage (`1.391` Latih : `320` Uji Asli):**
  - Seluruh **77 berkas sumber** di `augmented_manifest.json` dan kelompok nama induk **`IMG_XXXX`** dikunci di set latih (`0` data augmentasi dan `0` overlap grup masuk ke 320 data uji).

---

## ⚙️ Alur Pengerjaan Pipeline 4 Tahap PCD (`CPMK-1` s.d. `CPMK-3`)
"Otak" inferensi web Streamlit (`pcd_engine.py`) memuat langsung artefak model terlatih (`output_luaran_uas_pcd/model/`) dan mengeksekusi pipeline yang sama persis dengan notebook Google Colab:

1. **Tahap 1 — Praproses & Perbaikan Mutu (`CPMK-1`):**
   - Koreksi orientasi EXIF, konversi `BGR → CIELAB`, perbaikan kontras memakai **CLAHE pada kanal `L*`** (`clipLimit=2,0`, kisi `8×8`), dan reduksi derau dengan **Bilateral Filter** (`d=9`, `sigmaColor=75`, `sigmaSpace=75`).
   - Pada uji derau Gaussian (`σ=18`) sampel `AhaConvert_IMG_0882.jpg` (`PSNR baseline = 23,375 dB`, `SSIM = 0,7828`), **Bilateral Filter (`d=5`)** terbaik mencapai **`PSNR = 27,515 dB` | `SSIM = 0,8993`**.
2. **Tahap 2 — Segmentasi Adaptif Non-Terawasi (`CPMK-2`):**
   - **Hibrid `HSV-LAB`** menggunakan warna tepi frame (*border prior*), jarak krominansi (`a*, b*`), saturasi `S`, luminansi `L⁺`, serta peredam bayangan gelap (`0,20`), lalu pengambangan otomatis **Otsu**. Dibandingkan dengan *Otsu Global*, *Adaptif Lokal*, dan *K-Means (`k=3`)*.
3. **Tahap 3 — Penyempurnaan Morfologi & Geometris (`CPMK-2`):**
   - Deteksi tepi **Canny** otomatis, **Opening (`5×5`)** pembersih kerikil kecil, **Closing (`9×9`)** penyambung celah, **Binary Fill Holes**, **Connected Component Labeling (CCL)** beserta uji sensitivitas *Structuring Element* (`3×3` s.d. `11×11`), serta simulasi pemisahan objek bersentuhan via **Distance Transform + Watershed**.
4. **Tahap 4 — Ekstraksi Ciri & Klasifikasi 10 Kelas (`CPMK-3`):**
   - **Baseline (`SVM 71-Ciri`):** `40` ciri warna (`HSV/LAB` + histogram) + `24` tekstur (`GLCM d=1,3` + `LBP uniform` + kepadatan tepi `Canny`) + `7` ciri bentuk geometris → `Pipeline(StandardScaler → SVC RBF, C=10)`, di-tuning lewat **5-Fold `StratifiedGroupKFold`** (`CV F1 Macro = 0,6387`).
   - **Model Utama (`MobileNetV2-SVM`):** Ekstraksi fitur `1.280-D` dari ROI (*padding* `15%`, `224×224 px`) menggunakan `MobileNetV2` pralatih ImageNet + `L2 Normalizer` + `StandardScaler` + `SVM Head` (`C=5,0`).

---

## 📊 Ringkasan Hasil Evaluasi Aktual (`320` Citra Uji 100% Asli)

| Model Klasifikasi | Skenario Latih | Akurasi Uji | Presisi Macro | Recall Macro | F1-Score Macro |
|---|---|---|---|---|---|
| **SVM (71 Ciri Manual PCD)** | `Raw-Only` (1.281) | 62,19% | — | — | 0,6066 |
| **SVM (71 Ciri Manual PCD)** | `+Augmented Train-Only` (1.391) | **62,19%** | 0,6327 | 0,5993 | **0,6091** |
| **MobileNetV2-SVM (`MobileNetV2 + SVM Head`)** | `Raw-Only` (1.281) | 86,25% | — | — | 0,8441 |
| **MobileNetV2-SVM (`MobileNetV2 + SVM Head`)** | **`+Augmented Train-Only` (1.391)** | **86,88%** | **0,8856** | **0,8524** | **0,8604** |

- **Uji Ablasi SVM (Akurasi / F1):** Bentuk `38,75% / 0,3943` → Tekstur `43,44% / 0,4256` → Warna `53,44% / 0,5173` → Warna+Tekstur `60,00% / 0,5852` → Gabungan 71 Ciri `62,19% / 0,6091`.
- **Top-5 ANOVA F-Score:** `col_a_std` (`89,72`), `perim_area_ratio` (`88,07`), `largest_ratio` (`60,78`), `fg_ratio` (`59,38`), `col_S_std` (`57,51`).
- **Kinerja Tinggi & Kekeliruan Utama:** 7 kelas meraih `F1 0,84–0,99` (`08_tutup_botol` `0,9855`, `07_sedotan_plastik` `0,9677`, `09_sendok_garpu` `0,9667`); kekeliruan utama terjadi pada `04_bungkus_snack ↔ 05_sachet_kemasan` (`15×` tertukar) dan `10_botol_deterjen_sabun → 01_botol_minuman` (`4×` dari 13 uji).

---

## ⚠️ Kekurangan, Kelemahan, & Batasan Sistem
Evaluasi jujur terhadap kondisi aktual sistem pada rilis UAS saat ini:
1. **Plastik Bening pada Latar Terang atau Pasir Basah:** Gelas plastik bening (`02_gelas_cup`) dan botol transparan di atas pasir basah, kerikil, atau serasah pantai memiliki selisih krominansi `HSV-LAB` yang rendah sehingga *mask* segmentasi rentan terpecah atau ikut menangkap serasah terang/bayangan (contohnya deteksi komponen kecil berkeyakinan rendah di sudut atas sampel `AhaConvert_IMG_0916.jpg`).
2. **Kemasan Fleksibel Visual Mirip & Hilangnya Skala:** Pasangan `04_bungkus_snack` (`F1 = 0,6462`) dan `05_sachet_kemasan` (`F1 = 0,7778`) masih tertukar `15×` karena corak kemasan sama-sama mengilap serta hilangnya informasi ukuran fisik relatif saat citra di-*resize* ke `224×224 px`.
3. **Sampel Asli Kelas Minoritas Terbatas:** Kelas `10_botol_deterjen_sabun` baru memiliki `65` foto asli (`13` citra pada set uji asli; `85` lainnya berupa augmentasi *train-only*), sehingga `4` dari `13` foto uji masih terklasifikasi sebagai `01_botol_minuman` karena kemiripan siluet botol.
4. **Cakupan Mode `1 Foto = 1 Item` & Satuan Piksel (`%`):** Sistem dibangun mengikuti skema klasifikasi (`≥ 150` citra/kelas). Segmentasi klasik `CCL` + `Watershed` belum dirancang untuk foto *wide-angle* dengan tumpukan sampah rapat/bertindihan kompleks (yang membutuhkan detektor *bounding-box* + metrik `IoU`/`mAP`). Selain itu, metrik `Tutupan (%)` masih menghitung proporsi piksel terhadap *frame*, belum luas fisik absolut (`cm²`).
5. **Penggunaan `35` Citra Ber-Metadata C2PA:** Terdapat `35` citra asli ber-metadata `C2PA` hasil pemisahan 2 objek bertumpuk yang tetap dipakai (`FILTER_C2PA = False`) dan dicatat terbuka sebagai batasan akuisisi.

---

## 🔭 Rencana Pengembangan Selanjutnya
*(Keempat poin berikut merupakan saran penelitian lanjutan dan **belum** diterapkan pada versi UAS saat ini)*:
1. **Ekspansi Data Asli Lapangan:** Memperbanyak foto asli `10_botol_deterjen_sabun` serta variasi kondisi pencahayaan silau ekstrem dan latar pantai basah agar model tidak bertumpu pada augmentasi.
2. **Segmentasi Berbasis Deep Learning & Fitur Skala:** Menguji model segmentasi semantik/tepi modern (*deep-edge* / U-Net) untuk plastik transparan serta menyertakan rasio ukuran fisik agar kemasan *snack* dan *sachet* lebih mudah dibedakan.
3. **Detektor Multi-Objek Bertumpuk (`YOLO`):** Menyusun anotasi *bounding-box* untuk melatih detektor objek modern (seperti YOLO) guna menangani tumpukan sampah rapat dengan evaluasi standar `IoU`/`mAP`.
4. **Kalibrasi Luas Fisik (`cm²`):** Menambahkan objek/kartu acuan skala di lokasi survei sehingga proporsi piksel `Tutupan (%)` dapat dikonversi menjadi luas area nyata (`cm²`).

---

## 💻 Fitur Aplikasi Web Streamlit (`PilahPesisir`)
1. **Tab 1 — Deteksi & Pilah Sampah:** Uji foto baru via unggah berkas, kamera langsung, atau 11 foto sampel siap uji (`samples/`). Mendukung **Mode Utama (`1 Foto = 1 Item`, 86,88%)** dan **Mode Opsional (`Multi-Objek CCL`)**, kode polimer (`PET/PP/HDPE`), saran pemilahan, serta ekspor hasil PNG/CSV.
2. **Tab 2 — Lab Eksperimen 4-Tahap PCD:** Mengubah parameter `CLAHE`, kernel filter, segmentasi `HSV-LAB`, morfologi `Opening/Closing`, `Canny`, dan `Watershed` secara langsung untuk demonstrasi T1–T3.
3. **Tab 3 — Analitik Riset (`1.711` Citra):** Grafik distribusi anti-leakage, ablasi ciri, perbandingan model, dan *confusion matrix*.
4. **Tab 4 — Katalog 10 Kelas & Profil Tim:** Panduan ciri visual 10 kelas plastik serta panduan penggunaan untuk pengujian citra baru.

---

## 🚀 Cara Menjalankan

### 1. Akses Langsung Web Live (Tanpa Instalasi)
Buka tautan berikut dari browser laptop maupun ponsel untuk langsung menguji citra baru:
- **Live App:** https://k01-deteksi-dan-klasifikasi-makroplastik-pesisir-kendari.streamlit.app

### 2. Menjalankan Web Streamlit Secara Lokal
Pastikan Python 3.11 atau 3.12 sudah terpasang:
```bash
git clone https://github.com/MiqdadAsyrafRizqullah/Deteksi-dan-Klasifikasi-Makroplastik-Pesisir-Kendari.git
cd Deteksi-dan-Klasifikasi-Makroplastik-Pesisir-Kendari
pip install -r requirements.txt
streamlit run app.py
```

### 3. Deploy ke Streamlit Community Cloud (`share.streamlit.io`)
1. Masuk ke [share.streamlit.io](https://share.streamlit.io) dengan akun GitHub.
2. Klik **Create app** → **Deploy a public app from GitHub**.
3. Pilih repository `MiqdadAsyrafRizqullah/Deteksi-dan-Klasifikasi-Makroplastik-Pesisir-Kendari`, branch `main`, dan **Main file path** = `app.py` (Python **3.12** di *Advanced settings*).
4. Klik **Deploy**.

### 4. Menjalankan Notebook Pelatihan di Google Colab
1. Buka tautan [Google Colab Kelompok 1](https://colab.research.google.com/drive/1400mF5TTj--e9jGMPc_ZNFFDNO_QPkM7?usp=sharing).
2. Tambahkan pintasan folder [Dataset Sampah Plastik](https://drive.google.com/drive/folders/17OKWHuv89RfRYp7hfO3f2rz6R6E8sll_) ke **MyDrive**.
3. Aktifkan GPU (**Runtime → Change runtime type → T4 GPU**) lalu jalankan **Runtime → Run all**.

---

## 📁 Struktur Berkas Repositori
```text
├── app.py                        # Antarmuka utama web Streamlit PilahPesisir (4 tab)
├── pcd_engine.py                 # Engine 4 tahap PCD, ekstraksi 71 ciri, & inferensi model
├── requirements.txt              # Dependensi Python untuk lokal & Streamlit Cloud
├── .streamlit/config.toml        # Konfigurasi tema tampilan Streamlit
├── output_luaran_uas_pcd/
│   ├── model/                    # svm_ciri_pcd.joblib, mobilenetv2_base.keras, mobilenet_head.joblib, metadata_model.json
│   ├── *.csv                     # 5 berkas tabel evaluasi aktual (PSNR, ablasi, per-kelas, model, raw vs aug)
│   ├── *.png                     # Visualisasi hasil Tahap 1–4 & demo unseen Colab
│   └── ringkasan_laporan_d1.md   # Ringkasan angka otomatis hasil eksekusi Colab
├── samples/                      # 11 citra sampel lapangan terkompresi siap uji di web
├── .gitignore
├── REFERENSI.md                  # 19 daftar rujukan ilmiah terverifikasi beserta link DOI aktif
└── README.md
```

---

## 📋 Pernyataan Penggunaan AI & Integritas Akademik (Panduan UAS)

| Alat AI yang Dipakai | Bagian yang Dibantu | Bentuk Verifikasi Mandiri |
|---|---|---|
| **AI Image Editing** *(Nano Banana / Gemini)* | Memisahkan objek pada foto asli lapangan yang memuat dua atau lebih sampah bertumpuk dalam satu *frame* agar terpisah menjadi satu foto per objek sesuai kelasnya (`35` citra asli ber-metadata C2PA, tetap dipakai lewat `FILTER_C2PA = False` dan dicatat terbuka sebagai batasan) | Pemeriksaan visual manual seluruh hasil pemisahan, pelacakan daftar berkas C2PA di notebook, dan penyediaan sakelar `FILTER_C2PA` untuk audit dampak |
| **Asisten AI Pemrograman** *(Gemini / Antigravity)* | Peninjauan struktur kode, implementasi protokol *anti-data leakage* (`augmented_manifest.json` + pengelompokan `IMG_XXXX` + `StratifiedGroupKFold`), pembangunan prototipe web Streamlit, dan *debugging* kompatibilitas Google Colab | Menjalankan ulang penuh seluruh notebook di Google Colab, memeriksa *assertion* `0` kebocoran data, memverifikasi rujukan jurnal secara langsung, dan mencocokkan seluruh angka dengan `ringkasan_laporan_d1.md` |

Seluruh kode, data, angka evaluasi, dan daftar rujukan telah diperiksa serta diuji secara mandiri oleh **Kelompok 1 (Topik 10)**.
