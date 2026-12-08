# LAPORAN PROYEK MACHINE LEARNING
## Wildfire PM2.5 Prediction

---

## INFORMASI PROYEK

**Judul Proyek:** Prediksi Konsentrasi PM2.5 pada Wilayah Terdampak Kebakaran Hutan Menggunakan Machine Learning  
**Nama Kelompok:** Kelompok 12  
**Anggota 1:** Achmad Wildan Miftakhudin  
**NIM:** 244311032  
**Anggota 2:** Alfiansyah Wahyu Pratama  
**NIM:** 244311034  
**Anggota 3:** Irham Najib Azimul Qowi  
**NIM:** 244311045  
**Program Studi:** Teknologi Rekayasa Perangkat Lunak  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.  
**Tahun Akademik:** Semester 5 (Ganjil 2026/2027)  
**Link GitHub Repository:** https://github.com/Achmad-Wildan-M/wildfire-pm25-prediction  
**Link Aplikasi Demo (Streamlit):** [Isi setelah aplikasi di-deploy, lihat Bab 10.4]  
**Link Video Pembahasan:** [Isi setelah video diunggah]  
**SDG yang Dipilih:** SDG 3 – Kehidupan Sehat dan Sejahtera (Good Health and Well-Being)  
**Target SDG yang Relevan:** Target 3.9 – Mengurangi secara signifikan jumlah kematian dan penyakit akibat bahan kimia berbahaya serta pencemaran udara, air, dan tanah.

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan | Isi pada proyek ini |
|-------|-----------|-----------------|----------------|---------------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 | Prediksi PM2.5 (regresi) dari aktivitas kebakaran dan cuaca; data FIRMS + CAMS/ERA5 California 2022–2025 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) | Decision Tree (baseline), XGBoost (advanced), GRU (deep learning) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) | Random Search + CV kronologis, 6 eksperimen GRU, early stopping |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 | MAE, RMSE, R² di test 2025, error analysis, satu iterasi lifecycle |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Hasil tahap **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES

Pada proyek ini, mahasiswa diharapkan dapat:

1. **[L]** Mengidentifikasi masalah nyata dari ide sendiri yang selaras dengan SDGs ([Agenda 2030](https://sdgs.un.org/2030agenda)), yaitu pencemaran udara akibat kebakaran hutan (SDG 3 Target 3.9), lalu merumuskan problem statement (target, objective, data).
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) pada data kebakaran dan atmosfer (Bab 4.4).
3. **[L]** Melakukan data preparation yang sesuai dengan data deret waktu per lokasi (Bab 5).
4. **[M]** Merancang tiga model dengan justifikasi hypothesis space dan inductive bias: Decision Tree (baseline), XGBoost (advanced), dan GRU (deep learning).
5. **[O]** Mengoptimasi model secara sistematis: Random Search dengan cross-validation kronologis, eksperimen learning rate/batch size/dropout, dan early stopping.
6. **[P]** Menggunakan metrik regresi yang relevan (MAE, RMSE, R²) dan menganalisis hasilnya, termasuk error analysis.
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis (laporan ini).
8. Mengunggah seluruh kode proyek ke GitHub.
9. Menerapkan prinsip software engineering: struktur folder, modul `src/`, aplikasi demo `app/`, dan notebook yang dapat dijalankan ulang.

---

## 2. PROJECT OVERVIEW [L]

### 2.1 Latar Belakang

Kebakaran hutan merupakan salah satu faktor lingkungan yang dapat menyebabkan penurunan kualitas udara. Proses pembakaran vegetasi menghasilkan asap dan berbagai polutan, termasuk partikulat halus atau Particulate Matter 2.5 (PM2.5). Partikel PM2.5 berukuran sangat kecil sehingga dapat masuk ke saluran pernapasan dan menimbulkan dampak buruk bagi kesehatan manusia (Reid et al., 2016; WHO, 2021).

Konsentrasi PM2.5 di wilayah terdampak kebakaran berubah mengikuti aktivitas kebakaran dan kondisi atmosfer. Aktivitas kebakaran dapat direpresentasikan melalui titik panas (hotspot) dan Fire Radiative Power (FRP) dari satelit MODIS (Giglio et al., 2016). Kondisi meteorologi seperti suhu, kelembapan, dan angin memengaruhi penyebaran serta konsentrasi polutan di atmosfer.

Perkembangan penginderaan jauh dan layanan data atmosfer memungkinkan pengumpulan informasi kebakaran serta kualitas udara dalam cakupan wilayah dan periode yang luas. Data kebakaran diperoleh dari NASA Fire Information for Resource Management System (FIRMS), sedangkan data PM2.5 dan variabel cuaca diperoleh dari Open-Meteo yang menyajikan keluaran CAMS Air Quality (reanalysis atmosfer Copernicus, lihat Inness et al., 2019) dan ERA5 (Hersbach et al., 2020).

Proyek ini membandingkan tiga pendekatan: Decision Tree Regressor (Breiman et al., 1984) sebagai baseline, XGBoost Regressor (Chen & Guestrin, 2016) sebagai model Machine Learning lanjutan, dan Gated Recurrent Unit (Cho et al., 2014) sebagai model Deep Learning yang memanfaatkan urutan waktu. Tujuannya mengetahui kemampuan masing-masing model memprediksi PM2.5 di wilayah California, dan apakah informasi aktivitas kebakaran benar-benar membantu prediksi.

**Referensi:**
- Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
- Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proceedings of EMNLP 2014*, 1724–1734.
- Giglio, L., Schroeder, W., & Justice, C. O. (2016). The collection 6 MODIS active fire detection algorithm and fire products. *Remote Sensing of Environment, 178*, 31–41.
- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society, 146*(730), 1999–2049.
- Inness, A., et al. (2019). The CAMS reanalysis of atmospheric composition. *Atmospheric Chemistry and Physics, 19*, 3515–3556.
- Reid, C. E., et al. (2016). Critical review of health impacts of wildfire smoke exposure. *Environmental Health Perspectives, 124*(9), 1334–1343.
- World Health Organization. (2021). *WHO global air quality guidelines: particulate matter (PM2.5 and PM10), ozone, nitrogen dioxide, sulfur dioxide and carbon monoxide*. WHO.

### 2.2 Keterkaitan dengan SDGs (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban |
|---|---|---|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | SDG 3 – Kehidupan Sehat dan Sejahtera (Good Health and Well-Being). |
| **Target SDG** | Target mana yang paling relevan? | Target 3.9, yaitu mengurangi kematian dan penyakit akibat bahan kimia berbahaya serta pencemaran udara, air, dan tanah. |
| **Masalah nyata** | Masalah konkret apa? Siapa yang terdampak? | Kebakaran hutan menghasilkan asap dan partikulat PM2.5 yang menurunkan kualitas udara dan berpotensi membahayakan kesehatan masyarakat di wilayah terdampak. |
| **Peran ML** | Mengapa ML/DL cocok? | Hubungan antara aktivitas kebakaran, cuaca, dan PM2.5 bersifat nonlinier dan bergantung waktu. ML mempelajari pola itu dari data sehingga dapat menghasilkan estimasi PM2.5 dari fitur yang tersedia. |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG? | Tidak langsung. Kualitas prediksi PM2.5 (MAE, RMSE, R²) dan analisis fitur membantu memahami faktor yang memengaruhi kualitas udara saat kebakaran. Hasilnya bukan pengganti sistem pemantauan resmi. |
| **Pertimbangan etika** | Risiko bias, privasi, dampak salah prediksi? | Data berasal dari sumber terbuka dan tidak memuat data pribadi. Cakupan hanya 10 titik di California dan PM2.5 berasal dari reanalysis (estimasi), bukan sensor. Model menebak terlalu rendah pada episode asap ekstrem, jadi hasil tidak boleh dipakai sebagai pengukuran resmi atau dasar keputusan kesehatan. |

**Sumber ide:** Isu pencemaran udara akibat kebakaran hutan dan dampaknya terhadap kesehatan masyarakat, serta peluang memanfaatkan data satelit dan Machine Learning untuk pemantauan lingkungan.

### 2.3 Ringkasan Alur Lifecycle Proyek

Proyek dimulai dari **L**: target PM2.5 dirumuskan sebagai regresi, lalu data hotspot FIRMS dan data PM2.5 + cuaca CAMS/ERA5 digabung per titik grid dan interval 3 jam, dibersihkan, diberi fitur lag dan rolling, dan dibagi kronologis (train 2022–2023, validation 2024, test 2025). Pada **M**, tiga model dirancang: Decision Tree, XGBoost, dan GRU. Pada **O**, Decision Tree dan XGBoost dituning dengan Random Search dan cross-validation kronologis, sedangkan GRU dioptimasi lewat 6 eksperimen konfigurasi. Pada **P**, ketiga model dievaluasi sekali di test 2025. Temuan evaluasi (prediksi terlalu rendah di episode PM2.5 tinggi) mendorong satu iterasi perbaikan: model dilatih ulang dengan data train + validation (Bab 7.5).

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING [L]

### 3.1 Problem Statements

1. Aktivitas kebakaran hutan menghasilkan partikulat PM2.5 yang berdampak terhadap kualitas udara dan kesehatan manusia.
2. Konsentrasi PM2.5 dipengaruhi aktivitas kebakaran dan kondisi meteorologi, sehingga hubungan antarvariabel perlu dianalisis.
3. Data kebakaran dan data atmosfer berasal dari sumber yang berbeda sehingga harus diselaraskan berdasarkan lokasi dan waktu sebelum dipakai untuk pemodelan.
4. Diperlukan perbandingan beberapa pendekatan Machine Learning untuk mengetahui model yang paling baik memprediksi PM2.5 pada data yang digunakan.

### 3.2 Formulasi Learning Problem (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban |
|---|---|---|
| **Target** | Apa yang diprediksi? Jenis tugas? | Konsentrasi PM2.5 (µg/m³) per interval 3 jam di tiap titik grid. Tugas **regresi** (nilai numerik kontinu). |
| **Objective** | Apa yang dioptimalkan? Metrik utama? | Meminimalkan Mean Squared Error (MSE) antara PM2.5 aktual dan prediksi. Evaluasi memakai **MAE (metrik utama)**, RMSE, dan R². |
| **Data** | Sumber, ukuran, jenis, asumsi? | NASA FIRMS MODIS (34.314 baris) dan Open-Meteo CAMS + ERA5 (97.440 baris), data tabular deret waktu 10 titik grid California, 1 Sep 2022 – 31 Des 2025. Data tidak i.i.d. (ada ketergantungan ruang dan waktu), jadi split dibuat kronologis. |

**Asumsi data:** Data dari lokasi dan waktu berdekatan saling terkait, sehingga tidak diasumsikan i.i.d. Pembagian train, validation, dan test berdasarkan urutan waktu untuk mencegah kebocoran informasi temporal. Distribusi test (2025) bisa berbeda dari train, dan memang terbukti lebih ekstrem (Bab 7.4).

### 3.3 Goals

1. Mengumpulkan dan mengintegrasikan data aktivitas kebakaran hutan dari NASA FIRMS dengan data PM2.5 dan atmosfer dari CAMS/ERA5.
2. Menyiapkan dataset tabular yang selaras lokasi dan waktu dengan target PM2.5 yang jelas.
3. Mengembangkan tiga model regresi: Decision Tree Regressor, XGBoost Regressor, dan GRU.
4. Membandingkan performa ketiga model dengan MAE, RMSE, dan R² pada data uji.
5. Mengeksplorasi apakah fitur aktivitas kebakaran (jumlah hotspot dan FRP) meningkatkan performa prediksi dibandingkan tanpa fitur kebakaran.
6. Menghasilkan dokumentasi, kode eksperimen, dan aplikasi demo yang dapat dijalankan kembali.

> Goal 5 dan 6 terkait langsung dengan kontribusi pada SDG 3 Target 3.9: memahami apakah data kebakaran berguna untuk memprediksi pencemaran udara. Status pencapaian ada di Bab 8.1.

### 3.4 Solution Approach [M]

Tiga model digunakan, masing-masing dengan peran berbeda.

#### Model 1 – Baseline Model

**Nama Model:** Decision Tree Regressor.

**Teori Singkat:** Decision Tree Regressor membagi ruang fitur berulang-ulang berdasarkan ambang (threshold) pada fitur tertentu hingga terbentuk sejumlah daerah (leaf). Prediksi tiap leaf adalah rata-rata target pada daerah itu, dan pemisahan dipilih untuk menurunkan kesalahan kuadrat.

**Alasan Pemilihan:** Sederhana, tidak butuh scaling, menangkap hubungan nonlinier dasar, dan mudah ditafsirkan lewat aturan percabangan. Kedalaman dibatasi agar tidak overfit. Menjadi pembanding langsung bagi XGBoost yang juga berbasis pohon.

#### Model 2 – Advanced / ML Model

**Nama Model:** XGBoost Regressor (Extreme Gradient Boosting).

**Teori Singkat:** Ensemble berbasis gradient boosting. Pohon dibangun berurutan, dan tiap pohon baru dilatih untuk memperbaiki residual gabungan pohon sebelumnya. Prediksi akhir adalah jumlah kontribusi seluruh pohon, dengan learning rate dan regularisasi untuk mengendalikan kompleksitas.

**Alasan Pemilihan:** Sesuai untuk data tabular dengan banyak variabel lingkungan dan fitur riwayat (lag), dan dapat mempelajari interaksi antarfitur.

**Keunggulan:** menangkap pola nonlinier dan interaksi; ada regularisasi bawaan; menyediakan feature importance.

**Kelemahan:** banyak hyperparameter sehingga tuning memakan waktu; bisa overfit jika pohon terlalu banyak atau dalam; tidak memodelkan urutan waktu secara eksplisit (riwayat diberikan lewat fitur lag).

#### Model 3 – Deep Learning Model (WAJIB)

**Nama Model:** Gated Recurrent Unit (GRU).

**Jenis (kategori D, Time Series):** Recurrent Neural Network varian GRU untuk deret waktu multivariat.

**Teori Singkat:** GRU memakai gerbang (update gate dan reset gate) untuk mengatur informasi yang disimpan atau dilupakan di hidden state tiap langkah waktu, sehingga dapat belajar ketergantungan temporal dengan parameter lebih sedikit dibanding LSTM.

**Arsitektur final:** input `(8 langkah, 14 fitur)` → GRU 128 unit (1 layer) → Dropout 0,1 → Dense 32 (ReLU) → Output 1 (PM2.5). Total 59.457 parameter (Bab 6.3).

**Alasan Pemilihan:** Aktivitas kebakaran dan angin beberapa jam sebelumnya memengaruhi PM2.5 saat ini. GRU membaca urutan 24 jam langsung tanpa fitur lag buatan manual.

**Minimum Requirements untuk Deep Learning:**
- ✅ Dilatih minimal 10 epoch (model final berjalan 10 epoch, Bab 6.3.6)
- ✅ Ada plot loss dan metrik per epoch (`results/figures/gru_final_training_curves.png`)
- ✅ Ada hasil prediksi pada test set (Bab 7.2.3)
- ✅ Waktu training dicatat (75,14 detik, CPU)

---

## 4. DATA UNDERSTANDING [L]

### 4.1 Informasi Dataset

**Sumber Dataset:**
- NASA FIRMS (MODIS, wilayah USA difilter ke California): https://firms.modaps.eosdis.nasa.gov/download/
- Open-Meteo, CAMS Air Quality + ERA5 Historical Weather: https://open-meteo.com (keluaran reanalysis CAMS: https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4)

**Deskripsi Dataset:**

| | NASA FIRMS (mentah) | Open-Meteo CAMS + ERA5 (mentah) | Dataset terintegrasi (siap latih) |
|---|---|---|---|
| Jumlah baris | 34.314 | 97.440 | 97.370 (setelah membuang 70 baris warmup lag) |
| Jumlah kolom | 15 | 8 | 60 kolom (55 fitur input + `timestamp`, `pm25`, `year`, `month`, `hour`) |
| Tipe data | Tabular geospasial | Tabular deret waktu | Tabular deret waktu per grid |
| Ukuran file | 2,76 MB | 5,44 MB | train 10,86 MB, val 8,18 MB, test 8,17 MB |
| Format | CSV | CSV | CSV |

- **Wilayah:** California, 10 titik grid representatif.
- **Periode:** 1 September 2022 – 31 Desember 2025, interval 3 jam (`2022-09-01 21:00:00` hingga `2025-12-31 21:00:00`).
- **Berkas:** `data/raw/california_firms_hotspots_real.csv`, `data/raw/california_cams_era5_real.csv`, dan `data/processed/*.csv`.

### 4.2 Deskripsi Fitur

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai / Sumber |
|---|---|---|---|
| timestamp | Datetime | Waktu pengamatan (UTC, interval 3 jam) | 2025-08-05 09:00 |
| latitude, longitude | Float | Koordinat titik grid | 34.00, -118.25 |
| **pm25** | Float | **Target:** konsentrasi PM2.5 (µg/m³) | 6.5 (CAMS) |
| hotspot_count | Integer | Jumlah hotspot MODIS di grid pada interval itu | 0, 11, 46 (FIRMS) |
| avg_frp, max_frp | Float | Rata-rata dan maksimum Fire Radiative Power (MW) | 0.0, 35.2 (FIRMS) |
| temperature_2m | Float | Suhu udara 2 m (°C) | 24.5 (ERA5) |
| relative_humidity_2m | Float | Kelembapan relatif (%) | 38.0 (ERA5) |
| wind_u, wind_v | Float | Komponen angin timur-barat dan utara-selatan (m/s) | -1.2, 2.4 (ERA5) |
| wind_speed, wind_direction | Float | Kecepatan dan arah angin, dihitung dari `wind_u`, `wind_v` | turunan |
| thermal_index | Float | Indeks termal sederhana dari suhu dan kelembapan | turunan |
| hour_sin, hour_cos, month_sin, month_cos | Float | Pengkodean siklik jam dan bulan | turunan timestamp |
| `*_lag1` … `*_lag7` | Float | Nilai `hotspot_count`, `avg_frp`, `temperature_2m`, `relative_humidity_2m`, `wind_speed` pada t-1 sampai t-7 (35 fitur) | turunan |
| `*_rolling_24h_mean`, `hotspot_count_rolling_24h_sum` | Float | Rata-rata `hotspot_count`, `avg_frp`, `wind_speed` dan jumlah `hotspot_count` selama 24 jam (8 langkah) (4 fitur) | turunan |

Total **55 fitur input tabular** (16 fitur dasar + 35 lag + 4 rolling). **Tidak ada fitur lag atau rolling dari `pm25`** agar tidak terjadi target leakage. GRU memakai 14 fitur dasar per langkah waktu (Bab 6.3.3).

### 4.3 Kondisi Data (Hasil Audit Aktual)

- **Missing Values:** `0` nilai kosong pada kedua dataset mentah real (NASA FIRMS MODIS `34.314` baris dan Open-Meteo CAMS + ERA5 `97.440` baris).
- **Duplicate Data:** `0` baris duplikat pada kedua dataset mentah.
- **Outliers:** Pada data terintegrasi, `pm25` memiliki rata-rata `8,94` µg/m³, median `6,50` µg/m³, dan maksimum `328,80` µg/m³ (mencerminkan lonjakan ekstrem saat episode kebakaran hutan aktif). Dari `97.440` baris grid-waktu, sebanyak `6.776` periode (`6,95%`) memiliki aktivitas api (`hotspot_count > 0`).
- **Noise:** Data satelit dan reanalysis dapat memiliki ketidakpastian pengukuran atau estimasi.
- **Data Quality Issues:** Perbedaan resolusi spasial dan temporal antara FIRMS dan CAMS/ERA5 ditangani melalui agregasi spasial-temporal ke 10 titik grid California per interval 3 jam. Selain itu, data reanalysis atmosfer memodelkan dispersi asap secara global sehingga memiliki keterbatasan resolusi lokal.
- **Asumsi Data:** Data memiliki ketergantungan spasial dan temporal, sehingga pembagian data dilakukan secara kronologis (bukan acak) untuk mencegah kebocoran data.

### 4.4 Exploratory Data Analysis (EDA) Aktual

Hasil EDA dijalankan pada `notebooks/01_learning_problem_and_data_preparation.ipynb` menggunakan data real (2022–2025) dan empat visualisasi utama disimpan di `results/figures/`:

#### Visualisasi 1 – Distribusi Konsentrasi PM2.5 (`results/figures/pm25_distribution_aqi.png`)

**Visualisasi:** Histogram dan klasifikasi standar kualitas udara WHO/EPA.  
**Insight:** Distribusi PM2.5 real sangat miring ke kanan (*right-skewed*) dengan rata-rata `8,94` µg/m³, median `6,50` µg/m³, dan nilai maksimum `328,80` µg/m³ saat puncak kebakaran hutan.

#### Visualisasi 2 – Aktivitas Hotspot dan PM2.5 (`results/figures/firms_frp_vs_pm25.png`)

**Visualisasi:** Scatter/agregasi `hotspot_count` dan `avg_frp` terhadap konsentrasi PM2.5.  
**Insight:** Peningkatan jumlah titik panas dan *Fire Radiative Power* (FRP) berkaitan dengan kenaikan konsentrasi PM2.5, meskipun hubungannya tidak sepenuhnya linier karena dipengaruhi oleh kondisi angin dan sebaran asap.

#### Visualisasi 3 – Hubungan Variabel Meteorologi dan PM2.5 (`results/figures/meteorological_correlation_heatmap.png`)

**Visualisasi:** Matriks korelasi Pearson antara variabel kebakaran, meteorologi (`temperature_2m`, `relative_humidity_2m`, `wind_u`, `wind_v`, `wind_speed`), dan PM2.5.  
**Insight:** Korelasi linier langsung masing-masing variabel cuaca terhadap PM2.5 relatif kecil karena efek meteorologi (seperti stagnasi angin atau kelembapan rendah) bekerja secara non-linier dan berinteraksi dengan aktivitas api.

#### Visualisasi 4 – Pola Spasio-Temporal California (`results/figures/california_spatiotemporal_wildfire_pm25.png`)

**Visualisasi:** Peta sebaran hotspot & PM2.5 pada 10 titik grid California serta pola musiman dan diurnal.  
**Insight:** Aktivitas kebakaran dan lonjakan PM2.5 terkonsentrasi pada musim panas–gugur serta menunjukkan variasi spasial antarwilayah California dan siklus diurnal akibat dinamika atmosfer harian.

---

## 5. DATA PREPARATION [L]

Seluruh langkah dijalankan di `notebooks/01_learning_problem_and_data_preparation.ipynb` dan dapat diulang lewat `src/data_preprocessing.py`.

### 5.1 Data Cleaning

1. Waktu dikonversi ke `datetime` (UTC), lalu data difilter ke California dan periode penelitian.
2. Audit nilai kosong: **0 missing values** pada kedua dataset mentah.
3. Audit duplikat: **0 baris duplikat**.
4. Nilai PM2.5, FRP, suhu, kelembapan, dan angin diperiksa wajar terhadap satuan sumbernya. Nilai ekstrem PM2.5 (maksimum 328,80 µg/m³) **dipertahankan** karena mencerminkan episode kebakaran nyata, bukan kesalahan data.
5. Urutan waktu 3 jam di tiap grid diperiksa kontinu, karena fitur lag dan GRU memerlukan urutan yang tidak terputus.

### 5.2 Feature Engineering

- **Integrasi FIRMS dan CAMS/ERA5:** tiap hotspot dipetakan ke titik grid terdekat, waktunya dibulatkan ke interval 3 jam, lalu diagregasi per grid dan per interval menjadi `hotspot_count`, `avg_frp`, `max_frp`. Grid tanpa api pada interval itu diisi 0.
- **Fitur waktu siklik:** `hour_sin`, `hour_cos`, `month_sin`, `month_cos`.
- **Fitur fisika cuaca:** `wind_speed = sqrt(u² + v²)`, `wind_direction = arctan2(v, u)`, dan `thermal_index` dari suhu dan kelembapan.
- **Fitur lag t-1 sampai t-7** (21 jam) untuk `hotspot_count`, `avg_frp`, `temperature_2m`, `relative_humidity_2m`, `wind_speed` (35 fitur), dihitung per grid.
- **Rolling 24 jam** (8 langkah): rata-rata `hotspot_count`, `avg_frp`, `wind_speed` dan jumlah `hotspot_count`.
- **`pm25` masa lalu tidak dipakai sebagai fitur**, dan ada pemeriksaan otomatis (assert) bahwa tidak ada kolom `pm25_lag` atau `pm25_rolling`. Model harus belajar dari api dan cuaca, bukan dari autokorelasi target.
- 70 baris awal (7 per grid) dibuang karena lag belum lengkap, sehingga tersisa 97.370 baris.

### 5.3 Data Transformation

- **Model pohon (Decision Tree, XGBoost):** memakai 55 fitur apa adanya tanpa scaling.
- **GRU:** 14 fitur dasar di-scale dengan `StandardScaler` yang **di-fit hanya pada data train** (`data/processed/gru_scaler.joblib`), lalu dipakai di validation dan test. Target `pm25` tidak di-scale.
- **Sliding window per grid** membentuk input GRU berbentuk `(jumlah_sampel, 8, 14)` dengan target `pm25` di langkah terakhir. Window tidak melewati batas antar grid.
- Tidak ada fitur kategorikal, jadi tidak ada encoding.
- Tidak ada augmentasi, karena data fisis (kebakaran dan cuaca) dan data sintetis berisiko menghasilkan kondisi yang mustahil.

### 5.4 Data Splitting (Implementasi Aktual)

Karena data memiliki dimensi waktu, pembagian dilakukan secara **kronologis** (bukan *random split*) pada `notebooks/01_learning_problem_and_data_preparation.ipynb` setelah membuang `70` baris warmup awal:

- **Training set (2022-09-01 s.d. 2023-12-31):** `38.890` sampel (`39,94%`) — disimpan di `data/processed/train.csv`.
- **Validation set (2024):** `29.280` sampel (`30,07%`) — disimpan di `data/processed/val.csv`.
- **Test set (2025):** `29.200` sampel (`29,99%`) — disimpan di `data/processed/test.csv` (terkunci, baru dibuka di Bab 7).
- **Scaling:** `StandardScaler` (`tabular_scaler.joblib`) di-**fit hanya pada Training set (2022-09 s.d. 2023-12)** untuk kebutuhan model Deep Learning (GRU) pada tahap berikutnya, sedangkan model berbasis pohon (`DecisionTreeRegressor` dan `XGBRegressor`) dilatih langsung pada `train.csv` dan `val.csv` tanpa scaling.
- **Total fitur input tabular:** `55` fitur (`tabular_feature_names` di `data/processed/feature_names.json`), termasuk fitur lag `t-1` s.d. `t-7` dan rolling 24 jam tanpa fitur lag `pm25` (mencegah *target leakage*).

### 5.5 Data Balancing

Tidak dilakukan. Ini tugas regresi dengan target kontinu, jadi SMOTE tidak berlaku. Distribusi PM2.5 sangat miring ke kanan (episode ekstrem jarang), dan dampaknya terhadap model dibahas di Bab 7.4 dan 7.5. Tidak ada bobot sampel atau resampling yang dipakai.

### 5.6 Ringkasan Data Preparation

| Proses | Apa yang dilakukan | Mengapa penting | Bagaimana dilakukan |
|---|---|---|---|
| Data cleaning | Memeriksa missing values, duplikasi, nilai tidak wajar, dan tipe data | Menjaga kualitas data sebelum pemodelan | Audit `0` missing values & `0` duplikat pada `34.314` baris FIRMS dan `97.440` baris CAMS/ERA5; standardisasi datetime UTC |
| Data integration | Menyelaraskan FIRMS dan CAMS/ERA5 berdasarkan lokasi serta waktu | Membentuk satu dataset dengan fitur dan target yang sesuai | Agregasi hotspot ke 10 titik grid California pada resolusi interval 3 jam (`97.440` baris terintegrasi) |
| Feature engineering | Membentuk `hotspot_count`, `avg_frp`, fitur waktu siklik, dan fitur riwayat (`lag` t-1..t-7) | Merepresentasikan aktivitas kebakaran dan konteks temporal dalam bentuk fitur tabular | Menghasilkan `55` fitur input (membuang `70` baris warmup awal $\rightarrow$ `97.370` baris, tanpa fitur lag `pm25`) |
| Transformation | Konversi format waktu, `StandardScaler` fit hanya pada Train untuk GRU | Menyesuaikan data dengan kebutuhan model tanpa *data leakage* | `tabular_scaler.joblib` di-fit pada `train.csv`; model pohon memakai `train.csv`/`val.csv` langsung |
| Data splitting | Membagi data secara kronologis | Menguji kemampuan model pada periode yang lebih baru dan mencegah *temporal leakage* | Train: 2022-09..2023-12 (`38.890`), Val: 2024 (`29.280`), Test: 2025 (`29.200`, terkunci) |

---

## 6. MODELING [M + O]

Setiap model (6.1, 6.2, 6.3) dijelaskan dalam dua fase: **Model Design [M]** (sub-bab `.1`–`.3`) dan **Optimization [O]** (sub-bab `.4`–`.6`).

Semua model memakai data yang sama (`data/processed/train.csv`, `val.csv`, `test.csv`). Pemilihan model, tuning, dan pemilihan epoch memakai **validation set (2024)** atau cross-validation di data train. **Test set (2025) tidak dipakai di Bab 6** dan baru dibuka di Bab 7.

| Model | Notebook desain | Notebook optimasi | Berkas model |
|---|---|---|---|
| 1. Decision Tree (baseline) | `03_model_design_baseline_ml` | `04_tuning_baseline_ml` | `models/baseline_decision_tree.joblib`, `models/baseline_decision_tree_tuned.joblib` |
| 2. XGBoost (advanced) | `03_model_design_advanced_ml` | `04_tuning_advanced_ml` | `models/advanced_xgboost.joblib`, `models/advanced_xgboost_tuned.joblib`, `models/advanced_xgboost_tuned.json` |
| 3. GRU (deep learning) | `04_deep_learning_design` | `05_deep_learning_optimization` | `models/gru_deep_learning_design.pt`, `models/gru_deep_learning_final.pt`, `models/gru_final_weights.npz` |

### 6.1 Model 1 — Baseline Model (Decision Tree Regressor)

#### 6.1.1 Deskripsi Model [M]

**Nama Model:** Decision Tree Regressor (`sklearn.tree.DecisionTreeRegressor`).

**Teori Singkat:** Ruang fitur dibagi secara rekursif dengan aturan "fitur ≤ ambang" yang menurunkan kesalahan kuadrat paling banyak. Setiap daun memprediksi rata-rata target di daerahnya:

$$\hat{y}(\mathbf{x}) = \sum_{m=1}^{M} c_m \cdot \mathbb{I}(\mathbf{x} \in R_m), \quad c_m = \frac{1}{|R_m|} \sum_{i \in R_m} y_i$$

**Alasan Pemilihan:** Tidak perlu scaling, cepat dilatih, mudah dijelaskan lewat aturan percabangan, mampu menangkap hubungan nonlinier dasar, dan menjadi pembanding langsung bagi XGBoost yang juga berbasis pohon. Data kita tabular dengan 55 fitur numerik, sehingga cocok.

#### 6.1.2 Hypothesis Space & Inductive Bias [M]

- **Model family:** pohon keputusan tunggal.
- **Hypothesis space:** fungsi tangga (piecewise constant) dengan batas sejajar sumbu fitur. Kompleksitas dibatasi oleh `max_depth`, `min_samples_split`, dan `min_samples_leaf`.
- **Inductive bias:** hubungan fitur ke target dapat didekati oleh aturan ambang bertingkat, dan pemisahan yang menurunkan varians paling banyak dipilih secara serakah (greedy).
- **Implikasi untuk data kita:** cocok untuk pola ambang (misalnya "hotspot banyak dan angin lemah, maka PM2.5 tinggi"), tetapi prediksi bersifat kasar dan tidak bisa melampaui nilai rata-rata daun yang pernah dilihat. Pohon tunggal juga berisiko varians tinggi.

#### 6.1.3 Implementasi & Konfigurasi Baseline

Model dilatih menggunakan `sklearn.tree.DecisionTreeRegressor` pada `train.csv` (`38.890` baris, 2022-09-01 s.d. 2023-12-31, `55` fitur) dengan kedalaman dibatasi agar baseline tidak mengalami *overfitting* parah (tanpa tuning):
- `max_depth=8` (kedalaman maksimum pohon, menghasilkan `tree_depth=8` dan `n_leaves=141`)
- `min_samples_split=10` (minimum sampel untuk membelah simpul)
- `min_samples_leaf=5` (minimum sampel pada daun akhir)
- `criterion='squared_error'`, `random_state=42`

#### 6.1.4 Optimization [O] — Tuning Hyperparameter Baseline (Random Search + Cross-Validation)

Tuning baseline dilakukan pada `notebooks/04_tuning_baseline_ml.ipynb`. Berbeda dari evaluasi *model design*, tuning **hanya memakai `train.csv`** melalui *cross-validation*, sedangkan `val.csv` (2024) dipakai untuk mengukur skor **sebelum vs sesudah tuning** dan `test.csv` (2025) **tidak dimuat**.

Karena baris `train.csv` tersusun per grid (seluruh deret waktu satu lokasi, lalu lokasi berikutnya), CV tidak boleh memakai `KFold` acak atau `TimeSeriesSplit` baris-per-baris. Notebook memakai **`TimeSeriesGroupSplit`**: timestamp unik diurutkan, dibagi menjadi 4 fold *expanding window*, dan seluruh 10 grid pada timestamp yang sama dimasukkan ke fold yang sama. Dengan demikian tidak ada kebocoran spasial-temporal dan setiap fold tetap kronologis.

Ruang pencarian **Random Search** (2.800 kombinasi teoretis, 40 kandidat acak, 4-fold CV, metrik `neg_mean_absolute_error`):

| Hyperparameter | Nilai yang dicari |
|---|---|
| `max_depth` | `6, 8, 10, 12, 16, 20, None` |
| `min_samples_split` | `2, 5, 10, 20, 50` |
| `min_samples_leaf` | `1, 2, 5, 10, 20` |
| `max_features` | `None, 0.5, 0.8, 'sqrt'` |
| `ccp_alpha` | `0.0, 1e-6, 1e-5, 1e-4` |

**Best parameters:** `max_depth=10`, `min_samples_split=5`, `min_samples_leaf=10`, `max_features=0.5`, `ccp_alpha=1e-6` (pohon depth `10`, `369` daun). Random Search memerlukan `23.33` detik untuk 160 fit CV, sedangkan refit pada seluruh training set memerlukan `0.602` detik.

| Skenario | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---|---|
| Sebelum tuning — CV (4-fold) | 5.263971 | 11.759112 | -3.687579 |
| Sesudah tuning — CV (4-fold) | **4.965025** | **9.297660** | **-1.254141** |
| Sebelum tuning — Validation 2024 | 4.033975 | 7.918657 | 0.010723 |
| Sesudah tuning — Validation 2024 | **4.013312** | **7.360747** | **0.145211** |

Tuning memperbaiki seluruh metrik validation: MAE turun `0.51%`, RMSE turun `7.05%`, dan R² naik `+0.134` poin. Jarak *train–CV* menyempit dari `1.617` menjadi `1.285` dan jarak *CV–validation* dari `1.230` menjadi `0.952`, sehingga model hasil tuning tidak hanya lebih akurat tetapi juga lebih stabil. Beberapa fold CV memiliki R² negatif karena berisi episode PM2.5 ekstrem yang tidak terwakili pada jendela training sebelumnya; model hasil tuning memperkecil masalah tersebut (rata-rata R² CV `-3.6876` → `-1.2540`).

Artefak tuning: model `models/baseline_decision_tree_tuned.joblib`, metrik `results/metrics/baseline_tuning_metrics.json`, dan visualisasi `results/figures/baseline_tuning_comparison.png`. Baseline awal tetap disimpan terpisah sebagai jejak eksperimen.

#### 6.1.5 Hasil Awal [O → P]

Hasil evaluasi tersimpan di `results/metrics/baseline_metrics.json` (model disimpan di `models/baseline_decision_tree.joblib`):
- **MAE (Validation):** `4.033975` µg/m³
- **RMSE (Validation):** `7.918657` µg/m³
- **R² (Validation):** `0.010723`
- **Waktu Training:** `0.668609` detik

#### 6.1.6 Analisis Awal & Peran Benchmark

Decision Tree Regressor selesai dilatih dalam `0.668609` detik dan menghasilkan MAE `4.033975` µg/m³ dengan R² positif tipis (`0.010723`) pada data validasi tahun 2024. Karena hanya menggunakan satu pohon tunggal dengan batas kedalaman 8 (`141` daun), prediksi bersifat kasar (*step-wise*) dan rentan terhadap *variance* tinggi pada batas partisi, sehingga menjadi tolok ukur objektif bagi metode *ensemble boosting* (`XGBoost`).

---

### 6.2 Model 2 — Advanced ML Model (XGBoost Regressor)

#### 6.2.1 Deskripsi Model [M]

**Nama Model:** XGBoost Regressor (`xgboost.XGBRegressor`).

**Teori Singkat:** Gradient boosting membangun banyak pohon berurutan. Tiap pohon baru $f_t$ dilatih memperbaiki residual dari gabungan pohon sebelumnya, dengan learning rate $\eta$ dan regularisasi L1/L2:

$$\hat{y}^{(t)}(\mathbf{x}) = \hat{y}^{(t-1)}(\mathbf{x}) + \eta \cdot f_t(\mathbf{x})$$

**Alasan Pemilihan:** Efektif untuk data tabular lingkungan berdimensi cukup tinggi (55 fitur api, cuaca, dan lag) dan punya pengendali overfitting bawaan.

**Keunggulan:**
- Menangkap pola nonlinier dan interaksi antarfitur (misalnya api × angin).
- Regularisasi bawaan (`reg_lambda`, `reg_alpha`, `gamma`, `min_child_weight`, subsampling).
- Menyediakan feature importance.

**Kelemahan:**
- Banyak hyperparameter sehingga tuning memakan waktu.
- Bisa overfit jika pohon terlalu banyak atau dalam.
- Tidak memodelkan urutan waktu secara eksplisit; riwayat harus diberikan lewat fitur lag.

#### 6.2.2 Hypothesis Space & Inductive Bias [M]

- **Model family:** ensemble aditif dari pohon keputusan dangkal.
- **Hypothesis space:** fungsi nonlinier piecewise yang jauh lebih halus daripada satu pohon, dengan interaksi antarfitur otomatis. Kapasitas diatur oleh jumlah pohon, kedalaman, dan learning rate.
- **Inductive bias:** struktur ambang (threshold) pada fitur tabular, dan fungsi target dapat didekati dengan penjumlahan banyak koreksi kecil.
- **Perbandingan dengan baseline:** XGBoost dapat mempelajari interaksi dan pola yang tidak bisa direpresentasikan satu pohon dengan kedalaman terbatas, sehingga bias dan varians sama-sama turun (terbukti di Bab 6.4).

#### 6.2.3 Implementasi & Konfigurasi Awal [M]

Model dilatih menggunakan `xgboost.XGBRegressor` pada dataset yang sama (`train.csv`, `38.890` baris, `55` fitur) dan dievaluasi pada `val.csv` (`29.280` baris, tahun 2024) dengan konfigurasi awal:
- `n_estimators=200` (jumlah pohon sekuensial)
- `max_depth=6` (kedalaman maksimum tiap pohon)
- `learning_rate=0.05` (laju pembelajaran / *shrinkage* kontribusi tiap pohon)
- `subsample=0.8` (fraksi sampel acak per pohon)
- `colsample_bytree=0.8` (fraksi fitur acak per pohon)
- `random_state=42`, `n_jobs=-1`

Hasil evaluasi aktual tersimpan di `results/metrics/advanced_metrics.json` (model disimpan di `models/advanced_xgboost.joblib`):
- **MAE (Validation):** `3.786348` µg/m³
- **RMSE (Validation):** `6.730963` µg/m³
- **R² (Validation):** `0.285225`
- **Waktu Training:** `4.144368` detik (Google Colab, CPU)

#### 6.2.4 Optimization: Hyperparameter Tuning [O]

Tuning dilakukan pada `notebooks/04_tuning_advanced_ml.ipynb` dengan **Random Search + cross-validation**. Seperti pada baseline (6.1.4), tuning **hanya memakai `train.csv`** melalui `TimeSeriesGroupSplit` (timestamp unik diurutkan, 4 fold *expanding window*, seluruh 10 grid pada timestamp yang sama berada di fold yang sama). `val.csv` (2024) hanya dipakai untuk mengukur skor **sebelum vs sesudah tuning**, dan `test.csv` (2025) **tidak dimuat**.

Ruang pencarian **Random Search** (40 kandidat acak, 4-fold CV, metrik `neg_mean_absolute_error`, `random_state=42`):

| Hyperparameter | Rentang |
|---|---|
| `n_estimators` | 100 – 599 (integer) |
| `learning_rate` | 0.01 – 0.2 (log-uniform) |
| `max_depth` | 3 – 8 (integer) |
| `min_child_weight` | 1 – 19 (integer) |
| `gamma` | 0 – 5 (uniform) |
| `subsample` | 0.5 – 1.0 (uniform) |
| `colsample_bytree` | 0.5 – 1.0 (uniform) |
| `reg_lambda` | 0.1 – 50 (log-uniform) |
| `reg_alpha` | 0.001 – 10 (log-uniform) |

**Best parameters:** `n_estimators=138`, `learning_rate=0.0150573`, `max_depth=8`, `min_child_weight=16`, `gamma=4.24335`, `subsample=0.905057`, `colsample_bytree=0.661275`, `reg_lambda=15.2912`, `reg_alpha=0.0149406`. Random Search memerlukan `278.98` detik untuk 160 fit CV (40 kandidat × 4 fold), sedangkan refit pada seluruh training set memerlukan `4.84` detik. Skor CV terbaik: MAE `4.353549`.

Lima kandidat terbaik:

| Peringkat | MAE train (CV) | MAE CV | std CV | `n_estimators` | `learning_rate` | `max_depth` | `min_child_weight` | `gamma` |
|---|---|---|---|---|---|---|---|---|
| 1 | 3.7564 | **4.3535** | 0.5299 | 138 | 0.0151 | 8 | 16 | 4.2433 |
| 2 | 3.0286 | 4.4251 | 0.5699 | 444 | 0.0153 | 7 | 1 | 2.7135 |
| 3 | 3.6134 | 4.4327 | 0.5190 | 293 | 0.0102 | 8 | 18 | 3.3175 |
| 4 | 3.4208 | 4.4572 | 0.5398 | 502 | 0.0113 | 6 | 4 | 0.9326 |
| 5 | 3.7869 | 4.4800 | 0.5121 | 278 | 0.0139 | 6 | 13 | 3.5533 |

Skor sebelum vs sesudah tuning:

| Skenario | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---|---|
| Sebelum tuning — CV (4-fold) | 4.617638 | 8.183764 | -0.638607 |
| Sesudah tuning — CV (4-fold) | **4.353549** | **7.095609** | **-0.088730** |
| Sebelum tuning — Validation 2024 | 3.786348 | 6.730963 | 0.285225 |
| Sesudah tuning — Validation 2024 | **3.670838** | **6.292024** | **0.375409** |

Tuning memperbaiki seluruh metrik. Pada validation 2024, MAE turun `3.05%`, RMSE turun `6.52%`, dan R² naik `+0.0902` poin. Pada CV, MAE turun `5.72%` dan RMSE turun `13.30%`. R² CV masih negatif (`-0.0887`) karena sebagian fold berisi episode PM2.5 ekstrem yang tidak terwakili pada jendela training sebelumnya, tetapi membaik dari `-0.6386`.

Dibandingkan Decision Tree hasil tuning (6.1.4: MAE `4.013312`, RMSE `7.360747`, R² `0.145211`), XGBoost hasil tuning lebih baik pada validation: MAE `8.53%` lebih rendah, RMSE `14.52%` lebih rendah, dan R² `0.375409` berbanding `0.145211`. Pada CV juga lebih baik (MAE `4.353549` berbanding `4.965025`).

**Catatan keterbatasan pencarian:**
- Beberapa best parameter berada di tepi ruang pencarian: `max_depth=8` (batas atas), `gamma=4.24` (batas atas 5), `min_child_weight=16` (batas atas 19), dan `learning_rate=0.015` (dekat batas bawah 0.01). Kelima kandidat teratas juga semuanya memakai `learning_rate` sekitar 0.01–0.015. Optimum sebenarnya mungkin berada di luar rentang ini, sehingga ruang pencarian dapat diperluas pada iterasi berikutnya.
- Simpangan baku CV antarfold (`≈0.52–0.57`) lebih besar daripada selisih MAE CV antarkandidat teratas (`4.35`–`4.48`), sehingga urutan lima kandidat teratas tidak sepenuhnya pasti. Hasilnya cukup untuk menyimpulkan bahwa konfigurasi hasil tuning lebih baik daripada konfigurasi awal, tetapi bukan bahwa kandidat peringkat 1 pasti terbaik secara mutlak.

Artefak tuning: model `models/advanced_xgboost_tuned.joblib`, metrik `results/metrics/advanced_tuning_metrics.json`, dan visualisasi `results/figures/advanced_tuning_comparison.png`. Model awal tetap disimpan terpisah sebagai jejak eksperimen.

#### 6.2.5 Kontrol Overfitting [O]

Kontrol overfitting yang dipakai pada XGBoost:

| Teknik | Parameter (nilai terpilih) | Efek |
|---|---|---|
| Pembatasan kompleksitas pohon | `max_depth=8`, `min_child_weight=16`, `gamma=4.24335` | Split hanya dilakukan jika cukup sampel (`min_child_weight`) dan penurunan loss cukup besar (`gamma`), sehingga pohon tidak menghafal noise meski lebih dalam |
| Regularisasi bobot daun | `reg_lambda=15.2912` (L2), `reg_alpha=0.0149406` (L1) | Menekan kontribusi daun yang ekstrem; L2 jauh lebih kuat dibanding konfigurasi awal (`reg_lambda=1.0`) |
| Subsampling | `subsample=0.905057`, `colsample_bytree=0.661275` | Setiap pohon hanya melihat sebagian baris dan fitur, mirip bagging |
| Shrinkage | `learning_rate=0.0150573` dengan `n_estimators=138` | Langkah kecil per pohon sehingga koreksi residual bertahap dan lebih stabil |
| Validasi kronologis | `TimeSeriesGroupSplit` (4 fold expanding window) | Mencegah kebocoran spasial-temporal pada estimasi skor |

Bukti dari selisih error (MAE) antara train, CV, dan validation:

| | Gap train–CV | Gap CV–validation | Gap train–validation |
|---|---|---|---|
| Sebelum tuning | 1.6445 | 0.8313 | 0.8132 |
| Sesudah tuning | **0.9081** | **0.6827** | **0.2253** |

Gap train–CV menyempit `44.8%`, gap CV–validation menyempit `17.9%`, dan gap train–validation menyempit `72.3%`. MAE training sedikit naik (sekitar `2.97` menjadi `3.45`, dihitung dari MAE CV dikurangi gap), sementara MAE validation turun. Artinya model hasil tuning tidak lagi menghafal data training dan generalisasinya ke tahun 2024 membaik.

Learning curve model hasil tuning (RMSE, `advanced_tuning_comparison.png`) menunjukkan RMSE training dan validation sama-sama turun, lalu RMSE validation mendatar di sekitar `6.3` menjelang pohon ke-100 sampai ke-138 tanpa naik kembali, sehingga tidak ada tanda overfitting pada jumlah pohon yang dipilih. Selisih antara kurva training dan validation juga sempit di akhir kurva.

#### 6.2.6 Hasil Model [O → P]

Model XGBoost hasil tuning mencapai pada Validation Set 2024:
- **MAE:** `3.670838` µg/m³ (konfigurasi awal: `3.786348`)
- **RMSE:** `6.292024` µg/m³ (konfigurasi awal: `6.730963`)
- **R²:** `0.375409` (konfigurasi awal: `0.285225`)
- **Waktu refit:** `4.84` detik

Model ini lebih baik daripada konfigurasi awal XGBoost maupun Decision Tree hasil tuning pada ketiga metrik. Model hasil tuning dipilih sebagai kandidat Model 2 untuk evaluasi akhir.

Fitur dengan *feature importance* tertinggi adalah `latitude` dan `longitude` (masing-masing sekitar `0.20` dan `0.175`), disusul `hotspot_count_rolling_24h_mean`, `hotspot_count_rolling_24h_sum`, `max_frp`, dan `wind_speed_rolling_24h_mean`. Dominasi `latitude`/`longitude` menunjukkan bahwa model banyak belajar tingkat dasar PM2.5 yang khas pada tiap dari 10 titik grid, sementara aktivitas kebakaran dan angin berperan sebagai penyesuaian di atasnya. Ini perlu diperhatikan ketika model diterapkan pada lokasi di luar 10 titik grid ini. Evaluasi akhir pada test set ada di Bab 7.

> **Catatan lingkungan:** Notebook `03_model_design_advanced_ml` dan `04_tuning_advanced_ml` pertama kali dijalankan di Google Colab. File `.joblib` XGBoost dari Colab tidak selalu bisa dibuka di versi xgboost lain, sehingga di PC lokal model dilatih ulang dari `best_params` dan disimpan sebagai `models/advanced_xgboost_tuned.json` (format portabel). Hasilnya sedikit berbeda (validation MAE `3.6619` vs `3.6708`), jadi angka validation XGBoost di bab ini berasal dari Colab, dan angka di Bab 7 berasal dari model yang dilatih ulang lokal.

---

### 6.3 Model 3 — Deep Learning Model (GRU) [M + O]

**Notebook:** `notebooks/04_deep_learning_design.ipynb` (desain dan training awal) dan `notebooks/05_deep_learning_optimization.ipynb` (optimasi dan model final). Framework PyTorch, CPU.

#### 6.3.1 Deskripsi Model [M]

**Nama Model:** Gated Recurrent Unit (GRU) Regressor.

**Jenis Deep Learning:**
- [ ] Multilayer Perceptron (MLP)
- [ ] Convolutional Neural Network (CNN)
- [x] **Recurrent Neural Network (LSTM/GRU)** untuk data sekuensial/time series
- [ ] Transfer Learning
- [ ] Transformer-based
- [ ] Autoencoder
- [ ] Neural Collaborative Filtering

**Alasan Pemilihan:** Data berupa time series multivariat tiap 3 jam di 10 titik grid. Api dan angin beberapa jam sebelumnya memengaruhi PM2.5 saat ini, jadi urutan waktu penting. GRU membaca urutan langkah demi langkah dan punya gate untuk mengatur informasi yang diingat. GRU dipilih dibanding LSTM karena parameternya lebih sedikit dan ringan di CPU. CNN tidak cocok karena datanya bukan gambar, dan tidak ada model pralatih untuk kasus ini.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias [M]

Arsitektur final (konfigurasi E6 di notebook 05; versi awal di notebook 04 memakai 64 unit dengan 17.473 parameter):

| Layer | Tipe | Output | Parameter |
|---|---|---|---|
| Input | tensor | `(batch, 8, 14)` | 0 |
| Recurrent | `nn.GRU(hidden_size=128, num_layers=1)` | `(batch, 8, 128)` | 55.296 |
| Regularisasi | `nn.Dropout(0.1)` | `(batch, 128)` | 0 |
| Dense | `nn.Linear(128, 32)` + ReLU | `(batch, 32)` | 4.128 |
| Output | `nn.Linear(32, 1)` | `(batch, 1)` | 33 |
| **Total** | | | **59.457 (semua trainable)** |

**Hypothesis space:** fungsi dari urutan 8 langkah × 14 fitur ke satu nilai PM2.5, dengan kapasitas 59.457 parameter.

**Inductive bias arsitektur:**
- Bobot GRU dipakai bersama di semua langkah waktu (weight sharing).
- Urutan waktu berpengaruh, jadi `t-1` dan `t-7` diperlakukan berbeda.
- Gate update dan reset mengatur informasi yang diingat atau dilupakan.
- Tidak ada asumsi kedekatan lokasi seperti CNN. `latitude` dan `longitude` masuk sebagai fitur biasa, dan window dibuat per grid.
- Output linear, jadi prediksi tidak dipaksa positif.

#### 6.3.3 Input & Preprocessing Khusus [M]

- **Input shape:** `(n_sampel, 8, 14)`. Sliding window per grid, target `pm25` di langkah terakhir.
- **14 fitur per langkah:** `hotspot_count`, `avg_frp`, `max_frp`, `temperature_2m`, `relative_humidity_2m`, `wind_u`, `wind_v`, `wind_speed`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `latitude`, `longitude`.
- **Normalisasi:** `StandardScaler` di-fit hanya di data train (`data/processed/gru_scaler.joblib`). Target tidak di-scale.
- **Tanpa augmentasi** (data fisis) dan **tanpa `pm25` masa lalu** sebagai input (mencegah target leakage).
- Jumlah sekuens: train 38.820, validation 29.210, test 29.130 (7 langkah pertama tiap grid hilang karena butuh window 8).

#### 6.3.4 Optimization: Konfigurasi Training [O]

```
- Optimizer: Adam
- Learning rate: 1e-3 (diubah di beberapa eksperimen)
- Loss function: MSELoss
- Metrics: MSE, RMSE, MAE, R² di validation
- Batch size: 256 (diubah di satu eksperimen)
- Epochs: maksimal 30, minimal 10
- Validation: validation set terpisah (2024)
- Callbacks: ReduceLROnPlateau (factor 0,5, patience 2) dan early stopping (patience 5, bobot terbaik dipulihkan)
- Regularisasi: Dropout (0,1 atau 0,3), weight decay L2 di sebagian eksperimen, gradient clipping 1,0
- Seed: 42
```

**Eksperimen optimasi** (6 konfigurasi, nilai di epoch terbaik pada validation 2024):

| Eksperimen | Perubahan | Learning Rate | Batch | Regularisasi | Unit GRU | Epoch terbaik | Val MSE | Val MAE | Val R² |
|---|---|---|---|---|---|---|---|---|---|
| E1 | konfigurasi awal | 1e-3 | 256 | dropout 0,1 | 64 | 3 | 41,892 | 3,835 | 0,340 |
| E2 | learning rate kecil | 3e-4 | 256 | dropout 0,1 | 64 | 7 | 41,493 | 3,948 | 0,346 |
| E3 | batch kecil | 1e-3 | 128 | dropout 0,1 | 64 | 3 | 40,181 | 3,578 | 0,367 |
| E4 | dropout besar | 1e-3 | 256 | dropout 0,3 | 64 | 6 | 40,703 | 3,605 | 0,359 |
| E5 | dropout + L2 | 1e-3 | 256 | dropout 0,3 + wd 1e-4 | 64 | 6 | 40,648 | 3,616 | 0,360 |
| **E6 (final)** | unit lebih banyak | 1e-3 | 256 | dropout 0,1 | **128** | 3 | **39,351** | **3,552** | **0,380** |

Konfigurasi final dipilih dari MSE validation terkecil. Selisih antar eksperimen kecil (sekitar 2 poin MSE), jadi E6 dibaca sebagai "sedikit lebih baik". Data tersimpan di `results/metrics/gru_optimization_experiments.json`.

#### 6.3.5 Implementasi (Ringkas) [M + O]

**Framework:** PyTorch.

```python
class GRURegressor(nn.Module):
    def __init__(self, n_features, hidden_size=64, num_layers=1, dense_size=32, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_size, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, dense_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        h = self.dropout(out[:, -1, :])      # hidden state langkah terakhir
        return self.fc2(self.relu(self.fc1(h)))
```

#### 6.3.6 Training Process & Diagnosis Optimasi [O]

**Training time:** 75,14 detik untuk model final (10 epoch). Training awal (64 unit, 12 epoch) 30,71 detik.

**Computational resource:** CPU lokal (Intel Core i5, 4 thread PyTorch), PyTorch 2.15 (CPU), tanpa GPU.

**Training history:** `results/figures/gru_final_training_curves.png` (loss dan MAE per epoch) dan `results/figures/gru_optimization_experiments.png` (perbandingan eksperimen).

![Training dan validation loss GRU final](results/figures/gru_final_training_curves.png)

**Analisis Training:**
- **Overfitting?** Ya. Loss validation terendah di epoch 3 (39,35) lalu naik ke 49,59 di epoch 10, sementara loss train terus turun ke 40,47. Bobot di epoch terbaik yang dipakai.
- **Sudah converge?** Loss train masih turun pelan, tetapi validation tidak membaik. Semua eksperimen berhenti di sekitar epoch 10–12 lewat early stopping.
- **Perlu lebih banyak epoch?** Tidak. Menambah epoch hanya menambah overfitting.
- **Learning rate sesuai?** Ya. 1e-3 cukup, dan scheduler menurunkannya dua kali tanpa memperbaiki validation. Learning rate lebih kecil (E2) tidak lebih baik.

#### 6.3.7 Model Summary

```text
======================================================================
GRURegressor (PyTorch) - model.summary()
======================================================================
Layer                   Output shape                 Param #
----------------------------------------------------------------------
Input                   (batch, 8, 14)                     0
GRU(h=128, L=1)         (batch, 8, 128)                55296
Dropout(p=0.10)         (batch, 128)                       0
Linear(128->32) + ReLU  (batch, 32)                     4128
Linear(32->1)           (batch, 1)                        33
======================================================================
Total params     : 59,457
Trainable params : 59,457
Non-trainable    : 0
======================================================================
```

Model final: `models/gru_deep_learning_final.pt`. Ringkasan training: `results/metrics/gru_final_training.json`.

---

### 6.4 Perbandingan Awal Model 1 vs Model 2 (Validation Set 2024)

Tabel berikut merangkum hasil evaluasi aktual pada **Validation Set (2024, 29.280 sampel)**:

| Model | Dataset & Fitur | MAE (µg/m³) | RMSE (µg/m³) | R² | Waktu Training (detik) |
|---|---|---|---|---|---|
| **Decision Tree Regressor (Baseline)** | `train.csv` → `val.csv` (55 fitur) | 4.033975 | 7.918657 | 0.010723 | **0.668609** |
| **XGBoost Regressor (Advanced)** | `train.csv` → `val.csv` (55 fitur) | **3.786348** | **6.730963** | **0.285225** | 4.144368 |

> **Catatan tuning:** Setelah tuning, Decision Tree mencapai MAE `4.013312`, RMSE `7.360747`, dan R² `0.145211` (Bab 6.1.4), sedangkan XGBoost mencapai MAE `3.670838`, RMSE `6.292024`, dan R² `0.375409` (Bab 6.2.4). XGBoost unggul pada ketiga metrik, baik sebelum maupun sesudah tuning. Waktu training kedua model diukur pada lingkungan berbeda, sehingga tidak dibandingkan langsung. Perbandingan *model design* di atas tetap menggunakan konfigurasi awal yang setara (belum tuning).

#### Analisis Objektif (6 Poin Perbandingan)

1. **Performa Prediksi (MAE, RMSE, R²):** **XGBoost Regressor mengungguli Decision Tree Regressor secara konsisten pada seluruh metrik evaluasi**: MAE turun dari `4.033975` menjadi `3.786348` µg/m³ (~6,1% lebih rendah), RMSE turun dari `7.918657` menjadi `6.730963` µg/m³ (~15,0% lebih rendah), dan R² naik dari `0.010723` menjadi `0.285225`.
2. **Bias–Variance Tradeoff & Generalisasi:** Decision Tree tunggal (`max_depth=8`) memiliki *variance* partisi yang tinggi sehingga menghasilkan prediksi kasar pada data tahun 2024 yang belum pernah dilihat. Sebaliknya, XGBoost memadukan 200 pohon dangkal (`max_depth=6`) dengan `learning_rate=0.05`, `subsample=0.8`, dan `colsample_bytree=0.8`, yang secara efektif menekan *variance* sekaligus mengurangi *bias* melalui perbaikan residual berulang.
3. **Kemampuan Menangkap Pola Nonlinier & Interaksi Fitur:** Penurunan RMSE yang besar (`7.92` → `6.73` µg/m³) menunjukkan bahwa pembelajaran residual bertahap pada XGBoost jauh lebih mampu menangkap interaksi nonlinier antara intensitas kebakaran, lag temporal, dan kondisi angin pada episode PM2.5 tinggi.
4. **Efisiensi Komputasi:** Decision Tree selesai dalam `0.668609` detik, sedangkan XGBoost membutuhkan `4.144368` detik untuk melatih 200 pohon pada `38.890` baris × `55` fitur. Keduanya sangat cepat untuk eksperimen lanjutan (waktu diukur pada lingkungan berbeda).
5. **Interpretabilitas:** Decision Tree unggul dalam transparansi aturan tunggal (`141` daun), sementara XGBoost tetap dapat dianalisis menggunakan *feature importance* (*gain*/*weight*) untuk melihat fitur paling berkontribusi.
6. **Implikasi untuk Tahap Optimization [O]:** Hasil ini memvalidasi secara empiris keunggulan *gradient boosting* dibandingkan pohon tunggal. Pada tahap **Optimization [O]** berikutnya, XGBoost menjadi kandidat kuat untuk *hyperparameter tuning* lebih lanjut (misal `reg_alpha`, `reg_lambda`, `min_child_weight`, `n_estimators`) serta dibandingkan dengan model Deep Learning (**GRU**) sebelum evaluasi final pada Test Set (2025).

### 6.5 Ringkasan Tiga Model di Validation Set (sebelum test)

| Model | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---|---|
| Decision Tree (tuned) | 4.0133 | 7.3607 | 0.1452 |
| XGBoost (tuned) | 3.6708 | 6.2920 | 0.3754 |
| **GRU (final, E6)** | **3.5522** | **6.2731** | **0.3800** |

GRU sudah paling baik di validation pada ketiga metrik sebelum test set dibuka, walaupun selisihnya dengan XGBoost kecil. Skor GRU memakai epoch dan konfigurasi yang dipilih dari validation, jadi sedikit optimis. Penilaian jujurnya ada di Bab 7.


---

## 7. EVALUATION [P]

Semua hasil di bab ini berasal dari `notebooks/06_final_evaluation.ipynb`. Test set 2025 hanya dipakai di notebook itu. Prediksi test dihitung **sekali** untuk ketiga model (tanpa mengubah model berdasarkan test), lalu dipakai ulang di semua tabel dan grafik.

### 7.1 Metrik Evaluasi

Tugasnya **regresi**, sehingga dipakai:

- **MAE (µg/m³):** rata-rata selisih absolut. Mudah dibaca dan tidak terlalu terpengaruh lonjakan ekstrem. **Metrik utama.**
- **RMSE (µg/m³):** selisih dikuadratkan dulu, sehingga kesalahan besar saat asap tebal lebih terasa. Sejalan dengan loss MSE dan relevan karena kasus ekstrem paling penting bagi kesehatan.
- **R²:** proporsi variasi PM2.5 yang dijelaskan model. 0 sama dengan menebak rata-rata, negatif berarti lebih buruk dari rata-rata.

**Justifikasi:** Objective di Bab 3.2 adalah meminimalkan MSE, sehingga RMSE selaras dengan objective, sedangkan MAE memberi gambaran kesalahan tipikal. Satu metrik saja tidak cukup karena MAE bisa kelihatan kecil walau model gagal di kasus ekstrem. MAPE tidak dipakai karena banyak nilai PM2.5 kecil sehingga persentase errornya tidak stabil. Karena ini regresi, confusion matrix biasa tidak ada, jadi PM2.5 dikelompokkan ke kategori kualitas udara (batas US EPA) untuk membuat confusion matrix kategori.

### 7.2 Hasil Evaluasi Model (pada Test Set)

> Ketiga model dibandingkan pada **29.130 baris yang sama** (baris yang punya window 8 langkah, syarat GRU). Decision Tree dan XGBoost di semua 29.200 baris: MAE `4.9535` / `4.6370`, RMSE `11.2411` / `11.1030`.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Decision Tree (tuned) | 4.9575 | 11.2518 | 0.2424 |
| XGBoost (tuned) | 4.6398 | 11.1135 | 0.2609 |
| **GRU (final)** | **4.5767** | **10.6492** | **0.3213** |

![Aktual vs prediksi](results/figures/test_actual_vs_predicted.png)

#### 7.2.1 Model 1 — Baseline (Decision Tree Regressor)

```
- MAE : 4.9575 µg/m³
- RMSE: 11.2518 µg/m³
- R²  : 0.2424
- Akurasi kategori kualitas udara: 84,7%
```

Confusion matrix kategori ada di gambar bawah (`results/figures/test_confusion_matrix_aqi.png`). Decision Tree satu-satunya yang menebak sebagian kategori "Tidak sehat" dengan benar (33 dari 200).

#### 7.2.2 Model 2 — Advanced (XGBoost Regressor)

```
- MAE : 4.6398 µg/m³
- RMSE: 11.1135 µg/m³
- R²  : 0.2609
- Akurasi kategori kualitas udara: 85,6%
```

Joblib XGBoost dari Colab tidak bisa dibuka di PC lokal, jadi model dilatih ulang dari `best_params` hasil tuning (data train yang sama). **Feature importance** (`results/figures/test_feature_importance.png`): `latitude` dan `longitude` paling tinggi, lalu fitur aktivitas api dan angin.

![Feature importance](results/figures/test_feature_importance.png)

#### 7.2.3 Model 3 — Deep Learning (GRU)

```
- MAE : 4.5767 µg/m³
- RMSE: 10.6492 µg/m³
- R²  : 0.3213
- Akurasi kategori kualitas udara: 84,6%
```

Training history sudah ada di Bab 6.3.6. GRU paling banyak menebak kategori "Tidak sehat bagi kelompok sensitif" dengan benar (126 dari 493), lebih baik dari Decision Tree (37) dan XGBoost (25).

![Confusion matrix kategori](results/figures/test_confusion_matrix_aqi.png)

**Contoh prediksi test (GRU, UTC; PM2.5 dalam µg/m³):**

| Waktu | Titik grid | Aktual | Decision Tree | XGBoost | GRU | Keterangan |
|---|---|---|---|---|---|---|
| 2025-02-09 09:00 | (37.00, -119.25) | 5.7 | 5.5 | 6.9 | 4.9 | benar |
| 2025-12-31 18:00 | (39.00, -120.00) | 5.3 | 4.7 | 4.8 | 5.2 | benar |
| 2025-04-10 15:00 | (34.75, -120.00) | 6.2 | 6.1 | 7.0 | 7.2 | benar |
| 2025-06-07 00:00 | (39.25, -123.00) | 7.2 | 6.1 | 6.7 | 6.0 | benar |
| 2025-03-24 00:00 | (34.75, -120.00) | 7.6 | 5.0 | 5.5 | 8.7 | benar |
| 2025-01-10 00:00 | (34.00, -118.25) | 328.8 | 13.7 | 24.4 | 36.3 | **salah jauh** (hotspot 0) |
| 2025-08-05 09:00 | (34.75, -120.00) | 281.3 | 56.2 | 39.7 | 36.7 | **salah jauh** |
| 2025-08-04 12:00 | (34.75, -120.00) | 271.0 | 18.1 | 26.5 | 37.9 | **salah jauh** |
| 2025-08-04 15:00 | (34.75, -120.00) | 258.9 | 18.1 | 30.9 | 38.0 | **salah jauh** (hotspot 0) |
| 2025-08-03 12:00 | (34.75, -120.00) | 253.3 | 18.1 | 16.4 | 31.8 | **salah jauh** |

### 7.3 Perbandingan Ketiga Model

Waktu training adalah waktu fit ulang di PC ini (CPU yang sama), kecuali GRU yang diambil dari training model final. Waktu inferensi adalah waktu memprediksi seluruh data test (rata-rata 3 kali jalan).

| Model | MAE | RMSE | R² | Training Time | Inference Time (test) | Ukuran model |
|---|---|---|---|---|---|---|
| Baseline (Decision Tree) | 4.9575 | 11.2518 | 0.2424 | 0,47 dtk | 0,028 dtk (≈1 ms/1000 baris) | 369 daun |
| Advanced (XGBoost) | 4.6398 | 11.1135 | 0.2609 | 3,25 dtk | 0,054 dtk (≈2 ms/1000 baris) | 138 pohon |
| **Deep Learning (GRU)** | **4.5767** | **10.6492** | **0.3213** | 75,14 dtk | 0,444 dtk (≈15 ms/1000 baris) | 59.457 parameter |

![Perbandingan tiga model](results/figures/test_model_comparison.png)

### 7.4 Analisis Hasil

1. **Model terbaik:** GRU (MAE 4,577, RMSE 10,649, R² 0,321), diikuti XGBoost dan Decision Tree. Selisih GRU dengan XGBoost di MAE hanya 0,06, di RMSE lebih jelas (0,46). GRU juga yang terbaik di validation (Bab 6.5), jadi hasilnya konsisten di dua periode.

2. **Perbandingan dengan baseline:** XGBoost menurunkan MAE sekitar 6,4% dan GRU sekitar 7,7% dibanding Decision Tree. R² naik dari 0,242 menjadi 0,261 (XGBoost) dan 0,321 (GRU). Peningkatannya nyata tetapi tidak besar.

3. **Trade-off:** Decision Tree paling cepat dan mudah dijelaskan tetapi paling lemah. XGBoost melatih sekitar 23 kali lebih cepat dan inferensinya sekitar 8 kali lebih cepat daripada GRU dengan skor yang selisihnya kecil, sehingga XGBoost adalah alternatif praktis. GRU dipilih sebagai model terbaik karena unggul di validation dan test pada ketiga metrik.

4. **Error analysis:**
   - Saat PM2.5 ≤ 12 µg/m³ (78% data test), error kecil (MAE 2,75 sampai 3,22) dan model cenderung menebak sedikit terlalu tinggi.
   - Pada tingkat PM2.5 yang lebih tinggi, ketiganya menebak terlalu rendah:

   | Tingkat PM2.5 aktual | Jumlah | MAE DT / XGB / GRU | Rata-rata (prediksi − aktual) DT / XGB / GRU |
   |---|---|---|---|
   | ≤ 12 | 22.703 | 3,22 / 3,06 / 2,75 | +1,8 / +2,1 / +1,0 |
   | 12 – 35,4 | 5.686 | 7,61 / 6,14 / 7,52 | −2,7 / −3,5 / −3,2 |
   | 35,4 – 55,4 | 493 | 18,67 / 19,66 / 17,64 | −16,9 / −19,6 / −17,6 |
   | > 55,4 | 248 | 75,94 / 84,96 / 78,66 | −74,3 / −85,0 / −78,7 |

   - Baris dengan PM2.5 > 55,4 hanya 0,85% data tetapi dari perkiraan kasar menyumbang sekitar separuh atau lebih dari total kuadrat error.
   - Confusion matrix kategori: akurasi 84,6% sampai 85,6%, tetapi hampir semuanya dari kategori "Baik". Kategori "Sangat tidak sehat" tidak pernah tertebak benar (0 dari 48 untuk ketiga model). Untuk peringatan kualitas udara, model belum bisa diandalkan menangkap episode asap tebal.
   - Error terbesar ada di grid (34.00, -118.25) dan pada bulan Agustus–September. Beberapa error terbesar terjadi pada jam yang `hotspot_count`-nya 0, jadi satelit MODIS tidak menangkap api pada jam itu padahal asapnya tebal.

   ![Periode PM2.5 tertinggi](results/figures/test_peak_episode.png)

5. **Overfitting/Underfitting & Generalization Gap:**

   | Model | MAE train / val / test | RMSE train / val / test | R² train / val / test |
   |---|---|---|---|
   | Decision Tree | 3,68 / 4,01 / 4,96 | 6,43 / 7,36 / 11,25 | 0,553 / 0,145 / 0,242 |
   | XGBoost | 3,43 / 3,66 / 4,64 | 6,08 / 6,29 / 11,11 | 0,601 / 0,375 / 0,261 |
   | GRU | 3,80 / 3,55 / 4,58 | 7,28 / 6,27 / 10,65 | 0,428 / 0,380 / 0,321 |

   Gap train–validation kecil. Lompatan terbesar adalah dari validation ke test, karena data 2025 lebih ekstrem (std PM2.5: train 9,63, validation 7,96, test 12,92; puncak 328,8 µg/m³ lebih tinggi dari maksimum train 236,6). Jadi turunnya skor di test bukan semata overfitting, melainkan pergeseran distribusi. Decision Tree dan XGBoost overfit ringan, sedangkan GRU cenderung underfit ringan (MAE train 3,80 lebih besar dari validation 3,55, karena epoch 3 diambil lebih awal dan validation 2024 lebih tenang).

6. **Kesesuaian inductive bias:**
   - GRU memang dirancang untuk urutan waktu dan hasilnya terbaik, jadi asumsi itu cukup cocok. Namun keuntungannya kecil karena pohon sudah diberi fitur lag dan rolling 24 jam yang memuat informasi riwayat serupa.
   - Pohon (prediksi konstan per daun, tidak bisa melampaui nilai yang ada di train) maupun GRU yang dilatih dengan MSE sama-sama "menarik" prediksi ke tengah pada puncak PM2.5.
   - Fitur terpenting ketiganya `latitude` dan `longitude`, yaitu level dasar tiap titik grid, lalu aktivitas api dan angin sebagai penyesuaian.

7. **Ablasi fitur kebakaran (Goals 3.3 poin 5):** XGBoost dengan hyperparameter sama dilatih tanpa 20 fitur kebakaran (kolom `hotspot` dan `frp`), dinilai di validation:

   | Fitur | MAE | RMSE | R² |
   |---|---|---|---|
   | Semua 55 fitur | 3.662 | 6.292 | 0.375 |
   | Tanpa 20 fitur kebakaran (35 fitur) | 3.587 | 6.299 | 0.374 |

   Skornya hampir sama, bahkan di baris yang ada hotspot-nya model tanpa fitur kebakaran lebih baik (MAE 4,40 vs 5,14). Satu kali jalan dengan satu model, jadi belum pasti, tetapi **tidak ada bukti bahwa fitur hotspot dan FRP MODIS menambah skor** di data ini. Kemungkinan penyebabnya: hotspot dipetakan ke 10 titik grid yang berjauhan (api belum tentu dekat titik ukur), dan satelit hanya lewat beberapa kali sehari.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
|---|---|---|---|
| Semua model menebak jauh terlalu rendah saat PM2.5 tinggi. Di train, PM2.5 > 35,4 hanya 2,2% (validation 1,3%), jadi model hampir tidak melihat episode asap tebal | **[O]** optimasi (data latih) | Latih ulang ketiga model dengan **train + validation (2022-09 s.d. 2024)**, hyperparameter tetap, GRU 3 epoch seperti model final | Decision Tree dan XGBoost membaik, GRU hampir tidak berubah (tabel di bawah) |

| Model | RMSE eval 1 → iterasi | MAE eval 1 → iterasi | R² eval 1 → iterasi | Bias di PM2.5 > 55,4 |
|---|---|---|---|---|
| Decision Tree | 11,252 → 11,020 | 4,958 → 4,786 | 0,242 → 0,273 | −74 → −66 |
| XGBoost | 11,114 → 10,685 | 4,640 → 4,376 | 0,261 → 0,317 | −85 → −78 |
| GRU | 10,649 → 10,693 | 4,577 → 4,502 | 0,321 → 0,316 | −79 → −81 |

- Menambah data 2024 membantu model berbasis pohon. GRU hampir tidak berubah (MAE turun 0,07, RMSE naik 0,04).
- Setelah iterasi, XGBoost dan GRU hampir sama di RMSE (10,685 vs 10,693) dan XGBoost lebih baik di MAE. Selisih 0,008 terlalu kecil untuk menyebut satu lebih baik.
- Menebak terlalu rendah di PM2.5 tinggi hanya sedikit membaik, jadi masalahnya bukan cuma kurang data. Penyebab lain: hotspot tidak terdeteksi di jam puncak, dan loss MSE tidak memberi bobot khusus pada kejadian langka.
- **Catatan jujur:** ini kedua kalinya test set dipakai, dan setelah model ikut belajar dari 2024 tidak ada validation yang bersih lagi. Karena itu hasil utama laporan tetap **evaluasi pertama** (Bab 7.2 sampai 7.4), dan hasil iterasi dicatat sebagai perbandingan transparan (`results/metrics/final_test_iteration_train_val.json`).

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:** **GRU** (MAE 4,577, RMSE 10,649, R² 0,321 di test 2025).

**Alasan:**
1. Terbaik di validation 2024 dan test 2025 pada ketiga metrik, jadi konsisten di dua periode.
2. Sudah unggul di validation sebelum test dibuka, sehingga bukan hasil memilih dari test.
3. Sesuai sifat data, yaitu urutan waktu api dan angin, dan membaca riwayat 24 jam tanpa fitur lag buatan.

Selisih dengan XGBoost kecil dan GRU jauh lebih mahal (training sekitar 23 kali, inferensi sekitar 8 kali), sehingga XGBoost adalah alternatif praktis. Model GRU inilah yang dipakai di aplikasi demo (Bab 10.4).

**Pencapaian Goals (Bab 3.3):**

| Goal | Status | Catatan |
|---|---|---|
| 1. Mengintegrasikan data FIRMS dengan PM2.5 dan atmosfer | Tercapai | FIRMS MODIS dan Open-Meteo CAMS + ERA5, 97.440 baris grid-waktu |
| 2. Dataset tabular selaras lokasi dan waktu | Tercapai | 55 fitur, split kronologis, tanpa lag PM2.5 |
| 3. Mengembangkan tiga model regresi | Tercapai | Decision Tree, XGBoost, GRU |
| 4. Membandingkan ketiga model (MAE, RMSE, R²) di test | Tercapai | GRU terbaik tipis |
| 5. Apakah fitur kebakaran meningkatkan performa | **Tidak terbukti** | Ablasi: skor hampir sama tanpa fitur kebakaran |
| 6. Dokumentasi, kode, dan demo yang bisa dijalankan ulang | Tercapai | Notebook 01 sampai 06, `src/`, `app/` |

### 8.2 Key Insights

**Insight dari Data:**
- PM2.5 sangat miring ke kanan: rata-rata 8,94, median 6,50, maksimum 328,80 µg/m³. Episode ekstrem jarang tetapi dominan pada error.
- Hanya sekitar 7% periode grid-waktu yang punya hotspot aktif.
- Data 2025 lebih ekstrem dari train (std 12,92 vs 9,63), sehingga skor test turun untuk semua model.

**Insight dari Modeling:**
- Level dasar tiap titik grid (`latitude`, `longitude`) paling menentukan prediksi.
- Fitur kebakaran dari MODIS tidak terbukti menambah skor.
- Semua model menebak terlalu rendah pada PM2.5 tinggi, jadi belum layak sebagai sistem peringatan.
- Menambah data tahun terbaru membantu model pohon, tetapi tidak untuk GRU.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|-------|-----------------|-----------|
| **L** – Learning Problem | Regresi PM2.5 dari data FIRMS + CAMS/ERA5; split kronologis; tanpa lag PM2.5 | Split kronologis wajib untuk data deret waktu, dan distribusi test bisa bergeser |
| **M** – Model Design | Decision Tree, XGBoost, GRU dengan inductive bias berbeda | Model yang lebih kompleks tidak selalu jauh lebih baik, dan fitur lag membuat pohon sebanding dengan GRU |
| **O** – Optimization | Random Search + CV kronologis (pohon), 6 eksperimen dan early stopping (GRU) | Early stopping penting karena GRU overfit setelah epoch 3 |
| **P** – Predict & Evaluate | MAE, RMSE, R² di test; error analysis; satu iterasi train + validation | Metrik rata-rata menyembunyikan kegagalan di kasus ekstrem, jadi analisis per tingkat PM2.5 perlu |

### 8.4 Kontribusi Proyek

**Manfaat praktis:** Pipeline dan model ini dapat menjadi dasar untuk memahami faktor yang memengaruhi PM2.5 saat kebakaran, dan aplikasi demo membantu mengeksplorasi skenario what-if (misalnya aktivitas api naik atau angin tenang).

**Kontribusi terhadap SDGs:** Mendukung SDG 3 Target 3.9 secara tidak langsung, yaitu lewat pemahaman faktor pencemaran udara akibat kebakaran. Kontribusinya terbatas: model belum akurat pada episode asap tebal, cakupan hanya 10 titik di California, dan PM2.5 berasal dari reanalysis, jadi bukan pengganti pemantauan resmi.

**Pembelajaran yang didapat:** merancang split tanpa kebocoran waktu, membandingkan model dengan inductive bias berbeda, membaca hasil secara jujur (termasuk hasil negatif pada fitur kebakaran), serta membangun demo yang bisa dijalankan siapa saja.

---

## 9. FUTURE WORK (Opsional)

**Data:**
- [x] Mengumpulkan lebih banyak data (tambah tahun dan titik grid)
- [x] Menambah variasi data (AOD, hotspot VIIRS, PM2.5 dari sensor lapangan)
- [x] Feature engineering lebih lanjut (jarak hotspot ke titik ukur, arah angin dari sumber api)

**Model:**
- [x] Loss atau bobot sampel yang menekankan episode PM2.5 tinggi, atau target ditransformasi (log)
- [x] Hyperparameter tuning lebih ekstensif (ruang pencarian XGBoost diperlebar karena beberapa parameter mepet batas; GRU dengan beberapa seed)
- [x] Ensemble methods (gabungan GRU dan XGBoost)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [x] Membuat web application (Streamlit): sudah ada di `app/` (Bab 10.4)
- [ ] Containerization dengan Docker
- [x] Deploy ke cloud (Streamlit Community Cloud)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [x] Improving inference speed (aplikasi sudah memakai GRU versi numpy tanpa PyTorch)
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** https://github.com/Achmad-Wildan-M/wildfire-pm25-prediction

```text
wildfire-pm25-prediction/
├── app/
│   ├── streamlit_app.py                  # aplikasi demo (Streamlit)
│   ├── inference.py                      # fitur + prediksi tiga model
│   └── requirements.txt                  # dependensi ringan untuk deploy
├── data/
│   ├── raw/
│   │   ├── california_firms_hotspots_real.csv
│   │   └── california_cams_era5_real.csv
│   └── processed/
│       ├── train.csv, val.csv, test.csv
│       ├── tabular_scaler.joblib, gru_scaler.joblib
│       └── feature_names.json
├── models/
│   ├── baseline_decision_tree.joblib
│   ├── baseline_decision_tree_tuned.joblib
│   ├── advanced_xgboost.joblib
│   ├── advanced_xgboost_tuned.joblib
│   ├── advanced_xgboost_tuned.json
│   ├── gru_deep_learning_design.pt
│   ├── gru_deep_learning_final.pt
│   └── gru_final_weights.npz
├── notebooks/
│   ├── 01_learning_problem_and_data_preparation.ipynb   # [L] EDA + data preparation
│   ├── 03_model_design_baseline_ml.ipynb                # [M]
│   ├── 03_model_design_advanced_ml.ipynb                # [M]
│   ├── 04_tuning_baseline_ml.ipynb                      # [O]
│   ├── 04_tuning_advanced_ml.ipynb                      # [O]
│   ├── 04_deep_learning_design.ipynb                    # [M]
│   ├── 05_deep_learning_optimization.ipynb              # [O]
│   └── 06_final_evaluation.ipynb                        # [P]
├── results/
│   ├── figures/   # EDA, tuning, kurva training GRU, grafik evaluasi test
│   └── metrics/   # *_metrics.json, gru_final_training.json, final_test_evaluation.json, ...
├── src/
│   ├── download_real_data.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── verify_data.py
│   └── export_gru_numpy.py
├── .gitignore
├── requirements.txt
└── README.md
```

Catatan: notebook EDA dan data preparation digabung dalam satu notebook (`01_...`), berbeda dari saran struktur template yang memisahkannya.

### 10.2 Environment & Dependencies

**Python Version:** 3.13

**Main Libraries & Versions** (versi yang dipakai menjalankan notebook 05, 06, dan aplikasi demo):
```
numpy==2.5.4
pandas==3.0.6
scikit-learn==1.9.1
matplotlib==3.11.2
seaborn==0.13.2
xgboost==3.4.1
torch==2.15.0 (CPU)
streamlit==1.68.0
plotly==7.2.0
```
`requirements.txt` memakai batas minimum (`>=`) supaya fleksibel. Notebook `03_model_design_advanced_ml` dan `04_tuning_advanced_ml` pertama kali dijalankan di Google Colab, dan hasilnya di PC lokal sedikit berbeda (lihat catatan di Bab 6.2).

### 10.3 Reproducibility Checklist

- [x] Random seed ditetapkan (`random_state=42`, `torch.manual_seed(42)`, `np.random.seed(42)`)
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir (dari root proyek maupun dari folder `notebooks/`)
- [x] Test set tidak dipakai saat training/tuning (hanya di `06_final_evaluation`; iterasi 7.5 dicatat sebagai evaluasi kedua)
- [x] Versi library tercatat (Bab 10.2)

**Cara menjalankan ulang:**
```bash
pip install -r requirements.txt
python src/verify_data.py                      # cek data olahan
jupyter nbconvert --to notebook --execute --inplace notebooks/05_deep_learning_optimization.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/06_final_evaluation.ipynb
```

### 10.4 Aplikasi Demo (Streamlit)

Aplikasi `app/streamlit_app.py` mendemokan **model terbaik (GRU)** dan membandingkannya dengan XGBoost dan Decision Tree.

**Tata letak:** tema terang tetap (`.streamlit/config.toml`) supaya tampilan dan kontras teks sama di semua komputer. Panel kontrol di kiri, banner ringkasan model terbaik di atas, dan empat tab:
- **Demo prediksi:** kartu konteks (lokasi, waktu, status data, PM2.5 aktual), gauge prediksi GRU, grafik batang tiga model vs aktual, kartu tiap model dengan selisih terhadap aktual, penjelasan otomatis, grafik riwayat 24 jam (api, suhu/kelembapan, angin), peta lokasi, dan tabel data yang bisa diedit.
- **Kenapa GRU?:** empat alasan pemilihan, grafik MAE/RMSE/R² validation vs test, serta catatan biaya dan keterbatasan.
- **Hasil evaluasi:** ringkasan skor test dan sub-tab (prediksi vs aktual, confusion matrix, episode puncak, kesalahan per tingkat PM2.5, fitur dan model).
- **Tentang:** alur proyek, input model, kategori kualitas udara, dan keterbatasan.

**Cara memakai:**
1. Pilih **contoh siap pakai** dari data test 2025 (hari bersih Chico, kualitas sedang Los Angeles, kebakaran Los Angeles Januari 2025, episode asap Santa Barbara Agustus 2025, puncak PM2.5 Los Angeles), atau pilih sendiri titik grid, tanggal, dan jam.
2. Lihat prediksi GRU di gauge dan perbandingannya dengan XGBoost, Decision Tree, dan nilai aktual.
3. Coba **skenario cepat** (api naik, tanpa api, angin tenang, cuaca panas dan kering), atau nyalakan "Ubah nilai riwayat secara manual" dan edit tabel di bawah halaman. Efek perubahan ditampilkan otomatis.
4. Baca grafik riwayat 24 jam (8 langkah × 3 jam) untuk melihat kenapa prediksinya begitu.

**Menjalankan lokal:**
```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

**Deploy ke Streamlit Community Cloud:** buka https://share.streamlit.io, login dengan GitHub, pilih repository ini, branch `main`, dan *Main file path* `app/streamlit_app.py`. Dependensi dibaca dari `app/requirements.txt`. Setelah jadi, tempel URL-nya di bagian **INFORMASI PROYEK**.

**Mengapa GRU:** model terbaik di validation dan test pada ketiga metrik, dan sudah unggul di validation sebelum test dibuka (Bab 8.1). Di aplikasi, GRU dijalankan dengan numpy dari bobot yang sama (`models/gru_final_weights.npz`, selisih dengan PyTorch di bawah 1e-5), sehingga tidak perlu memasang PyTorch.

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint | Realisasi pada proyek |
|--------|-----------------|-----------|--------------------------|----------------------|
| **1 (Minggu 10)** | **L** – Learning Problem | Ide sendiri selaras satu SDG, dataset, studi literatur, problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat; **Checkpoint 1** | SDG 3 Target 3.9; data FIRMS + CAMS/ERA5; Bab 1–3 dan Lampiran B terisi |
| **2 (Minggu 11)** | **L** – Data | Data understanding, EDA, cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub | `01_learning_problem_and_data_preparation.ipynb`; split kronologis 2022–2023 / 2024 / 2025 |
| **3 (Minggu 12)** | **M** – Model Design | Latih baseline dan advanced; hypothesis space dan inductive bias (Bab 6.1–6.2) | Hasil baseline dan advanced di validation; **Checkpoint 2** | `03_model_design_baseline_ml`, `03_model_design_advanced_ml` |
| **4 (Minggu 13)** | **M → O** | Tuning Model 2; desain Model 3 dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end | `04_tuning_baseline_ml`, `04_tuning_advanced_ml`, `04_deep_learning_design` |
| **5 (Minggu 14)** | **O** – Optimization | Optimasi Model 3: eksperimen, plot loss/metrik, diagnosis (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen; **Checkpoint 3** | `05_deep_learning_optimization` (6 eksperimen, model final) |
| **6 (Minggu 15)** | **P** – Predict & Evaluate | Evaluasi test, perbandingan 3 model, error analysis, iterasi, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi | `06_final_evaluation`, laporan ini, aplikasi demo `app/`; video dan presentasi dikerjakan terpisah |

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot | Pemenuhan pada laporan ini |
|----------|-------|-------|----------------------------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% | Bab 2.2, Lampiran A dan B |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% | Bab 2 dan 3 (8 referensi) |
| Data understanding & data preparation (tanpa data leakage) | L | 10% | Bab 4 dan 5 |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% | Bab 6.1 dan 6.2 |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% | Bab 6.3 |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% | Bab 6.1.4, 6.2.4–6.2.5, 6.3.4 |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% | Bab 7 |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% | Bab 10 |
| Video pembahasan & kualitas penulisan laporan | – | 5% | Link video di bagian informasi proyek |
| **Total** | | **100%** | |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **berasal dari mahasiswa**, bukan dari daftar contoh. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target yang relevan. **Proyek ini: SDG 3, Target 3.9.**
- Masalah nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (di sini regresi PM2.5).
- Dataset tersedia dan cukup untuk tiga model termasuk deep learning (97.370 baris, 55 fitur).

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) | Dipilih |
|-----|------------------|--------------------------------|---------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) | |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) | |
| **3** | **Kehidupan Sehat dan Sejahtera** | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes. **Proyek ini: prediksi PM2.5 saat kebakaran hutan (Target 3.9)** | ✅ |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) | |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks | |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) | |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) | |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran | |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance | |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik | |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas | |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan | |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan | |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang | |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra | |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud | |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah | |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|----------|-----------------|
| Nama / NIM | Achmad Wildan Miftakhudin (244311032), Alfiansyah Wahyu Pratama (244311034), Irham Najib Azimul Qowi (244311045) |
| Judul ide | Prediksi Konsentrasi PM2.5 pada Wilayah Terdampak Kebakaran Hutan Menggunakan Machine Learning |
| SDG & target yang dipilih | SDG 3 – Kehidupan Sehat dan Sejahtera; Target 3.9 (mengurangi kematian dan penyakit akibat pencemaran udara) |
| Masalah nyata yang diangkat | Asap kebakaran hutan menaikkan PM2.5 dan membahayakan kesehatan masyarakat di wilayah terdampak |
| Tugas ML (Target & jenis tugas) | Regresi: konsentrasi PM2.5 (µg/m³) per 3 jam di 10 titik grid California |
| Objective & metrik utama | Meminimalkan MSE; metrik MAE (utama), RMSE, dan R² |
| Dataset (sumber, URL, ukuran, jenis data) | NASA FIRMS MODIS (https://firms.modaps.eosdis.nasa.gov/download/, 34.314 baris) dan Open-Meteo CAMS + ERA5 (https://open-meteo.com, 97.440 baris); tabular deret waktu, 2022-09 s.d. 2025-12 |
| Rencana tiga model (baseline / advanced / deep learning) | Decision Tree Regressor / XGBoost Regressor / GRU (PyTorch) |
| Risiko & pertimbangan etika (bias, privasi) | Tidak ada data pribadi. Cakupan terbatas (10 titik di California), PM2.5 dari reanalysis, dan model menebak terlalu rendah di episode ekstrem, jadi tidak untuk keputusan kesehatan |
| Referensi awal (minimal 2) | Chen & Guestrin (2016) XGBoost; Cho et al. (2014) GRU; Inness et al. (2019) CAMS reanalysis; Giglio et al. (2016) MODIS fire (daftar lengkap di Bab 2.1) |

**Kriteria persetujuan dosen:**
- [x] Ide berasal dari mahasiswa dan tidak duplikat
- [x] Selaras jelas dengan satu SDG dan targetnya
- [x] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [x] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [x] Layak untuk tiga model termasuk deep learning dalam 6 minggu
