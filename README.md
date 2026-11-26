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
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.,
**Tahun Akademik:** Semester 5 (Ganjil 2026/2027)  
**Link GitHub Repository:** https://github.com/Achmad-Wildan-M/wildfire-pm25-prediction
**Link Video Pembahasan:** [Masukkan URL video jika sudah tersedia]  
**SDG yang Dipilih:** SDG 3 – Kehidupan Sehat dan Sejahtera (Good Health and Well-Being)  
**Target SDG yang Relevan:** Target 3.9 – Mengurangi secara signifikan jumlah kematian dan penyakit akibat bahan kimia berbahaya serta pencemaran udara, air, dan tanah.

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini mengikuti empat tahap ML Lifecycle, yaitu Learning Problem (L), Model Design (M), Optimization (O), dan Predict & Evaluate (P).

| Tahap | Fokus pada proyek |
|---|---|
| **Learning Problem [L]** | Merumuskan prediksi konsentrasi PM2.5 sebagai permasalahan regresi serta mengumpulkan dan menyiapkan data kebakaran hutan dan meteorologi. |
| **Model Design [M]** | Merancang model baseline (**Decision Tree Regressor**), model Machine Learning lanjutan (**XGBoost Regressor**), dan rencana model Deep Learning (**Gated Recurrent Unit / GRU**). |
| **Optimization [O]** | Melatih model, menentukan loss function, melakukan tuning hyperparameter, dan mengendalikan overfitting. |
| **Predict & Evaluate [P]** | Mengevaluasi prediksi menggunakan MAE, RMSE, dan R² serta membandingkan performa antarmodel. |

Alur proyek:

`Learning Problem [L] → Model Design [M] → Optimization [O] → Predict & Evaluate [P]`

Hasil evaluasi akan digunakan untuk menentukan perbaikan pada tahap sebelumnya, misalnya memperbaiki fitur, preprocessing, arsitektur, atau hyperparameter.

---

## 1. LEARNING OUTCOMES

Melalui proyek ini, mahasiswa diharapkan mampu:

1. **[L]** Mengidentifikasi permasalahan pencemaran udara akibat kebakaran hutan dan menghubungkannya dengan SDG 3 Target 3.9.
2. **[L]** Merumuskan prediksi konsentrasi PM2.5 sebagai permasalahan regresi.
3. **[L]** Mengumpulkan, mengeksplorasi, dan mengintegrasikan data aktivitas kebakaran hutan serta data atmosfer.
4. **[L]** Melakukan preprocessing dan feature engineering pada data yang memiliki dimensi waktu dan lokasi.
5. **[M]** Merancang tiga model, yaitu Decision Tree Regressor, XGBoost Regressor, dan GRU.
6. **[O]** Melatih serta mengoptimasi model menggunakan konfigurasi dan hyperparameter yang sesuai.
7. **[P]** Mengevaluasi dan membandingkan performa model menggunakan MAE, RMSE, dan R².
8. Mendokumentasikan proses eksperimen dan mengunggah kode proyek ke GitHub.

---

## 2. PROJECT OVERVIEW [L]

### 2.1 Latar Belakang

Kebakaran hutan merupakan salah satu faktor lingkungan yang dapat menyebabkan penurunan kualitas udara. Proses pembakaran vegetasi menghasilkan asap dan berbagai polutan, termasuk partikulat halus atau Particulate Matter 2.5 (PM2.5). Partikel PM2.5 memiliki ukuran sangat kecil sehingga dapat masuk ke saluran pernapasan dan menimbulkan dampak buruk bagi kesehatan manusia.

Konsentrasi PM2.5 di wilayah terdampak kebakaran dapat berubah berdasarkan aktivitas kebakaran dan kondisi atmosfer. Aktivitas kebakaran dapat direpresentasikan melalui informasi titik panas (hotspot) dan Fire Radiative Power (FRP). Sementara itu, kondisi meteorologi seperti suhu, kelembapan, dan angin dapat memengaruhi penyebaran serta konsentrasi polutan di atmosfer.

Perkembangan teknologi penginderaan jauh dan layanan data atmosfer memungkinkan pengumpulan informasi kebakaran serta kualitas udara dalam cakupan wilayah dan periode yang luas. Data tersebut dapat dimanfaatkan sebagai masukan untuk membangun model Machine Learning yang mempelajari hubungan antara aktivitas kebakaran, kondisi meteorologi, dan konsentrasi PM2.5.

Berdasarkan permasalahan tersebut, proyek ini bertujuan mengembangkan model Machine Learning untuk memprediksi konsentrasi PM2.5 pada wilayah terdampak kebakaran hutan. Data aktivitas kebakaran direncanakan diperoleh dari NASA Fire Information for Resource Management System (FIRMS), sedangkan data PM2.5 dan variabel atmosfer diperoleh dari Copernicus Atmosphere Monitoring Service (CAMS) Global Reanalysis EAC4.

Proyek ini juga akan membandingkan tiga pendekatan, yaitu Decision Tree Regressor sebagai model baseline, XGBoost Regressor sebagai model Machine Learning lanjutan, dan Gated Recurrent Unit (GRU) sebagai model Deep Learning yang memanfaatkan urutan waktu. Perbandingan dilakukan untuk mengetahui kemampuan masing-masing model dalam memprediksi konsentrasi PM2.5.

### 2.2 Keterkaitan dengan SDGs (WAJIB)

| Komponen | Jawaban |
|---|---|
| **SDG yang dipilih** | SDG 3 – Kehidupan Sehat dan Sejahtera (Good Health and Well-Being). |
| **Target SDG** | Target 3.9, yaitu mengurangi kematian dan penyakit akibat bahan kimia berbahaya serta pencemaran udara, air, dan tanah. |
| **Masalah nyata** | Kebakaran hutan dapat menghasilkan asap dan partikulat PM2.5 yang menurunkan kualitas udara serta berpotensi membahayakan kesehatan masyarakat di wilayah terdampak. |
| **Peran ML** | Machine Learning digunakan untuk mempelajari pola hubungan antara aktivitas kebakaran, kondisi meteorologi, dan konsentrasi PM2.5 sehingga dapat menghasilkan estimasi konsentrasi PM2.5 berdasarkan fitur yang tersedia. |
| **Indikator kontribusi** | Performa prediksi konsentrasi PM2.5 yang diukur menggunakan MAE, RMSE, dan R². Hasilnya diharapkan dapat mendukung pemahaman dan pemantauan kualitas udara, bukan menggantikan sistem pemantauan resmi. |
| **Pertimbangan etika** | Data yang digunakan berasal dari sumber terbuka dan tidak memuat identitas pribadi. Keterbatasan cakupan spasial, temporal, dan estimasi reanalysis perlu diperhatikan. Hasil prediksi tidak boleh dianggap sebagai pengukuran resmi atau dasar diagnosis medis. |

**Sumber ide:** Isu pencemaran udara akibat kebakaran hutan dan potensi dampaknya terhadap kesehatan masyarakat, serta peluang pemanfaatan data satelit dan Machine Learning untuk pemantauan lingkungan.

### 2.3 Ringkasan Alur Lifecycle Proyek

Proyek dimulai dengan merumuskan target prediksi berupa konsentrasi PM2.5 dan mengumpulkan data hotspot dari NASA FIRMS serta data atmosfer dari CAMS. Selanjutnya, data akan dibersihkan, diselaraskan berdasarkan lokasi dan waktu, serta dieksplorasi untuk memahami karakteristiknya. Tiga model kemudian dirancang dan dilatih menggunakan data yang telah dipersiapkan. Performa model dievaluasi menggunakan MAE, RMSE, dan R². Hasil evaluasi akan menjadi dasar perbaikan pada tahap pengumpulan data, rekayasa fitur, desain model, maupun optimasi.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING [L]

### 3.1 Problem Statements

1. Aktivitas kebakaran hutan dapat menghasilkan partikulat PM2.5 yang berdampak terhadap kualitas udara dan kesehatan manusia.
2. Konsentrasi PM2.5 dipengaruhi oleh berbagai faktor, termasuk aktivitas kebakaran dan kondisi meteorologi, sehingga hubungan antarvariabel perlu dianalisis.
3. Data aktivitas kebakaran dan data atmosfer berasal dari sumber yang berbeda sehingga perlu diselaraskan berdasarkan lokasi dan waktu sebelum digunakan untuk pemodelan.
4. Diperlukan perbandingan beberapa pendekatan Machine Learning untuk mengetahui model yang paling baik dalam memprediksi konsentrasi PM2.5 pada data yang digunakan.

### 3.2 Formulasi Learning Problem (WAJIB)

| Komponen | Jawaban |
|---|---|
| **Target** | Konsentrasi PM2.5 dalam satuan µg/m³. Jenis tugas adalah regresi karena model memprediksi nilai numerik kontinu. |
| **Objective** | Meminimalkan kesalahan prediksi antara nilai PM2.5 aktual menurut dataset target dan nilai hasil prediksi model. Loss utama yang direncanakan adalah Mean Squared Error (MSE), sedangkan evaluasi menggunakan MAE, RMSE, dan R². |
| **Data** | Data hotspot dan atribut kebakaran dari NASA FIRMS serta PM2.5 dan variabel atmosfer dari CAMS EAC4. Data berbentuk tabular dengan atribut spasial dan temporal. Periode dan wilayah akhir ditetapkan setelah pemeriksaan ketersediaan serta kelengkapan data. |

**Asumsi data:** Data dari lokasi dan waktu yang berdekatan dapat memiliki keterkaitan. Oleh sebab itu, data tidak langsung diasumsikan i.i.d. Pembagian training, validation, dan test direncanakan berdasarkan urutan waktu untuk mengurangi kebocoran informasi temporal.

### 3.3 Goals

1. Mengumpulkan dan mengintegrasikan data aktivitas kebakaran hutan dari NASA FIRMS dengan data PM2.5 dan atmosfer dari CAMS.
2. Menyiapkan dataset tabular yang memiliki kesesuaian lokasi dan waktu serta target PM2.5 yang jelas.
3. Mengembangkan tiga model regresi, yaitu Decision Tree Regressor, XGBoost Regressor, dan GRU.
4. Membandingkan performa ketiga model menggunakan MAE, RMSE, dan R² pada data pengujian.
5. Mengeksplorasi apakah penambahan fitur aktivitas kebakaran, seperti jumlah hotspot dan FRP, dapat meningkatkan performa prediksi dibandingkan penggunaan fitur meteorologi saja.
6. Menghasilkan dokumentasi dan kode eksperimen yang dapat dijalankan kembali.

### 3.4 Solution Approach [M]

#### Model 1 – Baseline Model

**Nama Model:** Decision Tree Regressor.

**Teori Singkat:** Decision Tree Regressor membagi ruang fitur secara berulang berdasarkan nilai ambang (threshold) pada fitur tertentu hingga terbentuk sejumlah daerah (leaf). Prediksi pada setiap leaf adalah rata-rata nilai target pada daerah tersebut, dan pemisahan dipilih untuk mengurangi kesalahan kuadrat.

**Alasan Pemilihan:** Decision Tree dipilih sebagai baseline karena sederhana, tidak memerlukan scaling fitur, mampu menangkap hubungan nonlinier dasar, dan mudah diinterpretasikan melalui aturan percabangan. Kedalaman pohon akan dibatasi agar baseline tidak overfit. Model ini juga menjadi pembanding langsung bagi model ensemble berbasis pohon.

#### Model 2 – Advanced / ML Model

**Nama Model:** XGBoost Regressor (Extreme Gradient Boosting).

**Teori Singkat:** XGBoost merupakan metode ensemble berbasis gradient boosting. Pohon keputusan dibangun secara berurutan, dan setiap pohon baru dilatih untuk memperbaiki kesalahan (residual) dari gabungan pohon sebelumnya. Prediksi akhir diperoleh dari penjumlahan kontribusi seluruh pohon, dengan learning rate dan regularisasi untuk mengendalikan kompleksitas.

**Alasan Pemilihan:** Model ini dapat mempelajari hubungan nonlinier dan interaksi antarfitur, serta sesuai untuk data tabular yang memiliki beragam variabel lingkungan dan fitur riwayat (lag).

**Keunggulan:**
- Dapat menangkap pola nonlinier dan interaksi antarfitur.
- Memiliki regularisasi bawaan serta parameter pengendali kompleksitas, seperti learning rate, kedalaman pohon, dan subsampling.
- Menyediakan informasi feature importance sebagai salah satu alat interpretasi.

**Kelemahan:**
- Memiliki banyak hyperparameter sehingga proses tuning membutuhkan waktu.
- Dapat mengalami overfitting jika jumlah dan kedalaman pohon tidak dikendalikan.
- Tidak memodelkan urutan waktu secara eksplisit; informasi historis diberikan melalui fitur lag.

#### Model 3 – Deep Learning Model (WAJIB)

**Nama Model:** Gated Recurrent Unit (GRU).

**Jenis Deep Learning:** Recurrent Neural Network (RNN) varian GRU untuk data deret waktu multivariat.

**Teori Singkat:** GRU merupakan varian RNN yang menggunakan mekanisme gerbang (update gate dan reset gate) untuk mengatur informasi yang dipertahankan atau dilupakan pada hidden state di setiap langkah waktu. Dengan mekanisme tersebut, GRU dapat mempelajari ketergantungan temporal pada rangkaian masukan dengan jumlah parameter yang lebih sedikit dibandingkan LSTM.

**Rencana Arsitektur Awal:**
- Input layer: rangkaian (sequence) berbentuk (window, jumlah fitur); rencana awal menggunakan window 8 langkah waktu (24 jam) dengan interval tiga jam.
- GRU layer: 64 unit.
- Dense layer: 32 neuron, aktivasi ReLU.
- Output layer: 1 neuron untuk menghasilkan prediksi PM2.5 pada langkah waktu terakhir.
- Regularisasi: dropout atau L2 akan dipertimbangkan untuk mengendalikan overfitting.

**Alasan Pemilihan:** Aktivitas kebakaran dan kondisi angin pada beberapa jam sebelumnya dapat memengaruhi konsentrasi PM2.5 saat ini. GRU dirancang untuk mempelajari pola temporal tersebut dan memenuhi kebutuhan penggunaan model Deep Learning.

---

## 4. DATA UNDERSTANDING [L]

### 4.1 Informasi Dataset

Proyek ini direncanakan menggunakan dua sumber dataset utama.

#### Dataset 1 – NASA FIRMS

**Sumber:** NASA Fire Information for Resource Management System (FIRMS)  
**URL:** https://firms.modaps.eosdis.nasa.gov/download/  
**Jenis data:** Data tabular/geospasial dengan informasi waktu dan lokasi deteksi kebakaran.  
**Format yang tersedia:** CSV dan format geospasial lain sesuai produk yang dipilih.

Informasi yang akan digunakan meliputi:
- Latitude dan longitude: koordinat lokasi deteksi.
- Tanggal dan waktu deteksi.
- Brightness temperature: suhu kecerahan pada deteksi kebakaran.
- Fire Radiative Power (FRP): indikator energi radiasi kebakaran.
- Confidence: tingkat keyakinan deteksi, jika tersedia pada produk yang digunakan.

#### Dataset 2 – Copernicus CAMS Global Reanalysis EAC4

**Sumber:** Copernicus Atmosphere Monitoring Service (CAMS)  
**URL:** https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4  
**Jenis data:** Data atmosfer dan meteorologi berbasis grid spasial serta deret waktu.  
**Format:** Format data ilmiah seperti NetCDF atau format lain yang disediakan layanan.

Variabel yang direncanakan:
- PM2.5: target prediksi.
- Suhu: variabel kondisi atmosfer.
- Komponen angin U dan V: merepresentasikan arah/komponen pergerakan angin.
- Kelembapan relatif atau variabel kelembapan yang tersedia dan sesuai.

**Catatan ketersediaan:** CAMS EAC4 merupakan data reanalysis dengan cakupan historis global. Berdasarkan katalog ADS, cakupan temporal EAC4 adalah 2003 hingga 2025 dengan resolusi waktu tiga jam, sehingga rencana periode 2018–2023 berada dalam cakupan tersebut. Ketersediaan setiap variabel, resolusi, satuan, dan periode harus diverifikasi pada katalog serta dokumentasi dataset sebelum pengunduhan.

#### Cakupan Data Aktual

- **Wilayah studi:** California (10 titik grid representatif).
- **Periode:** 1 September 2022 – 31 Desember 2025 (`2022-09-01 21:00:00` hingga `2025-12-31 21:00:00`).
- **Resolusi waktu:** Interval 3 jam.
- **Sumber data aktual:** NASA FIRMS MODIS (USA, difilter ke California) dan Open-Meteo CAMS Air Quality + ERA5 Historical Weather.
- **Jumlah data mentah:** NASA FIRMS `34.314` baris (`15` kolom); Open-Meteo CAMS + ERA5 `97.440` baris (`8` kolom).
- **Jumlah data terintegrasi & siap latih (tabular):** `97.370` baris (setelah membuang `70` baris warmup awal untuk fitur lag) dengan `55` fitur input (`tabular_feature_names`).

### 4.2 Deskripsi Fitur

Tabel berikut merupakan rancangan fitur yang akan dibentuk setelah proses integrasi. Nama kolom final dapat disesuaikan dengan hasil preprocessing.

| Nama Fitur | Tipe Data | Deskripsi | Sumber |
|---|---|---|---|
| timestamp | Datetime | Waktu pengamatan atau agregasi | FIRMS/CAMS |
| hour | Integer | Jam (UTC) dari timestamp, mewakili pola harian | Turunan timestamp |
| month | Integer | Bulan dari timestamp, mewakili pola musiman | Turunan timestamp |
| latitude | Float | Koordinat lintang grid pengamatan | FIRMS/CAMS |
| longitude | Float | Koordinat bujur grid pengamatan | FIRMS/CAMS |
| hotspot_count | Integer | Jumlah deteksi hotspot pada grid dan periode tertentu | FIRMS |
| avg_frp | Float | Rata-rata Fire Radiative Power pada grid dan periode tertentu | FIRMS |
| temperature | Float | Suhu atmosfer | CAMS |
| relative_humidity | Float | Kelembapan relatif, jika tersedia atau dapat dihitung secara valid | CAMS |
| wind_u | Float | Komponen angin arah timur-barat | CAMS |
| wind_v | Float | Komponen angin arah utara-selatan | CAMS |
| pm25 | Float | Konsentrasi PM2.5 sebagai target prediksi | CAMS |

**Catatan:** Daftar fitur final bergantung pada produk, variabel, dan satuan yang benar-benar berhasil diunduh. Konversi satuan PM2.5 harus mengikuti metadata variabel CAMS. Jika nilai tersedia dalam kg/m³, konversi ke µg/m³ dilakukan dengan mengalikan nilai dengan 10⁹. Fitur riwayat (lag) dan jendela waktu untuk GRU dibentuk dari fitur di atas pada tahap Feature Engineering (Bab 5).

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

### 5.1 Data Cleaning

Rencana proses data cleaning:

1. Memeriksa tipe data setiap kolom dan mengubah kolom waktu ke format datetime.
2. Memeriksa nilai kosong pada variabel penting.
3. Memeriksa dan menangani data duplikat.
4. Memeriksa nilai tidak wajar pada PM2.5, FRP, suhu, dan variabel meteorologi.
5. Memastikan satuan variabel sesuai dengan dokumentasi sumber data.
6. Memfilter data berdasarkan wilayah dan periode penelitian.
7. Memeriksa kelengkapan urutan waktu (interval tiga jam) pada setiap grid, karena fitur lag dan GRU memerlukan urutan waktu yang tidak terputus.

Strategi penanganan missing values dan outliers akan ditentukan setelah karakteristik data diketahui. Nilai tidak akan dihapus atau diimputasi tanpa mempertimbangkan alasan dan dampaknya terhadap data.

### 5.2 Feature Engineering

Fitur yang direncanakan untuk dibentuk:

- `hotspot_count`: jumlah deteksi hotspot dalam satu grid dan periode waktu.
- `avg_frp`: rata-rata FRP pada grid dan periode waktu.
- `timestamp`: waktu pengamatan yang diselaraskan; dari kolom ini diturunkan `hour` dan `month`.
- `latitude` dan `longitude`: identitas lokasi/grid.
- Variabel meteorologi yang tersedia dan relevan, seperti suhu, kelembapan, serta komponen angin.
- Fitur riwayat (lag): nilai `hotspot_count`, `avg_frp`, dan variabel meteorologi pada langkah waktu sebelumnya (rencana awal hingga t-7, setara 21 jam). Fitur ini digunakan oleh Decision Tree dan XGBoost agar memperoleh informasi historis yang setara dengan jendela waktu GRU.
- Jendela waktu (sequence window) untuk GRU: rangkaian 8 langkah waktu dari fitur yang sama pada setiap grid, dengan target PM2.5 pada langkah waktu terakhir.

Fitur hotspot akan diagregasikan ke grid spasial dan interval waktu CAMS. Penggabungan dilakukan berdasarkan lokasi dan waktu yang sesuai. Definisi grid, toleransi waktu, serta metode agregasi akan didokumentasikan setelah ditetapkan.

PM2.5 pada waktu sebelumnya tidak digunakan sebagai fitur masukan agar model mempelajari hubungan antara aktivitas kebakaran, kondisi meteorologi, dan PM2.5, bukan sekadar autokorelasi target. Jumlah lag dan panjang jendela waktu dapat disesuaikan melalui eksperimen dan akan didokumentasikan.

### 5.3 Data Transformation

Transformasi yang direncanakan:

- Mengonversi waktu ke format datetime dan menyelaraskan zona waktu sesuai metadata sumber.
- Mengonversi satuan PM2.5 ke µg/m³ jika diperlukan.
- Menggabungkan data berdasarkan grid spasial dan waktu.
- Melakukan scaling fitur numerik untuk model yang membutuhkannya, khususnya GRU.
- Membentuk rangkaian data (sliding window) per grid sebagai input GRU dengan bentuk `(jumlah_sampel, window, jumlah_fitur)`.
- Menangani nilai kategorikal jika terdapat fitur kategorikal yang digunakan.

Scaler akan di-fit hanya menggunakan data training, kemudian diterapkan pada validation dan test set untuk mencegah data leakage. Model berbasis pohon seperti Decision Tree dan XGBoost umumnya tidak membutuhkan scaling fitur.

### 5.4 Data Splitting (Implementasi Aktual)

Karena data memiliki dimensi waktu, pembagian dilakukan secara **kronologis** (bukan *random split*) pada `notebooks/01_learning_problem_and_data_preparation.ipynb` setelah membuang `70` baris warmup awal:

- **Training set (2022-09-01 s.d. 2023-12-31):** `38.890` sampel (`39,94%`) — disimpan di `data/processed/train.csv`.
- **Validation set (2024):** `29.280` sampel (`30,07%`) — disimpan di `data/processed/val.csv`.
- **Test set (2025):** `29.200` sampel (`29,99%`) — disimpan di `data/processed/test.csv` (tetap terkunci dan tidak disentuh pada tahap Model Design).
- **Scaling:** `StandardScaler` (`tabular_scaler.joblib`) di-**fit hanya pada Training set (2022-09 s.d. 2023-12)** untuk kebutuhan model Deep Learning (GRU) pada tahap berikutnya, sedangkan model berbasis pohon (`DecisionTreeRegressor` dan `XGBRegressor`) dilatih langsung pada `train.csv` dan `val.csv` tanpa scaling.
- **Total fitur input tabular:** `55` fitur (`tabular_feature_names` di `data/processed/feature_names.json`), termasuk fitur lag `t-1` s.d. `t-7` dan rolling 24 jam tanpa fitur lag `pm25` (mencegah *target leakage*).

### 5.5 Data Balancing

Data balancing seperti SMOTE tidak direncanakan karena proyek merupakan tugas regresi dengan target numerik kontinu. Jika distribusi target sangat tidak merata, strategi penanganan akan dipertimbangkan berdasarkan hasil analisis data dan kebutuhan eksperimen.

### 5.6 Ringkasan Data Preparation

| Proses | Apa yang dilakukan | Mengapa penting | Bagaimana dilakukan |
|---|---|---|---|
| Data cleaning | Memeriksa missing values, duplikasi, nilai tidak wajar, dan tipe data | Menjaga kualitas data sebelum pemodelan | Audit `0` missing values & `0` duplikat pada `34.314` baris FIRMS dan `97.440` baris CAMS/ERA5; standardisasi datetime UTC |
| Data integration | Menyelaraskan FIRMS dan CAMS/ERA5 berdasarkan lokasi serta waktu | Membentuk satu dataset dengan fitur dan target yang sesuai | Agregasi hotspot ke 10 titik grid California pada resolusi interval 3 jam (`97.440` baris terintegrasi) |
| Feature engineering | Membentuk `hotspot_count`, `avg_frp`, fitur waktu siklik, dan fitur riwayat (`lag` t-1..t-7) | Merepresentasikan aktivitas kebakaran dan konteks temporal dalam bentuk fitur tabular | Menghasilkan `55` fitur input (membuang `70` baris warmup awal $\rightarrow$ `97.370` baris, tanpa fitur lag `pm25`) |
| Transformation | Konversi format waktu, `StandardScaler` fit pada Train untuk GRU masa depan | Menyesuaikan data dengan kebutuhan model tanpa *data leakage* | `tabular_scaler.joblib` di-fit pada `train.csv`; model pohon memakai `train.csv`/`val.csv` langsung |
| Data splitting | Membagi data secara kronologis | Menguji kemampuan model pada periode yang lebih baru dan mencegah *temporal leakage* | Train: 2022-09..2023-12 (`38.890`), Val: 2024 (`29.280`), Test: 2025 (`29.200`, terkunci) |

---

## 6. MODELING [M + O]

Sesuai template EAS, Bab 6 memuat dua fase untuk setiap model: **Model Design [M]** (sub-bab `.1`–`.3`) dan **Optimization [O]** (sub-bab `.4`–`.6`).

Pada tahap **Model Design [M]** (Minggu 12), fokus eksperimen adalah merancang, memahami *hypothesis space* serta *inductive bias*, dan membandingkan **Baseline Model (Decision Tree Regressor)** dengan **Advanced ML Model (XGBoost Regressor)** pada pipeline data real yang identik (`data/processed/train.csv` dan `data/processed/val.csv`, `55` fitur input, `0` kebocoran target `pm25`). Seluruh evaluasi dilakukan **hanya pada Validation Set (2024, 29.280 sampel)**, sedangkan Test Set (2025, 29.200 sampel) tetap terkunci untuk tahap evaluasi akhir.

> **Status tahap Optimization [O]:** Tuning **Model 1 (Baseline)** sudah selesai dan diisi pada sub-bab 6.1.4 (`notebooks/04_tuning_baseline_ml.ipynb`). Tuning **Model 2 (XGBoost)** masih menunggu hasil yang valid (sub-bab 6.2.4). Desain & training awal **Model 3 (GRU)** sudah diisi pada sub-bab 6.3.

### 6.1 Model 1 — Baseline Model (Decision Tree Regressor) (`notebooks/03_model_design_baseline_ml.ipynb`)

#### 6.1.1 Konsep Model Design, Hypothesis Space, dan Inductive Bias

Tahap *Model Design* mendefinisikan ruang fungsi (*hypothesis space*, $\mathcal{H}$) yang dapat dipelajari model sebelum proses optimasi/tuning berat dilakukan. *Inductive bias* adalah asumsi bawaan algoritma dalam memilih fungsi terbaik dari $\mathcal{H}$. Pada *Decision Tree Regressor*, $\mathcal{H}$ terdiri atas partisi ruang fitur berbentuk kotak-kotak ortogonal (*axis-aligned step functions*), dengan *inductive bias* berupa pemisahan rekursif berbasis ambang batas (*threshold*) yang memaksimalkan penurunan varians (*squared error*) pada tiap simpul.

#### 6.1.2 Formulasi Matematis & Alasan Pemilihan Baseline

Decision Tree Regressor membagi ruang 55 fitur menjadi $M$ daerah (daun) $R_1, R_2, \dots, R_M$ yang saling lepas dan memprediksi rata-rata nilai target pada setiap daun:

$$\hat{y}(\mathbf{x}) = \sum_{m=1}^{M} c_m \cdot \mathbb{I}(\mathbf{x} \in R_m), \quad c_m = \frac{1}{|R_m|} \sum_{i \in R_m} y_i$$

Model ini dipilih sebagai **baseline** karena tidak memerlukan scaling fitur, mampu menangkap hubungan nonlinier dasar, cepat dilatih, mudah diinterpretasikan melalui aturan percabangan, serta menjadi pembanding langsung yang setara bagi model ensemble berbasis pohon (`XGBoost`).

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

**Best parameters:** `max_depth=10`, `min_samples_split=5`, `min_samples_leaf=10`, `max_features=0.5`, `ccp_alpha=1e-6` (pohon depth `10`, `369` daun). Random Search memerlukan `20.16` detik untuk 160 fit CV, sedangkan refit pada seluruh training set memerlukan `0.58` detik.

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

### 6.2 Model 2 — Advanced ML Model (XGBoost Regressor) (`notebooks/03_model_design_advanced_ml.ipynb`)

#### 6.2.1 Konsep Gradient Boosting & Pemilihan XGBoost Regressor

XGBoost (*Extreme Gradient Boosting*) adalah algoritma *ensemble learning* berbasis *gradient boosting* yang membangun banyak pohon keputusan secara **berurutan (sekuensial)**. Setiap pohon baru $f_k(\mathbf{x})$ dilatih untuk memprediksi dan memperbaiki kesalahan (*residual*) dari gabungan pohon-pohon sebelumnya, disertai regularisasi L1/L2 dan *learning rate* ($\eta$):

$$\hat{y}^{(t)}(\mathbf{x}) = \hat{y}^{(t-1)}(\mathbf{x}) + \eta \cdot f_t(\mathbf{x})$$

Model ini dipilih sebagai model ML lanjutan karena sangat efektif untuk data tabular lingkungan berdimensi tinggi (55 fitur api, cuaca, dan lag temporal) dan memiliki mekanisme pengendalian *overfitting* bawaan.

#### 6.2.2 Mekanisme Kerja & Kemampuan Menangkap Non-linearitas

Berbeda dari satu pohon tunggal pada Decision Tree yang langsung membuat prediksi akhir dari satu partisi, XGBoost menggabungkan ratusan pohon dangkal yang saling melengkapi. Teknik *subsampling* baris (`subsample`) dan fitur (`colsample_bytree`) membantu model mempelajari interaksi kompleks antarfitur kebakaran (`hotspot_count`, `avg_frp`, lag `t-1`..`t-7`) dan meteorologi (`wind_speed`, `temperature_2m`, `relative_humidity_2m`) tanpa mudah *overfit*.

#### 6.2.3 Implementasi & Konfigurasi Awal [M]

Model dilatih menggunakan `xgboost.XGBRegressor` pada dataset yang sama (`train.csv`, `38.890` baris, `55` fitur) dan dievaluasi pada `val.csv` (`29.280` baris, tahun 2024) dengan konfigurasi awal:
- `n_estimators=200` (jumlah pohon sekuensial)
- `max_depth=6` (kedalaman maksimum tiap pohon)
- `learning_rate=0.05` (laju pembelajaran / *shrinkage* kontribusi tiap pohon)
- `subsample=0.8` (fraksi sampel acak per pohon)
- `colsample_bytree=0.8` (fraksi fitur acak per pohon)
- `random_state=42`, `n_jobs=-1`

Hasil evaluasi aktual tersimpan di `results/metrics/advanced_metrics.json` (model disimpan di `models/advanced_xgboost.joblib`):
- **MAE (Validation):** `3.804766` µg/m³
- **RMSE (Validation):** `6.763528` µg/m³
- **R² (Validation):** `0.278292`
- **Waktu Training:** `2.431622` detik

#### 6.2.4 Optimization: Hyperparameter Tuning [O]

_(Akan diisi: metode Grid Search / Random Search, search space, skema validasi (k-fold CV / validation set), best parameters, serta skor validasi sebelum vs sesudah tuning pada notebook `04_tuning_advanced_ml`.)_

#### 6.2.5 Kontrol Overfitting [O]

_(Akan diisi: regularisasi/pembatasan kompleksitas. Mekanisme awal yang sudah dipakai: `max_depth=6`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`; detail tuning akan dilengkapi.)_

#### 6.2.6 Hasil Model [O → P]

_(Hasil validasi awal sudah dicantumkan pada 6.2.3; evaluasi akhir pada test set akan diisi di Bab 7.)_

---

### 6.3 Model 3 — Deep Learning Model (GRU) [`M + O`]

**Notebook:** `notebooks/04_deep_learning_design.ipynb` (PyTorch, CPU). **Status:** desain arsitektur, preprocessing khusus DL, dan **training awal (sanity check)** sudah berjalan *end-to-end*; tuning dan evaluasi final pada Test Set (2025) menyusul.

#### 6.3.1 Deskripsi Model [`M`]

**Nama Model:** Gated Recurrent Unit (GRU) Regressor.

**Jenis Deep Learning:** ☑ **Recurrent Neural Network (LSTM/GRU) — data sekuensial/time series**. (☐ MLP · ☐ CNN · ☐ Transfer Learning · ☐ Transformer · ☐ Autoencoder · ☐ Neural Collaborative Filtering)

**Alasan Pemilihan:** Data berupa **time series multivariat** beraturan tiap **3 jam** (10 titik grid California, `window=8` langkah = 24 jam). Aktivitas kebakaran dan kondisi atmosfer beberapa jam sebelumnya memengaruhi PM2.5, sehingga GRU yang memproses **urutan** dan memiliki **gate** (*update*/*reset*) lebih tepat dibanding MLP tabular. GRU dipilih dibanding LSTM karena jumlah parameternya lebih sedikit (tanpa *cell state* terpisah) dan efisien dijalankan di CPU. CNN tidak dipilih karena tidak ada lokalitas spasial 2D yang perlu diproses sebagai citra; Transfer Learning tidak dipilih karena tidak tersedia model pralatih untuk domain ini.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias [`M`]

| Layer | Tipe | Ukuran Output | Jumlah Parameter |
|---|---|---|---|
| Input | `Tensor` | `(batch, 8, 14)` | 0 |
| Recurrent | `nn.GRU(hidden_size=64, num_layers=1, batch_first=True)` | `(batch, 8, 64)` | 15.360 |
| Regularisasi | `nn.Dropout(0.1)` | `(batch, 64)` | 0 |
| Dense | `nn.Linear(64, 32)` + `nn.ReLU` | `(batch, 32)` | 2.080 |
| Output | `nn.Linear(32, 1)` | `(batch, 1)` | 33 |
| **Total** | | | **17.473 (trainable)** |

**Inductive Bias Arsitektur:**
- *Recurrent weight sharing* di sepanjang waktu (satu peta transisi dipakai tiap langkah).
- **Order sensitivity** — urutan waktu bermakna (`t-1` lebih dekat daripada `t-7`), tidak *permutation invariant* seperti MLP.
- **Gating** (*update*/*reset*) mengatur informasi yang disimpan/dilupakan → menangani dependensi jangka menengah.
- Tidak ada *built-in spatial locality* (berbeda dari CNN); `latitude`/`longitude` disuapi sebagai fitur per langkah dan sekuens dibangun **per grid**.
- Lapisan output linear untuk prediksi kontinu (tidak dipaksa non-negatif).

#### 6.3.3 Input & Preprocessing Khusus [`M`]

- **Input shape:** `(n_samples, window=8, n_features=14)`; sekuens dibuat *sliding window* **per grid** pada deret waktu 3-jam kontinu; target = `pm25` pada langkah terakhir.
- **14 fitur sekuens:** `hotspot_count`, `avg_frp`, `max_frp`, `temperature_2m`, `relative_humidity_2m`, `wind_u`, `wind_v`, `wind_speed`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `latitude`, `longitude`.
- **Normalisasi:** `StandardScaler` **fit hanya pada Training set (2022-09 s.d. 2023-12)** lalu diterapkan ke validation/test (anti *data leakage*); scaler disimpan di `data/processed/gru_scaler.joblib`. **Target `pm25` tidak di-scaling** (satuan µg/m³).
- **Augmentasi:** **tidak digunakan** — data fisis (kebakaran/cuaca); augmentasi sintetis berisiko menciptakan sampel tidak valid. Satu-satunya "augmentasi" temporal adalah *sliding window* (historis bertumpang-tindih).
- **Anti target-leakage:** `pm25` **bukan** fitur masukan, tidak ada fitur `_lag`, dan split bersifat **kronologis**; Test Set (2025) tidak disentuh.

#### 6.3.4 Optimization: Konfigurasi Training [`O`]

| Komponen | Nilai |
|---|---|
| Framework | PyTorch (CPU) |
| Optimizer | Adam (`lr=1e-3`) |
| Loss | `MSELoss` (regresi) |
| Batch size | 256 |
| Epochs | 12 (training awal) |
| Callback / scheduler | `ReduceLROnPlateau` (factor 0.5, patience 2) |
| Regularisasi | Dropout 0.1 + grad-clip 1.0 |
| Random seed | 42 |
| Skema validasi | Validation set terpisah (2024); test 2025 terkunci |

#### 6.3.5 Implementasi (Ringkas) [`M + O`]

```python
class GRURegressor(nn.Module):
    def __init__(self, n_features, window=8, hidden_size=64, num_layers=1, dense_size=32, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_size, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, dense_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)          # (batch, window, hidden)
        h = self.dropout(out[:, -1])  # hidden langkah terakhir
        return self.fc2(self.relu(self.fc1(h)))
```

#### 6.3.6 Training Process & Diagnosis Optimasi [`O`]

- **Training time:** ±**30,71 detik** (12 epoch, CPU).
- **Computational resource:** CPU (local), PyTorch 2.x.
- **Jumlah sekuens:** train `38.820`, validation `29.210`; test `29.130` (disiapkan, **tidak** dievaluasi).
- **Kurva loss:** `results/figures/gru_initial_training_loss.png`.

| Epoch | Train MSE | Val MSE |
|---|---|---|
| 1 | 114.40 | 54.05 |
| 2 | 69.73 | 44.39 |
| 3 | 57.18 | 41.92 |
| 6 | 49.22 | 45.44 |
| 12 | **42.74** | **47.71** |

**Analisis awal:** Loss **turun** dari epoch 1 ke 12 tanpa error (sanity check lolos). Gap train–val melebar pada epoch akhir (indikasi *overfitting* ringan), sehingga tahap Optimization berikutnya perlu *early stopping* dan/atau tuning kapasitas. Model **belum final**; evaluasi pada Test Set 2025 akan dilakukan pada Bab 7.

#### 6.3.7 Model Summary

Output `model.summary()` (tersimpan juga di `models/gru_model_summary.txt` dan `results/metrics/gru_model_summary.json`):

```text
==============================================================================
GRURegressor (PyTorch)  -  model.summary()
==============================================================================
Input shape   : (batch, window=8, n_features=14)
Target        : pm25 (ug/m3)  | Loss: MSELoss | Optimizer: Adam
==============================================================================
Layer                 Output shape               Param #
------------------------------------------------------------------------------
Input                 (batch,8,14)                     0
GRU(h=64,L=1)         (batch,8,64)                 15360
Dropout(p=0.10)       (batch,64)                       0
Linear(64->32)+ReLU   (batch,32)                    2080
Linear(32->1)         (batch,1)                       33
==============================================================================
Total params          : 17,473
Trainable params      : 17,473
Non-trainable params  : 0
==============================================================================
```

---

### 6.4 Perbandingan Awal Model 1 vs Model 2 (Validation Set 2024)

Tabel berikut merangkum hasil evaluasi aktual pada **Validation Set (2024, 29.280 sampel)**:

| Model | Dataset & Fitur | MAE (µg/m³) | RMSE (µg/m³) | R² | Waktu Training (detik) |
|---|---|---|---|---|---|
| **Decision Tree Regressor (Baseline)** | `train.csv` → `val.csv` (55 fitur) | 4.033975 | 7.918657 | 0.010723 | **0.668609** |
| **XGBoost Regressor (Advanced)** | `train.csv` → `val.csv` (55 fitur) | **3.804766** | **6.763528** | **0.278292** | 2.431622 |

> **Catatan tuning baseline:** Setelah tuning pada Bab 6.1.4, Decision Tree mencapai MAE `4.013312`, RMSE `7.360747`, dan R² `0.145211`. XGBoost konfigurasi awal tetap unggul pada ketiga metrik (MAE `3.804766`, RMSE `6.763528`, R² `0.278292`), sehingga perbandingan *model design* di atas tetap menggunakan konfigurasi awal yang setara (belum tuning).

#### Analisis Objektif (6 Poin Perbandingan)

1. **Performa Prediksi (MAE, RMSE, R²):** **XGBoost Regressor mengungguli Decision Tree Regressor secara konsisten pada seluruh metrik evaluasi**: MAE turun dari `4.033975` menjadi `3.804766` µg/m³ (~5,7% lebih rendah), RMSE turun signifikan dari `7.918657` menjadi `6.763528` µg/m³ (~14,6% lebih rendah), dan R² melonjak dari `0.010723` menjadi `0.278292`.
2. **Bias–Variance Tradeoff & Generalisasi:** Decision Tree tunggal (`max_depth=8`) memiliki *variance* partisi yang tinggi sehingga menghasilkan prediksi kasar pada data tahun 2024 yang belum pernah dilihat. Sebaliknya, XGBoost memadukan 200 pohon dangkal (`max_depth=6`) dengan `learning_rate=0.05`, `subsample=0.8`, dan `colsample_bytree=0.8`, yang secara efektif menekan *variance* sekaligus mengurangi *bias* melalui perbaikan residual berulang.
3. **Kemampuan Menangkap Pola Nonlinier & Interaksi Fitur:** Penurunan RMSE yang besar (`7.92` → `6.76` µg/m³) menunjukkan bahwa pembelajaran residual bertahap pada XGBoost jauh lebih mampu menangkap interaksi nonlinier antara intensitas kebakaran, lag temporal, dan kondisi angin pada episode PM2.5 tinggi.
4. **Efisiensi Komputasi:** Decision Tree selesai dalam `0.668609` detik, sedangkan XGBoost hanya membutuhkan `2.431622` detik untuk melatih 200 pohon pada `38.890` baris × `55` fitur—sangat efisien untuk eksperimen lanjutan.
5. **Interpretabilitas:** Decision Tree unggul dalam transparansi aturan tunggal (`141` daun), sementara XGBoost tetap dapat dianalisis menggunakan *feature importance* (*gain*/*weight*) untuk melihat fitur paling berkontribusi.
6. **Implikasi untuk Tahap Optimization [O]:** Hasil ini memvalidasi secara empiris keunggulan *gradient boosting* dibandingkan pohon tunggal. Pada tahap **Optimization [O]** berikutnya, XGBoost menjadi kandidat kuat untuk *hyperparameter tuning* lebih lanjut (misal `reg_alpha`, `reg_lambda`, `min_child_weight`, `n_estimators`) serta dibandingkan dengan model Deep Learning (**GRU**) sebelum evaluasi final pada Test Set (2025).

---

## 7. EVALUATION [P]

> **Status:** Evaluasi akhir pada **Test Set (2025)** belum dilakukan (test set masih terkunci). Sub-bab 7.1–7.5 akan diisi setelah model final dipilih dan dievaluasi pada tahap Predict & Evaluate [P].

### 7.1 Metrik Evaluasi

Tugas ini adalah **regresi**, sehingga metrik yang direncanakan: **MAE**, **RMSE**, **R²**, dan (opsional) **MAPE**. Justifikasi pemilihan metrik akan ditulis setelah evaluasi akhir.

### 7.2 Hasil Evaluasi Model (pada Test Set)

_(Akan diisi: hasil MAE/RMSE/R² ketiga model pada test set 2025.)_

#### 7.2.1 Model 1 — Baseline (Decision Tree Regressor)
_(Akan diisi.)_

#### 7.2.2 Model 2 — Advanced (XGBoost Regressor)
_(Akan diisi.)_

#### 7.2.3 Model 3 — Deep Learning (GRU)
_(Akan diisi.)_

### 7.3 Perbandingan Ketiga Model

_(Akan diisi: tabel perbandingan ketiga model + visualisasi.)_

### 7.4 Analisis Hasil

_(Akan diisi: model terbaik, trade-off performa vs kompleksitas vs waktu, error analysis, overfitting/underfitting, serta kesesuaian inductive bias.)_

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

_(Akan diisi: minimal satu iterasi perbaikan berdasarkan hasil evaluasi.)_

---

## 8. CONCLUSION

> **Status:** Akan diisi setelah evaluasi akhir (Bab 7).

### 8.1 Kesimpulan Utama
_(Akan diisi: model terbaik, alasan, dan pencapaian goals di Bab 3.3.)_

### 8.2 Key Insights
_(Akan diisi: insight dari data dan insight dari modeling.)_

### 8.3 Ringkasan per Tahap Lifecycle
_(Akan diisi: ringkasan L → M → O → P.)_

### 8.4 Kontribusi Proyek
_(Akan diisi: manfaat praktis, kontribusi terhadap SDG 3 Target 3.9, dan pembelajaran yang didapat.)_

---

## 9. FUTURE WORK (Opsional)

_(Akan diisi: saran pengembangan pada aspek Data, Model, Deployment, dan Optimization.)_

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** https://github.com/Achmad-Wildan-M/wildfire-pm25-prediction

Struktur repositori saat ini:

```text
wildfire-pm25-prediction/
├── data/
│   ├── raw/
│   │   ├── california_firms_hotspots_real.csv
│   │   └── california_cams_era5_real.csv
│   └── processed/
│       ├── train.csv, val.csv, test.csv
│       ├── tabular_scaler.joblib
│       ├── gru_scaler.joblib
│       └── feature_names.json
├── models/
│   ├── baseline_decision_tree.joblib
│   ├── baseline_decision_tree_tuned.joblib
│   ├── advanced_xgboost.joblib
│   └── gru_deep_learning_design.pt
├── notebooks/
│   ├── 01_learning_problem_and_data_preparation.ipynb
│   ├── 03_model_design_baseline_ml.ipynb
│   ├── 03_model_design_advanced_ml.ipynb
│   ├── 04_deep_learning_design.ipynb
│   ├── 04_tuning_baseline_ml.ipynb
│   └── 04_tuning_advanced_ml.ipynb
├── results/
│   ├── figures/
│   │   ├── pm25_distribution_aqi.png
│   │   ├── firms_frp_vs_pm25.png
│   │   ├── meteorological_correlation_heatmap.png
│   │   ├── california_spatiotemporal_wildfire_pm25.png
│   │   ├── baseline_tuning_comparison.png
│   │   └── gru_initial_training_loss.png
│   └── metrics/
│       ├── baseline_metrics.json
│       ├── baseline_tuning_metrics.json
│       ├── advanced_metrics.json
│       ├── gru_deep_learning_design_initial.json
│       ├── gru_training_history_initial.json
│       └── gru_model_summary.json
├── src/
│   ├── download_real_data.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   └── verify_data.py
├── .gitignore
├── requirements.txt
└── README.md
```

### 10.2 Environment & Dependencies

- **Python:** 3.13 (environment pengembangan saat ini).
- **Library utama:** lihat `requirements.txt` (numpy, pandas, scikit-learn, torch, xgboost, matplotlib, seaborn, xarray, netCDF4, cdsapi, joblib, tqdm, jupyter).

### 10.3 Reproducibility Checklist

- [x] Random seed ditetapkan (`random_state=42` / `torch.manual_seed(42)`).
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir.
- [x] Test set (2025) tidak dipakai saat training/tuning.
- [x] Versi library tercatat (`requirements.txt`).

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

_(Akan diisi: tabel timeline per minggu mengikuti dokumen EAS / `Panduan_Tahapan_6_Minggu.md`.)_

---

## 12. RUBRIK PENILAIAN (USULAN)

_(Mengikuti dokumen template EAS; bobot dapat disesuaikan dengan kebijakan mata kuliah.)_

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

- **SDG yang dipilih:** SDG 3 — Kehidupan Sehat dan Sejahtera.
- **Target:** Target 3.9 — mengurangi kematian dan penyakit akibat bahan kimia berbahaya serta pencemaran udara, air, dan tanah.

_(Detail lampiran mengikuti dokumen template EAS.)_

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (CHECKPOINT 1)

_(Mengikuti dokumen template EAS; diisi pada Checkpoint 1.)_
