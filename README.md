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
| **Model Design [M]** | Merancang model baseline (**Linear Regression**), model Machine Learning lanjutan (**Random Forest Regressor** / rencana lanjutan XGBoost), dan rencana model Deep Learning (**Gated Recurrent Unit / GRU**). |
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

- **Wilayah studi:** California (10 sel grid spasial pada resolusi CAMS EAC4).
- **Periode:** 1 Juni 2018 – 30 November 2023 (`2018-06-01 21:00:00` hingga `2023-11-30 21:00:00`).
- **Resolusi waktu:** Interval 3 jam.
- **Resolusi spasial:** Grid CAMS EAC4 sebesar $0{,}75^\circ \times 0{,}75^\circ$ ($\pm 80$ km).
- **Jumlah data mentah:** NASA FIRMS `73.710` baris (`14–15` kolom); CAMS EAC4 `87.840` baris (`8` kolom).
- **Jumlah data terintegrasi & siap latih (tabular):** `87.770` baris (setelah membuang `70` baris warmup awal untuk fitur lag) dengan `55` fitur input (`tabular_feature_names`).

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

- **Missing Values:** `0` nilai kosong (`0.0%`) pada kedua dataset mentah (NASA FIRMS `73.710` baris dan CAMS EAC4 `87.840` baris).
- **Duplicate Data:** `0` baris duplikat pada kedua dataset mentah.
- **Outliers:** Pada data terintegrasi, `pm25` memiliki rata-rata `21,60` µg/m³, median `10,04` µg/m³, minimum `2,00` µg/m³, maksimum `467,39` µg/m³, dan skewness `4,57` (`12.440` observasi atau `14,17%` teridentifikasi sebagai pencilan IQR yang merepresentasikan episode kebakaran besar). `hotspot_count` memiliki rata-rata `0,84`, maksimum `57`, dan `12.028` periode (`13,69%`) dengan aktivitas api $>0$.
- **Noise:** Data satelit dan reanalysis dapat memiliki ketidakpastian pengukuran atau estimasi.
- **Data Quality Issues:** Perbedaan resolusi spasial dan temporal antara FIRMS dan CAMS ditangani melalui agregasi spasial-temporal ke grid CAMS $0{,}75^\circ$ per 3 jam. Selain itu, model CAMS EAC4 menggunakan emisi kebakaran dari GFAS yang diturunkan dari pengamatan satelit (Fire Radiative Power), sehingga fitur kebakaran dan target PM2.5 tidak sepenuhnya independen. Hal ini dicantumkan sebagai keterbatasan dalam menafsirkan hasil.
- **Asumsi Data:** Data memiliki ketergantungan spasial dan temporal, sehingga pembagian data dilakukan secara kronologis (bukan acak) untuk mencegah kebocoran data.

### 4.4 Exploratory Data Analysis (EDA) Aktual

Hasil EDA dijalankan pada `notebooks/01_learning_problem_eda.ipynb` dan empat visualisasi utama disimpan di `results/figures/`:

#### Visualisasi 1 – Distribusi Konsentrasi PM2.5 (`results/figures/pm25_distribution_aqi.png`)

**Visualisasi:** Histogram dan klasifikasi standar kualitas udara WHO/EPA.  
**Insight:** Distribusi PM2.5 sangat miring ke kanan (*right-skewed*, skewness `4,57`) dengan rata-rata `21,60` µg/m³ dan median `10,04` µg/m³. Sebanyak `17,48%` observasi melampaui pedoman 24 jam WHO (`15` µg/m³), dan `8,76%` masuk kategori *Unhealthy* hingga *Hazardous* terutama pada puncak kebakaran musim panas 2020 dan 2021.

#### Visualisasi 2 – Aktivitas Hotspot dan PM2.5 (`results/figures/firms_frp_vs_pm25.png`)

**Visualisasi:** Scatter/agregasi `hotspot_count` dan `avg_frp` terhadap konsentrasi PM2.5.  
**Insight:** `hotspot_count` memiliki korelasi linier positif yang kuat dengan PM2.5 (`r = 0,631`). Pada kondisi tanpa hotspot (`0` hotspot), rata-rata PM2.5 hanya `15,56` µg/m³, sedangkan pada episode *megafire* (`>20` hotspot) rata-rata PM2.5 melonjak menjadi `187,69` µg/m³ (lebih dari 10 kali lipat).

#### Visualisasi 3 – Hubungan Variabel Meteorologi dan PM2.5 (`results/figures/meteorological_correlation_heatmap.png`)

**Visualisasi:** Matriks korelasi Pearson antara variabel kebakaran, meteorologi, dan PM2.5.  
**Insight:** Variabel kebakaran mendominasi korelasi linier langsung (`hotspot_count` `r = 0,63`, `avg_frp` `r = 0,58`), sedangkan variabel meteorologi memiliki korelasi linier langsung yang kecil (`temperature_2m` `r = 0,04`, `wind_speed` `r = -0,03`) karena pengaruhnya bersifat non-linier fisis (misalnya kecepatan angin rendah `<1,5` m/s memerangkap asap di dekat permukaan).

#### Visualisasi 4 – Pola Spasio-Temporal California (`results/figures/california_spatiotemporal_wildfire_pm25.png`)

**Visualisasi:** Peta sebaran hotspot & PM2.5 di California serta tren bulanan (musiman) dan diurnal.  
**Insight:** Hotspot terkonsentrasi di California Utara (*Sierra Nevada* dan *Northern Coastal Ranges*), sementara akumulasi asap memburuk di lembah (*Central Valley* dan *San Joaquin*). Puncak musiman terjadi konsisten pada Agustus (`35,78` µg/m³) dan September (`35,16` µg/m³), serta puncak diurnal pada malam hingga dini hari (`21:00–00:00` UTC) akibat inversi suhu malam hari.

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

- **Training set (2018–2021):** `58.490` sampel (`66,64%`) — disimpan di `data/processed/train.csv` & `train_scaled.csv`.
- **Validation set (2022):** `14.640` sampel (`16,68%`) — disimpan di `data/processed/val.csv` & `val_scaled.csv`.
- **Test set (2023):** `14.640` sampel (`16,68%`) — disimpan di `data/processed/test.csv` & `test_scaled.csv` (tetap terkunci dan tidak disentuh pada tahap Model Design).
- **Scaling:** `StandardScaler` (`tabular_scaler.joblib`) di-**fit hanya pada Training set (2018–2021)**, kemudian diterapkan pada Validation dan Test set.
- **Total fitur input tabular:** `55` fitur (`tabular_feature_names` di `data/processed/feature_names.json`), termasuk fitur lag `t-1` s.d. `t-7` dan rolling 24 jam tanpa fitur lag `pm25` (mencegah *target leakage*).
- **Dataset sekuens GRU (persiapan):** `train_gru` = `58.420`, `val_gru` = `14.640`, `test_gru` = `14.640` (window = `8` langkah waktu, `14` fitur).

### 5.5 Data Balancing

Data balancing seperti SMOTE tidak direncanakan karena proyek merupakan tugas regresi dengan target numerik kontinu. Jika distribusi target sangat tidak merata, strategi penanganan akan dipertimbangkan berdasarkan hasil analisis data dan kebutuhan eksperimen.

### 5.6 Ringkasan Data Preparation

| Proses | Apa yang dilakukan | Mengapa penting |
|---|---|---|
| Data cleaning | Memeriksa missing values, duplikasi, nilai tidak wajar, dan tipe data | Menjaga kualitas data sebelum pemodelan |
| Data integration | Menyelaraskan FIRMS dan CAMS berdasarkan lokasi serta waktu | Membentuk satu dataset dengan fitur dan target yang sesuai |
| Feature engineering | Membentuk jumlah hotspot, rata-rata FRP, fitur waktu, dan fitur riwayat (lag) per grid/periode | Merepresentasikan aktivitas kebakaran dan konteks temporal dalam bentuk fitur tabular |
| Transformation | Konversi satuan, format waktu, scaling bila diperlukan, dan pembentukan jendela waktu untuk GRU | Menyesuaikan data dengan kebutuhan model |
| Data splitting | Membagi data secara kronologis | Menguji kemampuan model pada periode yang lebih baru dan mengurangi data leakage |

---

## 6. MODEL DESIGN [M]

Pada tahap **Model Design [M]** (Minggu 12), fokus eksperimen adalah merancang, memahami *hypothesis space* serta *inductive bias*, dan membandingkan **Baseline Model (Linear Regression)** dengan **Advanced ML Model (Random Forest Regressor)** pada pipeline data yang identik (`data/processed/train_scaled.csv` dan `data/processed/val_scaled.csv`, `55` fitur input, `0` kebocoran target `pm25`). Seluruh evaluasi dilakukan **hanya pada Validation Set (2022, 14.640 sampel)**, sedangkan Test Set (2023) tetap terkunci untuk tahap evaluasi akhir.

### 6.1 Baseline Model — Linear Regression (`notebooks/03_model_design_baseline_ml.ipynb`)

#### 6.1.1 Konsep Model Design, Hypothesis Space, dan Inductive Bias

Tahap *Model Design* mendefinisikan ruang fungsi (*hypothesis space*, $\mathcal{H}$) yang dapat dipelajari model sebelum proses optimasi/tuning berat dilakukan. *Inductive bias* adalah asumsi bawaan algoritma dalam memilih fungsi terbaik dari $\mathcal{H}$. Pada regresi linier, $\mathcal{H}$ dibatasi pada kombinasi linier seluruh fitur input, dengan *inductive bias* berupa asumsi bahwa perubahan target `pm25` bersifat proporsional dan aditif terhadap setiap fitur.

#### 6.1.2 Formulasi Matematis & Alasan Pemilihan Baseline

Model Linear Regression memodelkan hubungan antara 55 fitur terstandarisasi $\mathbf{x} = (x_1, x_2, \dots, x_{55})$ dan target konsentrasi PM2.5 ($y$) sebagai:

$$\hat{y} = \beta_0 + \sum_{i=1}^{55} \beta_i x_i$$

Parameter $\beta$ diestimasi dengan metode *Ordinary Least Squares* (OLS) yang meminimalkan *Mean Squared Error* (MSE). Model ini dipilih sebagai **baseline** karena sederhana, cepat dilatih, deterministik, mudah diinterpretasikan melalui bobot koefisien $\beta_i$, serta menjadi tolok ukur minimum bagi model nonlinier yang lebih kompleks.

#### 6.1.3 Implementasi & Konfigurasi Baseline

Model dilatih menggunakan `sklearn.linear_model.LinearRegression` pada `train_scaled.csv` (`58.490` baris, `55` fitur) dengan parameter default tanpa tuning (`copy_X=True`, `fit_intercept=True`, `n_jobs=None`, `positive=False`, `tol=1e-06`).

#### 6.1.4 Hasil Evaluasi Validation Set (2022)

Hasil evaluasi tersimpan di `results/metrics/baseline_metrics.json`:
- **MAE (Validation):** `10.517291` µg/m³
- **RMSE (Validation):** `13.794155` µg/m³
- **R² (Validation):** `-0.120104`
- **Waktu Training:** `0.481314` detik

#### 6.1.5 Analisis Awal & Peran Benchmark

Linear Regression selesai dilatih dalam waktu kurang dari setengah detik (`0.481314` s). Nilai R² yang negatif (`-0.120104`) pada data validasi tahun 2022 menunjukkan bahwa model linier murni belum mampu menjelaskan variansi PM2.5 dengan baik—baik karena hubungan antara aktivitas kebakaran dan kondisi meteorologi (seperti stagnasi angin dan inversi suhu) bersifat nonlinier, maupun karena adanya pergeseran distribusi episode kebakaran antara periode latih (2018–2021) dan validasi (2022). Hasil ini menjadi benchmark objektif untuk mengukur apakah model nonlinier mampu memberikan perbaikan.

---

### 6.2 Advanced ML Model — Random Forest Regressor (`notebooks/03_model_design_advanced_ml.ipynb`)

#### 6.2.1 Konsep Ensemble & Pemilihan Random Forest Regressor

Random Forest Regressor adalah model *ensemble learning* berbasis *bagging* (*Bootstrap Aggregating*) yang menggabungkan banyak *Decision Tree* independen. Setiap pohon dilatih pada sampel acak dengan pengembalian (*bootstrap sample*) dari data latih dan memilih subset fitur acak di setiap pemisahan (*split*). Prediksi akhir diperoleh dari rata-rata prediksi seluruh pohon:

$$\hat{y}_{\text{RF}}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x})$$

Model ini dipilih untuk data tabular lingkungan karena mampu memodelkan hubungan nonlinier dan interaksi antarfitur tanpa mengasumsikan linearitas.

#### 6.2.2 Mekanisme Kerja & Kemampuan Menangkap Non-linearitas

Berbeda dengan Linear Regression yang membatasi $\mathcal{H}$ pada bidang datar, setiap pohon keputusan mempartisi ruang fitur secara rekursif menggunakan aturan ambang batas (*threshold*), misalnya kombinasi antara `hotspot_count` tinggi dan `wind_speed` rendah. Dengan menggabungkan banyak pohon, Random Forest dapat merepresentasikan interaksi kompleks antarfitur kebakaran, lag temporal (`t-1` s.d. `t-7`), dan variabel cuaca.

#### 6.2.3 Implementasi, Konfigurasi Awal & Evaluasi Validation Set (2022)

Model dilatih menggunakan `sklearn.ensemble.RandomForestRegressor` pada dataset yang sama (`train_scaled.csv`, `58.490` baris, `55` fitur) dan dievaluasi pada `val_scaled.csv` (`14.640` baris, tahun 2022) dengan konfigurasi awal:
- `n_estimators=100` (jumlah pohon dalam ensemble)
- `max_depth=15` (kedalaman maksimum tiap pohon)
- `min_samples_split=2` (minimum sampel untuk membelah node)
- `min_samples_leaf=1` (minimum sampel pada daun akhir)
- `random_state=42`, `n_jobs=-1`

Hasil evaluasi aktual tersimpan di `results/metrics/advanced_metrics.json`:
- **MAE (Validation):** `10.583428` µg/m³
- **RMSE (Validation):** `22.774900` µg/m³
- **R² (Validation):** `-2.053381`
- **Waktu Training:** `44.7523` detik

---

### 6.3 Perbandingan Model (Linear Regression vs Random Forest Regressor)

Tabel berikut merangkum hasil evaluasi aktual pada **Validation Set (2022, 14.640 sampel)**:

| Model | Dataset & Fitur | MAE (µg/m³) | RMSE (µg/m³) | R² | Waktu Training (detik) |
|---|---|---|---|---|---|
| **Linear Regression (Baseline)** | `train_scaled` → `val_scaled` (55 fitur) | **10.517291** | **13.794155** | **-0.120104** | **0.481314** |
| **Random Forest Regressor (Advanced)** | `train_scaled` → `val_scaled` (55 fitur) | 10.583428 | 22.774900 | -2.053381 | 44.7523 |

#### Analisis Objektif (6 Poin Perbandingan)

1. **Performa Prediksi (MAE, RMSE, R²):** Secara keseluruhan pada data validasi 2022 sebelum tahap *tuning*, **Linear Regression mengungguli Random Forest Regressor** pada seluruh metrik: MAE sedikit lebih rendah (`10.517291` vs `10.583428` µg/m³), RMSE jauh lebih rendah (`13.794155` vs `22.774900` µg/m³), dan R² lebih tinggi (`-0.120104` vs `-2.053381`).
2. **Bias–Variance Tradeoff & Overfitting:** Random Forest dengan konfigurasi awal yang dalam (`max_depth=15`, `min_samples_split=2`, `min_samples_leaf=1`) memiliki *variance* tinggi dan cenderung menghafal lonjakan ekstrem *megafire* tahun 2020–2021 pada data latih. Ketika menghadapi distribusi tahun 2022 yang berbeda (*temporal distribution shift*), beberapa prediksi ekstrem menghasilkan kuadrat error besar yang menaikkan RMSE secara tajam (`22.774900` µg/m³). Sebaliknya, *inductive bias* linier yang kaku pada Linear Regression bertindak sebagai regularisasi alami yang lebih stabil terhadap outlier.
3. **Kemampuan Menangkap Pola Nonlinier:** Meskipun Random Forest secara teoretis mampu menangkap interaksi nonlinier antara api dan meteorologi, kapasitas tersebut justru berbalik menjadi *overfitting* apabila kompleksitas pohon tidak dibatasi pada tahap *Optimization*.
4. **Efisiensi Komputasi:** Linear Regression melatih 58.490 sampel hanya dalam `0.481314` detik, sekitar **93 kali lebih cepat** dibandingkan Random Forest (`44.7523` detik).
5. **Interpretabilitas:** Linear Regression menawarkan interpretabilitas langsung melalui koefisien setiap fitur, sedangkan Random Forest menyediakan *feature importance* berbasis penurunan impuritas untuk mengidentifikasi fitur paling berpengaruh.
6. **Implikasi untuk Tahap Optimization [O]:** Hasil validasi ini menunjukkan secara empiris bahwa model yang lebih kompleks tidak otomatis lebih baik tanpa regularisasi yang tepat. Pada tahap **Optimization [O]** berikutnya, Random Forest perlu di-tuning (misalnya membatasi `max_depth`, menaikkan `min_samples_leaf`, dan mengatur `max_features`), serta dibandingkan dengan model *boosting* (XGBoost) dan *sequence* (GRU) sebelum evaluasi akhir pada Test Set (2023).
