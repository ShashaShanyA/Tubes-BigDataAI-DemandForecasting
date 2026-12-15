
# 📈 Multi-Region Market Demand Forecasting Using Apache Spark & Gradient Boosted Trees

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5.1-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![PySpark MLlib](https://img.shields.io/badge/PySpark-MLlib-orange)](https://spark.apache.org/mllib/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20Store%20Sales-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)

> **Final Project — Mata Kuliah Artificial Intelligence dan Big Data**  
> **Studi Kasus:** Prediksi Permintaan Pasar (*Market Demand Forecasting*) Multi-Wilayah Berbasis Pemrosesan Data Terdistribusi.

---

## 📌 Ringkasan Proyek

Fluktuasi permintaan produk ritel di berbagai wilayah geografis sering kali memicu risiko ketidakefisienan rantai pasok, seperti kelebihan stok (*overstock*) maupun kekosongan barang (*stockout*). Proyek ini merancang sistem prediktif berskala besar menggunakan **Apache Spark (`PySpark`)** untuk mengolah lebih dari **3 juta catatan transaksi penjualan historis** yang diperkaya dengan dimensi lokasi geografis, kalender hari libur, serta indikator makroekonomi (harga minyak mentah harian).

Pemodelan dilakukan menggunakan algoritma *ensemble* terdistribusi **Gradient Boosted Trees (`GBTRegressor`)** yang dikomparasikan dengan **Random Forest (`RandomForestRegressor`)** pada ekosistem **PySpark MLlib** untuk menangkap pola non-linear dan dependensi deret waktu (*time-series*).

---

## 🏗️ Arsitektur & Alur Pemrosesan (*End-to-End Pipeline*)

```text
┌──────────────────────────────────────────────────────────────────────────┐
│ 1. DATA INGESTION & INTEGRATION (PySpark SQL)                            │
│    train.csv (~3M rows) + stores.csv + oil.csv + holidays_events.csv     │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 2. DISTRIBUTED PREPROCESSING & FEATURE ENGINEERING (Window Functions)    │
│    • Forward-fill imputasi harga minyak & filter anomali transaksi       │
│    • Ekstraksi fitur kalender (year, month, day_of_week, is_weekend)     │
│    • Fitur lag & rolling window per toko-produk (lag_7, lag_14, roll_7)  │
│    • Temporal Train-Test Split & Export ke Apache Parquet                │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 3. AI MODELING & EVALUATION (PySpark MLlib Pipeline)                     │
│    StringIndexer → OneHotEncoder → VectorAssembler → StandardScaler      │
│    • Model Utama    : Gradient Boosted Trees (GBTRegressor)              │
│    • Model Baseline : Random Forest (RandomForestRegressor)              │
│    • Metrik Evaluasi: RMSE, MAE, dan R² Score                            │
└────────────────────────────────────┬─────────────────────────────────────┘
                                     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 4. VISUALIZATION & BUSINESS INSIGHTS                                     │
│    • Grafik Aktual vs Prediksi harian per kategori & kota                │
│    • Komparasi volume permintaan lintas wilayah (300 DPI)                │
└──────────────────────────────────────────────────────────────────────────┘

```

---

## 📊 Deskripsi Dataset

Dataset bersumber dari kompetisi **Store Sales - Time Series Forecasting** di [Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data):

| Nama File | Deskripsi | Fitur Utama |
| --- | --- | --- |
| `train.csv` | Riwayat transaksi penjualan harian lintas toko & kategori produk (~3.000.888 baris) | `date`, `store_nbr`, `family`, `sales`, `onpromotion` |
| `stores.csv` | Metadata wilayah geografis & klasifikasi toko (54 toko) | `store_nbr`, `city`, `state`, `type`, `cluster` |
| `oil.csv` | Harga minyak mentah harian sebagai indikator makroekonomi | `date`, `dcoilwtico` |
| `holidays_events.csv` | Kalender hari libur nasional, regional, dan lokal | `date`, `type`, `locale`, `transferred` |

*(Catatan: Untuk menjaga ukuran repositori tetap ringan dan sesuai praktik terbaik rekayasa perangkat lunak, file `.csv` mentah dan `.parquet` hasil pemrosesan dikecualikan via `.gitignore` dan disimpan di penyimpanan cloud bersama).*

---

## 🧠 Metodologi & Pemilihan Algoritma

1. **Pemrosesan Big Data (`Apache Spark` & `Parquet`):**
Komputasi *Window Function* (`lag_7`, `lag_14`, dan `rolling_mean_7`) pada 3 juta baris transaksi lintas ratusan pasangan toko-produk membutuhkan distribusi memori terklaster agar terhindar dari *Out-Of-Memory (OOM)*. Hasil transformasi disimpan dalam format kolumnar **Apache Parquet** untuk mempercepat proses pembacaan saat pelatihan model.
2. **Validasi Kronologis (*Temporal Train-Test Split*):**
Pembagian data dilakukan berdasarkan batas waktu (`< 2017-07-01` sebagai data latih dan `>= 2017-07-01` sebagai data uji) guna mencegah kebocoran data masa depan (*data leakage*).
3. **Pemilihan Algoritma AI (`GBTRegressor` vs `RandomForestRegressor`):**
Karakteristik data transaksi penjualan merupakan data tabular terstruktur dengan interaksi non-linear antara lokasi wilayah, promosi, dan efek musiman. Pendekatan *distributed gradient boosting* (**GBTRegressor**) dipilih karena secara sekuensial meminimalkan *residual error* dari pohon keputusan sebelumnya, sehingga memberikan akurasi lebih tinggi pada pola *time-series* tabular dibandingkan *bagging* konvensional maupun arsitektur *deep learning* non-tabular.

---

## 📁 Struktur Repositori

```text
Tubes-BigDataAI-DemandForecasting/
├── data/                                   # Direktori dataset lokal / mount cloud (di-ignore Git)
├── notebooks/
│   ├── 01_data_engineering.ipynb           # Multi-table join, cleaning, window features, & export Parquet
│   ├── 02_modeling_evaluation.ipynb        # MLlib Pipeline, training GBT vs RF, & evaluasi metrik
│   └── 03_visualization_insights.ipynb     # Visualisasi grafik prediksi & analisis permintaan wilayah
├── outputs/                                # Grafik evaluasi & visualisasi bisnis (300 DPI)
├── .gitignore                              # Pengecualian file data besar (.csv, .parquet)
├── requirements.txt                        # Daftar dependensi Python & PySpark
└── README.md                               # Dokumentasi proyek

```

---

## 🚀 Panduan Menjalankan Proyek (*Reproducibility*)

### Prasyarat Lingkungan

* Python `3.10+`
* Apache Spark `3.5.1` (`pyspark`) & Java JDK `8/11/17` (atau langsung menggunakan **Google Colab**)

### Langkah Eksekusi

1. **Kloning Repositori**
```bash
git clone [https://github.com/ShashaShanyA/Tubes-BigDataAI-DemandForecasting.git](https://github.com/ShashaShanyA/Tubes-BigDataAI-DemandForecasting.git)
cd Tubes-BigDataAI-DemandForecasting

```


2. **Instalasi Dependensi (Jika Dijalankan Secara Lokal)**
```bash
pip install -r requirements.txt

```


3. **Persiapan Dataset**
Unduh dataset dari [Kaggle Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data), lalu letakkan `train.csv`, `stores.csv`, `oil.csv`, dan `holidays_events.csv` ke dalam direktori `data/` (lokal) atau Google Drive `MyDrive/Tubes_BigDataAI_Dataset/` (Google Colab).
4. **Jalankan Notebook Secara Berurutan**
* **Tahap 1 (`notebooks/01_data_engineering.ipynb`):** Melakukan integrasi tabel, *data cleaning*, ekstraksi fitur *lag/rolling*, *temporal split*, dan menghasilkan `train_ready.parquet` serta `test_ready.parquet`.
* **Tahap 2 (`notebooks/02_modeling_evaluation.ipynb`):** Memuat file `.parquet`, melatih model `GBTRegressor` dan `RandomForestRegressor` menggunakan *PySpark ML Pipeline*, serta mencetak tabel evaluasi **RMSE**, **MAE**, dan **$R^2$**.
* **Tahap 3 (`notebooks/03_visualization_insights.ipynb`):** Menghasilkan grafik perbandingan prediksi vs aktual dan distribusi permintaan per wilayah ke folder `outputs/`.



---

## 📈 Hasil Evaluasi Model

Evaluasi dilakukan pada **81.972 baris data uji** (`>= 2017-07-01`) menggunakan `RegressionEvaluator` di PySpark MLlib:

| Model Algoritma (PySpark MLlib) | RMSE | MAE | $R^2$ Score | Waktu Training |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor (Baseline)** | `385.9982` | `98.9514` | `0.9143` | `377.78 detik` |
| **Gradient Boosted Trees Regressor (Main)** | **`372.7242`** | **`97.5216`** | **`0.9201`** | `873.57 detik` |

Model **Gradient Boosted Trees (`GBTRegressor`)** mengungguli *baseline* Random Forest di seluruh metrik akurasi dengan penurunan RMSE sebesar **13,27 poin** dan capaian **$R^2$ sebesar 0,9201** (mampu menjelaskan 92,01% variansi permintaan harian lintas wilayah).

---

## 🛠️ Teknologi yang Digunakan

* **Distributed Processing:** Apache Spark (`PySpark SQL`, `Window Functions`)
* **Machine Learning:** PySpark MLlib (`GBTRegressor`, `RandomForestRegressor`, `Pipeline`)
* **Data Storage:** Apache Parquet
* **Data Visualization:** Matplotlib, Seaborn, Pandas


## 🖼️ Preview Visualisasi

### 1. Tren Permintaan Aktual vs Prediksi Harian (Kategori `GROCERY I` — Kota Quito)
![Prediksi vs Aktual Quito](outputs/01_prediksi_vs_aktual_quito.png)

### 2. Komparasi Volume Permintaan Lintas 10 Wilayah Teratas
![Permintaan per Wilayah](outputs/02_permintaan_per_wilayah.png)

### 3. Top 10 Kategori Produk Berdasarkan Volume Permintaan
![Top 10 Kategori Produk](outputs/03_top10_kategori_produk.png)

### 4. Pengaruh Promosi dan Akhir Pekan terhadap Rata-Rata Permintaan
![Pengaruh Promosi dan Weekend](outputs/04_pengaruh_promosi_weekend.png)
