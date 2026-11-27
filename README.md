# Sistem Deteksi Dini Kegagalan Mesin Industri (Predictive Maintenance)

Aplikasi web berbasis **Django** dan **Machine Learning (Scikit-Learn)** untuk memprediksi risiko kegagalan mesin industri secara dini berdasarkan 6 parameter sensor operasional, lengkap dengan estimasi probabilitas risiko, rekomendasi tindakan perawatan teknis, serta halaman evaluasi model yang transparan.

---

## Masalah yang diselesaikan

Pada lini produksi manufaktur, kerusakan mesin yang terjadi mendadak (*unplanned downtime*) menyebabkan terhentinya proses produksi, pemborosan biaya perbaikan darurat, serta potensi cacat produk. Perawatan berkala berbasis waktu tetap (*scheduled preventive maintenance*) sering kali masih kurang efisien karena komponen yang belum aus ikut diganti atau sebaliknya rusak sebelum jadwal servis tiba.

Aplikasi ini menyelesaikan masalah tersebut dengan menerapkan pendekatan **Predictive Maintenance**: memanfaatkan data sensor operasional mesin secara real-time (suhu udara, suhu proses, kecepatan putar, torsi, tingkat keausan alat, dan tipe kualitas proses) untuk memprediksi apakah mesin berada pada kondisi **NORMAL** atau **BERISIKO GAGAL**, lengkap dengan ambang risiko (`Rendah`, `Sedang`, `Tinggi`) dan rekomendasi tindakan perawatan bagi operator/teknisi sebelum kegagalan nyata terjadi.

---

## Dataset

- **Nama Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Sumber Utama (Kaggle):** https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020
- **Sumber Resmi (UCI Machine Learning Repository):** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- **Lisensi:** CC BY-NC-SA 4.0 (Kaggle) / CC BY 4.0 (UCI)
- **Lokasi File Lokal:** `data/ai4i2020.csv`
- **Jumlah Data:** **10.000 baris** dan 14 kolom mentah (**0 missing values**), dengan distribusi kelas tidak seimbang:
  - Kelas Normal (`Machine failure = 0`): **9.661 baris (96,61%)**
  - Kelas Gagal (`Machine failure = 1`): **339 baris (3,39%)**

### Daftar Fitur yang Digunakan (6 Fitur Input) & Target

| Kolom | Tipe | Keterangan & Satuan |
|---|---|---|
| `Type` | Kategorikal (`L`, `M`, `H`) | Tipe kualitas produk/mesin: Low (6.000), Medium (2.997), High (1.003) |
| `Air temperature [K]` | Numerik | Suhu udara sekitar ruang proses dalam Kelvin (295,3 – 304,5 K) |
| `Process temperature [K]` | Numerik | Suhu proses pengerjaan mesin dalam Kelvin (305,7 – 313,8 K) |
| `Rotational speed [rpm]` | Numerik | Kecepatan putar spindel dalam rotasi per menit (1.168 – 2.886 rpm) |
| `Torque [Nm]` | Numerik | Beban torsi mesin dalam Newton-meter (3,8 – 76,6 Nm) |
| `Tool wear [min]` | Numerik | Akumulasi keausan pahat/alat potong dalam menit (0 – 253 menit) |
| **`Machine failure`** | **Target Biner (`0` / `1`)** | `0` = Normal, `1` = Mesin mengalami kegagalan |

### Penghapusan Kolom Identitas & Pencegahan *Data Leakage*

1. **Kolom Identitas (`UDI`, `Product ID`):** Dihapus karena hanya berupa nomor urut dan kode identifikasi produk yang tidak merepresentasikan kondisi fisik mesin.
2. **Kolom Sub-Kegagalan (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`):** **Wajib dihapus** sebelum pelatihan model karena kelima kolom ini adalah label jenis kegagalan spesifik yang baru tercatat setelah mesin gagal (*Tool Wear Failure*, *Heat Dissipation Failure*, *Power Failure*, *Overstrain Failure*, *Random Failure*). Jika kolom ini dibiarkan, target `Machine failure` bocor langsung ke fitur (*data leakage*) sehingga evaluasi model menjadi tidak valid di dunia nyata.

---

## Metode

Seluruh alur pelatihan ditulis secara modular di `ml/train.py` dan diintegrasikan ke Django melalui `predictor/ml_service.py`:

1. **Pemisahan Data Bebas Kebocoran (*Strict Ordering*):**
   Data dibagi terlebih dahulu menggunakan **Stratified Train/Test Split 80:20** (`stratify=y`, `random_state=42`) menjadi **8.000 data latih** (271 kasus gagal) dan **2.000 data uji** (68 kasus gagal) sebelum proses *fitting* preprocessing dilakukan.
2. **Preprocessing via Scikit-Learn `ColumnTransformer` + `Pipeline`:**
   - Fitur kategorikal `Type` diproses menggunakan `OneHotEncoder(categories=[["L", "M", "H"]], handle_unknown="ignore")`.
   - Lima fitur numerik distandarisasi menggunakan `StandardScaler()`.
   - Masing-masing model menggunakan instance `ColumnTransformer` terpisah di dalam `Pipeline` agar tidak terjadi kebocoran statistik antara data latih dan data uji.
3. **Penanganan Ketimpangan Kelas (*Class Imbalance*):**
   Karena kasus gagal hanya **3,39%**, pelatihan memberi bobot lebih besar pada kelas minoritas:
   - **Model Utama — `GradientBoostingClassifier`** (`n_estimators=150`, `learning_rate=0.1`, `max_depth=4`, `random_state=42`) dilatih menggunakan `compute_sample_weight(class_weight="balanced", y=y_train)`.
   - **Model Pembanding — `LogisticRegression`** (`class_weight="balanced"`, `max_iter=1000`, `random_state=42`) digunakan sebagai *baseline* linear agar peningkatan performa model ensemble terukur secara objektif.
4. **Integrasi Aplikasi Web Django (`pdm_project` & `predictor`):**
   - `predictor/ml_service.py`: Memuat `artifacts/pdm_model.pkl` secara *lazy/cached* (`@lru_cache`), menyusun input user ke `pandas.DataFrame` sesuai urutan kolom training, menghitung kelas + probabilitas (%), serta memetakan ambang risiko: **Rendah** (`< 25%`), **Sedang** (`25% – 49,99%`), dan **Tinggi** (`>= 50%` / prediksi kelas `1`) lengkap dengan saran tindakan perawatan teknis.
   - `predictor/forms.py`: Validasi nama/kode mesin (opsional, default `CNC-Milling-01`) dan rentang realistis untuk ke-6 parameter input beserta satuan dan pesan kesalahan berbahasa Indonesia.
   - `predictor/models.py`: Model `PredictionHistory` untuk menyimpan setiap riwayat analisis (nama/kode mesin, parameter input, status prediksi, probabilitas risiko, tingkat risiko, dan waktu analisis) ke SQLite.
   - `predictor/views.py`, aset lokal (`style.css`, `app.js`), dan template HTML: Antarmuka single-page **PrediMaint** (*offline-safe* tanpa CDN eksternal) di `/` yang terdiri dari Hero, 3 kartu statistik ringkas, Seksi `01 / 03` (form sensor berindikator progres + 2 tombol preset contoh + panel hasil instan), Seksi `02 / 03` (perbandingan model + grafik interaktif dengan modal zoom), dan Seksi `03 / 03` (arsip riwayat deteksi dengan pencarian langsung & tombol hapus ber-CSRF), serta rute `/evaluasi/` yang tetap tersedia.

---

## Hasil & evaluasi

Berikut adalah metrik evaluasi aktual pada **2.000 data uji** (*test set*) yang tersimpan di `artifacts/metrics.json`:

| Model | Accuracy | Precision (Gagal) | Recall (Gagal) | F1-Score (Gagal) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Gradient Boosting Classifier (Model Utama)** | **96,60%** | **50,00%** | **80,88%** | **61,80%** | **96,01%** |
| Logistic Regression (Baseline) | 82,45% | 14,18% | 82,35% | 24,19% | 90,70% |

### Pembacaan Confusion Matrix Model Terbaik (`Gradient Boosting Classifier`)

Dari **2.000 data uji** (1.932 mesin normal, 68 mesin gagal):

| Kondisi Aktual \ Prediksi Model | Prediksi Normal (`0`) | Prediksi Berisiko Gagal (`1`) |
|---|---:|---:|
| **Aktual Normal (`0`)** | **1.877** (*True Negative* / TN) | **55** (*False Positive* / FP) |
| **Aktual Gagal (`1`)** | **13** (*False Negative* / FN) | **55** (*True Positive* / TP) |

- **True Positive (TP = 55):** Dari 68 kegagalan aktual pada data uji, model berhasil mendeteksi **55 kasus (Recall 80,88%)** sehingga teknisi dapat bertindak sebelum mesin rusak mendadak.
- **False Negative (FN = 13):** Sebanyak 13 kasus kegagalan tidak terdeteksi oleh batas default 50% (termasuk kasus kegagalan acak *RNF* yang memang tidak bergantung pada sensor fisik).
- **False Positive (FP = 55):** Terdapat 55 alarm peringatan pada mesin yang sebenarnya masih normal. Angka ini jauh lebih terkendali dibandingkan *baseline* Logistic Regression yang menghasilkan **339 alarm palsu** (`Precision` hanya 14,18%).
- **Feature Importance Gradient Boosting:** Tiga fitur mekanis mendominasi prediksi yaitu **Torsi** (`35,34%`), **Kecepatan Putar** (`31,61%`), dan **Keausan Alat** (`25,88%`), diikuti **Suhu Udara** (`5,10%`), **Suhu Proses** (`1,81%`), dan **Tipe Mesin** (`0,27%`).

Visualisasi lengkap tersimpan dan ditampilkan langsung pada Seksi `02 / 03` di halaman utama `/` serta pada halaman `/evaluasi/` melalui `predictor/static/predictor/confusion_matrix.png` dan `predictor/static/predictor/feature_importance.png`.

---

## Cara menjalankan

1. **Siapkan virtual environment & instal dependensi:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Latih ulang & evaluasi model (opsional, artefak sudah tersedia di `artifacts/`):**
   ```bash
   python ml/train.py
   ```
3. **Jalankan migrasi database & verifikasi sistem:**
   ```bash
   python manage.py check
   python manage.py migrate
   python manage.py test
   ```
4. **Jalankan server web Django:**
   ```bash
   python manage.py runserver
   ```
5. Buka browser ke `http://127.0.0.1:8000/` untuk halaman prediksi, dan `http://127.0.0.1:8000/evaluasi/` untuk halaman evaluasi model.

---

## Refleksi singkat

- **Apa yang berhasil:** Pendekatan *Gradient Boosting* dengan pembobotan sampel seimbang berhasil menangkap interaksi non-linear antar parameter mekanis (seperti kombinasi torsi tinggi, kecepatan putar ekstrem, dan keausan alat tinggi) sehingga mencapai **ROC-AUC 96,01%** dan menekan alarm palsu lebih dari 6 kali lipat dibanding regresi logistik linear (55 FP vs 339 FP). Seluruh alur dari pelatihan bebas kebocoran hingga antarmuka Django berjalan teruji.
- **Keterbatasan:**
  1. **Sifat Data Sintetis:** Dataset AI4I 2020 merupakan simulasi proses milling industri, bukan log sensor pabrik riil yang memiliki derau perangkat keras (*sensor drift* atau *missing telemetry*).
  2. **Ketidakseimbangan Kelas Ekstrem (3,39%):** Meski *Recall* mencapai 80,88%, *Precision* berada di angka 50,00% karena masih ada 55 alarm palsu dan 13 kasus gagal lolos (sebagian disebabkan mode kegagalan acak *RNF* yang secara stokastik tidak bisa diprediksi dari sensor).
  3. **Input Snapshot Tunggal:** Aplikasi saat ini mengevaluasi kondisi pada satu titik waktu, belum membaca deret waktu (*time-series*) laju kenaikan keausan atau suhu.
- **Rencana perbaikan ke depan:** Melakukan *threshold tuning* berbasis biaya (*cost-sensitive threshold*) agar rasio False Positive vs False Negative dapat disesuaikan dengan biaya downtime pabrik, menambahkan interpretasi lokal per prediksi (misalnya **SHAP**), serta menghubungkan aplikasi ke aliran data sensor IoT/MQTT secara real-time untuk mencatat riwayat inspeksi otomatis di database.

---

## Link Video Presentasi

[TEMPEL_LINK_GOOGLE_DRIVE_ATAU_YOUTUBE_UNLISTED_DI_SINI]
