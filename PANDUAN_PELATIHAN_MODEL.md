# PANDUAN PELATIHAN MODEL & PEMBACAAN HASIL (FASE 2)
## Evaluasi Leave-One-Subject-Out (LOSO): Fitur Mentah (`raw_*`) vs Terkalibrasi (`cal_*`)

Dokumen ini memandu Anda menjalankan eksperimen pelatihan dan evaluasi model Machine Learning menggunakan skrip [`src/05_train_models.py`](src/05_train_models.py), serta menjelaskan cara membaca setiap file luaran (*artifacts*) untuk kebutuhan analisis hasil penelitian/skripsi.

---

## 1. Tujuan & Alur Eksperimen Fase 2

Eksperimen ini dirancang untuk menjawab pertanyaan inti penelitian:
> *"Apakah penambahan kalibrasi postur netral 30 detik per pengguna (`cal_*`) secara signifikan meningkatkan akurasi dan ketahanan klasifikasi 4 kelas postur dibandingkan fitur geometris mentah (`raw_*`)?"*

### Model yang Dibandingkan
Seluruh model dijalankan dengan konfigurasi terpusat pada bagian `classification` di [`config/settings.yaml`](config/settings.yaml):
1. **Rule-Based Baseline (`rule_based`)**: Aturan ambang geometris berjenjang; fitur lateral bertanda (`shoulder_angle_deg` dan `nose_shoulder_hoffset_norm`) memakai nilai absolut $|\cdot|$ agar kemiringan kiri & kanan simetris.
2. **Random Forest (`random_forest`)**: `n_estimators=200`, `max_depth=15`, `min_samples_leaf=5`, `class_weight="balanced"`.
3. **Support Vector Machine (`svm`)**: Kernel RBF (`C=1.0`, `gamma="scale"`, `class_weight="balanced"`).
4. **Multi-Layer Perceptron (`mlp`)**: Jaringan saraf tiruan (`hidden_layer_sizes=(64, 32)`, `activation="relu"`, `early_stopping=True`).

### Protokol Validasi Anti-Leakage (20-Fold LOSO)
* Dataset sumber hanya berasal dari kohort `dev`:
  * [`data/processed_csv/dataset_features_raw_dev.csv`](data/processed_csv/dataset_features_raw_dev.csv)
  * [`data/processed_csv/dataset_features_calibrated_dev.csv`](data/processed_csv/dataset_features_calibrated_dev.csv)
* Pengelompokan menggunakan `LeaveOneGroupOut` berdasarkan `participant_id` (20 lipatan/fold). Pada setiap fold, **19 partisipan** dipakai untuk melatih model dan **1 partisipan** menjadi subjek uji yang benar-benar asing bagi model.
* *Feature scaling* (`StandardScaler`) di-*fit* **hanya di dalam lipatan latih** tiap fold sehingga tidak ada kebocoran statistik (*data leakage*) dari partisipan uji.

---

## 2. Cara Menjalankan Skrip Pelatihan

### Langkah 1: Verifikasi Kesiapan Dataset & Pustaka ML (Tanpa Melatih)
Jalankan perintah ini terlebih dahulu untuk memastikan jumlah partisipan, kelengkapan fitur, dan sinkronisasi `raw` vs `calibrated` sudah sehat:
```powershell
.\.venv\Scripts\python.exe src/05_train_models.py --check-only
```
Pastikan muncul status **`SIAP DIJALANKAN`** dengan 20 partisipan dan 45.189 frame valid.

### Langkah 2: Jalankan Eksperimen Pelatihan & Evaluasi Penuh
Jalankan perintah utama berikut dari root proyek:
```powershell
.\.venv\Scripts\python.exe src/05_train_models.py
```
Perintah ini akan otomatis:
1. Menjalankan 20-fold LOSO untuk keempat model pada skenario `raw` maupun `calibrated` (total $2 \times 4 \times 20 = 160$ evaluasi fold).
2. Menghitung selisih peningkatan ($\Delta = \text{Calibrated} - \text{Raw}$) dan uji signifikansi statistik berpasangan (*Wilcoxon signed-rank* & *paired t-test*).
3. Melatih model final pada seluruh kohort `dev` dan menyimpan model ke `models/classifiers/`.
4. Membuat seluruh laporan (`.md`, `.csv`, `.json`) dan grafik visualisasi (`.png`) di `results/classification_reports/`.

### Opsi Tambahan CLI
* **Menjalankan skenario tertentu saja** (`raw` atau `calibrated`):
  ```powershell
  .\.venv\Scripts\python.exe src/05_train_models.py --feature-set calibrated
  ```
* **Menjalankan model tertentu saja** (misal hanya `random_forest` dan `svm`):
  ```powershell
  .\.venv\Scripts\python.exe src/05_train_models.py --models random_forest svm
  ```
* **Menjalankan cepat tanpa grafik PNG atau tanpa menyimpan model**:
  ```powershell
  .\.venv\Scripts\python.exe src/05_train_models.py --no-plots --no-save-models
  ```
* **Evaluasi akhir satu kali pada kohort `holdout`** (hanya bila data `holdout` sudah tersedia):
  ```powershell
  .\.venv\Scripts\python.exe src/05_train_models.py --evaluate-holdout
  ```

---

## 3. Daftar File Hasil Eksekusi (Output Artefak)

Setelah eksekusi selesai, seluruh hasil akan tersimpan rapi di dua direktori berikut:

### A. Laporan & Visualisasi (`results/classification_reports/`)
| Nama File | Format | Isi & Kegunaan |
|---|---|---|
| `loso_evaluation_report.md` | Markdown | **Laporan utama siap baca**. Berisi tabel perbandingan `raw` vs `calibrated`, metrik per kelas, dan ringkasan model terbaik. |
| `loso_evaluation_report_<timestamp>.md` | Markdown | Salinan arsip laporan ber-timestamp agar riwayat eksperimen tidak tertimpa jika konfigurasi diubah. |
| `loso_model_comparison.csv` | CSV | Tabel ringkasan seluruh metrik agregat (Subject Mean ± SD, Median/IQR, Pooled OOF, F1 per kelas, waktu latih) untuk diolah ke Excel/LaTeX. |
| `loso_per_participant_metrics.csv` | CSV | Skor akurasi, Macro-F1, dan F1 tiap kelas **untuk masing-masing dari 20 partisipan** (P001–P040). |
| `loso_evaluation_summary.json` | JSON | Data mentah terstruktur lengkap termasuk matriks kebingungan $4 \times 4$ dan nilai p uji statistik. |
| `loso_comparison_chart.png` | PNG | Grafik batang berdampingan (*grouped bar chart*) perbandingan Macro-F1 & Akurasi antara `Raw` vs `Calibrated` beserta *error bar* SD. |
| `confusion_matrix_<fset>_<model>.png` | PNG | Heatmap Confusion Matrix $4 \times 4$ (jumlah frame & persentase baris) untuk masing-masing model dan skenario fitur. |

### B. Bundel Model Terlatih (`models/classifiers/`)
| Nama File | Isi |
|---|---|
| `<feature_set>_<model>.joblib` | Bundel berisi objek `Pipeline` (`scaler` + `clf`), daftar kolom fitur, daftar kelas, dan hash konfigurasi (`config_sha256`). |
| `best_model_calibrated.joblib` | Salinan model dengan **Subject Mean Macro-F1 tertinggi** pada skenario `calibrated` (kandidat utama untuk integrasi ke `src/04_realtime_app.py`). |
| `best_model_raw.joblib` | Salinan model terbaik pada skenario `raw`. |

---

## 4. Panduan Membaca & Menganalisis Hasil untuk Laporan/Skripsi

### 4.1. Mengapa Ada "Subject-Level Mean ± SD" dan "Pooled OOF"?
* **Subject-Level Mean ± SD (METRIK UTAMA)**: Dihitung dengan mencari akurasi/Macro-F1 pada masing-masing dari 20 partisipan uji terlebih dahulu, lalu merata-ratakan ke-20 angka tersebut ($\mu \pm \sigma$). Ini adalah metrik paling sah secara metodologis karena **unit pengamatan independen penelitian adalah partisipan**, bukan frame individual (frame berurutan 15 fps dalam 1 rekaman memiliki autokorelasi temporal tinggi).
* **Pooled OOF (Out-of-Fold)**: Dihitung dengan menggabungkan seluruh 45.189 prediksi frame uji sekaligus. Berguna sebagai metrik pelengkap dan dasar menyusun Confusion Matrix global.

### 4.2. Membaca Tabel Komparasi Utama (`raw` vs `calibrated`)
Fokus pada 3 indikator kunci di Bagian 1 laporan Markdown:
1. **Kolom `Δ Macro-F1` dan `Δ Acc`**: Menunjukkan seberapa besar peningkatan performa rata-rata antar-subjek setelah menerapkan kalibrasi 30 detik. Nilai positif ($+$) membuktikan bahwa normalisasi terhadap postur netral individu berhasil meredam variasi anatomi dan jarak kamera antar-pengguna.
2. **Kolom `Subjek Membaik (F1)`** (misal `17/20`): Menunjukkan konsistensi manfaat kalibrasi. Jika mayoritas subjek mengalami kenaikan F1, efek kalibrasi bersifat merata dan bukan sekadar kebetulan pada 1–2 orang.
3. **Kolom `Wilcoxon p (F1)`**: Nilai *p-value* dari uji non-parametrik berpasangan (*Wilcoxon signed-rank test*) antar-20 partisipan. Jika $p < 0.05$, peningkatan kinerja akibat kalibrasi terbukti **signifikan secara statistik**.

### 4.3. Membaca Confusion Matrix $4 \times 4$
* **Diagonal Utama** (kiri-atas ke kanan-bawah): Persentase prediksi benar (*recall*) per kelas (`tegak`, `kepala_maju`, `membungkuk`, `miring`).
* **Sel di Luar Diagonal**: Pola kesalahan model. Perhatikan khususnya apakah:
  * `kepala_maju` dan `membungkuk` saling tertukar (wajar secara biomekanik karena keduanya menurunkan jarak vertikal hidung-bahu, sehingga fitur `cal_ear_shoulder_width_ratio` dan `cal_ear_shoulder_vdist_norm` berperan membedakannya).
  * `tegak` keliru terprediksi sebagai `kepala_maju` pada fitur `raw_*`, lalu kesalahan ini berkurang drastis pada fitur `cal_*`.

### 4.4. Menganalisis Variasi Antar-Partisipan (`loso_per_participant_metrics.csv`)
Buka file CSV ini untuk mengidentifikasi partisipan *outlier* (misalnya partisipan dengan akurasi jauh lebih rendah pada fitur `raw`, lalu melonjak setelah dikalibrasi; atau partisipan `P004` / `P012` dengan karakteristik pose tertentu). Ini sangat kuat dijadikan bahan diskusi studi kasus di bab pembahasan skripsi.

---

## 5. Template Pencatatan Ringkas Hasil Eksekusi

Setelah menjalankan `python src/05_train_models.py`, buka [`results/classification_reports/loso_evaluation_report.md`](results/classification_reports/loso_evaluation_report.md) dan catat ringkasan temuan eksperimen Anda ke tabel berikut:

| Model | Raw Subject Acc (Mean ± SD) | Calibrated Subject Acc (Mean ± SD) | Δ Acc | Raw Subject Macro-F1 (Mean ± SD) | Calibrated Subject Macro-F1 (Mean ± SD) | Δ Macro-F1 | Subjek Membaik | Wilcoxon p (F1) |
|---|---|---|---|---|---|---|---|---|
| **Rule-Based Baseline** | `...% ± ...%` | `...% ± ...%` | `...%` | `...% ± ...%` | `...% ± ...%` | `...%` | `.../20` | `...` |
| **Random Forest** | `...% ± ...%` | `...% ± ...%` | `...%` | `...% ± ...%` | `...% ± ...%` | `...%` | `.../20` | `...` |
| **SVM (RBF)** | `...% ± ...%` | `...% ± ...%` | `...%` | `...% ± ...%` | `...% ± ...%` | `...%` | `.../20` | `...` |
| **MLP Neural Net** | `...% ± ...%` | `...% ± ...%` | `...%` | `...% ± ...%` | `...% ± ...%` | `...%` | `.../20` | `...` |

**Catatan Ringkas Pasca-Eksekusi:**
* **Model Terbaik (Calibrated):** `...` (Subject Macro-F1 = `...%`, file: `models/classifiers/best_model_calibrated.joblib`)
* **Kesimpulan Hipotesis Kalibrasi:** `...`
* **Pasangan Kelas Paling Sering Tertukar:** `...`
