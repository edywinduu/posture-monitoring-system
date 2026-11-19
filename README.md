# Sistem Klasifikasi & Pemantauan Postur Kerja Laptop

Implementasi lengkap *pipeline* penelitian dan aplikasi web real-time untuk mengklasifikasikan **4 kelas postur tubuh bagian atas** (`tegak`, `kepala_maju`, `membungkuk`, `miring`) menggunakan **5 fitur geometris MediaPipe Pose**, dengan evaluasi dampak kalibrasi netral per pengguna pada skema **Leave-One-Subject-Out (LOSO)** 20 partisipan (45.189 frame valid).

> **Topik Penelitian:** *Pengaruh Kalibrasi Per Pengguna terhadap Kinerja Klasifikasi Postur Tubuh Bagian Atas Pengguna Laptop Berbasis Fitur Geometris MediaPipe Pose.*

---

## 1. Alur Lengkap Proyek (End-to-End Pipeline)

```text
[1. Akuisisi Data] ──▶ [2. Validasi & Rebuild] ──▶ [3. Latih & Evaluasi LOSO] ──▶ [4. Aplikasi Web Real-Time]
  Webcam / Video /        data/staging/ ──▶            RAW vs CALIBRATED            Kalibrasi 10s -> Klasifikasi
  Web Recorder             data/processed_csv/          (4 Model, 20-Fold)          -> Peringatan "Biip" -> Ekspor JSON
```

1. **Tahap 1 — Akuisisi Data & Ekstraksi Fitur**
   * Mendukung 3 jalur perekaman: **Mode A** Webcam OpenCV (`src/01_collect_data.py`), **Mode B** Video 4 kelas (`src/02_extract_features.py`), dan **Web Recorder** (`web/server.py`, dengan skrip migrasi skema `scripts/migrate_1_0_0_to_1_1_0.py` ke `schema_version 1.1.0`).
   * Protokol dataset penelitian menggunakan **kalibrasi netral 30 detik** (`median` + kontrol stabilitas `MAD`) yang dipisahkan secara ketat dari sampel berlabel untuk mencegah kebocoran data (*data leakage*).
2. **Tahap 2 — Audit, Validasi, & Pembangunan Dataset Final**
   * Data sementara berada di `data/staging/` hingga lulus seluruh aturan validasi (`utils/validation.py`, `src/03_validate_dataset.py`).
   * Hanya sesi berstatus `finalized` (saat ini **20 partisipan, 45.189 frame**) yang digabungkan secara idempoten menjadi `dataset_features_raw.csv` dan `dataset_features_calibrated.csv` di `data/processed_csv/`.
3. **Tahap 3 — Pelatihan Model & Evaluasi 20-Fold LOSO (`src/05_train_models.py`)**
   * Membandingkan skenario fitur **Mentah (`raw_*`)** vs **Terkalibrasi (`cal_*`)** pada 4 model dengan *StandardScaler* yang di-*fit* khusus pada data latih per fold:
     * **Rule-Based Baseline**, **Random Forest**, **SVM (RBF)**, dan **MLP Neural Net**.
   * Seluruh artefak model (`.joblib`) disimpan ke `models/classifiers/` dan laporan metrik ke `results/classification_reports/loso_evaluation_report.md`.
4. **Tahap 4 — Aplikasi Web Pemantauan Real-Time & Pelacakan Perilaku (`web/demo/`)**
   * Berjalan lewat `web/demo/demo_server.py` (atau rute `/demo/` pada `web/server.py`) menggunakan MediaPipe Pose di browser + inferensi server `.joblib`.
   * **Alur aplikasi:** Izin kamera → **kalibrasi netral 10 detik** (didahului hitung mundur 3 detik, minimal 80 frame valid) → inisialisasi sesi (`startSession()`) → klasifikasi real-time dengan peringatan visual & suara **"biip"** → akumulasi metrik perilaku in-memory (`SessionTracker`) → rekap & **Unduh JSON** (`finishSession()` / `POST /api/demo/session-summary`).

---

## 2. Ringkasan Hasil Evaluasi 20-Fold LOSO

Evaluasi utama memakai rata-rata per partisipan (**Subject-Level Mean ± SD**, *scaler* bebas kebocoran data):

| Model | F1 `raw` (Mean±SD) | F1 `calibrated` (Mean±SD) | Δ Macro-F1 | Akurasi `calibrated` | Artefak Terbaik |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Rule-Based Baseline** | 62.58% ± 23.56% | **73.15% ± 20.55%** | **+10.57%** | **77.42% ± 17.88%** | `best_model_calibrated.joblib` |
| **MLP Neural Net** | 63.21% ± 24.15% | 71.09% ± 22.59% | +7.88% | 74.34% ± 21.42% | `calibrated_mlp.joblib` |
| **Random Forest** | **63.56% ± 23.64%** | 70.48% ± 21.02% | +6.92% | 74.42% ± 19.88% | `best_model_raw.joblib` |
| **SVM (RBF)** | 63.10% ± 21.06% | 69.89% ± 19.00% | +6.79% | 74.44% ± 17.57% | `calibrated_svm.joblib` |

> Kalibrasi individual terbukti menaikkan performa klasifikasi di **seluruh model** (+6.79% hingga +10.57% Macro-F1). Laporan per kelas dan statistik Wilcoxon lengkap tersimpan di `results/classification_reports/loso_evaluation_report.md`.

---

## 3. Instalasi & Perintah Cepat (Quick Start)

Prasyarat: **Python 3.12 (64-bit)** pada Windows dan file model MediaPipe di `models/mediapipe/pose_landmarker_full.task`.

```powershell
# 1. Buat & pasang dependensi pada virtual environment (.venv)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Unduh model MediaPipe PoseLandmarker (jika belum ada)
New-Item -ItemType Directory -Force models\mediapipe | Out-Null
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task" `
  -OutFile "models\mediapipe\pose_landmarker_full.task"

# 3. Jalankan unit test (62 pengujian otomatis)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Jalankan web pemantauan postur real-time (Sikap · port 8001)
.\.venv\Scripts\python.exe web/demo/demo_server.py --port 8001
```

### Perintah Pipeline Lainnya (Berdasarkan Tahap)

```powershell
# Tahap 1: Perekaman dataset (Mode A Webcam / Mode B Video / Web Recorder)
.\.venv\Scripts\python.exe src/01_collect_data.py --participant P001 --session S001
.\.venv\Scripts\python.exe src/02_extract_features.py --all --session S001
.\.venv\Scripts\python.exe web/server.py --port 8000

# Tahap 2: Audit manifest, validasi, & bangun ulang dataset gabungan
.\.venv\Scripts\python.exe src/03_validate_dataset.py --list-sessions
.\.venv\Scripts\python.exe src/03_validate_dataset.py --rebuild

# Tahap 3: Latih ulang seluruh model & buat laporan evaluasi 20-fold LOSO
.\.venv\Scripts\python.exe src/05_train_models.py
```

---

## 4. Ringkasan 5 Fitur Geometris & Kalibrasi

Sistem mengekstrak 5 landmark MediaPipe Pose (`NOSE`, `LEFT_EAR`, `RIGHT_EAR`, `LEFT_SHOULDER`, `RIGHT_SHOULDER`) menjadi 5 fitur tak terikat skala jarak menggunakan lebar bahu ($\text{SW}$):

| Fitur (`<f>`) | Definisi Mentah (`raw_<f>`) | Metode Kalibrasi (`cal_<f>`) |
| :--- | :--- | :--- |
| `nose_shoulder_vdist_norm` | Jarak vertikal hidung ke titik tengah bahu / $\text{SW}$ | Rasio: $\text{raw} / r_f$ |
| `nose_shoulder_hoffset_norm` | Pergeseran horizontal hidung ke titik tengah bahu / $\text{SW}$ | Selisih: $\text{raw} - r_f$ |
| `ear_shoulder_width_ratio` | Jarak antartelinga / $\text{SW}$ | Rasio: $\text{raw} / r_f$ |
| `shoulder_angle_deg` | Sudut kemiringan garis bahu ($^\circ$) | Selisih: $\text{raw} - r_f$ |
| `ear_shoulder_vdist_norm` | Jarak vertikal titik tengah telinga ke bahu / $\text{SW}$ | Selisih: $\text{raw} - r_f$ |

Nilai referensi $r_f$ dihitung dari **median** frame kalibrasi netral valid, sehingga menjaga privasi dan menghindari ketergantungan bentuk tubuh antar-pengguna.

---

## 5. Format Output JSON Sesi Web (`SessionTracker`)

Saat pengguna menyelesaikan pemantauan melalui tombol **Akhiri sesi** di web demo, `finishSession()` merangkum metrik perilaku in-memory ke `results/logs/sessions/<session_id>.json` (dan siap diunduh lewat tombol **Unduh JSON**):

```json
{
  "session_id": "<uuid-atau-ses_timestamp>",
  "start_time": "<ISO-8601>",
  "end_time": "<ISO-8601>",
  "total_duration_seconds": 120,
  "calibration_baseline": { "nose_shoulder_vdist_norm": 0.52, "...": "..." },
  "behavioral_summary": {
    "distribution_seconds": { "tegak": 90, "kepala_maju": 15, "membungkuk": 10, "miring": 5 },
    "distribution_percentage": { "tegak": 75.0, "kepala_maju": 12.5, "membungkuk": 8.33, "miring": 4.17 },
    "total_transitions": 4,
    "max_consecutive_bad_posture_sec": 12,
    "average_confidence": 0.842,
    "average_confidence_per_class": { "tegak": 0.88, "kepala_maju": 0.79, "membungkuk": 0.76, "miring": 0.85 }
  }
}
```

---

## 6. Struktur Direktori Utama

```text
posture-monitoring-system/
├── config/settings.yaml                  # Konfigurasi terpusat (ambang, durasi, FPS, hyperparameter model)
├── data/
│   ├── raw_videos/                       # Video input Mode B per partisipan (diabaikan Git)
│   ├── staging/                          # Buffer sementara sesi sebelum validasi lulus (diabaikan Git)
│   ├── processed_csv/                    # CSV per partisipan + dataset gabungan final
│   └── manifests/sessions/               # Manifest JSON status & checksum per sesi
├── models/
│   ├── mediapipe/                        # Bundel MediaPipe PoseLandmarker (.task)
│   └── classifiers/                      # Artefak model terlatih (.joblib) & best_model_*.joblib
├── results/
│   ├── classification_reports/           # Laporan evaluasi LOSO (.md, .json) & grafik perbandingan
│   ├── validation_reports/               # Laporan audit & validasi dataset
│   └── logs/sessions/                    # Rekapan JSON sesi pemantauan web real-time
├── scripts/migrate_1_0_0_to_1_1_0.py     # Skrip migrasi dataset & frame skema 1.0.0 -> 1.1.0
├── src/
│   ├── 01_collect_data.py                # Mode A: Perekaman dataset webcam (OpenCV)
│   ├── 02_extract_features.py            # Mode B: Ekstraksi fitur dari video
│   ├── 03_validate_dataset.py            # Validasi sesi, finalisasi, & rebuild dataset
│   ├── 04_realtime_app.py                # Aplikasi CLI/OpenCV inspeksi geometri real-time
│   └── 05_train_models.py                # Pelatihan & evaluasi 20-fold LOSO (RAW vs CALIBRATED)
├── utils/                                # Modul inti: geometry, calibration, classification, session, validation
├── web/
│   ├── server.py                         # Server perekaman data web (port 8000) & integrasi rute /demo/
│   └── demo/                             # Web pemantauan postur real-time (Sikap, port 8001)
├── tests/                                # 62 unit test otomatis (sintetis, terisolasi di tmp_path)
├── AUDIT.md                              # Catatan audit lengkap 28 sesi & pemulihan dataset
├── PANDUAN_PENGAMBILAN_DATA.md           # Protokol perekaman data partisipan
└── PANDUAN_PELATIHAN_MODEL.md            # Panduan pelatihan model & eksperimen LOSO
```

---

## 7. Dokumen Rujukan Lainnya

* [AUDIT.md](AUDIT.md) — Laporan audit 28 sesi rekaman, penyesuaian toleransi, dan finalisasi ke 20 partisipan.
* [PANDUAN_PELATIHAN_MODEL.md](PANDUAN_PELATIHAN_MODEL.md) — Panduan eksperimen ML & pembacaan evaluasi LOSO.
* [PANDUAN_PENGAMBILAN_DATA.md](PANDUAN_PENGAMBILAN_DATA.md) — Protokol perekaman partisipan.
* [web/demo/README.md](web/demo/README.md) — Dokumentasi teknis web pemantauan real-time (`Sikap`).
* [results/classification_reports/loso_evaluation_report.md](results/classification_reports/loso_evaluation_report.md) — Laporan lengkap metrik LOSO.
