# System Design & Architecture Specification
## Posture Monitoring & Classification Research System

> Dokumen spesifikasi arsitektur dan sistem desain ini dirancang sebagai acuan teknis (*System Design Document / Context Specification*) bagi agen kecerdasan buatan (*AI Planner*) maupun pengembang manusia untuk memahami arsitektur, kontrak data, alur proses, dan fondasi matematis dari proyek ini.

---

## 1. Ringkasan Eksekutif & Konteks Penelitian

### 1.1. Judul & Fokus Penelitian
* **Judul Penelitian**: *“Pengaruh Kalibrasi Per Pengguna terhadap Kinerja Klasifikasi Postur Tubuh Bagian Atas Pengguna Laptop Berbasis Fitur Geometris MediaPipe Pose.”*
* **Fokus Utama**: Menilai apakah penambahan fase kalibrasi netral individual per pengguna (30 detik) secara signifikan meningkatkan akurasi dan ketahanan (*robustness*) model Machine Learning dalam mendeteksi postur kerja laptop yang buruk dibandingkan hanya menggunakan fitur mentah tanpa kalibrasi.
* **Protokol Evaluasi Target**: **Leave-One-Subject-Out (LOSO) Cross-Validation**, di mana data dari 1 partisipan dijadikan data uji (*test set*) dan seluruh partisipan lainnya dijadikan data latih (*training set*). Hal ini mensyaratkan tidak boleh ada kebocoran informasi (*data leakage*) antar partisipan maupun antar sesi.

### 1.2. Empat Kelas Postur Target
| No | Kelas Target | Label String | Definisi Postur & Karakteristik Visual |
| :---: | :--- | :--- | :--- |
| 1 | **Tegak** | `tegak` | Postur duduk ergonomis ideal. Punggung tegak wajar bersandar, bahu simetris rileks, pandangan mata lurus horizontal ke layar laptop. |
| 2 | **Kepala Maju** | `kepala_maju` | *Forward Head Posture* (FHP). Leher dan kepala condong menjulur ke depan mendekati layar, titik hidung bergeser ke bawah/depan sementara posisi garis bahu tetap di belakang. |
| 3 | **Membungkuk** | `membungkuk` | *Slouching / Kyphosis*. Tulang belakang melengkung ke depan, bahu melorot ke bawah, jarak vertikal antara hidung/telinga ke garis bahu merosot tajam. |
| 4 | **Miring** | `miring` | Postur asimetris lateral (*Lateral Tilt / Leaning*). Tubuh condong miring ke salah satu sisi (kiri/kanan), menyebabkan sudut kemiringan garis bahu menyimpang signifikan dari horizontal ($0^\circ$). |

*(Catatan: Fase Kalibrasi berdurasi 30 detik berposisi duduk tegak netral, namun secara ketat **Bukan** merupakan sampel kelas berlabel).*

---

## 2. Arsitektur Tingkat Tinggi & Aliran Data (*Data Flow*)

Sistem dirancang modular dengan pemisahan tegas antara akuisisi, rekayasa fitur (*feature engineering*), kalibrasi, *staging*, dan validasi.

```mermaid
flowchart TD
    subgraph INPUT ["Sumber Input"]
        WA["Mode A: Webcam Real-time\n(OpenCV GUI State Machine)"]
        WB["Mode B: 4 File Video per Subjek\n(tegak, kepala_maju, membungkuk, miring)"]
    end

    subgraph ENGINE ["Vision & Feature Engine"]
        MP["MediaPipe PoseLandmarker (Tasks API)\nEkstraksi 5 Landmark Kunci\n(NOSE, L/R EAR, L/R SHOULDER)"]
        GEO["Geometrical Feature Calculator\n(utils/geometry.py)\nEkstraksi 5 Fitur Mentah Terstandar"]
        VAL_F["Frame Quality Gatekeeper\n(Visibilitas >= 0.5, SW >= 30px, In-Frame)"]
    end

    subgraph STAGING ["Staging & Calibration Isolation"]
        STG["data/staging/<P_ID>/<S_ID>/\n• calibration_frames.csv\n• calibration_reference.json\n• features_raw.csv (staged)\n• diagnostic_all_frames.csv"]
        CALIB["Robust Calibration Engine\n(utils/calibration.py)\nMedian + MAD Baseline (30 Detik)"]
    end

    subgraph FINALIZATION ["Idempotent Finalization & Datasets"]
        MAN["Manifest Audit Trail\n(data/manifests/sessions/<P_ID>_<S_ID>.json)\nStatus: finalized"]
        PART_CSV["data/processed_csv/participants/<P_ID>/\n• features_raw.csv\n• features_calibrated.csv\n• calibration_reference.json"]
        REBUILD["Global Dataset Rebuilder (utils/session.py)"]
        DS_RAW["data/processed_csv/dataset_features_raw.csv"]
        DS_CAL["data/processed_csv/dataset_features_calibrated.csv"]
    end

    WA --> MP
    WB --> MP
    MP --> GEO
    GEO --> VAL_F
    VAL_F --> STG
    STG --> CALIB
    CALIB --> MAN
    MAN --> PART_CSV
    PART_CSV --> REBUILD
    REBUILD --> DS_RAW
    REBUILD --> DS_CAL
```

---

## 3. Spesifikasi Fitur Geometris & Rumus Matematis

### 3.1. Landmark Kunci MediaPipe
Hanya 5 landmark tubuh bagian atas yang digunakan (sesuai `mediapipe.tasks.python.vision.PoseLandmark`):
1. `NOSE` (Index 0)
2. `LEFT_EAR` (Index 7)
3. `RIGHT_EAR` (Index 8)
4. `LEFT_SHOULDER` (Index 11)
5. `RIGHT_SHOULDER` (Index 12)

Koordinat ternormalisasi $(x_{\text{norm}}, y_{\text{norm}}) \in [0, 1]^2$ dikonversi ke koordinat piksel sebelum operasi matematika:
$$x = x_{\text{norm}} \cdot W, \quad y = y_{\text{norm}} \cdot H$$
dengan titik $(0,0)$ berada di pojok kiri-atas frame.

### 3.2. Besaran Penunjang Geometri
* **Titik Tengah Bahu (*Shoulder Midpoint - SM*)**:
  $$\text{SM}_x = \frac{x_{\text{LS}} + x_{\text{RS}}}{2}, \quad \text{SM}_y = \frac{y_{\text{LS}} + y_{\text{RS}}}{2}$$
* **Lebar Bahu (*Shoulder Width - SW*)**: Digunakan sebagai faktor normalisasi skala jarak/kedalaman subjek:
  $$\text{SW} = \sqrt{(x_{\text{RS}} - x_{\text{LS}})^2 + (y_{\text{RS}} - y_{\text{LS}})^2}$$
  *(Ambang batas validitas: $\text{SW} \ge 30.0\text{ px}$).*
* **Titik Tengah Telinga (*Ear Midpoint - EM*) & Jarak Antar Telinga (*EW*)**:
  $$\text{EM}_y = \frac{y_{\text{LE}} + y_{\text{RE}}}{2}, \quad \text{EW} = \sqrt{(x_{\text{RE}} - x_{\text{LE}})^2 + (y_{\text{RE}} - y_{\text{LE}})^2}$$

### 3.3. Daftar 5 Fitur Geometris (`feature_version: 1.0.0`)
| No | Nama Fitur Basis (`<f>`) | Kolom Fitur Mentah (`raw_<f>`) | Rumus Fitur Mentah | Satuan Mentah | Transformasi Kalibrasi (`cal_<f>`) | Satuan Kalibrasi |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `nose_shoulder_vdist_norm` | `raw_nose_shoulder_vdist_norm` | $\frac{\text{SM}_y - y_{\text{NOSE}}}{\text{SW}}$ | Fraksi Lebar Bahu | **Rasio**: $\frac{\text{raw}}{r_f}$ | Rasio relatif terhadap netral ($1.0 = \text{netral}$) |
| 2 | `nose_shoulder_hoffset_norm` | `raw_nose_shoulder_hoffset_norm` | $\frac{x_{\text{NOSE}} - \text{SM}_x}{\text{SW}}$ | Fraksi Lebar Bahu | **Selisih**: $\text{raw} - r_f$ | Deviasi posisi ($0.0 = \text{netral}$) |
| 3 | `ear_shoulder_width_ratio` | `raw_ear_shoulder_width_ratio` | $\frac{\text{EW}}{\text{SW}}$ | Rasio Jarak | **Rasio**: $\frac{\text{raw}}{r_f}$ | Rasio relatif terhadap netral ($1.0 = \text{netral}$) |
| 4 | `shoulder_angle_deg` | `raw_shoulder_angle_deg` | $\operatorname{atan2}(y_A - y_B, x_B - x_A) \cdot \frac{180^\circ}{\pi}$ | Derajat ($^\circ$) | **Selisih**: $\text{raw} - r_f$ | Deviasi derajat sudut ($0^\circ = \text{netral}$) |
| 5 | `ear_shoulder_vdist_norm` | `raw_ear_shoulder_vdist_norm` | $\frac{\text{SM}_y - \text{EM}_y}{\text{SW}}$ | Fraksi Lebar Bahu | **Selisih**: $\text{raw} - r_f$ | Deviasi jarak ($0.0 = \text{netral}$) |

*(Keterangan: Sudut bahu dihitung dengan $A$ = bahu kiri-gambar, $B$ = bahu kanan-gambar. Positif jika bahu kanan-gambar terangkat lebih tinggi).*

---

## 4. Mekanisme Kalibrasi Per Pengguna (*Calibration Engine*)

### 4.1. Prinsip Isolasi & Anti-Leakage
1. **Bukan Model ML**: Kalibrasi adalah vektor referensi individual $r = [r_1, r_2, r_3, r_4, r_5]$ yang dihitung semata-mata dari fase tegak netral selama 30 detik pertama dari subjek bersangkutan.
2. **Karantina Informasi**: Nilai referensi $r$ dari partisipan $P_i$ hanya boleh digunakan untuk mentransformasikan sampel milik partisipan $P_i$ pada sesi $S_j$. Dilarang keras menggabungkan data kalibrasi lintas pengguna sebelum transformasi.

### 4.2. Statistik Robust: Median & MAD
Untuk mengatasi noise mikroskopis, kedipan kamera, atau gerakan bernapas ringan pada fase 30 detik:
* **Nilai Referensi ($r_f$)**:
  $$r_f = \operatorname{median}\left(\{x_{i,f} \mid i \in \text{frame kalibrasi valid}\}\right)$$
* **Tingkat Dispersi / Stabilitas ($\text{MAD}_f$)**:
  $$\text{MAD}_f = \operatorname{median}\left(\{|x_{i,f} - r_f|\}\right)$$

### 4.3. Kriteria Validitas Kalibrasi (Quality Gate)
Fase kalibrasi dinyatakan `PASSED` hanya jika memenuhi seluruh syarat (`config/settings.yaml`):
* Durasi aktif segmen kalibrasi $\ge 30.0$ detik.
* Jumlah frame valid $\ge 150$ frame (`min_valid_frames`).
* Rasio frame valid $\ge 0.70$ (`min_valid_ratio`).
* Nilai MAD setiap fitur tidak melampaui batas toleransi goyangan (`max_mad`).
* Untuk fitur transformasi rasio (`nose_shoulder_vdist_norm` dan `ear_shoulder_width_ratio`), nilai referensi $|r_f| \ge 0.10$ guna mencegah pembagian terhadap angka mendekati nol (*zero division defense*).

---

## 5. Kontrak Data & Skema CSV (`schema_version: 1.0.0`)

Satu baris CSV merepresentasikan **satu frame video** yang diproses. File mentah (`dataset_features_raw.csv`) dan terkalibrasi (`dataset_features_calibrated.csv`) memiliki relasi 1-ke-1 yang diikat secara presisi oleh `sample_id`.

Total kolom: **23 kolom** (18 Metadata + 5 Fitur Geometri).

### 5.1. Rincian Kolom Metadata (18 Kolom Pertama)
1. `participant_id`: String pseudonim regex `^P[0-9]{3}$` (contoh: `P001`).
2. `session_id`: String ID sesi regex `^S[0-9]{3}$` (contoh: `S001`).
3. `sample_id`: Kunci unik global `PXXX_SXXX_<label>_<source_mode>_F<idx>_<timestamp_ms>`.
4. `label`: Salah satu dari `tegak`, `kepala_maju`, `membungkuk`, `miring`.
5. `phase`: Nilai string `sample` (fase `calibration` dilarang masuk ke dataset berlabel final).
6. `frame_index`: Integer indeks frame berurutan dari sumber aslinya.
7. `timestamp_seconds`: Float waktu frame relatif terhadap awal segmen rekaman.
8. `source_mode`: String enum `webcam` atau `video`.
9. `source_video`: Nama file video (contoh: `tegak.mp4`) atau string kosong jika mode webcam.
10. `source_segment`: Identifier segmen (berguna untuk audit kebocoran data).
11. `frame_width`: Integer lebar frame piksel (contoh: 1280).
12. `frame_height`: Integer tinggi frame piksel (contoh: 720).
13. `schema_version`: String versi skema (contoh: `1.0.0`).
14. `feature_version`: String versi ekstraksi geometri (contoh: `1.0.0`).
15. `calibration_version`: String versi kalibrasi (contoh: `1.0.0`).
16. `landmark_quality`: Float visibilitas terendah di antara 5 landmark wajib ($0.0 - 1.0$).
17. `is_valid_frame`: Integer boolean ($1$ = valid, $0$ = tidak valid).
18. `ear_features_valid`: Integer boolean ($1$ = fitur telinga berhasil dihitung).

### 5.2. Rincian Kolom Fitur (5 Kolom Terakhir)
* **Dataset Fitur Mentah (`RAW_DATASET_COLUMNS`)**:
  `raw_nose_shoulder_vdist_norm`, `raw_nose_shoulder_hoffset_norm`, `raw_ear_shoulder_width_ratio`, `raw_shoulder_angle_deg`, `raw_ear_shoulder_vdist_norm`.
* **Dataset Fitur Terkalibrasi (`CAL_DATASET_COLUMNS`)**:
  `cal_nose_shoulder_vdist_norm`, `cal_nose_shoulder_hoffset_norm`, `cal_ear_shoulder_width_ratio`, `cal_shoulder_angle_deg`, `cal_ear_shoulder_vdist_norm`.

---

## 6. Pola Rekayasa Software (*Design Patterns & Engineering*)

Proyek ini dibangun dengan standar rekayasa perangkat lunak yang ketat untuk menjamin integritas data penelitian:

### 6.1. Atomic Writes & Crash-Resistant State Machine
* Semua berkas disk ditulis ke berkas sementara bertensi `.tmp_XXX` di direktori yang sama sebelum diganti secara atomik menggunakan pemanggilan sistem `os.replace()`.
* Jika komputer padam, proses terhenti (*crash*), atau pengguna membatalkan via `Ctrl+C`, berkas target tidak akan berada dalam status korup atau separuh tertulis.

### 6.2. Status Sesi (*Session Lifecycle*)
Sesi dikelola oleh file manifest `data/manifests/sessions/<P_ID>_<S_ID>.json`:
1. `in_progress`: Sesi sedang merekam atau mengekstrak frame.
2. `staged`: Data lengkap terkumpul di `data/staging/<P_ID>/<S_ID>/` menunggu validasi formal.
3. `finalized`: Sesi lolos uji integritas skema dan kalibrasi, lalu dipindahkan ke `data/processed_csv/participants/<P_ID>/`.
4. `validation_failed`: Sesi gagal uji kualitas; data staging dipertahankan untuk inspeksi diagnostik, tidak masuk ke dataset global.
5. `cancelled`: Sesi dibatalkan pengguna; data staging otomatis dibersihkan total (*cleanup*).

### 6.3. Idempotent Global Dataset Rebuild
* Dataset utama `dataset_features_raw.csv` dan `dataset_features_calibrated.csv` **TIDAK PERNAH** diperbarui menggunakan mode *append*.
* Setiap kali ada sesi baru yang difinalisasi, skrip membaca ulang seluruh manifest berstatus `finalized`, menggabungkan (*concatenate*) file CSV per-partisipan, dan menulis ulang dataset global secara atomik.
* Menjalankan proses berulang kali dengan parameter sama dijamin menghasilkan data bit-demi-bit yang konsisten tanpa risiko duplikasi baris (*idempotent*).

---

## 7. Struktur Modul & Fungsi Kode Sumber

```text
posture-monitoring-system/
├── config/
│   └── settings.yaml          # Single source of truth untuk konfigurasi & ambang batas
├── src/
│   ├── 01_collect_data.py     # Mode A: CLI GUI OpenCV interaktif untuk perekaman webcam
│   ├── 02_extract_features.py # Mode B: Batch video processing (4 file video per subjek)
│   ├── 03_validate_dataset.py # CLI pemeriksaan sesi, rebuild dataset, & laporan audit
│   └── 04_realtime_app.py     # Aplikasi demo HUD visualisasi sudut, offset, & status kalibrasi
├── utils/
│   ├── config.py              # Parser konfigurasi & penghitung SHA-256 settings.yaml
│   ├── schema.py              # Kontrak kolom, tipe data, dan daftar fitur
│   ├── pose_estimator.py      # Wrapper MediaPipe PoseLandmarker Tasks API (mode VIDEO)
│   ├── geometry.py            # Kalkulasi trigonometri & normalisasi fitur geometri
│   ├── calibration.py         # Robust median/MAD baseline & normalizer
│   ├── video_processing.py    # Sampler target FPS (15 fps) & pemisah segmen video
│   ├── session.py             # Atomic IO, state management, staging, & dataset compilation
│   ├── validation.py          # Pemeriksa integritas CSV, dtypes, distribusi kelas, & leakage
│   └── drawing.py             # Renderer overlay skeleton visual & HUD OpenCV
└── tests/                     # 50 Automated Pytest Suites (Geometry, Calibration, Pipeline, etc.)
```

---

## 8. Protokol Dua Mode Akuisisi Data

### 8.1. Mode A: Webcam Interaktif Langsung (`src/01_collect_data.py`)
* **Urutan Rekaman**:
  1. `Fase Kalibrasi`: Partisipan duduk tegak netral selama 30 detik (tekan `SPACE` untuk memulai setelah hitung mundur 3 detik).
  2. `Fase Sampel`: Berurutan merekam 4 kelas target (`tegak` $\rightarrow$ `kepala_maju` $\rightarrow$ `membungkuk` $\rightarrow$ `miring`), masing-masing berdurasi target 40 detik (minimal 30 detik).
* **Keyboard Control State Machine**:
  * `SPACE`: Mulai / Pause / Resume rekaman. (Durasi jeda tidak dihitung).
  * `R`: Rekam ulang kelas aktif saat ini. Baris sebelumnya di staging digantikan secara bersih.
  * `1`, `2`, `3`, `4`: Langsung lompat ke kelas tertentu untuk perekaman ulang parsial.
  * `C`: Ulangi fase kalibrasi 30 detik jika postur subjek goyang.
  * `F`: Finalisasi sesi (hanya aktif pada layar ringkasan akhir setelah seluruh kelas lengkap).
  * `ESC` / `Q`: Batalkan sesi dan hapus staging sementara.

### 8.2. Mode B: Ekstraksi Video Offline (`src/02_extract_features.py`)
Membaca direktori `data/raw_videos/<P_ID>/`:
* Wajib terdapat 4 file video: `tegak.mp4`, `kepala_maju.mp4`, `membungkuk.mp4`, `miring.mp4`.
* **Protokol Khusus `tegak.mp4`**:
  * Interval waktu $0.0 \le t < 30.0$ detik dialokasikan murni sebagai **Fase Kalibrasi**.
  * Interval waktu $t \ge 30.0$ detik diekstrak sebagai sampel berlabel kelas `tegak` (harus $\ge 30$ detik, sehingga total durasi video minimal 60 detik).
* Tiga file video lainnya masing-masing harus berdurasi minimal 30 detik dan langsung diekstrak sebagai sampel kelas terkait.

---

## 9. Petunjuk Bagi AI Planner / Developer untuk Tahap Klasifikasi (ML)

Bagi agen perencana AI (*AI Planner*) yang akan merancang arsitektur model klasifikasi berikutnya:

1. **Gunakan Fitur yang Tepat untuk Eksperimen Perbandingan**:
   * **Dataset Baseline (Tanpa Kalibrasi)**: Gunakan 5 kolom berprefiks `raw_*` dari `data/processed_csv/dataset_features_raw.csv`.
   * **Dataset Prosedur Usulan (Terkalibrasi)**: Gunakan 5 kolom berprefiks `cal_*` dari `data/processed_csv/dataset_features_calibrated.csv`.
2. **Skema Partisi Data Wajib**:
   * Evaluasi performa model (**SVM**, **Random Forest**, **MLP / Neural Network**) wajib menggunakan **Leave-One-Subject-Out (LOSO)** cross-validation dengan mengelompokkan data berdasarkan kolom `participant_id`.
   * **Jangan pernah melakukan random split biasa (misal K-Fold acak atau 80/20 random split)** karena frame-frame berdekatan dari subjek yang sama akan bocor ke set evaluasi (*spatial-temporal autocorrelation leak*).
3. **Metrik Evaluasi**:
   * Laporkan metrik per-subjek dan rata-rata makro: *Accuracy*, *Macro F1-Score*, *Precision*, *Recall*, serta *Confusion Matrix*.
   * Bandingkan secara statistik performa antara fitur `raw_*` vs `cal_*` untuk menguji signifikansi pengaruh kalibrasi per pengguna.
