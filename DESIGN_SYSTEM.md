# System Design & Architecture Specification
## Posture Monitoring & Classification Research System (`schema_version: 1.1.0`)

> Dokumen spesifikasi arsitektur dan sistem desain ini merupakan **sumber kebenaran tunggal (*Single Source of Truth*)** bagi agen kecerdasan buatan (*AI Planner*) maupun pengembang manusia untuk memahami arsitektur, kontrak data, alur proses, privasi, dan fondasi matematis dari proyek ini. Seluruh parameter operasional dikendalikan terpusat melalui [`config/settings.yaml`](config/settings.yaml).

---

## 1. Ringkasan Eksekutif & Konteks Penelitian

### 1.1. Judul & Fokus Penelitian
* **Judul Penelitian**: *“Pengaruh Kalibrasi Per Pengguna terhadap Kinerja Klasifikasi Postur Tubuh Bagian Atas Pengguna Laptop Berbasis Fitur Geometris MediaPipe Pose.”*
* **Fokus Utama**: Menilai apakah penambahan fase kalibrasi netral individual per pengguna (30 detik) secara signifikan meningkatkan akurasi dan ketahanan (*robustness*) model klasifikasi dalam mendeteksi postur kerja laptop dibandingkan hanya menggunakan fitur mentah tanpa kalibrasi (`raw_*` vs `cal_*`).
* **Model Pembanding**: Tiga model Machine Learning (**Random Forest**, **SVM**, **MLP**) ditambah **baseline aturan ambang (*rule-based threshold*)**.
* **Protokol Evaluasi Target**:
  1. **Kohort `dev`**: Digunakan untuk pengembangan, seleksi fitur/aturan, dan evaluasi silang **Leave-One-Subject-Out (LOSO) Cross-Validation** (pengelompokan wajib berdasarkan `participant_id`).
  2. **Kohort `holdout`**: Subjek terkunci yang sama sekali **tidak pernah** dipakai untuk memilih model, ambang aturan, maupun hiperparameter. Hanya dievaluasi pada tahap akhir pengujian generalisasi.

### 1.2. Empat Kelas Postur Target
| No | Kelas Target | Label String | Definisi Postur & Karakteristik Visual |
| :---: | :--- | :--- | :--- |
| 1 | **Tegak** | `tegak` | Postur duduk ergonomis ideal. Punggung tegak wajar bersandar, bahu simetris rileks, pandangan mata lurus horizontal ke layar laptop. |
| 2 | **Kepala Maju** | `kepala_maju` | *Forward Head Posture* (FHP). Leher dan kepala condong menjulur ke depan mendekati layar, rasio lebar telinga-bahu meningkat dan posisi vertikal hidung/telinga bergeser terhadap garis bahu. |
| 3 | **Membungkuk** | `membungkuk` | *Slouching / Kyphosis*. Tulang belakang melengkung ke depan, bahu melorot atau terangkat mendekati kepala sehingga jarak vertikal antara hidung/telinga ke garis bahu merosot tajam. |
| 4 | **Miring** | `miring` | Postur asimetris lateral (*Lateral Tilt / Leaning*). Tubuh condong miring ke salah satu sisi (kiri/kanan), menyebabkan sudut kemiringan garis bahu (`shoulder_angle_deg`) dan pergeseran horizontal hidung (`nose_shoulder_hoffset_norm`) menyimpang signifikan dari $0$. |

*(Catatan: Fase Kalibrasi berdurasi 30 detik berposisi duduk tegak netral dengan `phase = "calibration"` dan `label = ""`, serta secara ketat **BUKAN** merupakan sampel kelas berlabel).*

---

## 2. Arsitektur Tingkat Tinggi & Aliran Data (*Data Flow*)

Sistem dirancang modular dengan pemisahan tegas antara akuisisi, rekayasa fitur (*feature engineering*), kalibrasi, *staging* sementara, gerbang persetujuan (*consent gate*), dan finalisasi dataset per kohort.

```mermaid
flowchart TD
    subgraph INPUT ["Sumber Input & Metadata Non-PII"]
        META["participant_meta.json\n(jenis_kursi, tinggi_layar_relatif, posisi_duduk,\nmodel_laptop, consent_given=true)"]
        WA["Mode A: Webcam Real-time (src/01_collect_data.py)\n• Kalibrasi 30s (Pertama)\n• 4 Kelas Urutan Acak Ber-Seed (Target 40s, Min 30s)\n• Opsional: Multi-segmen berlabel condition_tag"]
        WB["Mode B: 4 Video per Subjek (src/02_extract_features.py)\n(tegak.mp4 >= 60s, lainnya >= 30s)\n• Hapus video mentah otomatis pasca-ekstraksi"]
    end

    subgraph ENGINE ["Vision & Feature Engine"]
        MP["MediaPipe PoseLandmarker (Tasks API - Mode VIDEO)\nEkstraksi 5 Landmark Kunci\n(NOSE, L/R EAR, L/R SHOULDER)"]
        GEO["Geometrical Feature Calculator (utils/geometry.py)\nEkstraksi 5 Fitur Mentah (feature_version 1.0.0)"]
        VAL_F["Frame Quality Gatekeeper\n(Visibilitas >= 0.5, Margin In-Frame >= 2%,\nSW >= 30px, EW >= 10px, require_ears=true)"]
    end

    subgraph STAGING ["Staging Sementara (Dibersihkan Pasca-Finalisasi)"]
        STG["data/staging/<PID>/<SID>/\n• calibration.csv (41 kolom diagnostik)\n• calibration_reference.json\n• class_<label>.csv (41 kolom diagnostik)\n• Dilarang menyimpan gambar/video"]
        CALIB["Robust Calibration Engine (utils/calibration.py)\nMedian + MAD Baseline (30s, >= 150 frame, rasio >= 0.70)"]
    end

    subgraph FINALIZATION ["Idempotent Finalization & Cohort Split"]
        MAN["Manifest Sesi (manifest_version 1.1.0)\ndata/manifests/sessions/<PID>_<SID>.json\nStatus: finalized | cohort: dev / holdout"]
        PART_CSV["data/processed_csv/participants/<PID>/<SID>/\n• features_raw.csv (25 kolom)\n• features_calibrated.csv (25 kolom)\n• calibration_reference.json\n• calibration_frames.csv (lokal, diabaikan Git)"]
        REBUILD["Global Dataset Rebuilder (utils/session.py)\n(Disjoint Cohort Check & Phase == 'sample' Gate)"]
        DS_DEV["Kohort Dev:\n• dataset_features_raw_dev.csv\n• dataset_features_calibrated_dev.csv"]
        DS_HOLD["Kohort Holdout:\n• dataset_features_raw_holdout.csv\n• dataset_features_calibrated_holdout.csv"]
    end

    META --> STG
    WA --> MP
    WB --> MP
    MP --> GEO
    GEO --> VAL_F
    VAL_F --> STG
    STG --> CALIB
    CALIB --> MAN
    MAN --> PART_CSV
    PART_CSV --> REBUILD
    REBUILD --> DS_DEV
    REBUILD --> DS_HOLD
```

---

## 3. Spesifikasi Fitur Geometris & Rumus Matematis (`feature_version: 1.0.0`)

### 3.1. Landmark Kunci MediaPipe & Kualitas Frame
Hanya 5 landmark tubuh bagian atas yang digunakan (`mediapipe.tasks.python.vision.PoseLandmark`):
1. `NOSE` (Index 0)
2. `LEFT_EAR` (Index 7)
3. `RIGHT_EAR` (Index 8)
4. `LEFT_SHOULDER` (Index 11)
5. `RIGHT_SHOULDER` (Index 12)

Koordinat ternormalisasi $(x_{\text{norm}}, y_{\text{norm}}) \in [0, 1]^2$ dikonversi ke koordinat piksel sebelum operasi matematika:
$$x = x_{\text{norm}} \cdot W, \quad y = y_{\text{norm}} \cdot H$$
dengan titik $(0,0)$ berada di pojok kiri-atas frame.

**Kriteria Kelayakan Frame (`landmarks` di [`config/settings.yaml`](config/settings.yaml))**:
* Visibilitas `NOSE`, `LEFT_SHOULDER`, `RIGHT_SHOULDER` wajib $\ge 0.50$ (`visibility_threshold`).
* Koordinat ternormalisasi ketiga landmark wajib berada di dalam batas margin frame $[0.02, 0.98]$ (`in_frame_margin_ratio: 0.02`).
* Lebar bahu piksel $\text{SW} \ge 30.0\text{ px}$ (`min_shoulder_width_px`).
* Karena `require_ears: true`, visibilitas `LEFT_EAR` dan `RIGHT_EAR` wajib $\ge 0.50$ dan jarak antar-telinga $\text{EW} \ge 10.0\text{ px}$ (`min_ear_width_px`).

### 3.2. Besaran Penunjang Geometri
* **Titik Tengah Bahu (*Shoulder Midpoint - SM*)**:
  $$\text{SM}_x = \frac{x_{\text{LS}} + x_{\text{RS}}}{2}, \quad \text{SM}_y = \frac{y_{\text{LS}} + y_{\text{RS}}}{2}$$
* **Lebar Bahu (*Shoulder Width - SW*)**:
  $$\text{SW} = \sqrt{(x_{\text{RS}} - x_{\text{LS}})^2 + (y_{\text{RS}} - y_{\text{LS}})^2}$$
* **Titik Tengah Telinga (*Ear Midpoint - EM*) & Jarak Antar Telinga (*EW*)**:
  $$\text{EM}_y = \frac{y_{\text{LE}} + y_{\text{RE}}}{2}, \quad \text{EW} = \sqrt{(x_{\text{RE}} - x_{\text{LE}})^2 + (y_{\text{RE}} - y_{\text{LE}})^2}$$

### 3.3. Daftar 5 Fitur Geometris Inti
| No | Nama Fitur Basis (`<f>`) | Kolom Fitur Mentah (`raw_<f>`) | Rumus Fitur Mentah | Satuan Mentah | Transformasi Kalibrasi (`cal_<f>`) | Satuan Kalibrasi |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `nose_shoulder_vdist_norm` | `raw_nose_shoulder_vdist_norm` | $\frac{\text{SM}_y - y_{\text{NOSE}}}{\text{SW}}$ | Fraksi Lebar Bahu | **Rasio**: $\frac{\text{raw}}{r_f}$ | Rasio relatif terhadap netral ($1.0 = \text{netral}$) |
| 2 | `nose_shoulder_hoffset_norm` | `raw_nose_shoulder_hoffset_norm` | $\frac{x_{\text{NOSE}} - \text{SM}_x}{\text{SW}}$ | Fraksi Lebar Bahu | **Selisih**: $\text{raw} - r_f$ | Deviasi posisi ($0.0 = \text{netral}$) |
| 3 | `ear_shoulder_width_ratio` | `raw_ear_shoulder_width_ratio` | $\frac{\text{EW}}{\text{SW}}$ | Rasio Jarak | **Rasio**: $\frac{\text{raw}}{r_f}$ | Rasio relatif terhadap netral ($1.0 = \text{netral}$) |
| 4 | `shoulder_angle_deg` | `raw_shoulder_angle_deg` | $\operatorname{atan2}(y_A - y_B, x_B - x_A) \cdot \frac{180^\circ}{\pi}$ | Derajat ($^\circ$) | **Selisih**: $\text{raw} - r_f$ | Deviasi derajat sudut ($0^\circ = \text{netral}$) |
| 5 | `ear_shoulder_vdist_norm` | `raw_ear_shoulder_vdist_norm` | $\frac{\text{SM}_y - \text{EM}_y}{\text{SW}}$ | Fraksi Lebar Bahu | **Selisih**: $\text{raw} - r_f$ | Deviasi jarak ($0.0 = \text{netral}$) |

*(Keterangan: Sudut bahu dihitung dengan $A$ = bahu kiri-gambar yakni $\min(x_{\text{LS}}, x_{\text{RS}})$ dan $B$ = bahu kanan-gambar yakni $\max(x_{\text{LS}}, x_{\text{RS}})$. Nilai `shoulder_angle_deg` dan `nose_shoulder_hoffset_norm` bertanda arah kiri/kanan; pada baseline aturan ambang gunakan nilai absolut $|\cdot|$).*

---

## 4. Mekanisme Kalibrasi Per Pengguna (`calibration_version: 1.0.0`)

### 4.1. Prinsip Isolasi & Anti-Leakage
1. **Bukan Model ML**: Kalibrasi adalah vektor referensi individual $r = [r_1, r_2, r_3, r_4, r_5]$ yang dihitung semata-mata dari fase tegak netral selama 30 detik pertama dari subjek bersangkutan.
2. **Karantina Informasi**: Nilai referensi $r$ dari partisipan $P_i$ pada sesi $S_j$ hanya digunakan untuk mentransformasikan sampel milik $(P_i, S_j)$. Dilarang keras menggabungkan data kalibrasi lintas pengguna. Frame kalibrasi (`phase == "calibration"`) tidak pernah masuk ke dataset berlabel.

### 4.2. Statistik Robust: Median & MAD
* **Nilai Referensi ($r_f$)**:
  $$r_f = \operatorname{median}\left(\{x_{i,f} \mid i \in \text{frame kalibrasi valid}\}\right)$$
* **Tingkat Dispersi / Stabilitas ($\text{MAD}_f$)**:
  $$\text{MAD}_f = \operatorname{median}\left(\{|x_{i,f} - r_f|\}\right)$$

### 4.3. Kriteria Validitas Kalibrasi & Kelas (Quality Gate)
Sesuai [`config/settings.yaml`](config/settings.yaml):
* **Durasi Kalibrasi**: $\ge 30.0$ detik (`durations.calibration_seconds`, toleransi `tolerance_seconds: 0.05` detik).
* **Frame Valid Kalibrasi**: Jumlah frame valid $\ge 150$ (`calibration.min_valid_frames`) dan rasio valid $\ge 0.70$ (`calibration.min_valid_ratio`).
* **Ambang Maksimum MAD (`calibration.max_mad`)**:
  * `nose_shoulder_vdist_norm`: $0.08$
  * `nose_shoulder_hoffset_norm`: $0.08$
  * `ear_shoulder_width_ratio`: $0.12$
  * `shoulder_angle_deg`: $6.0^\circ$
  * `ear_shoulder_vdist_norm`: $0.08$
* **Zero-Division Defense**: Untuk fitur rasio (`nose_shoulder_vdist_norm`, `ear_shoulder_width_ratio`), nilai referensi $|r_f| \ge 0.10$ (`calibration.min_reference_abs`).
* **Syarat per Kelas Sampel**: Durasi aktual $\ge 30.0$ detik (`durations.class_min_seconds`, target Mode A $40.0$ detik), jumlah frame valid $\ge 150$ (`validation.min_valid_frames_per_class`), dan rasio frame valid $\ge 0.70$ (`validation.min_valid_ratio_per_class`).

---

## 5. Kontrak Data & Skema CSV (`schema_version: 1.1.0`)

Satu baris CSV merepresentasikan **satu frame video** yang diproses pada laju target `processing.target_fps: 15.0` fps. File mentah (`features_raw.csv` / `dataset_features_raw_*.csv`) dan terkalibrasi (`features_calibrated.csv` / `dataset_features_calibrated_*.csv`) memiliki relasi 1-ke-1 yang diikat oleh `sample_id`.

### 5.1. Rincian 25 Kolom Dataset Berlabel (`RAW_DATASET_COLUMNS` & `CAL_DATASET_COLUMNS`)
Terdiri atas **20 Kolom Metadata** + **5 Kolom Fitur Geometri** = **25 Kolom**:

1. `participant_id` (`str`): ID pseudonim regex `^P[0-9]{3}$` (contoh: `P001`).
2. `session_id` (`str`): ID sesi regex `^S[0-9]{3}$` (contoh: `S001`).
3. `cohort` (`str`, **Baru di 1.1.0**): Kohort evaluasi subjek, wajib bernilai `'dev'` atau `'holdout'`. Dijamin saling lepas (*disjoint*) per `participant_id`.
4. `sample_id` (`str`): Kunci unik global berformat `{participant_id}_{session_id}_{source_segment}_{frame_index:06d}` (contoh: `P001_S001_webcam_tegak_t1_000012`).
5. `label` (`str`): Kelas postur (`tegak`, `kepala_maju`, `membungkuk`, `miring`).
6. `phase` (`str`): Wajib bernilai `sample` pada seluruh dataset berlabel (`calibration` dilarang keras masuk dataset berlabel).
7. `frame_index` (`int`): Indeks frame berurutan dari segmen/video sumber.
8. `timestamp_seconds` (`float`): Waktu frame relatif terhadap awal segmen/video (detik, monotonik naik).
9. `source_mode` (`str`): `'webcam'` (Mode A) atau `'video'` (Mode B).
10. `source_video` (`str`): Nama file video sumber (contoh: `tegak.mp4`) atau `""` pada Mode A.
11. `source_segment` (`str`): Identifier segmen rekaman (contoh: `webcam_tegak_t1` atau `webcam_tegak_t1_s1_cahaya_normal`).
12. `condition_tag` (`str`, **Baru di 1.1.0**): Label kondisi perekaman terkontrol sesuai `condition_tags` di [`config/settings.yaml`](config/settings.yaml) (`""`, `jarak_dekat`, `jarak_sedang`, `jarak_jauh`, `cahaya_normal`, `cahaya_redup`).
13. `frame_width` (`int`): Lebar frame piksel (contoh: `1280`).
14. `frame_height` (`int`): Tinggi frame piksel (contoh: `720`).
15. `schema_version` (`str`): Versi kontrak skema (`"1.1.0"`).
16. `feature_version` (`str`): Versi rumus fitur geometri (`"1.0.0"`).
17. `calibration_version` (`str`): Versi rumus kalibrasi (`"1.0.0"`).
18. `landmark_quality` (`float`): Nilai visibilitas minimum di antara landmark yang disyaratkan ($0.0 - 1.0$).
19. `is_valid_frame` (`int`): `1` jika frame lolos seluruh gerbang kualitas (hanya baris `is_valid_frame == 1` yang masuk ke dataset berlabel).
20. `ear_features_valid` (`int`): `1` jika fitur telinga berhasil dihitung.
21–25. **Lima Kolom Fitur (`float`)**:
  * Pada `RAW_DATASET_COLUMNS`: `raw_nose_shoulder_vdist_norm`, `raw_nose_shoulder_hoffset_norm`, `raw_ear_shoulder_width_ratio`, `raw_shoulder_angle_deg`, `raw_ear_shoulder_vdist_norm`.
  * Pada `CAL_DATASET_COLUMNS`: `cal_nose_shoulder_vdist_norm`, `cal_nose_shoulder_hoffset_norm`, `cal_ear_shoulder_width_ratio`, `cal_shoulder_angle_deg`, `cal_ear_shoulder_vdist_norm`.

### 5.2. Skema Diagnostik (`DIAGNOSTIC_COLUMNS` — 41 Kolom)
File staging (`data/staging/<PID>/<SID>/class_*.csv` dan `calibration.csv`) serta `calibration_frames.csv` menyimpan seluruh frame yang dibaca (termasuk `is_valid_frame == 0`) dengan **41 kolom**:
* 20 `METADATA_COLUMNS` + `rejection_reason` (alasan penolakan frame bila tidak valid) + 5 `RAW_FEATURE_COLUMNS` + 15 `LANDMARK_COLUMNS` (`lm_<landmark>_x`, `lm_<landmark>_y`, `lm_<landmark>_vis` untuk ke-5 landmark).

### 5.3. Kompatibilitas Mundur & Migrasi `1.0.0` $\rightarrow$ `1.1.0`
* Fungsi [`read_csv_typed`](utils/schema.py) otomatis mengisi nilai default `cohort = "dev"` dan `condition_tag = ""` ketika membaca berkas CSV versi `1.0.0` (23 kolom).
* Skrip [`scripts/migrate_1_0_0_to_1_1_0.py`](scripts/migrate_1_0_0_to_1_1_0.py) memigrasikan manifest sesi, CSV partisipan, dan `participant_meta.json` lama ke `1.1.0` secara atomik dan idempoten (mendukung flag `--dry-run`).

---

## 6. Metadata Partisipan Non-PII, Privasi, & Siklus Sesi

### 6.1. Metadata Partisipan (`participant_meta.json`) & Consent Gate
Setiap partisipan wajib memiliki berkas `data/processed_csv/participants/<PID>/participant_meta.json` yang hanya menyimpan atribut ergonomis tanpa informasi identitas pribadi (PII):
* `jenis_kursi` (`kursi_kerja`, `kursi_kayu`, `kursi_lipat`, `tanpa_sandaran`, `lainnya`)
* `tinggi_layar_relatif` (`rendah`, `sejajar`, `tinggi`)
* `posisi_duduk` (`meja_kerja`, `meja_makan`, `lesehan`, `lainnya`)
* `model_laptop` (string bebas deskriptif, mis. `"Laptop 14 inci"`)
* `consent_given` (`bool`)

**Aturan Keras**:
1. Kunci berbau PII (`nama`, `name`, `nim`, `nik`, `email`, `telepon`, `phone`, `alamat`, dll.) ditolak secara otomatis oleh [`validate_participant_meta`](utils/session.py).
2. **Consent Gate**: Sesi tidak dapat difinalisasi bila `participant_meta.json` belum ada (`consent_missing`) atau `consent_given != true` (`consent_not_given`).

### 6.2. Jaminan Privasi & Retensi Data
1. **Tidak Ada Citra di Staging**: Folder `data/staging/` hanya berisi CSV numerik dan JSON sementara; keberadaan file gambar/video (`.jpg`, `.png`, `.mp4`, dll.) di staging menggagalkan validasi (`media_in_staging`).
2. **Pembersihan Staging Otomatis**: Begitu sesi berhasil difinalisasi ke `data/processed_csv/participants/<PID>/<SID>/`, folder `data/staging/<PID>/<SID>/` langsung dihapus bersih (`privacy.delete_staging_after_finalize: true`).
3. **Penghapusan Video Mentah Mode B**: Secara default (`delete_raw_video_after_extract: true`), keempat file video `.mp4` di `data/raw_videos/<PID>/` langsung dihapus dari disk segera setelah ekstraksi dan finalisasi berhasil. Hanya fitur geometris numerik yang bertahan.
4. **Larangan Git untuk Frame Kalibrasi Mentah**: Berkas `calibration_frames.csv` dikecualikan di [`.gitignore`](.gitignore); hanya `features_raw.csv`, `features_calibrated.csv`, `calibration_reference.json`, `participant_meta.json`, dan manifest sesi yang dilacak di Git.

### 6.3. Penulisan Atomik & Dataset per Kohort
* Semua penulisan berkas menggunakan pola atomik (`.<nama_berkas>.<acak>.tmp` diikuti `os.fsync` dan `os.replace`) di [`utils/session.py`](utils/session.py).
* [`rebuild_combined`](utils/session.py) membangun ulang secara idempoten:
  * `data/processed_csv/dataset_features_raw_dev.csv` & `dataset_features_calibrated_dev.csv`
  * `data/processed_csv/dataset_features_raw_holdout.csv` & `dataset_features_calibrated_holdout.csv`
  * (serta `dataset_features_raw.csv` & `dataset_features_calibrated.csv` gabungan untuk kompatibilitas peralatan).

---

## 7. Struktur Modul & Fungsi Kode Sumber

```text
posture-monitoring-system/
├── config/
│   └── settings.yaml                 # Sumber kebenaran tunggal parameter, ambang, versi, & privasi
├── scripts/
│   └── migrate_1_0_0_to_1_1_0.py     # Skrip migrasi idempoten skema 1.0.0 -> 1.1.0 (--dry-run)
├── src/
│   ├── 01_collect_data.py            # Mode A: Akuisisi webcam real-time, urutan acak ber-seed, multi-segmen
│   ├── 02_extract_features.py        # Mode B: Ekstraksi fitur dari 4 video per subjek + auto-delete video
│   ├── 03_validate_dataset.py        # CLI validasi sesi/dataset, rebuild kohort, & manajemen sesi
│   └── 04_realtime_app.py            # Aplikasi demo HUD visualisasi geometri & kalibrasi real-time (belum memuat model ML)
├── utils/
│   ├── config.py                     # Parser settings.yaml, sinkronisasi flag privasi, & SHA-256 hash
│   ├── schema.py                     # Kontrak kolom 1.1.0 (25 kolom dataset, 41 kolom diagnostik)
│   ├── pose_estimator.py             # Wrapper MediaPipe PoseLandmarker Tasks API (mode VIDEO)
│   ├── geometry.py                   # Kalkulasi 5 fitur geometris inti (feature_version 1.0.0)
│   ├── calibration.py                # Statistik robust Median/MAD & transformasi cal_* (calibration_version 1.0.0)
│   ├── video_processing.py           # FrameSampler (15 fps), SegmentRecorder, & pemeriksaan video
│   ├── pipeline.py                   # Orkestrasi Mode B (preflight, ekstraksi, finalisasi, hapus video mentah)
│   ├── session.py                    # Atomic IO, SessionStore, consent gate, staging cleanup, & cohort rebuild
│   ├── validation.py                 # Validasi skema, disjoint kohort, kelengkapan 4 kelas, & reproduksibilitas
│   └── drawing.py                    # Renderer overlay skeleton & HUD OpenCV
└── tests/                            # 62 Automated Pytest Tests (6 modul uji sintetis di tmp_path)
```

---

## 8. Protokol Akuisisi Data & Panduan Transfer Antar Laptop

### 8.1. Mode A: Webcam Interaktif (`src/01_collect_data.py`)
* **Argumen CLI**: `--participant P003 [--session S001] [--cohort dev|holdout] [--seed 42] [--condition-tag ...] [--sub-conditions ...] [--meta ...]`.
* **Alur Sesi**:
  1. **Input Metadata & Consent**: Jika `participant_meta.json` belum ada dan `--meta` tidak diberikan, terminal meminta input singkat (`jenis_kursi`, `tinggi_layar_relatif`, `posisi_duduk`, `model_laptop`, dan persetujuan `consent_given`).
  2. **Fase Kalibrasi (Selalu Pertama)**: Duduk tegak netral 30 detik.
  3. **Fase Sampel (Urutan Kelas Diacak Ber-Seed)**: Keempat kelas (`tegak`, `kepala_maju`, `membungkuk`, `miring`) diacak secara deterministik menggunakan seed sesi (`class_order` dan `class_order_seed` tercatat di manifest) untuk menghilangkan *order effect*. Target durasi per kelas adalah 40 detik (minimum 30 detik), dapat dibagi menjadi beberapa sub-segmen kondisi bila `--sub-conditions` diberikan.
* **Kontrol Saat Perekaman**:
  * `SPACE`: Mulai segmen (setelah hitung mundur 3 detik) / Jeda (*Pause*) / Lanjutkan (*Resume*).
  * `R`: Batalkan dan mulai ulang segmen yang sedang aktif.
  * `ESC` / `Q`: Batalkan seluruh sesi dan bersihkan semua file staging/manifest sesi tersebut.
  * Pada akhir sesi, terminal menampilkan ringkasan validasi dan menawarkan opsi finalisasi (`F`) atau rekam ulang kelas tertentu.

### 8.2. Mode B: Ekstraksi Video Offline (`src/02_extract_features.py`)
* Membaca 4 video di `data/raw_videos/<PID>/` (`tegak.mp4`, `kepala_maju.mp4`, `membungkuk.mp4`, `miring.mp4`) dengan pemeriksaan FPS (`5.0` s.d. `240.0` fps) dan rasio decode ($\ge 0.70$).
* `tegak.mp4` wajib berdurasi $\ge 60$ detik: $0 \le t < 30$ detik dipakai murni untuk kalibrasi (`phase = "calibration"`), dan $t \ge 30$ detik dipakai sebagai sampel kelas `tegak` (`phase = "sample"`). Tiga video lainnya wajib $\ge 30$ detik.
* Wajib disertai metadata partisipan (`--meta` atau `participant_meta.json` yang sudah ada dengan `consent_given = true`). Setelah sesi berhasil difinalisasi, keempat file video mentah otomatis dihapus bila `delete_raw_video_after_extract: true`.

### 8.3. Panduan Memindahkan Data Partisipan dari Laptop Lain
Jika pengambilan data dilakukan di laptop kedua (misal untuk partisipan `P003` dan `P004`), **jangan menyalin video mentah atau file dataset gabungan**. Cukup salin berkas hasil finalisasi berikut ke repositori utama:
1. **Folder Partisipan**:
   * `data/processed_csv/participants/P003/participant_meta.json`
   * `data/processed_csv/participants/P003/S001/features_raw.csv`
   * `data/processed_csv/participants/P003/S001/features_calibrated.csv`
   * `data/processed_csv/participants/P003/S001/calibration_reference.json`
   *(Catatan: `calibration_frames.csv` tidak perlu disalin atau di-commit ke Git).*
2. **Manifest Sesi**:
   * `data/manifests/sessions/P003_S001.json`
3. **Bangun Ulang & Validasi di Laptop Utama**:
   Jalankan perintah berikut untuk menggabungkan dan memverifikasi integritas seluruh dataset (`dev` dan `holdout`):
   ```powershell
   .\.venv\Scripts\python.exe src/03_validate_dataset.py --rebuild
   ```

---

## 9. Petunjuk Bagi AI Planner / Developer untuk Tahap Klasifikasi (Fase Berikutnya)

1. **Isolasi Kohort**:
   * Seluruh eksperimen pemodelan, pemilihan hiperparameter, dan *cross-validation* hanya boleh membaca `dataset_features_raw_dev.csv` dan `dataset_features_calibrated_dev.csv`.
   * File `dataset_features_*_holdout.csv` hanya boleh disentuh untuk evaluasi akhir satu kali (*locked holdout evaluation*).
2. **Skema Evaluasi LOSO & Pencegahan Kebocoran**:
   * Gunakan `LeaveOneGroupOut` dengan `groups = df["participant_id"]`.
   * *Scaler* (`StandardScaler` / `RobustScaler`) dan pencarian hiperparameter wajib di-*fit* hanya pada lipatan latih (*train fold*).
3. **Penanganan Fitur Bertanda pada Baseline Aturan Ambang**:
   * Fitur `shoulder_angle_deg` dan `nose_shoulder_hoffset_norm` memiliki tanda positif/negatif sesuai arah miring kiri atau kanan. Gunakan nilai absolut (`abs`) saat merumuskan aturan ambang (*rule-based baseline*).
