# AUDIT — Fase 0 (read-only)

- **Tanggal**: 2026-11-01
- **Commit**: `e82e445` (working tree: `DESIGN_SYSTEM.md`, `P002_S001.json`, `participants/P002/` belum di-commit)
- **Cakupan**: `DESIGN_SYSTEM.md` vs kode nyata, kebocoran fase kalibrasi, data yang tersimpan di disk, dan status `04_realtime_app.py`.
- **Aturan fase**: tidak ada kode yang diubah. Satu-satunya file yang ditambahkan adalah dokumen ini.

Tingkat keparahan: **Tinggi** = berisiko pada validitas penelitian, privasi, atau kehilangan data · **Sedang** = salah atau menyesatkan, perlu diputuskan sebelum fase berikutnya · **Rendah** = kebersihan kode/dokumen · **Info** = catatan untuk fase berikutnya.

---

## 1. Hasil pytest

```
.\.venv\Scripts\python.exe -m pytest -o addopts=""
============================= 51 passed in 10.99s =============================
```

**51 lulus, 0 gagal.** Pesan `moov atom not found` di stderr adalah perilaku yang diharapkan: tes sengaja memakai video rusak (`test_video_processing.py`).
Catatan: `pytest.ini` sudah berisi `addopts = -q`, jadi menjalankan `pytest -q` menjadi `-qq` dan baris ringkasannya tidak tampil.

---

## 2. Ketidaksesuaian `DESIGN_SYSTEM.md` ↔ kode

> [!WARNING]
> `DESIGN_SYSTEM.md` dibuat pada sesi sebelumnya hanya dari README dan sebagian kode. Beberapa detail di dalamnya **dikarang dan tidak sesuai dengan kode** (D1–D4). Kode adalah sumber kebenaran sampai dokumen itu dikoreksi.

| ID | File (dokumen) | Baris kode acuan | Masalah | Keparahan |
|---|---|---|---|---|
| D1 | DESIGN_SYSTEM.md §5.1 | [schema.py:90-92](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/schema.py#L90-L92) | Format `sample_id` di dokumen (`PXXX_SXXX_<label>_<source_mode>_F<idx>_<timestamp_ms>`) **salah**. Yang benar: `{pid}_{sid}_{label}_{source_segment}_{frame_index:07d}`, mis. `P001_S001_tegak_webcam_tegak_t1_0000000`. Untuk frame kalibrasi, label diganti `calibration` ([video_processing.py:108](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/video_processing.py#L108)). | Sedang |
| D2 | DESIGN_SYSTEM.md §2 (mermaid), §7 | [session.py:49-52](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L49-L52), [session.py:222-225](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L222-L225) | Isi staging di dokumen (`features_raw.csv (staged)`, `diagnostic_all_frames.csv`) **tidak ada**. Isi sebenarnya: `calibration_frames.csv`, `calibration_reference.json`, dan `frames_<label>.csv` ×4. | Sedang |
| D3 | DESIGN_SYSTEM.md §2 | [session.py:124](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L124), [session.py:531-534](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L531-L534) | Path output partisipan yang benar adalah `participants/<PID>/<SID>/` (dokumen menulis `participants/<PID>/`). Isinya juga mencakup `calibration_frames.csv`, yang tidak disebut dokumen. | Sedang |
| D4 | DESIGN_SYSTEM.md §6.1 | [session.py:80-91](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L80-L91) | Nama file sementara di dokumen (`.tmp_XXX`) salah. Yang benar: `tempfile.mkstemp(prefix=".<nama>.", suffix=".tmp")` lalu `os.replace`. | Rendah |
| D5 | DESIGN_SYSTEM.md §2 | [video_processing.py:94-140](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/video_processing.py#L94-L140), [session.py:483](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L483) | Diagram menggambarkan "Quality Gatekeeper → staging", seolah hanya frame valid yang disimpan. Kenyataannya **semua** frame (valid maupun ditolak, beserta `rejection_reason`) ditulis ke staging. Penyaringan `is_valid_frame==1` baru terjadi saat finalisasi. | Rendah |
| D6 | DESIGN_SYSTEM.md §5 | [schema.py:62-70](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/schema.py#L62-L70) | Dokumen tidak menyebut skema diagnostik (`DIAGNOSTIC_COLUMNS` = 18 metadata + `rejection_reason` + 5 `raw_*` + 15 kolom `lm_*_{x,y,vis}`), padahal skema inilah yang dipakai di staging dan `calibration_frames.csv`. | Sedang |
| D7 | DESIGN_SYSTEM.md §6.2, docstring session.py:3-7 | grep `STATUS_CANCELLED` | Status `cancelled` **tidak pernah di-set** oleh kode mana pun (hanya diperiksa di [session.py:230,358,522](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L230); diimpor tapi tidak dipakai di 01_collect_data.py:57). Saat dibatalkan, kode memanggil `purge()` ([session.py:313-331](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L313-L331)), yang menghapus manifest sepenuhnya. Akibatnya, tidak ada jejak audit untuk sesi yang dibatalkan. | Sedang |
| D8 | DESIGN_SYSTEM.md §5.1 (#16) | [geometry.py:123-129](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/geometry.py#L123-L129) | Dokumen menyebut `landmark_quality` sebagai minimum dari 5 landmark. Yang benar: minimum dari landmark **wajib** (3 inti + 2 telinga hanya jika `require_ears=true`). Landmark yang hilang dihitung 0, dan jika tidak ada pose nilainya NaN. Dengan konfigurasi saat ini hasilnya setara. | Rendah |
| D9 | DESIGN_SYSTEM.md §7, README:102 | hasil pytest | Dokumen dan README menulis "50 tes". Hasil nyata: **51**. | Rendah |
| D10 | DESIGN_SYSTEM.md §8.1, settings.yaml:76-77 | [01_collect_data.py:204](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/01_collect_data.py#L204), [01_collect_data.py:432](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/01_collect_data.py#L432) | Durasi Mode A **sesuai** dokumen (target 40 dtk). Tetapi segmen berhenti tepat di `class_target_seconds`, sehingga `class_min_seconds` (30 dtk) tidak pernah berpengaruh di Mode A. Nilai itu hanya dipakai sebagai batas validasi ([session.py:434](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L434)) dan sebagai syarat durasi Mode B. Frasa "minimal 30 detik" di dokumen untuk Mode A jadi menyesatkan. | Rendah |
| D11 | DESIGN_SYSTEM.md §8.1 | [01_collect_data.py:463-473](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/01_collect_data.py#L463-L473) | Batasan tombol tidak dijelaskan di dokumen: `1-4` dan `C` hanya berfungsi di state `ready`/ringkasan, sedangkan `R` hanya di `recording`/`paused`. | Rendah |
| D12 | DESIGN_SYSTEM.md §6 "single source of truth" | lihat tabel 2b | Masih ada parameter yang di-hard-code di luar `settings.yaml`. | Sedang |
| D13 | DESIGN_SYSTEM.md §9, requirements.txt | `find_spec('sklearn') → False` | `scikit-learn` **tidak ada** di requirements dan tidak terpasang di `.venv`, padahal dokumen dan konteks penelitian mengasumsikannya. Belum ada kode ML sama sekali. | Info |
| D14 | TREE_PROJECT.md | — | Sudah usang: tata letak staging (`features_raw.csv`, `manifest.json`) tidak ada lagi, `config.py`/`schema.py`/`session.py`/`pipeline.py`/`calibration.py`/`pose_estimator.py`/`conftest.py` tidak tercantum, dan folder `participants/` tanpa level `<SID>`. | Rendah |
| D15 | settings.yaml:14-18 | [config.py:44-48](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/config.py#L44-L48), [schema.py:9](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/schema.py#L9) | `classes` di YAML tidak benar-benar mengendalikan apa pun: kode memakai `schema.CLASSES` yang di-hard-code, dan YAML hanya divalidasi harus identik. Komentar "urutan = urutan perekaman" di YAML menyesatkan. | Rendah |

### 2b. Parameter yang di-hard-code (melanggar aturan kerja #3)

| File | Baris | Nilai | Keparahan |
|---|---|---|---|
| [session.py](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L53) | 53 | `DURATION_TOLERANCE_S = 0.05` | Rendah |
| [pipeline.py](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/pipeline.py#L143) | 143 | Ambang peringatan dekode `0.95` | Rendah |
| [video_processing.py](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/video_processing.py#L202) | 202, 249 | Rentang FPS valid `1.0–240.0` | Rendah |
| [pipeline.py:67](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/pipeline.py#L67), [01_collect_data.py:254](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/01_collect_data.py#L254), [02_extract_features.py:46](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/02_extract_features.py#L46), [04_realtime_app.py:80](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/04_realtime_app.py#L80) | — | Default session `"S001"` | Rendah |
| [04_realtime_app.py](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/04_realtime_app.py#L211) | 211 | Fallback participant `"P000"` (lolos regex `^P[0-9]{3}$`; tidak disimpan ke disk) | Rendah |
| [geometry.py](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/geometry.py#L90-L93) | 90-93 | Nilai default argumen `compute_features` (0.5 / 30 / 0.0). Pemanggil produksi memakai `compute_features_cfg`, jadi aman. | Info |

---

## 3a. Verifikasi: frame kalibrasi tidak pernah masuk `dataset_features_*.csv`

**Kesimpulan: TERVERIFIKASI.** Ada pengaman berlapis, dan dataset nyata saat ini berisi `phase = {'sample': 4731}` pada raw maupun calibrated (23 kolom, P001 + P002).

| # | Lapisan | Bukti (baris) |
|---|---|---|
| 1 | Konstruksi segmen: segmen kalibrasi wajib berlabel `""`, segmen sampel wajib berlabel salah satu dari 4 kelas | [video_processing.py:80-83](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/video_processing.py#L80-L83) |
| 2 | Mode B: rute waktu `[0, 30)` → recorder kalibrasi, `[30, ∞)` → recorder `tegak`. Rentang tidak boleh tumpang tindih, dan `break` memastikan 1 frame hanya masuk ke 1 rute | [pipeline.py:108-119](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/pipeline.py#L108-L119), [video_processing.py:241-244](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/video_processing.py#L241-L244), [video_processing.py:260-265](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/video_processing.py#L260-L265) |
| 3 | Mode A: kalibrasi adalah `StepTarget` tersendiri yang disimpan lewat `save_calibration`, sedangkan kelas lewat `save_class` | [01_collect_data.py:117-121](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/01_collect_data.py#L117-L121), [01_collect_data.py:436-441](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/01_collect_data.py#L436-L441) |
| 4 | Penulisan ke staging: `save_calibration` menolak baris dengan phase ≠ calibration (→ `calibration_frames.csv`); `save_class` menolak baris dengan phase ≠ sample (→ `frames_<label>.csv`) | [session.py:240-242](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L240-L242), [session.py:269-271](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L269-L271) |
| 5 | **Titik kunci**: `build_final_tables` hanya membaca `class_file(cls)` untuk 4 kelas dan **tidak pernah** membaca `CALIB_FILE` | [session.py:477-492](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L477-L492) |
| 6 | Validasi sebelum menulis: `check_labels` memunculkan error `calibration_in_samples` jika phase ≠ `sample`. Fungsi ini dipanggil lewat `check_labeled_frame_table` di `finalize_session` | [validation.py:190-194](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/validation.py#L190-L194), [validation.py:301](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/validation.py#L301), [session.py:508-509](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L508-L509) |
| 7 | Cek tumpang tindih `(source_segment, frame_index)` dan `sample_id`, plus untuk Mode B: tidak boleh ada sampel `tegak` dengan t < 30 dtk | [session.py:443-463](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L443-L463), [validation.py:440-452](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/validation.py#L440-L452) |
| 8 | Dataset global hanya menggabungkan `features_raw.csv`/`features_calibrated.csv` dari sesi `finalized` | [session.py:605-628](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L605-L628) |

Celah kecil (defense-in-depth), tanpa bukti kebocoran:

| ID | File | Baris | Masalah | Keparahan |
|---|---|---|---|---|
| L1 | session.py | 605-628 | `rebuild_combined` hanya memeriksa duplikat `sample_id`, tanpa menjalankan ulang `check_labels`/phase. Jika CSV partisipan yang sudah dilacak git diedit manual, isinya langsung masuk ke dataset global. | Rendah |
| L2 | session.py | 477-484 | `build_final_tables` tidak memfilter `phase == 'sample'` secara eksplisit dan hanya mengandalkan lapisan 4 & 6. | Rendah |

---

## 3b. Verifikasi: apa saja yang tersimpan di disk

**Gambar/frame/video peserta: TIDAK ADA yang disimpan oleh kode.** Di `src/` dan `utils/` tidak ada `cv2.imwrite`, `VideoWriter`, `imencode`, `np.save`, `pickle`, atau `joblib`. Satu-satunya `VideoWriter` ada di [conftest.py:84](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/tests/conftest.py#L84) dan hanya menulis video sintetis ke `tmp_path`. Frame webcam diproses di memori lalu dibuang.

**Apakah `raw_videos` dihapus setelah ekstraksi? TIDAK.** Pipeline hanya membaca file tersebut ([pipeline.py:43](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/pipeline.py#L43), [pipeline.py:168](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/pipeline.py#L168)) dan tidak ada `unlink`/`rmtree` yang menyentuhnya. Saat ini `data/raw_videos/` kosong (hanya `.gitkeep`) karena kedua sesi yang ada direkam dengan Mode A (webcam). Folder ini sudah di-ignore git (`.gitignore`).

Data turunan yang tersimpan:

| Lokasi | Isi | Dilacak git? |
|---|---|---|
| `data/staging/<P>/<S>/frames_<label>.csv`, `calibration_frames.csv` | Semua frame (valid dan ditolak), termasuk **15 kolom koordinat landmark `lm_*`** (hidung, telinga, bahu) | Tidak (ignored) |
| `data/processed_csv/participants/<P>/<S>/calibration_frames.csv` | Salinan kalibrasi beserta kolom `lm_*` ([session.py:533](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L533)) | **Ya** |
| `.../features_raw.csv`, `features_calibrated.csv`, `calibration_reference.json` | 23 kolom fitur; referensi median/MAD | Ya |
| `data/manifests/sessions/*.json` | ID pseudonim, waktu, hash konfigurasi, commit git, statistik | Ya |
| `results/validation_reports/` | Laporan sesi/dataset, plus `audit_pilot_2_partisipan_20261026.md` dan 2 PNG grafik (bukan foto) | Tidak |
| `tests/fixtures/SYNTHETIC_TEST_ONLY_upright_person.jpg` | Foto fotorealistik seorang perempuan; diberi label sintetis | Ya (diasumsikan) |

| ID | File | Baris | Masalah | Keparahan |
|---|---|---|---|---|
| P1 | session.py | 495-552 | Staging **tidak dibersihkan** setelah finalisasi. Akibatnya, salinan lengkap semua frame (termasuk `lm_*`) untuk P001/P002 masih ada di `data/staging/`. Perlu keputusan kebijakan retensi. | Sedang |
| P2 | session.py / .gitignore | 533 | `calibration_frames.csv` yang berisi koordinat landmark per frame ikut dilacak git. Isinya bukan gambar, tetapi tetap data biometrik turunan. Perlu dipastikan sesuai persetujuan etik. | Sedang |
| P3 | tests/fixtures | — | Gambar orang tersebut **tidak dirujuk oleh tes mana pun** (grep kosong). Asal-usulnya ("sintetis") perlu dikonfirmasi; jika memang tidak dipakai, kandidat untuk dihapus. | Rendah |
| P4 | results/validation_reports | — | `audit_pilot_*.md` dan 2 PNG **tidak dihasilkan oleh kode di repo**, dan `matplotlib` tidak ada di requirements. Hasil ini tidak dapat direproduksi dari repo. | Sedang |
| P5 | session.py + 01_collect_data.py | [session.py:166-174](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L166-L174), [01_collect_data.py:279,295,319](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/01_collect_data.py#L279) | **Risiko kehilangan data**: `create(overwrite=True)` langsung menghapus output sesi yang sudah `finalized`. Jika operator lalu menekan Q/ESC atau Ctrl+C, `purge()` juga menghapus manifest, sehingga data final lama hilang permanen tanpa jejak. | **Tinggi** |
| P6 | session.py | 535-537 | Penggantian folder final dilakukan dengan `rmtree(out_dir)` lalu `os.replace(tmp_dir)`. Langkah ini tidak atomik: ada jeda singkat saat `out_dir` tidak ada. | Rendah |

---

## 4. Status `04_realtime_app.py`

**Aplikasi ini hanya HUD visualisasi, belum ada model ML.** Buktinya: [04_realtime_app.py:3-9](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/04_realtime_app.py#L3-L9) (docstring), [:108](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/04_realtime_app.py#L108) dan [:177](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/src/04_realtime_app.py#L177) ("Classifier: BELUM TERSEDIA"), serta tidak ada import `sklearn`/`joblib`/`pickle`. Fiturnya: landmark, 5 fitur raw/cal, kalibrasi 30 dtk langsung (`C`, hanya di memori dan tidak disimpan), dan memuat referensi sesi (`L`).

| ID | File | Baris | Masalah | Keparahan |
|---|---|---|---|---|
| R1 | 04_realtime_app.py | 55-59 | Referensi dari `participants_out` dimuat tanpa memeriksa kecocokan `participant_id`/`session_id`. Jalur staging memeriksanya ([session.py:309](file:///d:/Project/Kecerdasan%20Tiuran/posture-monitoring-system/utils/session.py#L309)), jalur ini tidak. | Rendah |

---

## 5. Temuan tambahan (catatan untuk fase berikutnya, belum diperbaiki)

| ID | File | Baris | Masalah | Keparahan |
|---|---|---|---|---|
| X1 | settings.yaml / data pilot | 88 | `max_mad.shoulder_angle_deg = 4.0` terlalu longgar. Grafik pilot (P002) menunjukkan sudut bahu bergeser dari ≈ +5° ke ≈ −7° selama kalibrasi, tetapi MAD = 3.57° sehingga tetap lulus. MAD tidak menangkap drift monoton. Ini menyangkut kualitas referensi kalibrasi, padahal kalibrasi adalah variabel utama penelitian. | **Tinggi** |
| X2 | geometry.py | 150-154 | `shoulder_angle_deg` dan `nose_shoulder_hoffset_norm` bertanda menurut sisi gambar. Kelas `miring` mencakup condong ke kiri **dan** ke kanan, jadi nilainya berlawanan tanda. Data P001 `miring` bahkan berayun antara +0.3 dan −0.3 dalam satu segmen. Baseline aturan ambang perlu memakai \|nilai\|. Fitur turunan `abs` harus lewat bump `feature_version` (aturan #1). | Info |
| X3 | video_processing.py | 259 | Timestamp Mode B dihitung sebagai `idx / fps metadata`. Untuk video VFR (rekaman HP), timestamp dan batas 30 dtk kalibrasi bisa melenceng. | Sedang |
| X4 | data | — | Saat ini baru ada 2 partisipan (4731 baris). LOSO bermakna butuh ≥ 3 subjek; target penelitian 20. | Info |
| X5 | — | — | Belum ada modul atau parameter untuk seed, LOSO, scaler, tuning, maupun baseline aturan di `settings.yaml`. Semuanya perlu ditambahkan di fase ML. | Info |

---

## 6. Ringkasan per tingkat keparahan

| Keparahan | ID |
|---|---|
| Tinggi | P5, X1 |
| Sedang | D1, D2, D3, D6, D7, D12, P1, P2, P4, X3 |
| Rendah | D4, D5, D8, D9, D10, D11, D14, D15, L1, L2, P3, P6, R1, item tabel 2b |
| Info | D13, X2, X4, X5 |
