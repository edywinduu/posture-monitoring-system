# Modul Perekaman Data Postur Berbasis Web (`web/`)

Modul ini memungkinkan partisipan merekam postur tubuh bagian atas (kepala hingga bahu) secara mandiri langsung dari browser laptop menggunakan **MediaPipe Pose Tasks-Vision JavaScript SDK (Client-Side)**, lalu mengekspor atau menyimpan hasilnya ke format CSV yang **100% identik dan kompatibel** dengan pipeline Python utama (`src/` & `utils/`).

---

## 1. Struktur File

```text
web/
├── index.html   # Antarmuka web perekaman (preview kamera, canvas landmark, kontrol & telemetri)
├── style.css    # Desain UI gelap (dark HUD) responsif
├── app.js       # Ekstraksi MediaPipe Pose client-side, kalkulasi geometri, kalibrasi, & ekspor CSV
├── server.py    # Server ringan (mendukung ThreadingHTTPServer bawaan, FastAPI, atau Flask)
└── README.md    # Dokumentasi penggunaan modul web
```

> **Isolasi Kode:** Seluruh file modul web berada di dalam direktori `web/` dan tidak mengubah satu baris pun kode Python yang sudah ada di luar folder `web/`.

---

## 2. Cara Menjalankan

Jalankan server lokal dari root proyek menggunakan virtual environment yang sudah ada:

```powershell
.\.venv\Scripts\python.exe web/server.py --port 8000
```

Atau tambahkan `--open-browser` agar otomatis membuka tab browser:

```powershell
.\.venv\Scripts\python.exe web/server.py --port 8000 --open-browser
```

Lalu buka **`http://127.0.0.1:8000`** di browser (Chrome / Edge / Firefox).

*Catatan:* Server lokal (`web/server.py`) secara otomatis menyajikan file model lokal `models/mediapipe/pose_landmarker_full.task` sehingga browser tidak perlu mengunduh ulang model 9.4 MB dari internet. Jika `web/index.html` dijalankan melalui static hosting terpisah, `app.js` otomatis melakukan fallback ke CDN resmi Google MediaPipe.

---

## 3. Alur Perekaman Mandiri di Browser

1. **Masukkan Identitas:**
   - **Partisipan ID**: Format pseudonim `^P[0-9]{3}$` (contoh: `P003`).
   - **Sesi / Task ID**: Format `^S[0-9]{3}$` (contoh: `S001`).
2. **Pastikan Visibilitas Landmark:**
   - Kamera beroperasi pada resolusi **1280×720** dengan sampling **15.0 FPS** (`FrameSampler`).
   - Pastikan kepala, hidung, mata, kedua telinga, mulut, dan kedua bahu terlihat jelas di dalam frame (`visibility >= 0.5`).
3. **Rekam Segmen Postur:**
   - **`[C]` Kalibrasi Netral (30 detik)**: Duduk tegak netral dan tenang menghadap layar.
   - **`[1]` Kelas `tegak` (40 detik)**: Duduk tegak ergonomis.
   - **`[2]` Kelas `kepala_maju` (40 detik)**: Kepala dan leher condong maju mendekati layar (*forward head posture*).
   - **`[3]` Kelas `membungkuk` (40 detik)**: Punggung melengkung dan bahu melorot (*slouching*).
   - **`[4]` Kelas `miring` (40 detik)**: Badan atau bahu condong miring ke kiri atau kanan.
4. **Tombol Kontrol:**
   - **▶ Mulai Rekam** (`[SPACE]`): Memulai hitung mundur 3 detik lalu merekam segmen aktif.
   - **⏸ Jeda / Lanjutkan** (`[SPACE]`): Menjeda sementara perekaman (durasi jeda tidak dihitung).
   - **⏹ Selesai Rekam** (`[S]`): Menghentikan dan menyimpan segmen aktif kapan saja.
   - **↺ Ulangi Segmen Ini** (`[R]`): Menghapus rekaman segmen aktif untuk diulang dari 0 detik.
   - **⬇ Unduh / Simpan CSV**: Mengunduh file CSV ke laptop partisipan atau langsung menyimpan & memfinalisasi ke pipeline Python.

---

## 4. Kompatibilitas Skema CSV (`schema_version: 1.0.0`)

Modul web menghasilkan 4 varian file CSV yang dapat diunduh langsung maupun disimpan otomatis ke server:

| Nama File Ekspor | Jumlah Kolom | Skema Acuan Pipeline Python | Kegunaan |
| :--- | :---: | :--- | :--- |
| `<PID>_<SID>_features_raw.csv` | **23 kolom** | `utils.schema.RAW_DATASET_COLUMNS` | **Siap digabung (append/merge)** langsung ke `data/processed_csv/dataset_features_raw.csv` atau disimpan sebagai `data/processed_csv/participants/<PID>/<SID>/features_raw.csv`. |
| `<PID>_<SID>_features_calibrated.csv` | **23 kolom** | `utils.schema.CAL_DATASET_COLUMNS` | **Siap digabung (append/merge)** langsung ke `data/processed_csv/dataset_features_calibrated.csv` atau disimpan sebagai `data/processed_csv/participants/<PID>/<SID>/features_calibrated.csv`. |
| `<PID>_<SID>_diagnostic_frames.csv` | **39 kolom** | `utils.schema.DIAGNOSTIC_COLUMNS` | Identik dengan `calibration_frames.csv` dan `data/staging/<PID>/<SID>/frames_<kelas>.csv` (mencakup 18 metadata + `rejection_reason` + 5 fitur mentah + 15 kolom koordinat `lm_*_{x,y,vis}`). |
| `<PID>_<SID>_upper_body_landmarks.csv` | **90 kolom** | Ekstensi penuh Kepala–Bahu (Indeks 0–12) | Mencakup 18 metadata + `rejection_reason` + 5 fitur mentah + koordinat lengkap `(x, y, z, vis, pres)` untuk 13 landmark kepala hingga bahu (*Nose, Left/Right Eye Inner/Center/Outer, Left/Right Ear, Mouth Left/Right, Left/Right Shoulder*). |

### Verifikasi & Rebuild Dataset Global
Jika menggunakan tombol **"Simpan ke Server & Gabung ke Dataset Pipeline"** saat menjalankan `web/server.py`, sesi yang lengkap otomatis disimpan ke `data/staging/<PID>/<SID>/`, divalidasi dan difinalisasi ke `data/processed_csv/participants/<PID>/<SID>/`, serta memperbarui `dataset_features_raw.csv` dan `dataset_features_calibrated.csv`.

Anda juga dapat memverifikasi dataset kapan saja menggunakan skrip validasi bawaan proyek:
```powershell
.\.venv\Scripts\python.exe src/03_validate_dataset.py --list-sessions
.\.venv\Scripts\python.exe src/03_validate_dataset.py --rebuild
```
