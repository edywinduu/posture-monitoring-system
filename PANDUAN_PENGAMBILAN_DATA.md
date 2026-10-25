# PANDUAN PENGAMBILAN DATASET PARTISIPAN
## Pipeline Data Penelitian Postur Tubuh Bagian Atas Laptop

Dokumen ini adalah lembar panduan operasional standar (*Standard Operating Procedure* / SOP) untuk tim pengumpul data penelitian. Harap ikuti instruksi ini secara disiplin agar dataset yang dihasilkan valid, konsisten, dan siap digunakan untuk eksperimen **Leave-One-Subject-Out (LOSO)**.

---

## 1. Aturan Dasar & Persiapan Partisipan

Sebelum memulai perekaman (baik Mode A maupun Mode B), pastikan hal-hal berikut:

1. **Gunakan ID Pseudonim (Wajib)**:
   * Format: `P001`, `P002`, `P003`, ..., `P020`.
   * **DILARANG** menggunakan nama lengkap, inisial nama, atau NIM sebagai ID folder/sesi demi privasi partisipan.
2. **Posisi Duduk & Laptop**:
   * Partisipan duduk menghadap laptop dalam jarak kerja normal (kira-kira 50–70 cm dari layar).
   * Layar laptop dibuka tegak wajar (~100°–110°), webcam mengarah ke wajah dan dada atas.
3. **Visibilitas Landmark Kamera**:
   * **Wajib terlihat jelas**: Kepala bagian atas, hidung, kedua telinga, dan kedua ujung bahu.
   * **Rambut / Aksesori**: Selipkan rambut atau rapikan jilbab agar kedua telinga tidak tertutup sepenuhnya (MediaPipe membutuhkan visibilitas telinga $\ge 0.5$).
   * **Pencahayaan**: Hindari membelakangi jendela terang (*backlight*). Gunakan penerangan ruangan yang merata.

---

## 2. Definisi 4 Kelas Postur

Instruksikan partisipan untuk memperagakan postur sesuai definisi penelitian berikut:

| No | Kelas | Penamaan File / Label | Deskripsi Peragaan Partisipan |
| :---: | :--- | :--- | :--- |
| **0** | **Kalibrasi** *(Bukan Kelas)* | *(Fase kalibrasi)* | Duduk postur netral/tegak santai selama 30 detik, pandangan lurus, tidak banyak bergerak. |
| **1** | **Tegak** | `tegak` | Duduk tegak ergonomis, punggung bersandar wajar, bahu relaks, pandangan lurus ke layar. |
| **2** | **Kepala Maju** | `kepala_maju` | Kepala dan leher condong menjulur ke depan mendekati layar (*forward head posture*), posisi bahu tetap. |
| **3** | **Membungkuk** | `membungkuk` | Punggung melengkung ke depan dan bahu melorot ke bawah (*slouching*). |
| **4** | **Miring** | `miring` | Badan atau bahu condong miring ke salah satu sisi (kiri atau kanan). |

---

## 3. CARA 1: Mode A — Pengambilan Langsung Menggunakan Webcam

Gunakan cara ini jika Anda berhadapan langsung dengan partisipan dan merekam data secara *real-time* menggunakan antarmuka OpenCV.

### Langkah Operasional:

1. Buka terminal PowerShell di folder proyek.
2. Jalankan perintah perekaman untuk ID partisipan terkait:
   ```powershell
   .\.venv\Scripts\python.exe src/01_collect_data.py --participant P001 --session S001
   ```
3. Jendela kamera OpenCV akan terbuka:
   * **Fase 1: Kalibrasi Netral (30 Detik)**
     * Partisipan duduk tegak netral.
     * Tekan tombol **`[SPACE]`** (Spasi) untuk memulai hitung mundur 3 detik, lalu biarkan sistem merekam selama 30 detik.
     * Sistem otomatis memverifikasi kestabilan postur partisipan.
   * **Fase 2: Perekaman 4 Kelas (Masing-masing 40 Detik)**
     * Sistem akan berurutan meminta kelas: `tegak` $\rightarrow$ `kepala_maju` $\rightarrow$ `membungkuk` $\rightarrow$ `miring`.
     * Partisipan memperagakan postur yang diminta, lalu tekan **`[SPACE]`** untuk mulai merekam.
     * Tunggu durasi berjalan hingga selesai.

### Tombol Kontrol Cepat Keyboard:
* **`[SPACE]`** : Mulai / Jeda (*Pause*) / Lanjutkan (*Resume*). Durasi saat dijeda tidak akan dihitung.
* **`[R]`** : **Ulangi segmen ini**. Jika pose salah di tengah jalan, tekan `R` untuk menghapus rekaman kelas tersebut dan mulai dari 0 detik.
* **`[1]` / `[2]` / `[3]` / `[4]`** : Lompat/ulang kelas tertentu saat berada di mode siap atau layar ringkasan (`1=tegak`, `2=kepala_maju`, `3=membungkuk`, `4=miring`).
* **`[C]`** : Ulangi fase kalibrasi 30 detik.
* **`[F]`** : **Konfirmasi & Finalisasi**. Hanya ditekan di layar ringkasan akhir jika status menunjukkan `LULUS (SIAP FINALISASI)`.
* **`[Q]` / `[ESC]`** : **Batalkan sesi & hapus bersih**. Jika partisipan tidak melanjutkan sesi, menekan `Q`/`ESC` (atau `Ctrl+C`) akan **menghapus bersih** seluruh file sementara dan folder partisipan tersebut sehingga ID yang sama dapat langsung dipakai ulang tanpa residu.

---

## 4. CARA 2: Mode B — Pengambilan Melalui Impor Rekaman Video

Gunakan cara ini jika Anda merekam partisipan terlebih dahulu menggunakan aplikasi kamera laptop bawaan (misal *Windows Camera* / *OBS*), atau jika partisipan mengumpulkan video rekaman mandiri.

### Langkah 1: Struktur File Video Wajib

Simpan 4 file video untuk setiap partisipan di direktori `data/raw_videos/<participant_id>/`:

```text
data/raw_videos/
└── P001/
    ├── tegak.mp4          <-- DURASI WAJIB: MINIMAL 60 - 70 DETIK
    ├── kepala_maju.mp4    <-- Durasi minimal: 30 - 40 detik
    ├── membungkuk.mp4     <-- Durasi minimal: 30 - 40 detik
    └── miring.mp4         <-- Durasi minimal: 30 - 40 detik
```
*(Format yang didukung: `.mp4`, `.avi`, `.mov`, `.mkv`).*

> [!CRITICAL]
> **ATURAN PROTOKOL VIDEO `tegak.mp4`**:
> * **Detik 0 s.d. 30**: Digunakan untuk **Fase Kalibrasi Postur Netral**. Partisipan harus duduk diam tegak netral.
> * **Detik 30 s.d. Selesai**: Digunakan sebagai **Sampel Berlabel `tegak`** (minimal 30 detik).
> * **Total durasi `tegak.mp4` WAJIB $\ge 60$ detik**. Jika video kurang dari 60 detik, sistem otomatis **menolak** video untuk mencegah pengurangan durasi kalibrasi diam-diam.

---

### Langkah 2: Preflight Check (Pemeriksaan Durasi Cepat)

Sebelum memproses MediaPipe, jalankan pengecekan durasi:
```powershell
.\.venv\Scripts\python.exe src/02_extract_features.py --participant P001 --preflight-only
```
Pastikan terminal menampilkan **`PREFLIGHT LULUS`**.

---

### Langkah 3: Ekstraksi dan Finalisasi

Jalankan ekstraksi fitur (otomatis memisahkan kalibrasi, menghitung fitur geometris, dan memfinalisasi data):

* **Satu partisipan:**
  ```powershell
  .\.venv\Scripts\python.exe src/02_extract_features.py --participant P001 --session S001
  ```
* **Banyak partisipan sekaligus:**
  ```powershell
  .\.venv\Scripts\python.exe src/02_extract_features.py --participant P001 P002 P003 --session S001
  ```
* **Semua partisipan yang ada di folder `data/raw_videos/`:**
  ```powershell
  .\.venv\Scripts\python.exe src/02_extract_features.py --all --session S001
  ```

---

## 5. Pemeriksaan Kualitas & Validasi Dataset Akhir

Setelah satu atau beberapa sesi selesai diambil/diekstraksi, tim wajib memverifikasi integritas dataset dengan perintah berikut:

### 1. Periksa Daftar Sesi yang Masuk
```powershell
.\.venv\Scripts\python.exe src/03_validate_dataset.py --list-sessions
```
* Pastikan kolom `STATUS` bernilai **`finalized`**.
* Pastikan kolom `CALIB` bernilai **`passed`**.

### 2. Bangun Ulang Dataset Gabungan & Periksa Laporan Validasi
```powershell
.\.venv\Scripts\python.exe src/03_validate_dataset.py --rebuild
```
Perintah ini akan menyusun ulang file:
* `data/processed_csv/dataset_features_raw.csv` (fitur mentah)
* `data/processed_csv/dataset_features_calibrated.csv` (fitur terkalibrasi)

Pastikan laporan validasi di terminal dan di folder `results/validation_reports/` berstatus:
> **Status: LULUS (PASSED) | Error: 0**

---

## 6. Aturan Kolaborasi Git (2 Orang / Tim)

1. **Bagi Rentang ID Partisipan:** Setiap anggota wajib menggunakan `participant_id` yang berbeda (misal Anggota A: `P001`–`P010`, Anggota B: `P011`–`P020`) agar tidak pernah terjadi bentrok file.
2. **Validasi Sebelum Commit:** Pastikan sesi sudah berstatus `finalized` dan lolos validasi sebelum melakukan `git add` dan `git commit` pada `data/processed_csv/participants/<PID>/` dan `data/manifests/sessions/<PID>_<SID>.json`.
3. **Jangan Commit Video & Dataset Gabungan:** `data/raw_videos/`, `data/staging/`, serta kedua file gabungan `dataset_features_raw.csv` dan `dataset_features_calibrated.csv` otomatis diabaikan oleh `.gitignore`.
4. **Rebuild Setelah `git pull`:** Setiap kali menarik pembaruan dari rekan tim (`git pull`), jalankan:
   ```powershell
   .\.venv\Scripts\python.exe src/03_validate_dataset.py --rebuild
   ```
   untuk menyatukan seluruh CSV partisipan menjadi `dataset_features_raw.csv` dan `dataset_features_calibrated.csv` di komputer masing-masing.

---

## 7. Penanganan Masalah (*Troubleshooting*)

| Masalah | Penyebab | Solusi |
| :--- | :--- | :--- |
| **Video tegak ditolak (`Video tegak terlalu pendek`)** | Durasi video `tegak.mp4` $< 60$ detik. | Rekam ulang video `tegak.mp4` dengan durasi minimal 60–75 detik (30 detik pertama netral, sisanya tegak). |
| **Banyak frame ditolak (`low_visibility:LEFT_EAR`)** | Telinga tertutup rambut, pencahayaan gelap, atau wajah terlalu miring. | Rapikan rambut/jilbab agar kedua daun telinga terlihat jelas oleh kamera laptop. |
| **Kalibrasi Gagal (`postur tidak stabil`)** | Partisipan banyak bergerak atau menoleh saat fase kalibrasi 30 detik. | Ulangi kalibrasi (`[C]` di Mode A). Ingatkan partisipan untuk duduk tenang selama 30 detik. |
| **Ingin memproses ulang video yang sudah ada** | Folder sesi sudah ada di staging/final. | Tambahkan flag `--overwrite` saat menjalankan perintah: <br>`python src/02_extract_features.py -p P001 -s S001 --overwrite` |
| **Partisipan batal / tidak jadi melanjutkan** | Sesi berhenti di tengah atau ingin menghapus partisipan sepenuhnya. | Jika saat webcam menekan `Q`/`ESC`, data otomatis terhapus bersih. Untuk menghapus manual via terminal:<br>• Hapus 1 partisipan: `.\.venv\Scripts\python.exe src/03_validate_dataset.py --delete-participant P001`<br>• Hapus semua sesi menggantung: `.\.venv\Scripts\python.exe src/03_validate_dataset.py --purge-unfinished` |
