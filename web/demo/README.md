# Sikap · Web Demo Klasifikasi Postur (`web/demo/`)

Halaman demo tahap akhir penelitian *"Pengaruh Kalibrasi Per Pengguna terhadap Kinerja Klasifikasi
Postur Tubuh Bagian Atas Pengguna Laptop Berbasis Fitur Geometris MediaPipe Pose"*.

Alur: **izin → kamera → kalibrasi tegak 10 detik → klasifikasi 4 kelas real-time**
(`tegak`, `kepala_maju`, `membungkuk`, `miring`), dengan peringatan kalau postur berisiko bertahan
lebih lama dari batas yang dipilih.

Folder ini terpisah dari web perekaman data (`web/index.html`) dan tidak mengubah file lain.

## Isi

| File | Isi |
|---|---|
| `index.html` | Satu halaman: pop-up izin, kamera, hasil, riwayat sesi, statistik |
| `style.css` | Gaya poster Jepang minimalis (warna di `:root`) |
| `posture.js` | Fitur geometris, kalibrasi median/MAD, baseline aturan (salinan dari `web/app.js` dan `utils/`) |
| `app.js` | Kamera, MediaPipe Pose, alur kalibrasi, prediksi, tampilan |
| `demo_server.py` | Server kecil: menyajikan halaman + API model `.joblib` dan statistik LOSO |

## Menjalankan

Dari root proyek:

```powershell
.\.venv\Scripts\python.exe web/demo/demo_server.py --port 8001
```

(Atau jalankan `python web/demo/demo_server.py --port 8001`; server otomatis beralih ke `.venv` proyek bila tersedia.)

Buka `http://127.0.0.1:8001`.

- **Model `.joblib`** dibaca dari `models/classifiers/calibrated_<model>.joblib` hasil
  `src/05_train_models.py`. Pilihan **Otomatis** memakai model dengan F1 LOSO terbaik
  (sama seperti `best_model_calibrated.joblib`). Butuh `scikit-learn` dan `joblib` (lihat `requirements.txt`).
- **Statistik** (tabel perbandingan model, Δ F1 kalibrasi vs mentah, confusion matrix) dibaca dari
  `results/classification_reports/loso_evaluation_summary.json`.
- Kalau model/scikit-learn belum ada, halaman tetap jalan memakai **baseline aturan ambang**
  dari `config/settings.yaml` (`classification.rule_based.calibrated`), dan keterangannya muncul di bawah judul.

Halaman ini juga bisa dibuka lewat server perekaman (`web/server.py`) di `/demo/`, tapi di sana
hanya baseline aturan yang tersedia karena API model ada di `demo_server.py`.

## Privasi

Video tidak direkam dan tidak dikirim. MediaPipe berjalan di browser; yang dikirim ke server lokal
hanya 5 angka fitur terkalibrasi per prediksi, dan tidak ada yang disimpan ke disk.

## Catatan konsistensi

Rumus di `posture.js` harus sama dengan `utils/geometry.py`, `utils/calibration.py`, dan
`config/settings.yaml`. Kalau salah satunya diubah, sesuaikan juga `posture.js`.
Ambang kalibrasi dan baseline aturan otomatis diambil dari `settings.yaml` saat memakai `demo_server.py`.
