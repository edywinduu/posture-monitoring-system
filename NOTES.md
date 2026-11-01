# Catatan Lintas Fase (`NOTES.md`)

Dokumen ini mencatat temuan atau keputusan desain yang berada di luar cakupan **Fase 1 (Lapisan Data `schema_version: 1.1.0`)** agar tidak diperbaiki diam-diam dan dapat ditindaklanjuti pada fase berikutnya sesuai aturan kerja.

---

## 1. Keputusan Desain untuk Fase Klasifikasi & Baseline Aturan Ambang
* **Penggunaan Nilai Absolut (`abs`) untuk Fitur Lateral Bertanda**:
  * Pada [`utils/geometry.py`](utils/geometry.py), fitur `shoulder_angle_deg` dan `nose_shoulder_hoffset_norm` mempertahankan tanda positif/negatif (miring kiri vs miring kanan) sesuai kontrak `feature_version: 1.0.0`.
  * Sesuai keputusan pengguna, pada fase implementasi **baseline aturan ambang (*rule-based threshold*)** nanti, pemeriksaan kelas `miring` wajib menggunakan nilai absolut (`abs(raw_shoulder_angle_deg)`, `abs(cal_shoulder_angle_deg)`, `abs(raw_nose_shoulder_hoffset_norm)`, `abs(cal_nose_shoulder_hoffset_norm)`) agar kemiringan ke kiri dan ke kanan terdeteksi secara simetris.

## 2. Status `src/04_realtime_app.py` (Cakupan Fase Inferensi Real-Time)
* Saat ini [`src/04_realtime_app.py`](src/04_realtime_app.py) baru berfungsi sebagai **HUD visualisasi geometri dan kalibrasi real-time** (menampilkan 5 fitur `raw_*` dan `cal_*` tanpa memuat model `.pkl`/`.joblib` maupun prediksi kelas postur).
* Integrasi pemuatan model ML terlatih / baseline aturan ambang ke dalam HUD real-time akan dikerjakan pada fase aplikasi/inferensi setelah fase pelatihan & evaluasi LOSO selesai.

## 3. Temuan Teknis di Luar Fase 1 (Belum Diubah)
1. **Perilaku `--overwrite` yang Dibatalkan di Tengah Sesi (`utils/session.py`)**:
   * Apabila sebuah sesi sudah berstatus `finalized` lalu dijalankan ulang dengan flag `--overwrite` dan kemudian dibatalkan (`ESC`/`Q`) di tengah jalan, pemanggilan `store.purge()` akan menghapus folder sesi tersebut secara penuh (termasuk hasil finalisasi lama). Jika diinginkan mekanisme *rollback* ke sesi final lama saat `--overwrite` dibatalkan, hal tersebut dapat ditambahkan pada pemeliharaan `SessionStore` berikutnya.
2. **Timestamp Video Variable Frame Rate / VFR (`utils/video_processing.py`)**:
   * Fungsi `iter_video_frames` saat ini menghitung waktu frame sebagai `idx / fps` berdasarkan FPS header kontainer video. Apabila di masa depan digunakan video ponsel dengan *Variable Frame Rate* (VFR) ekstrem, pembacaan `cv2.CAP_PROP_POS_MSEC` dapat dipertimbangkan dengan tetap menjaga sifat monotonik timestamp MediaPipe (`timestamp_ms`).
