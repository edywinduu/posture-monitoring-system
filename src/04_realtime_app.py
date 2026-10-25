"""Aplikasi Pemantauan Real-Time (Tahap Diagnostik Geometri & Kalibrasi).

CATATAN PENTING SESUAI ATURAN PENELITIAN:
* Pada tahap ini model klasifikasi (Random Forest / SVM / MLP) BELUM dilatih.
* Aplikasi ini TIDAK memuat classifier palsu atau menampilkan prediksi kelas
  rekayasa. Panel status secara eksplisit menampilkan bahwa model klasifikasi
  belum tersedia.
* Aplikasi ini juga TIDAK memberikan klaim diagnosis medis; yang ditampilkan
  hanyalah pengamatan fitur geometris mentah & terkalibrasi secara real-time.

Kontrol jendela OpenCV:
* [C]     : Jalankan / ulangi kalibrasi postur netral 30 detik secara langsung
* [L]     : Muat referensi kalibrasi dari sesi yang sudah ada (--participant & --session)
* [Q/ESC] : Keluar
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.calibration import CalibrationResult, calibrate_value, compute_reference  # noqa: E402
from utils.config import ConfigError, load_config, override, resolve_path  # noqa: E402
from utils.drawing import (  # noqa: E402
    COLOR_ACCENT,
    COLOR_BAD,
    COLOR_INFO,
    COLOR_MUTED,
    COLOR_OK,
    COLOR_WARN,
    draw_panel,
    draw_progress_bar,
    format_feature_lines,
    prepare_display_frame,
)
from utils.geometry import compute_features_cfg  # noqa: E402
from utils.pose_estimator import MediaPipePoseEstimator, PoseEstimatorError  # noqa: E402
from utils.schema import FEATURE_NAMES, PHASE_CALIBRATION, SOURCE_WEBCAM  # noqa: E402
from utils.session import CALIB_REF_FILE, SessionError, SessionStore  # noqa: E402
from utils.video_processing import FrameSampler, SegmentMeta, SegmentRecorder  # noqa: E402


def _try_load_existing_calibration(
    cfg: dict, participant_id: str | None, session_id: str
) -> CalibrationResult | None:
    if not participant_id:
        return None
    out_ref = resolve_path(cfg, "participants_out") / participant_id / session_id / CALIB_REF_FILE
    if out_ref.exists():
        import json

        return CalibrationResult.from_dict(json.loads(out_ref.read_text(encoding="utf-8")))
    try:
        store = SessionStore(cfg, participant_id, session_id)
        return store.load_calibration()
    except Exception:  # noqa: BLE001
        return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Aplikasi real-time untuk inspeksi landmark MediaPipe Pose, kualitas deteksi, "
        "fitur geometris, dan kalibrasi individual (tanpa classifier palsu)."
    )
    p.add_argument("--config", "-c", default=None, help="Path ke config/settings.yaml.")
    p.add_argument("--camera", type=int, default=None, help="Override indeks kamera webcam.")
    p.add_argument(
        "--participant",
        "-p",
        default=None,
        help="Opsional: participant_id (mis. P001) untuk memuat referensi kalibrasi sesi yang ada.",
    )
    p.add_argument("--session", "-s", default="S001", help="Opsional: session_id referensi kalibrasi (default: S001).")
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Verifikasi konfigurasi, model MediaPipe, dan status classifier tanpa membuka webcam.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.camera is not None:
            cfg = override(cfg, {"webcam": {"camera_index": int(args.camera)}})
    except ConfigError as exc:
        print(f"[ERROR KONFIGURASI] {exc}", file=sys.stderr)
        return 2

    calib = _try_load_existing_calibration(cfg, args.participant, args.session)

    if args.check_only:
        try:
            with MediaPipePoseEstimator(cfg) as est:
                print(f"Model MediaPipe siap: {est.model_path}")
        except PoseEstimatorError as exc:
            print(f"[ERROR MEDIAPIPE] {exc}", file=sys.stderr)
            return 1
        print("Status classifier: BELUM TERSEDIA (model klasifikasi belum dilatih pada tahap pipeline data).")
        if calib is not None:
            print(f"Referensi kalibrasi dimuat ({args.participant}/{args.session}): status={calib.status}")
        else:
            print("Referensi kalibrasi: belum dimuat (dapat dikalibrasi langsung dengan tombol [C]).")
        return 0

    wc = cfg["webcam"]
    cap = cv2.VideoCapture(int(wc["camera_index"]))
    if not cap.isOpened():
        print(f"[ERROR] Webcam index {wc['camera_index']} tidak dapat dibuka.", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(wc["frame_width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(wc["frame_height"]))

    vis_thr = float(cfg["landmarks"]["visibility_threshold"])
    mirror = bool(wc["mirror_display"])
    cal_target_s = float(cfg["durations"]["calibration_seconds"])
    target_fps = float(cfg["processing"]["target_fps"])

    calibrating = False
    cal_rec: SegmentRecorder | None = None
    cal_sampler = FrameSampler(target_fps)
    cal_elapsed = 0.0
    cal_last_wall: float | None = None
    cal_frame_idx = 0

    win = "Pemantauan Postur Laptop Real-Time (Mode Geometri & Kalibrasi)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        with MediaPipePoseEstimator(cfg) as est:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                now = time.monotonic()
                h, w = frame.shape[:2]

                if calibrating and cal_rec is not None:
                    dt = 0.0 if cal_last_wall is None else max(0.0, now - cal_last_wall)
                    cal_last_wall = now
                    cal_elapsed += dt
                    cal_rec.n_read += 1
                    if cal_sampler.accept(cal_elapsed):
                        _, fres, lm = cal_rec.process(frame, cal_frame_idx, cal_elapsed)
                    else:
                        lm = est.detect(frame, int(round(now * 1000)))
                        fres = compute_features_cfg(lm, w, h, cfg)
                    cal_frame_idx += 1
                    if cal_elapsed >= cal_target_s:
                        df = cal_rec.to_dataframe()
                        calib = compute_reference(df, cfg)
                        cal_rec.close()
                        cal_rec = None
                        calibrating = False
                else:
                    lm = est.detect(frame, int(round(now * 1000)))
                    fres = compute_features_cfg(lm, w, h, cfg)

                cal_vals = None
                if calib is not None and calib.passed:
                    cal_vals = {
                        f: calibrate_value(f, fres.features[f], calib.reference.get(f))
                        for f in FEATURE_NAMES
                    }

                canvas = prepare_display_frame(frame, lm, vis_threshold=vis_thr, mirror_display=mirror)
                info_lines = [
                    ("Classifier: BELUM TERSEDIA (model belum dilatih)", COLOR_WARN),
                    ("Mode: Pengamatan fitur geometris (bukan diagnosis medis)", COLOR_MUTED),
                ]
                if calibrating:
                    info_lines.append((f"Kalibrasi berlangsung: {cal_elapsed:.1f}s / {cal_target_s:.1f}s", COLOR_ACCENT))
                    draw_progress_bar(
                        canvas, 16, h - 42, w - 32, 24, cal_elapsed / cal_target_s, COLOR_ACCENT, "Kalibrasi postur netral"
                    )
                elif calib is None:
                    info_lines.append(("Kalibrasi: BELUM TERSEDIA — tekan [C] untuk kalibrasi 30 detik", COLOR_WARN))
                elif calib.passed:
                    info_lines.append((f"Kalibrasi: AKTIF (valid {calib.n_valid}/{calib.n_processed} frame)", COLOR_OK))
                else:
                    info_lines.append((f"Kalibrasi: GAGAL ({'; '.join(calib.reasons)[:55]})", COLOR_BAD))
                info_lines.append(("[C] Kalibrasi 30s | [L] Muat ulang referensi | [Q/ESC] Keluar", COLOR_MUTED))

                y_next = draw_panel(canvas, 16, 16, min(650, w - 32), info_lines, title="PEMANTAUAN POSTUR REAL-TIME")
                draw_panel(
                    canvas,
                    16,
                    y_next,
                    min(650, w - 32),
                    format_feature_lines(fres, cal_vals),
                    title="Fitur Geometris (Mentah & Terkalibrasi)",
                )
                cv2.imshow(win, canvas)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("c"), ord("C")) and not calibrating:
                    if cal_rec is not None:
                        cal_rec.close()
                    meta = SegmentMeta(
                        args.participant or "P000",
                        args.session,
                        "",
                        PHASE_CALIBRATION,
                        SOURCE_WEBCAM,
                        "",
                        "realtime_calibration",
                    )
                    cal_rec = SegmentRecorder(cfg, meta, MediaPipePoseEstimator(cfg))
                    cal_sampler = FrameSampler(target_fps)
                    cal_elapsed = 0.0
                    cal_last_wall = time.monotonic()
                    cal_frame_idx = 0
                    calibrating = True
                if key in (ord("l"), ord("L")) and not calibrating:
                    calib = _try_load_existing_calibration(cfg, args.participant, args.session)
    finally:
        if cal_rec is not None:
            cal_rec.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
