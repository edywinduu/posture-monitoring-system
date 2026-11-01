"""Fixture pytest.

PERINGATAN: Semua data di sini SINTETIS dan hanya untuk unit test teknis.
Data ditulis ke folder sementara pytest (tmp_path), TIDAK PERNAH ke data/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import load_config, override  # noqa: E402

# Landmark sintetis "tegak" (koordinat ternormalisasi, visibilitas tinggi).
SYNTHETIC_UPRIGHT = {
    "NOSE": (0.50, 0.35, 0.99),
    "LEFT_EAR": (0.56, 0.33, 0.99),
    "RIGHT_EAR": (0.44, 0.33, 0.99),
    "LEFT_SHOULDER": (0.65, 0.60, 0.99),
    "RIGHT_SHOULDER": (0.35, 0.60, 0.99),
}


class FakeEstimator:
    """Estimator palsu (SINTETIS). Menghasilkan landmark tetap + noise kecil.

    ``fail_every``: setiap frame ke-n mengembalikan None (simulasi gagal deteksi).
    """

    def __init__(self, base=None, noise=0.002, fail_every=0, seed=0):
        self.base = base or SYNTHETIC_UPRIGHT
        self.noise = noise
        self.fail_every = fail_every
        self.rng = np.random.default_rng(seed)
        self.calls = 0
        self.closed = False

    def detect(self, frame, timestamp_ms):
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            return None
        return {k: (x + self.rng.normal(0, self.noise), y + self.rng.normal(0, self.noise), v)
                for k, (x, y, v) in self.base.items()}

    def close(self):
        self.closed = True


@pytest.fixture
def cfg(tmp_path):
    """Konfigurasi proyek dengan path ke tmp_path dan durasi diperkecil untuk test."""
    base = load_config()
    d = tmp_path / "data"
    return override(base, {
        "paths": {
            "raw_videos": str(d / "raw_videos"),
            "staging": str(d / "staging"),
            "processed": str(d / "processed_csv"),
            "participants_out": str(d / "processed_csv" / "participants"),
            "dataset_raw": str(d / "processed_csv" / "dataset_features_raw.csv"),
            "dataset_calibrated": str(d / "processed_csv" / "dataset_features_calibrated.csv"),
            "dataset_raw_dev": str(d / "processed_csv" / "dataset_features_raw_dev.csv"),
            "dataset_raw_holdout": str(d / "processed_csv" / "dataset_features_raw_holdout.csv"),
            "dataset_calibrated_dev": str(d / "processed_csv" / "dataset_features_calibrated_dev.csv"),
            "dataset_calibrated_holdout": str(d / "processed_csv" / "dataset_features_calibrated_holdout.csv"),
            "manifests": str(d / "manifests" / "sessions"),
            "logs": str(tmp_path / "results" / "logs"),
            "validation_reports": str(tmp_path / "results" / "validation_reports"),
        },
        "durations": {"calibration_seconds": 3.0, "class_target_seconds": 3.0, "class_min_seconds": 2.0},
        "processing": {"target_fps": 10.0},
        "calibration": {"min_valid_frames": 10},
        "validation": {"min_valid_frames_per_class": 10},
        "delete_raw_video_after_extract": False,
    })


def write_synthetic_video(path: Path, seconds: float, fps: int = 10, size=(320, 240)) -> Path:
    """Menulis video SINTETIS (frame abu-abu bernomor) untuk test I/O video."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), "VideoWriter mp4v tidak tersedia"
    for i in range(int(round(seconds * fps))):
        frame = np.full((h, w, 3), (i * 3) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def make_videos(cfg):
    """Membuat empat video sintetis untuk satu partisipan."""
    from utils.config import resolve_path
    from utils.session import ensure_default_participant_meta

    def _make(pid="P901", tegak_s=6.0, other_s=3.0, skip=(), with_consent=True):
        if with_consent:
            ensure_default_participant_meta(cfg, pid, consent_given=True)
        pdir = resolve_path(cfg, "raw_videos") / pid
        for cls in ("tegak", "kepala_maju", "membungkuk", "miring"):
            if cls in skip:
                continue
            write_synthetic_video(pdir / f"{cls}.mp4", tegak_s if cls == "tegak" else other_s)
        return pdir

    return _make
