"""Pembungkus MediaPipe Pose Landmarker (Tasks API).

Versi MediaPipe yang terpasang (diverifikasi: mediapipe 1.1.1) TIDAK lagi
menyediakan ``mediapipe.solutions.pose``; hanya Tasks API
``mediapipe.tasks.python.vision.PoseLandmarker`` yang tersedia, dengan file
model ``.task`` terpisah. Nama landmark diambil dari enum
``vision.PoseLandmark`` (NOSE=0, LEFT_EAR=7, RIGHT_EAR=8, LEFT_SHOULDER=11,
RIGHT_SHOULDER=12) dan diverifikasi saat inisialisasi.

Antarmuka estimator yang dipakai pipeline hanya::

    detect(frame_bgr, timestamp_ms) -> dict[name, (x, y, visibility)] | None

sehingga unit test dapat memakai estimator palsu tanpa MediaPipe.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from utils.config import resolve_project_path
from utils.schema import LANDMARK_NAMES


class PoseEstimatorError(RuntimeError):
    pass


class Estimator(Protocol):
    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> dict | None: ...
    def close(self) -> None: ...


class MediaPipePoseEstimator:
    """PoseLandmarker mode VIDEO (memakai pelacakan antar-frame).

    Buat instance BARU untuk setiap segmen (kalibrasi / tiap kelas) agar
    pelacakan tidak terbawa antar-segmen. Timestamp harus naik monoton;
    jika tidak, dinaikkan 1 ms secara otomatis.
    """

    def __init__(self, cfg: dict):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:  # pragma: no cover
            raise PoseEstimatorError(
                "MediaPipe tidak terpasang. Jalankan: pip install -r requirements.txt"
            ) from exc
        mc = cfg["mediapipe"]
        model_path = resolve_project_path(mc["model_path"])
        if not Path(model_path).exists():
            raise PoseEstimatorError(
                f"File model MediaPipe tidak ditemukan: {model_path}. "
                "Unduh model (lihat README bagian Instalasi) atau ubah "
                "mediapipe.model_path di config/settings.yaml."
            )
        self._mp = mp
        members = vision.PoseLandmark.__members__
        missing = [n for n in LANDMARK_NAMES if n not in members]
        if missing:
            raise PoseEstimatorError(f"Landmark tidak tersedia di API MediaPipe: {missing}")
        self._index = {n: int(members[n].value) for n in LANDMARK_NAMES}
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=int(mc["num_poses"]),
            min_pose_detection_confidence=float(mc["min_pose_detection_confidence"]),
            min_pose_presence_confidence=float(mc["min_pose_presence_confidence"]),
            min_tracking_confidence=float(mc["min_tracking_confidence"]),
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = -1
        self.model_path = str(model_path)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> dict | None:
        import cv2

        ts = int(timestamp_ms)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect_for_video(image, ts)
        if not result.pose_landmarks:
            return None
        pose = result.pose_landmarks[0]
        out = {}
        for name, idx in self._index.items():
            lm = pose[idx]
            vis = lm.visibility if lm.visibility is not None else float("nan")
            out[name] = (float(lm.x), float(lm.y), float(vis))
        return out

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def mediapipe_version() -> str | None:
    try:
        import mediapipe as mp
        return getattr(mp, "__version__", None)
    except ImportError:  # pragma: no cover
        return None
