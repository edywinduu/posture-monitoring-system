"""Pemrosesan frame bersama (webcam & video) dan impor video (Mode B).

Kedua mode akuisisi memakai :class:`SegmentRecorder` yang sama:
frame -> estimator pose -> utils.geometry.compute_features_cfg -> baris CSV
diagnostik dengan kolom ``utils.schema.DIAGNOSTIC_COLUMNS``.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from utils.geometry import compute_features_cfg
from utils.schema import (
    CLASSES, DIAGNOSTIC_COLUMNS, FEATURE_NAMES, LANDMARK_NAMES, PHASE_CALIBRATION,
    PHASE_SAMPLE, SOURCE_VIDEO, VALID_COHORTS, make_sample_id,
)

EstimatorFactory = Callable[[], object]


class VideoError(RuntimeError):
    """Video hilang, rusak, atau tidak memenuhi protokol."""


# ----------------------------------------------------------------------------
# Sampling & perekaman segmen
# ----------------------------------------------------------------------------
class FrameSampler:
    """Menerima frame paling banyak ``target_fps`` per detik (berbasis timestamp)."""

    def __init__(self, target_fps: float | None):
        self.interval = 1.0 / float(target_fps) if target_fps and target_fps > 0 else 0.0
        self._next = None

    def accept(self, t: float) -> bool:
        if self.interval == 0.0:
            return True
        if self._next is None or t >= self._next - 1e-9:
            # Jadwal tetap (bukan relatif ke frame terakhir) agar laju stabil.
            base = t if self._next is None else self._next
            self._next = base + self.interval
            while self._next <= t:
                self._next += self.interval
            return True
        return False


def resize_frame(frame: np.ndarray, resize_width: int | None) -> np.ndarray:
    if not resize_width:
        return frame
    h, w = frame.shape[:2]
    if w == resize_width:
        return frame
    new_h = int(round(h * resize_width / w))
    return cv2.resize(frame, (int(resize_width), new_h), interpolation=cv2.INTER_AREA)


@dataclass
class SegmentMeta:
    participant_id: str
    session_id: str
    label: str              # kelas, atau "" untuk kalibrasi
    phase: str              # calibration | sample
    source_mode: str        # webcam | video
    source_video: str       # nama file (video) atau ""
    source_segment: str     # mis. "video_tegak", "webcam_kepala_maju_t2"
    cohort: str = "dev"
    condition_tag: str = ""


class SegmentRecorder:
    """Memproses frame satu segmen (kalibrasi atau satu kelas)."""

    def __init__(self, cfg: dict, meta: SegmentMeta, estimator):
        if meta.phase == PHASE_SAMPLE and meta.label not in CLASSES:
            raise ValueError(f"Label tidak valid: {meta.label!r}")
        if meta.phase == PHASE_CALIBRATION and meta.label:
            raise ValueError("Segmen kalibrasi tidak boleh memiliki label kelas")
        allowed_cohorts = tuple(cfg.get("cohorts", {}).get("allowed", VALID_COHORTS))
        if meta.cohort not in allowed_cohorts:
            raise ValueError(f"Cohort tidak valid: {meta.cohort!r} (diizinkan: {allowed_cohorts})")
        allowed_tags = cfg.get("condition_tags")
        if allowed_tags is not None and meta.condition_tag not in allowed_tags:
            raise ValueError(
                f"condition_tag tidak valid: {meta.condition_tag!r} (diizinkan: {list(allowed_tags)})"
            )
        self.cfg = cfg
        self.meta = meta
        self.estimator = estimator
        self.rows: list[dict] = []
        self.n_read = 0  # frame yang dibaca dari sumber dalam segmen ini
        v = cfg["versions"]
        self._versions = (str(v["schema_version"]), str(v["feature_version"]),
                          str(v["calibration_version"]))
        self._resize = cfg["processing"].get("resize_width")

    def process(self, frame_bgr: np.ndarray, frame_index: int, timestamp_s: float):
        """Proses satu frame terpilih; mengembalikan (row, FeatureResult, landmarks)."""
        frame = resize_frame(frame_bgr, self._resize)
        h, w = frame.shape[:2]
        try:
            landmarks = self.estimator.detect(frame, int(round(timestamp_s * 1000)))
            error = None
        except Exception as exc:  # noqa: BLE001 - dicatat sebagai alasan penolakan
            landmarks, error = None, f"estimator_error:{type(exc).__name__}"
        res = compute_features_cfg(landmarks, w, h, self.cfg)
        reasons = list(res.rejection_reasons)
        if error:
            reasons = [error]
        m = self.meta
        label_for_id = m.label if m.phase == PHASE_SAMPLE else "calibration"
        row = {
            "participant_id": m.participant_id,
            "session_id": m.session_id,
            "cohort": m.cohort,
            "sample_id": make_sample_id(m.participant_id, m.session_id, label_for_id,
                                        m.source_segment, frame_index),
            "label": m.label,
            "phase": m.phase,
            "frame_index": int(frame_index),
            "timestamp_seconds": round(float(timestamp_s), 6),
            "source_mode": m.source_mode,
            "source_video": m.source_video,
            "source_segment": m.source_segment,
            "condition_tag": m.condition_tag,
            "frame_width": int(w),
            "frame_height": int(h),
            "schema_version": self._versions[0],
            "feature_version": self._versions[1],
            "calibration_version": self._versions[2],
            "landmark_quality": res.landmark_quality,
            "is_valid_frame": int(res.is_valid_frame and not error),
            "ear_features_valid": int(res.ear_features_valid and not error),
            "rejection_reason": ";".join(reasons),
        }
        for f in FEATURE_NAMES:
            row[f"raw_{f}"] = res.features[f]
        for name in LANDMARK_NAMES:
            p = landmarks.get(name) if landmarks else None
            key = name.lower()
            row[f"lm_{key}_x"] = p[0] if p else math.nan
            row[f"lm_{key}_y"] = p[1] if p else math.nan
            row[f"lm_{key}_vis"] = p[2] if p else math.nan
        self.rows.append(row)
        return row, res, landmarks

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=DIAGNOSTIC_COLUMNS)

    def close(self):
        if hasattr(self.estimator, "close"):
            self.estimator.close()


def segment_stats(df: pd.DataFrame, n_read: int, duration_s: float) -> dict:
    """Statistik frame satu segmen untuk manifest."""
    n_proc = int(len(df))
    n_valid = int(df["is_valid_frame"].astype(int).sum()) if n_proc else 0
    reasons: Counter = Counter()
    if n_proc:
        for r in df.loc[df["is_valid_frame"].astype(int) == 0, "rejection_reason"]:
            for part in str(r).split(";"):
                if part:
                    reasons[part] += 1
    return {
        "frames_read": int(n_read),
        "frames_processed": n_proc,
        "frames_valid": n_valid,
        "frames_rejected": n_proc - n_valid,
        "valid_ratio": round(n_valid / n_proc, 6) if n_proc else 0.0,
        "rejection_reasons": dict(reasons),
        "actual_duration_seconds": round(float(duration_s), 3),
    }


# ----------------------------------------------------------------------------
# Mode B: video
# ----------------------------------------------------------------------------
@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    duration_seconds: float
    width: int
    height: int


def probe_video(path: str | Path) -> VideoInfo:
    """Memastikan video ada, dapat dibuka, dan memiliki FPS/frame yang wajar."""
    path = Path(path)
    if not path.exists():
        raise VideoError(f"File video tidak ditemukan: {path}")
    if path.stat().st_size == 0:
        raise VideoError(f"File video kosong (0 byte): {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError(f"Video tidak dapat dibuka (rusak/codec tidak didukung): {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoError(f"Frame pertama video tidak dapat dibaca: {path}")
        if not (1.0 <= fps <= 240.0):
            raise VideoError(f"FPS video tidak valid ({fps}): {path}")
        if count <= 0:
            raise VideoError(f"Jumlah frame video tidak diketahui/0: {path}")
    finally:
        cap.release()
    return VideoInfo(str(path), fps, count, count / fps, w, h)


def find_class_videos(participant_dir: Path, extensions: list[str]) -> tuple[dict[str, Path], list[str]]:
    """Mencari tepat satu video per kelas. Mengembalikan (peta, daftar_error)."""
    found: dict[str, Path] = {}
    errors: list[str] = []
    if not participant_dir.is_dir():
        return found, [f"Folder partisipan tidak ditemukan: {participant_dir}"]
    for cls in CLASSES:
        cands = [participant_dir / f"{cls}{ext}" for ext in extensions]
        cands = [c for c in cands if c.exists()]
        if not cands:
            errors.append(f"Video kelas '{cls}' tidak ditemukan ({cls}{{{','.join(extensions)}}})")
        elif len(cands) > 1:
            errors.append(f"Lebih dari satu video untuk kelas '{cls}': {[c.name for c in cands]}")
        else:
            found[cls] = cands[0]
    return found, errors


def process_video_segments(
    video_path: Path,
    routes: list[tuple[float, float | None, SegmentRecorder]],
    target_fps: float,
) -> dict:
    """Membaca video sekali dan meneruskan frame ke recorder sesuai rentang waktu.

    ``routes``: daftar (mulai_detik, akhir_detik|None, recorder). Rentang
    bersifat setengah terbuka [mulai, akhir) dan TIDAK boleh tumpang tindih,
    sehingga satu frame tidak pernah masuk ke dua segmen.
    Timestamp frame = frame_index / FPS (FPS dari metadata video).
    """
    ordered = sorted(routes, key=lambda r: r[0])
    for (s1, e1, _), (s2, _, _) in zip(ordered, ordered[1:]):
        if e1 is None or e1 > s2:
            raise ValueError("Rentang segmen video tumpang tindih")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoError(f"Video tidak dapat dibuka: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not (1.0 <= fps <= 240.0):
        cap.release()
        raise VideoError(f"FPS video tidak valid ({fps}): {video_path}")
    samplers = [FrameSampler(target_fps) for _ in ordered]
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t = idx / fps
            for k, (start, end, rec) in enumerate(ordered):
                if t >= start and (end is None or t < end):
                    rec.n_read += 1  # durasi segmen = rec.n_read / fps
                    if samplers[k].accept(t):
                        rec.process(frame, idx, t)
                    break
            idx += 1
    finally:
        cap.release()
    return {
        "frames_decoded": idx,
        "fps": fps,
        "decoded_duration_seconds": idx / fps,
    }
