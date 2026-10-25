"""Visualisasi landmark, kerangka tubuh atas, dan panel status OpenCV.

Catatan penting mengenai pencerminan (mirror_display):
* Ekstraksi fitur geometris SELALU dilakukan pada frame asli kamera/video.
* Jika ``mirror_display=True`` untuk antarmuka webcam, gambar dan koordinat x
  landmark dicerminkan (1 - x) HANYA untuk tampilan layar agar terasa alami
  bagi partisipan, sedangkan teks HUD digambar setelah pencerminan.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import cv2
import numpy as np

from utils.geometry import FeatureResult
from utils.schema import FEATURE_NAMES

Landmarks = Mapping[str, tuple[float, float, float]]

COLOR_OK = (60, 200, 80)
COLOR_WARN = (0, 190, 255)
COLOR_BAD = (50, 60, 230)
COLOR_INFO = (235, 235, 235)
COLOR_MUTED = (180, 180, 180)
COLOR_BG = (22, 22, 26)
COLOR_ACCENT = (255, 190, 60)

CONNECTIONS: tuple[tuple[str, str], ...] = (
    ("LEFT_SHOULDER", "RIGHT_SHOULDER"),
    ("LEFT_EAR", "RIGHT_EAR"),
    ("NOSE", "LEFT_EAR"),
    ("NOSE", "RIGHT_EAR"),
)


def _to_px(
    lm: Landmarks, name: str, w: int, h: int, mirror: bool
) -> tuple[int, int, float] | None:
    p = lm.get(name) if lm else None
    if p is None or not (math.isfinite(p[0]) and math.isfinite(p[1])):
        return None
    x = 1.0 - p[0] if mirror else p[0]
    y = p[1]
    vis = p[2] if p[2] is not None and math.isfinite(p[2]) else 0.0
    return int(round(x * w)), int(round(y * h)), float(vis)


def draw_landmarks(
    canvas: np.ndarray,
    landmarks: Landmarks | None,
    vis_threshold: float = 0.5,
    mirror_coords: bool = False,
) -> np.ndarray:
    """Menggambar landmark utama dan garis bantu pada ``canvas`` (in-place)."""
    if not landmarks:
        return canvas
    h, w = canvas.shape[:2]
    pts: dict[str, tuple[int, int, float]] = {}
    for name in ("NOSE", "LEFT_EAR", "RIGHT_EAR", "LEFT_SHOULDER", "RIGHT_SHOULDER"):
        p = _to_px(landmarks, name, w, h, mirror_coords)
        if p is not None:
            pts[name] = p

    for a, b in CONNECTIONS:
        if a in pts and b in pts:
            ok = pts[a][2] >= vis_threshold and pts[b][2] >= vis_threshold
            col = COLOR_OK if ok else COLOR_WARN
            cv2.line(canvas, pts[a][:2], pts[b][:2], col, 2, cv2.LINE_AA)

    if "LEFT_SHOULDER" in pts and "RIGHT_SHOULDER" in pts:
        ls, rs = pts["LEFT_SHOULDER"], pts["RIGHT_SHOULDER"]
        sm = ((ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2)
        cv2.circle(canvas, sm, 5, COLOR_ACCENT, -1, cv2.LINE_AA)
        if "NOSE" in pts:
            cv2.line(canvas, sm, pts["NOSE"][:2], COLOR_ACCENT, 1, cv2.LINE_AA)

    for name, (x, y, vis) in pts.items():
        col = COLOR_OK if vis >= vis_threshold else COLOR_BAD
        cv2.circle(canvas, (x, y), 6, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 7, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def draw_panel(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    lines: Sequence[tuple[str, tuple[int, int, int]]],
    title: str | None = None,
    alpha: float = 0.72,
) -> int:
    """Menggambar kotak semi-transparan berisi baris teks; mengembalikan y akhir."""
    line_h = 22
    pad = 10
    n_lines = len(lines) + (1 if title else 0)
    box_h = pad * 2 + n_lines * line_h
    H, W = canvas.shape[:2]
    x2, y2 = min(W - 1, x + w), min(H - 1, y + box_h)
    if x2 <= x or y2 <= y:
        return y
    sub = canvas[y:y2, x:x2]
    bg = np.full_like(sub, COLOR_BG)
    cv2.addWeighted(bg, alpha, sub, 1.0 - alpha, 0, sub)
    cv2.rectangle(canvas, (x, y), (x2, y2), (75, 75, 85), 1)
    cy = y + pad + 15
    if title:
        cv2.putText(canvas, title, (x + pad, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_ACCENT, 2, cv2.LINE_AA)
        cy += line_h
    for text, color in lines:
        cv2.putText(canvas, text, (x + pad, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        cy += line_h
    return y2 + 8


def draw_progress_bar(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    progress: float,
    color: tuple[int, int, int] = COLOR_OK,
    label: str = "",
) -> None:
    p = max(0.0, min(1.0, float(progress)))
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (40, 40, 45), -1)
    fill_w = int(round(w * p))
    if fill_w > 0:
        cv2.rectangle(canvas, (x, y), (x + fill_w, y + h), color, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (120, 120, 130), 1)
    if label:
        cv2.putText(canvas, label, (x + 8, y + h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.46, COLOR_INFO, 1, cv2.LINE_AA)


def format_feature_lines(
    res: FeatureResult | None,
    cal_values: Mapping[str, float] | None = None,
) -> list[tuple[str, tuple[int, int, int]]]:
    """Memformat fitur mentah (dan terkalibrasi bila tersedia) untuk panel HUD."""
    if res is None:
        return [("Fitur belum tersedia", COLOR_MUTED)]
    short = {
        "nose_shoulder_vdist_norm": "nose_vdist",
        "nose_shoulder_hoffset_norm": "nose_hoff ",
        "ear_shoulder_width_ratio": "ear_w_rat ",
        "shoulder_angle_deg": "sh_angle  ",
        "ear_shoulder_vdist_norm": "ear_vdist ",
    }
    out: list[tuple[str, tuple[int, int, int]]] = []
    q = res.landmark_quality
    q_txt = f"{q:.2f}" if math.isfinite(q) else "N/A"
    status_txt = "VALID" if res.is_valid_frame else f"DITOLAK ({res.rejection_reason or '-'})"
    status_col = COLOR_OK if res.is_valid_frame else COLOR_BAD
    out.append((f"Deteksi: {status_txt} | vis_min={q_txt}", status_col))
    for f in FEATURE_NAMES:
        rv = res.features.get(f, float("nan"))
        r_str = f"{rv:+.3f}" if math.isfinite(rv) else "  NaN "
        line = f"{short[f]}: raw={r_str}"
        if cal_values is not None and f in cal_values:
            cv = cal_values[f]
            c_str = f"{cv:+.3f}" if cv is not None and math.isfinite(cv) else "  NaN "
            line += f" | cal={c_str}"
        out.append((line, COLOR_INFO if math.isfinite(rv) else COLOR_WARN))
    return out


def prepare_display_frame(
    frame_bgr: np.ndarray,
    landmarks: Landmarks | None,
    vis_threshold: float = 0.5,
    mirror_display: bool = True,
) -> np.ndarray:
    """Menyiapkan salinan frame untuk layar (cermin opsional + gambar landmark)."""
    canvas = cv2.flip(frame_bgr, 1) if mirror_display else frame_bgr.copy()
    draw_landmarks(canvas, landmarks, vis_threshold=vis_threshold, mirror_coords=mirror_display)
    return canvas
