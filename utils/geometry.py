"""Ekstraksi fitur geometris tubuh bagian atas dari landmark MediaPipe Pose.

Modul ini adalah SATU-SATUNYA implementasi rumus fitur dan dipakai oleh
mode webcam, mode video, dan aplikasi real-time.

Konvensi (feature_version 1.0.0)
--------------------------------
* Input: landmark ternormalisasi MediaPipe (x, y dalam [0, 1] relatif lebar
  dan tinggi gambar, ``visibility`` dalam [0, 1]).
* Koordinat diubah EKSPLISIT ke piksel: ``x_px = x * W``, ``y_px = y * H``
  sebelum menghitung jarak/sudut, karena x dan y ternormalisasi memiliki
  skala berbeda bila W != H.
* Sumbu gambar: x ke kanan, y ke BAWAH (konvensi OpenCV). Fitur vertikal
  dibalik tandanya sehingga nilai positif = "di atas".
* Fitur dihitung dari frame ASLI kamera/video (tidak dicerminkan).
  "Kanan/kiri" pada fitur horizontal & sudut berarti arah GAMBAR, bukan
  arah anatomis partisipan.
* SW (shoulder width) = jarak Euclid piksel antara bahu kiri & kanan.
  Fitur jarak dinormalisasi dengan SW sehingga tanpa satuan (satuan "lebar
  bahu"). Normalisasi ini MENGURANGI, tetapi tidak menghilangkan, pengaruh
  jarak dan perspektif kamera.

Definisi fitur
--------------
1. nose_shoulder_vdist_norm   = (SM_y - NOSE_y) / SW
2. nose_shoulder_hoffset_norm = (NOSE_x - SM_x) / SW   (+ = hidung ke kanan gambar)
3. ear_shoulder_width_ratio   = |EAR_L - EAR_R| / SW
4. shoulder_angle_deg         = deg(atan2(A_y - B_y, B_x - A_x)),
   A = bahu dengan x lebih kecil (kiri gambar), B = bahu kanan gambar.
   + = bahu kanan-gambar lebih tinggi. Rentang (-90, 90).
5. ear_shoulder_vdist_norm    = (SM_y - EM_y) / SW, EM = titik tengah telinga.

SM = titik tengah kedua bahu. Fitur tidak valid bernilai NaN (bukan 0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

from utils.schema import EAR_FEATURES, FEATURE_NAMES

# name -> (x_norm, y_norm, visibility)
Landmarks = Mapping[str, tuple[float, float, float]]

CORE_LANDMARKS = ("NOSE", "LEFT_SHOULDER", "RIGHT_SHOULDER")
EAR_LANDMARKS = ("LEFT_EAR", "RIGHT_EAR")

NAN = float("nan")


@dataclass
class FeatureResult:
    features: dict[str, float]
    is_valid_frame: bool
    ear_features_valid: bool
    landmark_quality: float          # min visibility landmark wajib; NaN jika tidak ada pose
    rejection_reasons: list[str] = field(default_factory=list)

    @property
    def rejection_reason(self) -> str:
        return ";".join(self.rejection_reasons)


def _empty_features() -> dict[str, float]:
    return {f: NAN for f in FEATURE_NAMES}


def _finite(*vals: float) -> bool:
    return all(v is not None and math.isfinite(v) for v in vals)


def _landmark_ok(lm: Landmarks, name: str, vis_thr: float, margin: float) -> tuple[bool, str | None]:
    if name not in lm or lm[name] is None:
        return False, f"missing:{name}"
    x, y, v = lm[name]
    if not _finite(x, y):
        return False, f"non_finite:{name}"
    if v is None or not math.isfinite(v) or v < vis_thr:
        return False, f"low_visibility:{name}"
    if not (-margin <= x <= 1 + margin and -margin <= y <= 1 + margin):
        return False, f"out_of_frame:{name}"
    return True, None


def compute_features(
    landmarks: Landmarks | None,
    frame_width: int,
    frame_height: int,
    visibility_threshold: float = 0.5,
    require_ears: bool = True,
    min_shoulder_width_px: float = 30.0,
    in_frame_margin: float = 0.0,
) -> FeatureResult:
    """Menghitung kelima fitur mentah dan status validitas satu frame.

    Fitur yang tidak dapat dihitung bernilai NaN. Untuk diagnostik, fitur
    tetap dihitung bila geometrinya memungkinkan walaupun frame ditolak.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width dan frame_height harus > 0")
    feats = _empty_features()
    if not landmarks:
        return FeatureResult(feats, False, False, NAN, ["no_pose_detected"])

    reasons: list[str] = []
    core_ok = True
    for name in CORE_LANDMARKS:
        ok, why = _landmark_ok(landmarks, name, visibility_threshold, in_frame_margin)
        if not ok:
            core_ok = False
            reasons.append(why)
    ears_ok = True
    ear_reasons: list[str] = []
    for name in EAR_LANDMARKS:
        ok, why = _landmark_ok(landmarks, name, visibility_threshold, in_frame_margin)
        if not ok:
            ears_ok = False
            ear_reasons.append(why)
    if require_ears:
        reasons.extend(ear_reasons)

    required = list(CORE_LANDMARKS) + (list(EAR_LANDMARKS) if require_ears else [])
    vis = [landmarks[n][2] for n in required if n in landmarks and landmarks[n] is not None]
    vis = [v for v in vis if v is not None and math.isfinite(v)]
    # Landmark wajib yang hilang dianggap visibilitas 0.
    if len(vis) < len(required):
        vis.append(0.0)
    quality = min(vis)

    W, H = float(frame_width), float(frame_height)

    def px(name: str) -> tuple[float, float] | None:
        p = landmarks.get(name)
        if p is None or not _finite(p[0], p[1]):
            return None
        return p[0] * W, p[1] * H

    nose, ls, rs = px("NOSE"), px("LEFT_SHOULDER"), px("RIGHT_SHOULDER")
    le, re_ = px("LEFT_EAR"), px("RIGHT_EAR")

    sw = NAN
    if ls is not None and rs is not None:
        sw = math.hypot(rs[0] - ls[0], rs[1] - ls[1])
        smx, smy = (ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0
        if sw < min_shoulder_width_px:
            reasons.append("shoulder_width_too_small")
            core_ok = False
        if sw > 0:
            a, b = (ls, rs) if ls[0] <= rs[0] else (rs, ls)
            feats["shoulder_angle_deg"] = math.degrees(math.atan2(a[1] - b[1], b[0] - a[0]))
            if nose is not None:
                feats["nose_shoulder_vdist_norm"] = (smy - nose[1]) / sw
                feats["nose_shoulder_hoffset_norm"] = (nose[0] - smx) / sw
            if le is not None and re_ is not None:
                feats["ear_shoulder_width_ratio"] = math.hypot(re_[0] - le[0], re_[1] - le[1]) / sw
                emy = (le[1] + re_[1]) / 2.0
                feats["ear_shoulder_vdist_norm"] = (smy - emy) / sw

    if not ears_ok:
        for f in EAR_FEATURES:
            feats[f] = NAN

    # Fitur wajib harus finite agar frame valid.
    mandatory = [f for f in FEATURE_NAMES if f not in EAR_FEATURES or require_ears]
    if core_ok and (ears_ok or not require_ears):
        if not all(_finite(feats[f]) for f in mandatory):
            reasons.append("non_finite_feature")
    ear_valid = ears_ok and all(_finite(feats[f]) for f in EAR_FEATURES)
    is_valid = not reasons
    return FeatureResult(feats, is_valid, ear_valid, quality, reasons)


def compute_features_cfg(landmarks: Landmarks | None, frame_width: int,
                         frame_height: int, cfg: dict) -> FeatureResult:
    """Wrapper yang membaca ambang dari konfigurasi."""
    lc = cfg["landmarks"]
    return compute_features(
        landmarks, frame_width, frame_height,
        visibility_threshold=float(lc["visibility_threshold"]),
        require_ears=bool(lc["require_ears"]),
        min_shoulder_width_px=float(lc["min_shoulder_width_px"]),
        in_frame_margin=float(lc["in_frame_margin"]),
    )
