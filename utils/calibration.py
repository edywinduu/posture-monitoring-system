"""Kalibrasi per pengguna (calibration_version 1.0.0).

Kalibrasi adalah REFERENSI individual dari fase postur netral/tegak 30 detik,
bukan model klasifikasi. Referensi hanya diterapkan pada data partisipan &
sesi yang sama.

Referensi
---------
ref_f = median(raw_f) atas frame kalibrasi yang valid (statistik robust).
Stabilitas diukur dengan MAD_f = median(|raw_f - ref_f|).

Transformasi (tergantung sifat fitur)
-------------------------------------
* ``ratio``      : cal = raw / ref        (tanpa satuan, 1.0 = sama dengan netral)
  Dipakai hanya untuk besaran yang selalu positif dan jauh dari nol pada postur
  netral. Syarat: |ref| >= calibration.ratio_min_reference; jika tidak,
  kalibrasi GAGAL (tidak ada pembagian dengan angka mendekati nol).
* ``difference`` : cal = raw - ref        (satuan sama dengan fitur mentah,
  0 = sama dengan netral). Dipakai untuk fitur bertanda/bisa mendekati nol.

Nilai mentah NaN/inf -> nilai terkalibrasi NaN.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from utils.schema import EAR_FEATURES, FEATURE_NAMES

CALIBRATION_METHODS: dict[str, str] = {
    "nose_shoulder_vdist_norm": "ratio",
    "nose_shoulder_hoffset_norm": "difference",
    "ear_shoulder_width_ratio": "ratio",
    "shoulder_angle_deg": "difference",
    "ear_shoulder_vdist_norm": "difference",
}
CALIBRATED_UNITS: dict[str, str] = {
    "nose_shoulder_vdist_norm": "rasio terhadap netral (tanpa satuan)",
    "nose_shoulder_hoffset_norm": "selisih lebar bahu (tanpa satuan)",
    "ear_shoulder_width_ratio": "rasio terhadap netral (tanpa satuan)",
    "shoulder_angle_deg": "selisih derajat",
    "ear_shoulder_vdist_norm": "selisih lebar bahu (tanpa satuan)",
}
assert set(CALIBRATION_METHODS) == set(FEATURE_NAMES)


class CalibrationError(RuntimeError):
    """Referensi kalibrasi tidak tersedia / tidak valid."""


@dataclass
class CalibrationResult:
    status: str                         # "passed" | "failed"
    reasons: list[str]
    n_processed: int
    n_valid: int
    valid_ratio: float
    reference: dict[str, float | None]  # median per fitur
    mad: dict[str, float | None]
    n_valid_per_feature: dict[str, int]
    methods: dict[str, str] = field(default_factory=lambda: dict(CALIBRATION_METHODS))
    calibration_version: str = ""
    feature_version: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CalibrationResult":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in keys})


def _clean(v: float) -> float | None:
    return None if v is None or not math.isfinite(v) else float(v)


def compute_reference(frames: pd.DataFrame, cfg: dict) -> CalibrationResult:
    """Menghitung referensi dari frame kalibrasi.

    ``frames`` minimal berisi kolom ``is_valid_frame`` dan ``raw_<fitur>``
    untuk SEMUA frame kalibrasi yang diproses (valid & ditolak).
    """
    cc = cfg["calibration"]
    require_ears = bool(cfg["landmarks"]["require_ears"])
    n_processed = int(len(frames))
    valid = frames[frames["is_valid_frame"].astype(int) == 1] if n_processed else frames
    n_valid = int(len(valid))
    ratio = (n_valid / n_processed) if n_processed else 0.0
    reasons: list[str] = []
    min_frames = int(cc["min_valid_frames"])
    if n_valid < min_frames:
        reasons.append(f"frame kalibrasi valid {n_valid} < minimum {min_frames}")
    if ratio < float(cc["min_valid_ratio"]):
        reasons.append(
            f"rasio frame valid {ratio:.2f} < minimum {float(cc['min_valid_ratio']):.2f}"
        )

    reference: dict[str, float | None] = {}
    mad: dict[str, float | None] = {}
    n_feat: dict[str, int] = {}
    for f in FEATURE_NAMES:
        col = f"raw_{f}"
        vals = valid[col].to_numpy(dtype=float) if n_valid else np.array([], dtype=float)
        vals = vals[np.isfinite(vals)]
        n_feat[f] = int(vals.size)
        optional = f in EAR_FEATURES and not require_ears
        if vals.size < min_frames:
            reference[f], mad[f] = None, None
            if not optional:
                reasons.append(f"{f}: nilai valid {vals.size} < minimum {min_frames}")
            continue
        ref = float(np.median(vals))
        m = float(np.median(np.abs(vals - ref)))
        reference[f], mad[f] = _clean(ref), _clean(m)
        max_mad = cc.get("max_mad", {}).get(f)
        if max_mad is not None and m > float(max_mad):
            reasons.append(f"{f}: postur tidak stabil (MAD {m:.4f} > {float(max_mad):.4f})")
        if CALIBRATION_METHODS[f] == "ratio" and abs(ref) < float(cc["ratio_min_reference"]):
            reasons.append(
                f"{f}: |referensi| {abs(ref):.4f} < {float(cc['ratio_min_reference'])} "
                "(transformasi rasio tidak aman)"
            )

    return CalibrationResult(
        status="failed" if reasons else "passed",
        reasons=reasons,
        n_processed=n_processed,
        n_valid=n_valid,
        valid_ratio=round(ratio, 6),
        reference=reference,
        mad=mad,
        n_valid_per_feature=n_feat,
        calibration_version=str(cfg["versions"]["calibration_version"]),
        feature_version=str(cfg["versions"]["feature_version"]),
    )


def calibrate_value(feature: str, raw: float, ref: float | None) -> float:
    """Transformasi satu nilai. NaN bila raw/ref tidak valid."""
    if ref is None or raw is None or not math.isfinite(raw) or not math.isfinite(ref):
        return float("nan")
    method = CALIBRATION_METHODS[feature]
    if method == "difference":
        return raw - ref
    if method == "ratio":
        if ref == 0:
            return float("nan")
        return raw / ref
    raise ValueError(f"Metode kalibrasi tidak dikenal: {method}")


def apply_calibration(raw_df: pd.DataFrame, calib: CalibrationResult,
                      features: Iterable[str] = FEATURE_NAMES) -> pd.DataFrame:
    """Mengembalikan DataFrame kolom ``cal_<fitur>`` (indeks sama dengan input).

    Hanya boleh dipanggil dengan referensi milik partisipan & sesi yang sama
    (dicek oleh pemanggil di utils/session.py).
    """
    if not calib.passed:
        raise CalibrationError("Kalibrasi tidak lulus; fitur terkalibrasi tidak dibuat.")
    out = pd.DataFrame(index=raw_df.index)
    for f in features:
        ref = calib.reference.get(f)
        raw = raw_df[f"raw_{f}"].to_numpy(dtype=float)
        if ref is None or not math.isfinite(ref):
            out[f"cal_{f}"] = np.nan
            continue
        with np.errstate(all="ignore"):
            if CALIBRATION_METHODS[f] == "difference":
                vals = raw - ref
            else:
                vals = raw / ref
        vals[~np.isfinite(vals)] = np.nan
        out[f"cal_{f}"] = vals
    return out
