"""Test kalibrasi per pengguna (data SINTETIS)."""
import math

import numpy as np
import pandas as pd
import pytest

from utils.calibration import (CALIBRATION_METHODS, CalibrationError, apply_calibration,
                               calibrate_value, compute_reference)
from utils.schema import FEATURE_NAMES, RAW_FEATURE_COLUMNS


def frames(n, valid=None, base=None, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    base = base or {"nose_shoulder_vdist_norm": 0.8, "nose_shoulder_hoffset_norm": 0.01,
                    "ear_shoulder_width_ratio": 0.45, "shoulder_angle_deg": 1.0,
                    "ear_shoulder_vdist_norm": 0.85}
    df = pd.DataFrame({f"raw_{k}": v + rng.normal(0, noise, n) for k, v in base.items()})
    df["is_valid_frame"] = 1 if valid is None else valid
    return df


def test_reference_is_median_of_valid_frames(cfg):
    df = frames(20)
    df.loc[0:4, "raw_nose_shoulder_vdist_norm"] = 50.0      # outlier pada frame valid
    df.loc[5:6, "is_valid_frame"] = 0
    df.loc[5:6, "raw_shoulder_angle_deg"] = 999.0            # frame tidak valid diabaikan
    r = compute_reference(df, cfg)
    assert r.passed, r.reasons
    assert r.reference["nose_shoulder_vdist_norm"] == pytest.approx(0.8)  # median robust
    assert r.reference["shoulder_angle_deg"] == pytest.approx(1.0)
    assert r.n_valid == 18 and r.n_processed == 20


def test_calibration_fails_when_too_few_valid_frames(cfg):
    r = compute_reference(frames(5), cfg)  # min_valid_frames = 10 di cfg test
    assert not r.passed
    assert any("minimum" in x for x in r.reasons)
    with pytest.raises(CalibrationError):
        apply_calibration(frames(5), r)


def test_calibration_fails_on_low_valid_ratio(cfg):
    valid = [1] * 12 + [0] * 18
    r = compute_reference(frames(30, valid=valid), cfg)
    assert not r.passed and any("rasio" in x for x in r.reasons)


def test_calibration_fails_on_unstable_posture(cfg):
    r = compute_reference(frames(40, noise=5.0), cfg)
    assert not r.passed and any("tidak stabil" in x for x in r.reasons)


def test_ratio_reference_near_zero_fails(cfg):
    base = {"nose_shoulder_vdist_norm": 0.01, "nose_shoulder_hoffset_norm": 0.0,
            "ear_shoulder_width_ratio": 0.45, "shoulder_angle_deg": 0.0, "ear_shoulder_vdist_norm": 0.0}
    r = compute_reference(frames(20, base=base), cfg)
    assert not r.passed
    assert any("rasio tidak aman" in x for x in r.reasons)
    # fitur 'difference' dengan referensi 0 tidak menimbulkan kegagalan
    assert not any("hoffset" in x for x in r.reasons)


def test_transform_formulas(cfg):
    r = compute_reference(frames(20), cfg)
    raw = frames(3)
    raw["raw_nose_shoulder_vdist_norm"] = [0.4, 0.8, np.nan]
    raw["raw_shoulder_angle_deg"] = [11.0, 1.0, np.inf]
    out = apply_calibration(raw, r)
    assert out["cal_nose_shoulder_vdist_norm"].tolist()[:2] == pytest.approx([0.5, 1.0])  # rasio
    assert math.isnan(out["cal_nose_shoulder_vdist_norm"].iloc[2])
    assert out["cal_shoulder_angle_deg"].tolist()[:2] == pytest.approx([10.0, 0.0])        # selisih
    assert math.isnan(out["cal_shoulder_angle_deg"].iloc[2])                              # inf -> NaN
    assert calibrate_value("nose_shoulder_hoffset_norm", 0.11, 0.01) == pytest.approx(0.10)
    assert math.isnan(calibrate_value("ear_shoulder_width_ratio", 0.5, None))


def test_each_participant_uses_own_reference(cfg):
    ra = compute_reference(frames(20, base={**dict.fromkeys(FEATURE_NAMES, 1.0), "shoulder_angle_deg": 0.0}), cfg)
    rb = compute_reference(frames(20, base={**dict.fromkeys(FEATURE_NAMES, 2.0), "shoulder_angle_deg": 5.0}), cfg)
    sample = frames(1, base={**dict.fromkeys(FEATURE_NAMES, 2.0), "shoulder_angle_deg": 5.0})
    a, b = apply_calibration(sample, ra), apply_calibration(sample, rb)
    assert a["cal_nose_shoulder_vdist_norm"].iloc[0] == pytest.approx(2.0)
    assert b["cal_nose_shoulder_vdist_norm"].iloc[0] == pytest.approx(1.0)
    assert a["cal_shoulder_angle_deg"].iloc[0] == pytest.approx(5.0)
    assert b["cal_shoulder_angle_deg"].iloc[0] == pytest.approx(0.0)


def test_methods_documented_for_every_feature():
    assert set(CALIBRATION_METHODS) == set(FEATURE_NAMES)
    assert set(CALIBRATION_METHODS.values()) <= {"ratio", "difference"}
    assert len(RAW_FEATURE_COLUMNS) == len(FEATURE_NAMES)
