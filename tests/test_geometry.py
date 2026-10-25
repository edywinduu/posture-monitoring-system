"""Test rumus geometris (data koordinat SINTETIS dengan jawaban diketahui)."""
import math

import pytest

from tests.conftest import SYNTHETIC_UPRIGHT
from utils.geometry import compute_features, compute_features_cfg


def lm(**over):
    d = dict(SYNTHETIC_UPRIGHT)
    d.update(over)
    return d


def test_known_values_square_frame():
    # Frame 1000x1000: bahu (350,600)-(650,600) -> SW=300, SM=(500,600)
    r = compute_features(lm(), 1000, 1000)
    f = r.features
    assert r.is_valid_frame and r.ear_features_valid
    assert f["nose_shoulder_vdist_norm"] == pytest.approx((600 - 350) / 300)
    assert f["nose_shoulder_hoffset_norm"] == pytest.approx(0.0, abs=1e-12)
    assert f["ear_shoulder_width_ratio"] == pytest.approx(120 / 300)
    assert f["shoulder_angle_deg"] == pytest.approx(0.0, abs=1e-12)
    assert f["ear_shoulder_vdist_norm"] == pytest.approx((600 - 330) / 300)


def test_pixel_conversion_non_square():
    # 1280x720: SW = 0.30*1280 = 384 px; vdist = 0.25*720/384
    r = compute_features(lm(), 1280, 720)
    assert r.features["nose_shoulder_vdist_norm"] == pytest.approx(0.25 * 720 / 384)


def test_horizontal_sign_and_angle_sign():
    # Hidung bergeser ke kanan gambar -> hoffset positif
    r = compute_features(lm(NOSE=(0.56, 0.35, 0.99)), 1000, 1000)
    assert r.features["nose_shoulder_hoffset_norm"] == pytest.approx(60 / 300)
    # Bahu kanan-gambar (LEFT_SHOULDER di x=0.65) lebih tinggi -> sudut positif
    r = compute_features(lm(LEFT_SHOULDER=(0.65, 0.55, 0.99)), 1000, 1000)
    expected = math.degrees(math.atan2(600 - 550, 650 - 350))
    assert r.features["shoulder_angle_deg"] == pytest.approx(expected)
    assert r.features["shoulder_angle_deg"] > 0
    # Bahu kiri-gambar lebih tinggi -> sudut negatif
    r = compute_features(lm(RIGHT_SHOULDER=(0.35, 0.55, 0.99)), 1000, 1000)
    assert r.features["shoulder_angle_deg"] < 0


def test_angle_independent_of_left_right_assignment():
    # Bila MediaPipe menukar kiri/kanan (mis. gambar dicerminkan), sudut tetap
    # didefinisikan dari bahu kiri-gambar ke kanan-gambar.
    a = compute_features(lm(LEFT_SHOULDER=(0.65, 0.55, 0.99)), 1000, 1000)
    b = compute_features(lm(LEFT_SHOULDER=(0.35, 0.60, 0.99), RIGHT_SHOULDER=(0.65, 0.55, 0.99)), 1000, 1000)
    assert a.features["shoulder_angle_deg"] == pytest.approx(b.features["shoulder_angle_deg"])


def test_scale_invariance_of_normalised_features():
    # Memperbesar semua jarak relatif SM (kamera lebih dekat) tidak mengubah fitur ternormalisasi.
    def scaled(s):
        return {k: (0.5 + (x - 0.5) * s, 0.6 + (y - 0.6) * s, v) for k, (x, y, v) in SYNTHETIC_UPRIGHT.items()}
    a = compute_features(scaled(1.0), 1000, 1000).features
    b = compute_features(scaled(1.3), 1000, 1000).features
    for k in a:
        assert a[k] == pytest.approx(b[k])


def test_no_pose_gives_nan_not_zero():
    r = compute_features(None, 640, 480)
    assert not r.is_valid_frame
    assert r.rejection_reasons == ["no_pose_detected"]
    assert all(math.isnan(v) for v in r.features.values())


def test_low_visibility_rejected_with_reason():
    r = compute_features(lm(NOSE=(0.5, 0.35, 0.2)), 640, 480, visibility_threshold=0.5)
    assert not r.is_valid_frame
    assert "low_visibility:NOSE" in r.rejection_reasons
    assert r.landmark_quality == pytest.approx(0.2)


def test_ears_optional_vs_required():
    bad_ear = lm(LEFT_EAR=(0.56, 0.33, 0.1))
    req = compute_features(bad_ear, 640, 480, require_ears=True)
    assert not req.is_valid_frame and "low_visibility:LEFT_EAR" in req.rejection_reasons
    opt = compute_features(bad_ear, 640, 480, require_ears=False)
    assert opt.is_valid_frame and not opt.ear_features_valid
    assert math.isnan(opt.features["ear_shoulder_width_ratio"])
    assert math.isnan(opt.features["ear_shoulder_vdist_norm"])
    assert math.isfinite(opt.features["nose_shoulder_vdist_norm"])


def test_small_shoulder_width_rejected():
    tiny = lm(LEFT_SHOULDER=(0.51, 0.60, 0.99), RIGHT_SHOULDER=(0.49, 0.60, 0.99))
    r = compute_features(tiny, 640, 480, min_shoulder_width_px=30)
    assert not r.is_valid_frame and "shoulder_width_too_small" in r.rejection_reasons


def test_non_finite_and_out_of_frame():
    r = compute_features(lm(NOSE=(float("nan"), 0.35, 0.99)), 640, 480)
    assert not r.is_valid_frame and "non_finite:NOSE" in r.rejection_reasons
    r = compute_features(lm(NOSE=(1.2, 0.35, 0.99)), 640, 480)
    assert not r.is_valid_frame and "out_of_frame:NOSE" in r.rejection_reasons


def test_cfg_wrapper_uses_config(cfg):
    from utils.config import override
    strict = override(cfg, {"landmarks": {"visibility_threshold": 0.995}})
    assert compute_features_cfg(lm(), 640, 480, cfg).is_valid_frame
    assert not compute_features_cfg(lm(), 640, 480, strict).is_valid_frame
