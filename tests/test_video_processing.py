"""Test Mode B (video) dan pemrosesan frame bersama. Video & landmark SINTETIS."""
import numpy as np
import pandas as pd
import pytest

from tests.conftest import FakeEstimator, write_synthetic_video
from utils.config import resolve_path
from utils.pipeline import preflight_videos, process_participant_videos
from utils.schema import (CAL_DATASET_COLUMNS, DIAGNOSTIC_COLUMNS, PHASE_CALIBRATION, PHASE_SAMPLE,
                          RAW_DATASET_COLUMNS, SOURCE_WEBCAM, read_csv_typed)
from utils.session import SessionStore
from utils.video_processing import (FrameSampler, SegmentMeta, SegmentRecorder, VideoError,
                                    probe_video)


def run(cfg, pid="P901", **kw):
    return process_participant_videos(cfg, pid, "S001", estimator_factory=lambda: FakeEstimator(),
                                      log=lambda *_: None, **kw)


def test_frame_sampler_rate():
    s = FrameSampler(10)
    ts = np.arange(0, 2, 1 / 30)
    assert sum(s.accept(t) for t in ts) == 20
    assert sum(FrameSampler(0).accept(t) for t in ts) == len(ts)


def test_missing_video_reports_clear_error(cfg, make_videos):
    make_videos(skip=("miring",))
    _, _, errors = preflight_videos(cfg, "P901")
    assert any("miring" in e and "tidak ditemukan" in e for e in errors)
    res = run(cfg)
    assert not res.ok and res.status == "preflight_failed"
    assert not SessionStore(cfg, "P901", "S001").exists()  # tidak ada sesi dibuat


def test_corrupt_video_reports_clear_error(cfg, make_videos, tmp_path):
    pdir = make_videos()
    (pdir / "membungkuk.mp4").write_bytes(b"ini bukan video")
    with pytest.raises(VideoError, match="tidak dapat dibuka|tidak dapat dibaca|tidak valid"):
        probe_video(pdir / "membungkuk.mp4")
    empty = tmp_path / "kosong.mp4"
    empty.write_bytes(b"")
    with pytest.raises(VideoError, match="kosong"):
        probe_video(empty)
    with pytest.raises(VideoError, match="tidak ditemukan"):
        probe_video(tmp_path / "tidak_ada.mp4")
    res = run(cfg)
    assert not res.ok and any("membungkuk" in m for m in res.messages)


def test_short_tegak_video_invalid_without_shrinking_calibration(cfg, make_videos):
    make_videos(tegak_s=4.0)  # butuh 3 s kalibrasi + 2 s sampel = 5 s
    res = run(cfg)
    assert not res.ok
    assert any("Video tegak terlalu pendek" in m and "tidak dikurangi" in m for m in res.messages)


def test_video_mode_end_to_end_and_calibration_split(cfg, make_videos):
    make_videos(tegak_s=6.0, other_s=3.0)
    res = run(cfg)
    assert res.ok, res.messages
    store = SessionStore(cfg, "P901", "S001")
    m = store.load()
    assert m["status"] == "finalized"
    calib = read_csv_typed(store.out_dir / "calibration_frames.csv")
    raw = read_csv_typed(store.out_dir / "features_raw.csv")
    cal = read_csv_typed(store.out_dir / "features_calibrated.csv")
    assert list(raw.columns) == RAW_DATASET_COLUMNS
    assert list(cal.columns) == CAL_DATASET_COLUMNS
    assert set(raw["label"]) == {"tegak", "kepala_maju", "membungkuk", "miring"}
    # Kalibrasi = 3 s pertama video tegak, tidak berlabel, tidak masuk sampel
    assert (calib["phase"] == PHASE_CALIBRATION).all() and (calib["label"] == "").all()
    assert calib["timestamp_seconds"].max() < 3.0
    teg = raw[raw["label"] == "tegak"]
    assert teg["timestamp_seconds"].min() >= 3.0
    assert not set(calib["frame_index"]) & set(teg["frame_index"])
    assert (raw["phase"] == PHASE_SAMPLE).all()
    # Jumlah frame wajar: 10 fps sumber, target 10 fps -> 30 frame kalibrasi
    assert m["calibration"]["frames_read"] == 30
    assert m["classes"]["tegak"]["frames_read"] == 30
    assert m["classes"]["miring"]["frames_valid"] == 30


def test_webcam_and_video_share_schema(cfg):
    """Kedua mode memakai SegmentRecorder yang sama -> kolom identik."""
    out = {}
    for mode, video in (("video", "tegak.mp4"), (SOURCE_WEBCAM, "")):
        meta = SegmentMeta("P902", "S001", "tegak", PHASE_SAMPLE, mode, video, f"{mode}_tegak")
        rec = SegmentRecorder(cfg, meta, FakeEstimator())
        for i in range(3):
            rec.process(np.zeros((240, 320, 3), np.uint8), i, i / 10)
        out[mode] = rec.to_dataframe()
    assert list(out["video"].columns) == list(out[SOURCE_WEBCAM].columns) == DIAGNOSTIC_COLUMNS
    assert (out["video"].dtypes.values == out[SOURCE_WEBCAM].dtypes.values).all()


def test_recorder_logs_rejected_frames(cfg):
    meta = SegmentMeta("P902", "S001", "miring", PHASE_SAMPLE, "video", "miring.mp4", "video_miring")
    rec = SegmentRecorder(cfg, meta, FakeEstimator(fail_every=2))
    for i in range(10):
        rec.process(np.zeros((240, 320, 3), np.uint8), i, i / 10)
    df = rec.to_dataframe()
    assert len(df) == 10 and df["is_valid_frame"].sum() == 5
    assert (df.loc[df["is_valid_frame"] == 0, "rejection_reason"] == "no_pose_detected").all()


def test_invalid_label_rejected_by_recorder(cfg):
    with pytest.raises(ValueError):
        SegmentRecorder(cfg, SegmentMeta("P902", "S001", "rebahan", PHASE_SAMPLE, "video", "", "x"),
                        FakeEstimator())
    with pytest.raises(ValueError):
        SegmentRecorder(cfg, SegmentMeta("P902", "S001", "tegak", PHASE_CALIBRATION, "video", "", "x"),
                        FakeEstimator())
