"""Test staging, finalisasi idempoten, dan dataset gabungan (data SINTETIS)."""
import json

import numpy as np
import pandas as pd
import pytest

from tests.conftest import FakeEstimator
from utils.config import resolve_path
from utils.pipeline import process_participant_videos
from utils.schema import CLASSES, PHASE_CALIBRATION, PHASE_SAMPLE, SOURCE_WEBCAM, read_csv_typed
from utils.session import (SessionError, SessionExistsError, SessionStore, delete_participant,
                        ensure_default_participant_meta, finalize_session, purge_unfinished_sessions, rebuild_combined)
from utils.video_processing import SegmentMeta, SegmentRecorder, segment_stats


def record(cfg, store, label, n=30, phase=PHASE_SAMPLE, fail_every=0, seg_suffix="t1"):
    seg = f"webcam_{label or 'calibration'}_{seg_suffix}"
    meta = SegmentMeta(store.pid, store.sid, label, phase, SOURCE_WEBCAM, "", seg, cohort=store.cohort)
    rec = SegmentRecorder(cfg, meta, FakeEstimator(fail_every=fail_every))
    for i in range(n):
        rec.process(np.zeros((240, 320, 3), np.uint8), i, i / 10)
    df = rec.to_dataframe()
    return df, segment_stats(df, n, n / 10), seg


def webcam_session(cfg, pid="P903", sid="S001", classes=CLASSES, n=30, cohort="dev", with_consent=True):
    if with_consent:
        ensure_default_participant_meta(cfg, pid, consent_given=True)
    store = SessionStore(cfg, pid, sid, cohort=cohort)
    store.create(SOURCE_WEBCAM)
    df, st, seg = record(cfg, store, "", n=n, phase=PHASE_CALIBRATION)
    assert store.save_calibration(df, st, seg).passed
    for cls in classes:
        df, st, seg = record(cfg, store, cls, n=n)
        store.save_class(cls, df, st, seg)
    return store


def test_incomplete_session_cannot_be_finalized(cfg):
    store = webcam_session(cfg, classes=CLASSES[:3])
    store.mark("staged")
    ok, rep, _ = finalize_session(cfg, store.pid, store.sid)
    assert not ok and rep.has_code("class_missing")
    assert store.load()["status"] == "validation_failed"
    assert not resolve_path(cfg, "dataset_raw").exists() or len(read_csv_typed(resolve_path(cfg, "dataset_raw"))) == 0
    assert store.staging_dir.exists()  # staging dipertahankan


def test_in_progress_session_cannot_be_finalized(cfg):
    store = webcam_session(cfg)  # semua kelas ada, tetapi status masih in_progress (mis. crash)
    ok, rep, _ = finalize_session(cfg, store.pid, store.sid)
    assert not ok and rep.has_code("session_incomplete")


def test_cancelled_session_never_finalized(cfg):
    store = webcam_session(cfg)
    store.mark("cancelled", "dibatalkan operator")
    ok, rep, _ = finalize_session(cfg, store.pid, store.sid)
    assert not ok and rep.has_code("session_cancelled")
    assert store.load()["status"] == "cancelled"
    with pytest.raises(SessionError):
        df, st, seg = record(cfg, store, "tegak")
        store.save_class("tegak", df, st, seg)


def test_failed_calibration_blocks_finalization(cfg):
    ensure_default_participant_meta(cfg, "P904", consent_given=True)
    store = SessionStore(cfg, "P904", "S001")
    store.create(SOURCE_WEBCAM)
    df, st, seg = record(cfg, store, "", n=30, phase=PHASE_CALIBRATION, fail_every=2)  # 50% valid
    assert not store.save_calibration(df, st, seg).passed
    for cls in CLASSES:
        d, s, g = record(cfg, store, cls)
        store.save_class(cls, d, s, g)
    store.mark("staged")
    ok, rep, _ = finalize_session(cfg, store.pid, store.sid)
    assert not ok and rep.has_code("calibration_failed")


def test_finalize_twice_is_idempotent(cfg):
    store = webcam_session(cfg)
    store.mark("staged")
    ok1, rep1, _ = finalize_session(cfg, store.pid, store.sid)
    assert ok1, [i.message for i in rep1.errors]
    n1 = len(read_csv_typed(resolve_path(cfg, "dataset_raw")))
    ok2, _, _ = finalize_session(cfg, store.pid, store.sid)
    rebuild_combined(cfg)
    n2 = len(read_csv_typed(resolve_path(cfg, "dataset_raw")))
    assert ok2 and n1 == n2 == 4 * 30


def test_video_reprocess_with_overwrite_does_not_duplicate(cfg, make_videos):
    make_videos()
    f = lambda: FakeEstimator()  # noqa: E731
    r1 = process_participant_videos(cfg, "P901", "S001", estimator_factory=f, log=lambda *_: None)
    assert r1.ok, r1.messages
    n1 = len(read_csv_typed(resolve_path(cfg, "dataset_raw")))
    r_dup = process_participant_videos(cfg, "P901", "S001", estimator_factory=f, log=lambda *_: None)
    assert not r_dup.ok and r_dup.status == "exists"
    r2 = process_participant_videos(cfg, "P901", "S001", estimator_factory=f, overwrite=True, log=lambda *_: None)
    assert r2.ok
    assert len(read_csv_typed(resolve_path(cfg, "dataset_raw"))) == n1


def test_retake_class_replaces_not_duplicates(cfg):
    store = webcam_session(cfg)
    df, st, seg = record(cfg, store, "miring", n=25, seg_suffix="t2")
    store.save_class("miring", df, st, seg)
    staged = read_csv_typed(store.class_file("miring"))
    assert len(staged) == 25 and set(staged["source_segment"]) == {seg}
    assert store.load()["classes"]["miring"]["attempts"] == 2


def test_combined_keeps_participant_and_session_identity(cfg):
    for pid in ("P905", "P906"):
        s = webcam_session(cfg, pid=pid)
        s.mark("staged")
        assert finalize_session(cfg, pid, "S001")[0]
    raw = read_csv_typed(resolve_path(cfg, "dataset_raw"))
    cal = read_csv_typed(resolve_path(cfg, "dataset_calibrated"))
    assert set(raw["participant_id"]) == {"P905", "P906"}
    assert (raw.groupby("participant_id").size() == 120).all()
    assert (raw["sample_id"] == cal["sample_id"]).all()
    assert pd.api.types.is_string_dtype(raw["participant_id"]) and raw["session_id"].str.match(r"S\d{3}").all()


def test_existing_session_requires_overwrite(cfg):
    store = SessionStore(cfg, "P907", "S001")
    store.create(SOURCE_WEBCAM)
    with pytest.raises(SessionExistsError):
        SessionStore(cfg, "P907", "S001").create(SOURCE_WEBCAM)


def test_ids_must_be_pseudonymous(cfg):
    with pytest.raises(SessionError):
        SessionStore(cfg, "Budi", "S001")
    with pytest.raises(SessionError):
        SessionStore(cfg, "P001", "sesi1")


def test_manifest_contents(cfg):
    store = webcam_session(cfg)
    store.mark("staged")
    finalize_session(cfg, store.pid, store.sid)
    m = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    for key in ("participant_id", "session_id", "created_at", "source_mode", "code_version",
                "config_sha256", "versions", "calibration", "classes", "validation", "status"):
        assert key in m
    c = m["classes"]["tegak"]
    for key in ("target_duration_seconds", "actual_duration_seconds", "frames_read",
                "frames_valid", "frames_rejected", "status"):
        assert key in c
    assert m["status"] == "finalized" and m["calibration"]["status"] == "passed"


def test_webcam_collector_pause_resume_restart_and_cancel(cfg):
    """Menguji mesin status Mode A (jeda, lanjut, ulang kelas, batal, finalisasi)."""
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "collect_data", Path(__file__).resolve().parents[1] / "src" / "01_collect_data.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["collect_data"] = mod
    spec.loader.exec_module(mod)
    WebcamCollector = mod.WebcamCollector
    StepTarget = mod.StepTarget

    coll = WebcamCollector(cfg, "P920", "S001", estimator_factory=lambda: FakeEstimator(), headless=True)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)

    def make_stream(seconds=3.0, pause_at=None, action_at=None):
        n = int(round(seconds * 10)) + 1
        items = []
        wall = 0.0
        for i in range(n):
            if pause_at is not None and i == pause_at:
                items.append((blank, wall, "pause"))
                wall += 5.0  # jeda 5 detik wall-clock tidak boleh menambah durasi aktif
                items.append((blank, wall, "resume"))
                wall += 0.1
            act = action_at[1] if (action_at and i == action_at[0]) else None
            items.append((blank, wall, act))
            wall += 0.1
        return items

    # 1. Kalibrasi dengan jeda & lanjutkan
    r_cal = coll.record_segment_from_iter(
        StepTarget(PHASE_CALIBRATION, "", 3.0), make_stream(3.0, pause_at=10)
    )
    assert r_cal["outcome"] == "saved" and r_cal["calibration"].passed

    # 2. Rekam keempat kelas
    for cls in CLASSES:
        r = coll.record_segment_from_iter(StepTarget(PHASE_SAMPLE, cls, 3.0), make_stream(3.0))
        assert r["outcome"] == "saved"

    # 3. Ulangi kelas 'miring' dengan aksi restart di tengah lalu rekam ulang penuh
    r_res = coll.record_segment_from_iter(
        StepTarget(PHASE_SAMPLE, "miring", 3.0), make_stream(3.0, action_at=(5, "restart"))
    )
    assert r_res["outcome"] == "restart"
    assert coll.store.load()["classes"]["miring"]["status"] == "pending"

    r_re = coll.record_segment_from_iter(StepTarget(PHASE_SAMPLE, "miring", 3.0), make_stream(3.0))
    assert r_re["outcome"] == "saved"
    assert coll.store.load()["classes"]["miring"]["attempts"] == 2

    # 4. Pemeriksaan & finalisasi
    rep = coll.stage_and_validate()
    assert rep.passed
    ok, _, _ = coll.confirm_and_finalize()
    assert ok
    assert set(read_csv_typed(resolve_path(cfg, "dataset_raw"))["label"]) == set(CLASSES)

    # 5. Sesi lain yang dibatalkan di tengah langsung dihapus bersih (folder & manifest hilang)
    coll2 = WebcamCollector(cfg, "P921", "S001", estimator_factory=lambda: FakeEstimator(), headless=True)
    r_cancel = coll2.record_segment_from_iter(
        StepTarget(PHASE_CALIBRATION, "", 3.0), make_stream(3.0, action_at=(4, "cancel"))
    )
    assert r_cancel["outcome"] == "cancelled"
    assert not coll2.store.exists()
    assert not coll2.store.staging_dir.exists()
    assert not coll2.store.staging_dir.parent.exists()  # folder partisipan P921 ikut dihapus bersih
    assert set(read_csv_typed(resolve_path(cfg, "dataset_raw"))["participant_id"]) == {"P920"}


def test_delete_participant_and_purge_unfinished(cfg):
    s1 = webcam_session(cfg, pid="P930")
    s1.mark("staged")
    assert finalize_session(cfg, "P930", "S001")[0]

    # Sesi kedua belum dilanjutkan (in_progress)
    s2 = webcam_session(cfg, pid="P931")
    assert s2.exists()

    purged = purge_unfinished_sessions(cfg)
    assert purged == ["P931/S001"]
    assert not s2.exists() and not s2.staging_dir.parent.exists()

    # Hapus partisipan P930 secara eksplisit
    info = delete_participant(cfg, "P930")
    assert info["participant_id"] == "P930"
    assert not s1.exists() and not s1.out_dir.parent.exists() and not s1.staging_dir.parent.exists()
    assert len(read_csv_typed(resolve_path(cfg, "dataset_raw"))) == 0
