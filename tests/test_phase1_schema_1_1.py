"""Unit test Fase 1 (schema_version 1.1.0): kohort, condition_tag, urutan acak ber-seed,
participant_meta & consent gate, privasi, validasi baru, dan migrasi 1.0.0 -> 1.1.0.
Semua data SINTETIS di tmp_path.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.migrate_1_0_0_to_1_1_0 import migrate_1_0_0_to_1_1_0
from tests.conftest import FakeEstimator
from tests.test_data_pipeline import record, webcam_session
from utils.config import override, resolve_path
from utils.pipeline import process_participant_videos
from utils.schema import (
    CAL_DATASET_COLUMNS,
    CLASSES,
    DIAGNOSTIC_COLUMNS,
    PHASE_CALIBRATION,
    PHASE_SAMPLE,
    RAW_DATASET_COLUMNS,
    SOURCE_WEBCAM,
    read_csv_typed,
)
from utils.session import (
    SessionError,
    SessionStore,
    atomic_write_csv,
    atomic_write_json,
    check_staged_session,
    dataset_paths,
    finalize_session,
    participant_meta_path,
    rebuild_combined,
    save_participant_meta,
)
from utils.validation import (
    ValidationReport,
    check_cohort_disjoint,
    check_labeled_frame_table,
    check_participant_class_completeness,
    validate_final_dataset,
)
from utils.video_processing import SegmentMeta, SegmentRecorder


def _load_collect_module():
    spec = importlib.util.spec_from_file_location(
        "collect_data_p1", Path(__file__).resolve().parents[1] / "src" / "01_collect_data.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["collect_data_p1"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# A. Kohort (dev vs holdout) & Pemisahan Dataset Global
# ---------------------------------------------------------------------------
def test_cohort_dev_and_holdout_split_datasets(cfg):
    s_dev = webcam_session(cfg, pid="P901", sid="S001", cohort="dev")
    s_dev.mark("staged")
    ok_dev, rep_dev, _ = finalize_session(cfg, "P901", "S001")
    assert ok_dev, [e.message for e in rep_dev.errors]

    s_hold = webcam_session(cfg, pid="P902", sid="S001", cohort="holdout")
    s_hold.mark("staged")
    ok_hold, rep_hold, _ = finalize_session(cfg, "P902", "S001")
    assert ok_hold, [e.message for e in rep_hold.errors]

    paths = dataset_paths(cfg)
    raw_dev = read_csv_typed(paths["raw_dev"])
    cal_dev = read_csv_typed(paths["cal_dev"])
    raw_hold = read_csv_typed(paths["raw_holdout"])
    cal_hold = read_csv_typed(paths["cal_holdout"])

    assert list(raw_dev.columns) == RAW_DATASET_COLUMNS
    assert list(cal_dev.columns) == CAL_DATASET_COLUMNS
    assert len(RAW_DATASET_COLUMNS) == 25 and len(CAL_DATASET_COLUMNS) == 25

    assert set(raw_dev["participant_id"]) == {"P901"}
    assert set(raw_dev["cohort"]) == {"dev"}
    assert set(raw_hold["participant_id"]) == {"P902"}
    assert set(raw_hold["cohort"]) == {"holdout"}
    assert set(raw_dev["participant_id"]).isdisjoint(set(raw_hold["participant_id"]))

    rep = validate_final_dataset(cfg)
    assert rep.passed, [e.message for e in rep.errors]
    assert rep.summary["partisipan_dev"] == 1
    assert rep.summary["partisipan_holdout"] == 1
    assert rep.summary["partisipan_per_kohort"] == {"dev": 1, "holdout": 1}


def test_invalid_cohort_rejected(cfg):
    with pytest.raises(SessionError, match=r"(?i)cohort"):
        SessionStore(cfg, "P901", "S001", cohort="invalid_cohort")
    with pytest.raises(ValueError, match=r"(?i)cohort"):
        SegmentRecorder(
            cfg,
            SegmentMeta("P901", "S001", "tegak", PHASE_SAMPLE, SOURCE_WEBCAM, "", "seg", cohort="invalid"),
            FakeEstimator(),
        )


def test_same_participant_in_two_cohorts_blocked(cfg):
    s1 = webcam_session(cfg, pid="P901", sid="S001", cohort="dev")
    s1.mark("staged")
    assert finalize_session(cfg, "P901", "S001")[0]

    # Sesi kedua untuk partisipan yang sama tetapi di kohort berbeda (holdout) ditolak langsung saat create()
    with pytest.raises(SessionError, match=r"(?i)konflik kohort"):
        webcam_session(cfg, pid="P901", sid="S002", cohort="holdout")

    # Jika sesi dibuat di dev lalu manifest diubah manual ke holdout, finalisasi menolak dengan cohort_overlap
    s2 = webcam_session(cfg, pid="P901", sid="S002", cohort="dev")
    s2.manifest["cohort"] = "holdout"
    s2.cohort = "holdout"
    s2.mark("staged")
    ok, rep, _ = finalize_session(cfg, "P901", "S002")
    assert not ok and rep.has_code("cohort_overlap")


# ---------------------------------------------------------------------------
# B. Kondisi Rekaman (condition_tag) & Multi-Segmen per Kelas di Mode A
# ---------------------------------------------------------------------------
def test_condition_tag_validation_and_multi_segment_mode_a(cfg):
    with pytest.raises(ValueError, match="condition_tag"):
        SegmentRecorder(
            cfg,
            SegmentMeta(
                "P901", "S001", "tegak", PHASE_SAMPLE, SOURCE_WEBCAM, "", "seg",
                condition_tag="kondisi_ilegal"
            ),
            FakeEstimator(),
        )

    mod = _load_collect_module()
    WebcamCollector = mod.WebcamCollector

    coll = WebcamCollector(
        cfg,
        "P940",
        "S001",
        estimator_factory=lambda: FakeEstimator(),
        headless=True,
        cohort="dev",
        seed=123,
        sub_conditions=["cahaya_normal", "cahaya_redup"],
    )
    steps = coll.build_steps()
    # 1 kalibrasi + 4 kelas * 2 sub-segmen = 9 langkah
    assert len(steps) == 1 + 4 * 2
    assert steps[0].phase == PHASE_CALIBRATION

    blank = np.zeros((240, 320, 3), dtype=np.uint8)

    def make_stream(seconds: float):
        n = int(round(seconds * 10)) + 2
        return [(blank, i * 0.1, None) for i in range(n)]

    for st in steps:
        res = coll.record_segment_from_iter(st, make_stream(st.target_seconds))
        assert res["outcome"] == "saved"

    rep = coll.stage_and_validate()
    assert rep.passed, [e.message for e in rep.errors]
    ok, _, _ = coll.confirm_and_finalize()
    assert ok

    raw = read_csv_typed(coll.store.out_dir / "features_raw.csv")
    assert set(raw["condition_tag"]) == {"cahaya_normal", "cahaya_redup"}
    assert not raw["sample_id"].duplicated().any()
    for cls in CLASSES:
        sub = raw[raw["label"] == cls]
        assert set(sub["condition_tag"]) == {"cahaya_normal", "cahaya_redup"}
        segs = set(sub["source_segment"])
        assert len(segs) == 2
        assert any("s1_cahaya_normal" in g for g in segs)
        assert any("s2_cahaya_redup" in g for g in segs)


# ---------------------------------------------------------------------------
# C. Urutan Acak Kelas per Sesi dengan Seed (Kalibrasi Tetap Pertama)
# ---------------------------------------------------------------------------
def test_randomized_class_order_with_seed(cfg):
    mod = _load_collect_module()
    compute_class_order = mod.compute_class_order
    WebcamCollector = mod.WebcamCollector

    o1 = compute_class_order(CLASSES, seed=42, randomize=True)
    o2 = compute_class_order(CLASSES, seed=42, randomize=True)
    assert o1 == o2
    assert set(o1) == set(CLASSES) and len(o1) == 4

    # Pastikan berbagai seed menghasilkan setidaknya lebih dari 1 permutasi unik
    distinct_orders = {tuple(compute_class_order(CLASSES, seed=s, randomize=True)) for s in range(20)}
    assert len(distinct_orders) > 1

    coll = WebcamCollector(
        cfg, "P941", "S001", estimator_factory=lambda: FakeEstimator(), headless=True, seed=77
    )
    steps = coll.build_steps()
    assert steps[0].phase == PHASE_CALIBRATION and steps[0].label == ""
    assert [s.label for s in steps[1:]] == coll.class_order
    manifest = coll.store.load()
    assert manifest["class_order"] == coll.class_order
    assert manifest["class_order_seed"] == 77


# ---------------------------------------------------------------------------
# D. Metadata Partisipan tanpa PII & Consent Gate
# ---------------------------------------------------------------------------
def test_consent_gate_blocks_finalization_when_missing_or_false(cfg):
    # 1. Tanpa participant_meta.json -> gagal dengan consent_missing
    store = webcam_session(cfg, pid="P950", sid="S001", with_consent=False)
    store.mark("staged")
    ok1, rep1, _ = finalize_session(cfg, "P950", "S001")
    assert not ok1 and rep1.has_code("consent_missing")

    # 2. Dengan consent_given=False -> gagal dengan consent_not_given
    save_participant_meta(
        cfg,
        "P950",
        {
            "jenis_kursi": "kursi_kerja",
            "tinggi_layar_relatif": "sejajar",
            "posisi_duduk": "meja_kerja",
            "consent_given": False,
            "model_laptop": "ThinkPad_14",
        },
    )
    store.mark("staged")
    ok2, rep2, _ = finalize_session(cfg, "P950", "S001")
    assert not ok2 and rep2.has_code("consent_not_given")

    # 3. Setelah consent_given=True -> lulus finalisasi
    save_participant_meta(
        cfg,
        "P950",
        {
            "jenis_kursi": "kursi_kerja",
            "tinggi_layar_relatif": "sejajar",
            "posisi_duduk": "meja_kerja",
            "consent_given": True,
            "model_laptop": "ThinkPad_14",
        },
    )
    store.mark("staged")
    ok3, rep3, _ = finalize_session(cfg, "P950", "S001")
    assert ok3, [e.message for e in rep3.errors]


def test_participant_meta_rejects_pii_and_invalid_values(cfg):
    with pytest.raises(SessionError, match="PII"):
        save_participant_meta(
            cfg,
            "P951",
            {
                "nama": "Budi",
                "jenis_kursi": "kursi_kerja",
                "tinggi_layar_relatif": "sejajar",
                "posisi_duduk": "meja_kerja",
                "consent_given": True,
                "model_laptop": "Laptop",
            },
        )
    with pytest.raises(SessionError, match="tinggi_layar_relatif"):
        save_participant_meta(
            cfg,
            "P951",
            {
                "jenis_kursi": "kursi_kerja",
                "tinggi_layar_relatif": "sangat_tinggi",
                "posisi_duduk": "meja_kerja",
                "consent_given": True,
                "model_laptop": "Laptop",
            },
        )


# ---------------------------------------------------------------------------
# E. Privasi (Hapus Video Mentah, Hapus Staging, Larang Gambar di Staging)
# ---------------------------------------------------------------------------
def test_delete_raw_video_after_extract_default_true(cfg, make_videos):
    cfg_del = override(cfg, {"delete_raw_video_after_extract": True})
    pdir = make_videos(pid="P960")
    assert len(list(pdir.glob("*.mp4"))) == 4

    res = process_participant_videos(
        cfg_del, "P960", "S001", estimator_factory=lambda: FakeEstimator(), log=lambda *_: None
    )
    assert res.ok, res.messages
    # Video mentah harus sudah dihapus setelah ekstraksi berhasil
    assert not pdir.exists() or len(list(pdir.glob("*.mp4"))) == 0
    # Hanya fitur & koordinat numerik yang bertahan di processed_csv
    out_dir = resolve_path(cfg_del, "participants_out") / "P960" / "S001"
    assert (out_dir / "features_raw.csv").exists()
    assert (out_dir / "features_calibrated.csv").exists()
    assert participant_meta_path(cfg_del, "P960").exists()


def test_staging_rejects_media_and_cleaned_after_finalize(cfg):
    store = webcam_session(cfg, pid="P961", sid="S001")
    store.mark("staged")

    # Simulasi ada gambar bocor di staging -> wajib ditolak
    rogue_img = store.staging_dir / "frame_leak.jpg"
    rogue_img.write_bytes(b"fake_jpeg_bytes")
    rep_bad = check_staged_session(cfg, store)
    assert not rep_bad.passed and rep_bad.has_code("media_in_staging")

    # Hapus gambar bocor -> finalisasi berhasil dan folder staging langsung dibersihkan
    rogue_img.unlink()
    ok, rep_ok, _ = finalize_session(cfg, "P961", "S001")
    assert ok, [e.message for e in rep_ok.errors]
    assert not store.staging_dir.exists()


# ---------------------------------------------------------------------------
# F. Validasi Baru (Disjoint Kohort, 4 Kelas Lengkap, Rasio Valid, Phase Sample)
# ---------------------------------------------------------------------------
def test_validation_new_checks(cfg):
    s1 = webcam_session(cfg, pid="P970", sid="S001", cohort="dev")
    s1.mark("staged")
    assert finalize_session(cfg, "P970", "S001")[0]

    raw_dev = read_csv_typed(dataset_paths(cfg)["raw_dev"])

    # (i) Kohort dev & holdout saling lepas per participant_id
    rep_overlap = ValidationReport("overlap")
    fake_holdout = raw_dev.copy()
    fake_holdout["cohort"] = "holdout"
    check_cohort_disjoint(raw_dev, rep_overlap, "raw", other_df=fake_holdout)
    assert not rep_overlap.passed and rep_overlap.has_code("cohort_overlap")

    # (ii) Tiap partisipan wajib memiliki 4 kelas lengkap & rasio valid >= ambang
    rep_missing_cls = ValidationReport("missing_cls")
    df_3cls = raw_dev[raw_dev["label"] != "miring"].copy()
    check_participant_class_completeness(df_3cls, cfg, rep_missing_cls, "raw")
    assert not rep_missing_cls.passed and rep_missing_cls.has_code("class_missing_in_dataset")

    rep_low_ratio = ValidationReport("low_ratio")
    m_low = {("P970", "S001"): {"status": "finalized", "classes": {"tegak": {"valid_ratio": 0.50}}}}
    check_participant_class_completeness(raw_dev, cfg, rep_low_ratio, "raw", manifests=m_low)
    assert not rep_low_ratio.passed and rep_low_ratio.has_code("low_valid_ratio")

    # (iv) Tidak boleh ada baris phase != 'sample'
    rep_phase = ValidationReport("phase")
    df_bad_phase = raw_dev.copy()
    df_bad_phase.loc[0, "phase"] = PHASE_CALIBRATION
    check_labeled_frame_table(df_bad_phase, cfg, rep_phase, "raw", "raw")
    assert not rep_phase.passed and rep_phase.has_code("calibration_in_samples")


# ---------------------------------------------------------------------------
# G. Migrasi Skema 1.0.0 -> 1.1.0 (Idempoten & --dry-run)
# ---------------------------------------------------------------------------
def test_migration_1_0_0_to_1_1_0_dry_run_and_idempotent(cfg):
    # Buat sesi 1.1.0 lalu turunkan paksa ke format 1.0.0 (23 kolom, tanpa cohort/condition_tag/meta)
    store = webcam_session(cfg, pid="P980", sid="S001", cohort="dev")
    store.mark("staged")
    assert finalize_session(cfg, "P980", "S001")[0]

    # Hapus participant_meta.json dan dataset split baru untuk mensimulasikan kondisi 1.0.0 murni
    meta_file = participant_meta_path(cfg, "P980")
    if meta_file.exists():
        meta_file.unlink()
    for key in ("raw_dev", "cal_dev", "raw_holdout", "cal_holdout"):
        p = dataset_paths(cfg)[key]
        if p.exists():
            p.unlink()

    # Turunkan CSV di participants/P980/S001 ke 23 kolom (tanpa cohort & condition_tag, schema_version=1.0.0)
    for csv_name, cols_11 in (
        ("features_raw.csv", RAW_DATASET_COLUMNS),
        ("features_calibrated.csv", CAL_DATASET_COLUMNS),
        ("calibration_frames.csv", DIAGNOSTIC_COLUMNS),
    ):
        p = store.out_dir / csv_name
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        df["schema_version"] = "1.0.0"
        cols_10 = [c for c in cols_11 if c not in ("cohort", "condition_tag")]
        atomic_write_csv(p, df[cols_10])

    # Turunkan manifest ke 1.0.0
    m = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    m["manifest_version"] = "1.0.0"
    m.pop("cohort", None)
    m.pop("class_order", None)
    m.pop("class_order_seed", None)
    m["versions"]["schema_version"] = "1.0.0"
    atomic_write_json(store.manifest_path, m)

    # 1. Jalankan --dry-run: tidak boleh mengubah file di disk
    res_dry = migrate_1_0_0_to_1_1_0(cfg, dry_run=True)
    assert len(res_dry["manifests_migrated"]) == 1
    assert len(res_dry["participant_meta_created"]) == 1
    assert len(res_dry["csvs_migrated"]) == 3
    assert not meta_file.exists()
    df_still_10 = pd.read_csv(store.out_dir / "features_raw.csv", dtype=str, keep_default_na=False)
    assert "cohort" not in df_still_10.columns and len(df_still_10.columns) == 23

    # 2. Jalankan migrasi sebenarnya
    res_apply = migrate_1_0_0_to_1_1_0(cfg, dry_run=False)
    assert len(res_apply["manifests_migrated"]) == 1
    assert len(res_apply["participant_meta_created"]) == 1
    assert len(res_apply["csvs_migrated"]) == 3
    assert res_apply["rebuild_needed"] is True
    assert meta_file.exists()

    df_11 = pd.read_csv(store.out_dir / "features_raw.csv", dtype=str, keep_default_na=False)
    assert list(df_11.columns) == RAW_DATASET_COLUMNS
    assert (df_11["schema_version"] == "1.1.0").all()
    assert (df_11["cohort"] == "dev").all()
    assert (df_11["condition_tag"] == "").all()

    # 3. Jalankan sekali lagi -> wajib idempoten (0 perubahan)
    res_second = migrate_1_0_0_to_1_1_0(cfg, dry_run=False)
    assert res_second["manifests_migrated"] == []
    assert res_second["participant_meta_created"] == []
    assert res_second["csvs_migrated"] == []
    assert res_second["rebuild_needed"] is False

    # 4. Dataset hasil migrasi lulus validasi penuh 1.1.0
    rep_final = validate_final_dataset(cfg)
    assert rep_final.passed, [e.message for e in rep_final.errors]
