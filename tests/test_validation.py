"""Test validasi skema & dataset (data SINTETIS)."""
import numpy as np
import pandas as pd
import pytest

from tests.test_data_pipeline import webcam_session
from utils.config import resolve_path
from utils.schema import RAW_DATASET_COLUMNS, read_csv_typed
from utils.session import atomic_write_csv, finalize_session
from utils.validation import ValidationReport, check_labeled_frame_table, validate_final_dataset


@pytest.fixture
def final_dataset(cfg):
    for pid in ("P910", "P911"):
        s = webcam_session(cfg, pid=pid)
        s.mark("staged")
        assert finalize_session(cfg, pid, "S001")[0]
    return read_csv_typed(resolve_path(cfg, "dataset_raw"))


def table_report(df, cfg):
    rep = ValidationReport("t")
    check_labeled_frame_table(df, cfg, rep, "x", "raw")
    return rep


def test_valid_dataset_passes(cfg, final_dataset):
    rep = validate_final_dataset(cfg)
    assert rep.passed, [i.message for i in rep.errors]
    assert rep.summary["partisipan"] == 2
    md = rep.to_markdown()
    assert "LULUS" in md and "Leave-One-Subject-Out" in md


def test_unknown_label_rejected(cfg, final_dataset):
    df = final_dataset.copy()
    df.loc[0, "label"] = "rebahan"
    assert table_report(df, cfg).has_code("invalid_label")


def test_missing_required_column_rejected(cfg, final_dataset):
    rep = table_report(final_dataset.drop(columns=["participant_id"]), cfg)
    assert not rep.passed and rep.has_code("missing_columns")


def test_empty_ids_rejected(cfg, final_dataset):
    df = final_dataset.copy()
    df.loc[3, "session_id"] = ""
    assert table_report(df, cfg).has_code("empty_id")


def test_duplicates_detected(cfg, final_dataset):
    df = pd.concat([final_dataset, final_dataset.iloc[:5]], ignore_index=True)
    rep = table_report(df, cfg)
    assert rep.has_code("duplicate_frames") and rep.has_code("duplicate_sample_id")


def test_nan_and_inf_policy(cfg, final_dataset):
    df = final_dataset.copy()
    df.loc[0, "raw_shoulder_angle_deg"] = np.nan
    df.loc[1, "raw_nose_shoulder_vdist_norm"] = np.inf
    rep = table_report(df, cfg)
    assert rep.has_code("missing_feature") and rep.has_code("infinite_feature")
    # Fitur telinga NaN dengan ear_features_valid=0 diperbolehkan bila require_ears=false
    from utils.config import override
    loose = override(cfg, {"landmarks": {"require_ears": False}})
    df2 = final_dataset.copy()
    df2.loc[0, ["raw_ear_shoulder_width_ratio", "raw_ear_shoulder_vdist_norm"]] = np.nan
    df2.loc[0, "ear_features_valid"] = 0
    assert table_report(df2, loose).passed
    assert table_report(df2, cfg).has_code("ear_required")


def test_bad_timestamps_detected(cfg, final_dataset):
    df = final_dataset.copy()
    df.loc[0, "timestamp_seconds"] = -1.0
    assert table_report(df, cfg).has_code("bad_timestamp")


def test_calibration_frames_in_samples_detected(cfg, final_dataset):
    df = final_dataset.copy()
    df.loc[0, "phase"] = "calibration"
    assert table_report(df, cfg).has_code("calibration_in_samples")


def test_appended_duplicate_dataset_detected(cfg, final_dataset):
    # Simulasi penggabungan yang salah (append dua kali)
    path = resolve_path(cfg, "dataset_raw")
    atomic_write_csv(path, pd.concat([final_dataset, final_dataset])[RAW_DATASET_COLUMNS])
    rep = validate_final_dataset(cfg)
    assert not rep.passed and rep.has_code("duplicate_sample_id")


def test_tampered_calibrated_value_detected(cfg, final_dataset):
    path = resolve_path(cfg, "dataset_calibrated")
    cal = read_csv_typed(path)
    cal.loc[0, "cal_shoulder_angle_deg"] += 1.0
    atomic_write_csv(path, cal)
    rep = validate_final_dataset(cfg)
    assert rep.has_code("calibration_not_reproducible")


def test_non_final_session_in_dataset_detected(cfg, final_dataset):
    from utils.session import SessionStore
    s = SessionStore(cfg, "P910", "S001")
    s.mark("validation_failed", "simulasi")
    rep = validate_final_dataset(cfg)
    assert rep.has_code("non_final_session_in_dataset")
