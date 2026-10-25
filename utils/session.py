"""Manifest sesi, staging, pemeriksaan kelengkapan, dan finalisasi idempoten.

Siklus status manifest::

    in_progress -> staged -> finalized
         |            \\-> validation_failed (staging dipertahankan)
         \\-> cancelled  (tidak pernah difinalisasi)

* Semua penulisan file memakai pola tulis-sementara + ``os.replace`` (atomik)
  sehingga crash tidak meninggalkan file setengah jadi. Jika program berhenti
  mendadak, manifest tetap ``in_progress`` dan sesi TIDAK masuk dataset final.
* Dataset gabungan selalu DIBANGUN ULANG dari seluruh sesi berstatus
  ``finalized`` (bukan append), sehingga finalisasi berulang tidak pernah
  menggandakan baris.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.calibration import CalibrationResult, apply_calibration, compute_reference
from utils.config import PROJECT_ROOT, code_version, resolve_path
from utils.schema import (
    CAL_DATASET_COLUMNS, CLASSES, DIAGNOSTIC_COLUMNS, METADATA_COLUMNS, PHASE_CALIBRATION,
    PHASE_SAMPLE, RAW_DATASET_COLUMNS, RAW_FEATURE_COLUMNS, SOURCE_VIDEO, read_csv_typed,
)
from utils.validation import (
    METHOD_NOTES, ValidationReport, check_columns, check_dtypes, check_ids, check_labels,
    check_labeled_frame_table, check_raw_cal_relation, check_timestamps, check_versions,
    class_balance_tables,
)

MANIFEST_VERSION = "1.0.0"
STATUS_IN_PROGRESS = "in_progress"
STATUS_STAGED = "staged"
STATUS_FAILED = "validation_failed"
STATUS_FINALIZED = "finalized"
STATUS_CANCELLED = "cancelled"

CALIB_FILE = "calibration_frames.csv"
CALIB_REF_FILE = "calibration_reference.json"
RAW_OUT = "features_raw.csv"
CAL_OUT = "features_calibrated.csv"
DURATION_TOLERANCE_S = 0.05


class SessionError(RuntimeError):
    pass


class SessionExistsError(SessionError):
    pass


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def rel(p: Path | str) -> str:
    """Path relatif root proyek (untuk manifest; tidak bergantung komputer)."""
    p = Path(p)
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


# ----------------------------------------------------------------------------
# Penulisan atomik
# ----------------------------------------------------------------------------
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_bytes(path, json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default).encode("utf-8"))


def atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    _atomic_write_bytes(path, df.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"Tidak dapat diserialisasi: {type(o)}")


# ----------------------------------------------------------------------------
# Session store
# ----------------------------------------------------------------------------
class SessionStore:
    def __init__(self, cfg: dict, participant_id: str, session_id: str):
        validate_ids(cfg, participant_id, session_id)
        self.cfg = cfg
        self.pid = participant_id
        self.sid = session_id
        self.staging_dir = resolve_path(cfg, "staging") / participant_id / session_id
        self.manifest_path = resolve_path(cfg, "manifests") / f"{participant_id}_{session_id}.json"
        self.out_dir = resolve_path(cfg, "participants_out") / participant_id / session_id
        self.manifest: dict[str, Any] | None = None

    # --- manifest -----------------------------------------------------------
    def exists(self) -> bool:
        return self.manifest_path.exists()

    def load(self) -> dict:
        if not self.manifest_path.exists():
            raise SessionError(f"Manifest tidak ditemukan: {rel(self.manifest_path)}")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return self.manifest

    def save(self) -> None:
        assert self.manifest is not None
        self.manifest["updated_at"] = now_iso()
        atomic_write_json(self.manifest_path, self.manifest)

    def event(self, name: str, detail: str = "") -> None:
        assert self.manifest is not None
        self.manifest.setdefault("events", []).append({"time": now_iso(), "event": name, "detail": detail})

    @property
    def status(self) -> str | None:
        if self.manifest is None and self.exists():
            self.load()
        return self.manifest.get("status") if self.manifest else None

    def create(self, source_mode: str, overwrite: bool = False, extra: dict | None = None) -> dict:
        """Membuat manifest baru (status in_progress)."""
        if self.exists():
            old = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not overwrite:
                raise SessionExistsError(
                    f"Sesi {self.pid}/{self.sid} sudah ada (status: {old.get('status')}). "
                    "Gunakan session_id baru, atau --overwrite untuk memproses ulang."
                )
            if old.get("source_mode") != source_mode:
                raise SessionExistsError(
                    f"Sesi {self.pid}/{self.sid} sudah ada dengan mode '{old.get('source_mode')}'. "
                    "Gunakan session_id lain untuk mode berbeda."
                )
            was_final = old.get("status") == STATUS_FINALIZED
            self._clear_staging()
            self._clear_outputs()
            if was_final:
                # Keluarkan sesi lama dari dataset gabungan sampai difinalisasi ulang.
                self.manifest = old
                self.manifest["status"] = STATUS_IN_PROGRESS
                self.save()
                rebuild_combined(self.cfg)
        c = self.cfg
        self.manifest = {
            "manifest_version": MANIFEST_VERSION,
            "participant_id": self.pid,
            "session_id": self.sid,
            "source_mode": source_mode,
            "status": STATUS_IN_PROGRESS,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "finalized_at": None,
            "code_version": code_version(),
            "mediapipe_version": _mp_version(),
            "mediapipe_model": c["mediapipe"]["model_path"],
            "config_path": rel(c["_config_path"]),
            "config_sha256": c["_config_sha256"],
            "versions": dict(c["versions"]),
            "settings_snapshot": {k: c[k] for k in ("landmarks", "processing", "durations",
                                                     "calibration", "validation", "mediapipe")},
            "source_files": {},
            "calibration": {"status": "pending", "attempts": 0,
                            "target_duration_seconds": float(c["durations"]["calibration_seconds"])},
            "classes": {cls: {"status": "pending", "attempts": 0,
                              "target_duration_seconds": float(c["durations"]["class_target_seconds"]),
                              "min_duration_seconds": float(c["durations"]["class_min_seconds"])}
                        for cls in CLASSES},
            "validation": {"status": "not_run"},
            "failure_reasons": [],
            "events": [],
        }
        if extra:
            self.manifest.update(extra)
        self.event("created", f"mode={source_mode}, overwrite={overwrite}")
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.save()
        return self.manifest

    def _clear_staging(self) -> None:
        if self.staging_dir.exists():
            for f in self.staging_dir.iterdir():
                if f.is_file() and (f.name in (CALIB_FILE, CALIB_REF_FILE) or f.name.startswith("frames_")):
                    f.unlink()

    def _clear_outputs(self) -> None:
        if self.out_dir.exists():
            shutil.rmtree(self.out_dir)

    # --- staging data ---------------------------------------------------------
    def class_file(self, label: str) -> Path:
        if label not in CLASSES:
            raise ValueError(f"Label tidak valid: {label!r}")
        return self.staging_dir / f"frames_{label}.csv"

    def _require_open(self) -> None:
        if self.manifest is None:
            self.load()
        if self.manifest["status"] in (STATUS_FINALIZED, STATUS_CANCELLED):
            raise SessionError(f"Sesi berstatus {self.manifest['status']}; tidak dapat diubah.")

    def save_calibration(self, df: pd.DataFrame, stats: dict, source_segment: str,
                         source_video: str = "") -> CalibrationResult:
        """Menyimpan frame kalibrasi (terpisah dari sampel) & menghitung referensi.

        Pengambilan ulang kalibrasi MENGGANTI file sebelumnya (tidak digandakan).
        """
        self._require_open()
        if len(df) and (df["phase"] != PHASE_CALIBRATION).any():
            raise SessionError("Data kalibrasi berisi baris non-kalibrasi")
        atomic_write_csv(self.staging_dir / CALIB_FILE, df[DIAGNOSTIC_COLUMNS])
        result = compute_reference(df, self.cfg)
        ref_doc = {"participant_id": self.pid, "session_id": self.sid,
                   "source_segment": source_segment, "source_video": source_video,
                   "created_at": now_iso(), **result.to_dict()}
        atomic_write_json(self.staging_dir / CALIB_REF_FILE, ref_doc)
        cal = self.manifest["calibration"]
        cal.update({
            "status": result.status,
            "attempts": int(cal.get("attempts", 0)) + 1,
            "source_segment": source_segment,
            "source_video": source_video,
            "staged_file": rel(self.staging_dir / CALIB_FILE),
            "reference_file": rel(self.staging_dir / CALIB_REF_FILE),
            "reference": result.reference,
            "mad": result.mad,
            "reasons": result.reasons,
            **stats,
        })
        self.event("calibration_saved", f"status={result.status}, attempt={cal['attempts']}")
        self.save()
        return result

    def save_class(self, label: str, df: pd.DataFrame, stats: dict, source_segment: str,
                   source_video: str = "") -> None:
        """Menyimpan seluruh frame satu kelas. Ulang kelas = file DIGANTI, bukan ditambah."""
        self._require_open()
        if len(df) and ((df["label"] != label).any() or (df["phase"] != PHASE_SAMPLE).any()):
            raise SessionError(f"Data kelas {label} berisi label/fase lain")
        atomic_write_csv(self.class_file(label), df[DIAGNOSTIC_COLUMNS])
        entry = self.manifest["classes"][label]
        entry.update({
            "status": "recorded",
            "attempts": int(entry.get("attempts", 0)) + 1,
            "source_segment": source_segment,
            "source_video": source_video,
            "staged_file": rel(self.class_file(label)),
            **stats,
        })
        self.event("class_saved", f"label={label}, attempt={entry['attempts']}, valid={stats.get('frames_valid')}")
        self.save()

    def discard_class(self, label: str) -> None:
        """Menandai kelas belum direkam (dipakai saat operator mengulang kelas)."""
        self._require_open()
        f = self.class_file(label)
        if f.exists():
            f.unlink()
        entry = self.manifest["classes"][label]
        entry["status"] = "pending"
        self.event("class_discarded", label)
        self.save()

    def mark(self, status: str, reason: str = "") -> None:
        if self.manifest is None:
            self.load()
        self.manifest["status"] = status
        if reason:
            self.manifest.setdefault("failure_reasons", []).append(reason)
        self.event(f"status_{status}", reason)
        self.save()

    def load_calibration(self) -> CalibrationResult:
        p = self.staging_dir / CALIB_REF_FILE
        if not p.exists():
            raise SessionError(f"Referensi kalibrasi tidak ditemukan: {rel(p)}")
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("participant_id") != self.pid or d.get("session_id") != self.sid:
            raise SessionError("Referensi kalibrasi bukan milik partisipan/sesi ini")
        return CalibrationResult.from_dict(d)

    def purge(self, rebuild: bool = False) -> None:
        """Menghapus bersih sesi (staging, output, manifest) dan folder partisipan jika kosong."""
        if self.staging_dir.exists():
            shutil.rmtree(self.staging_dir, ignore_errors=True)
        p_stage = self.staging_dir.parent
        if p_stage.exists() and not any(p_stage.iterdir()):
            p_stage.rmdir()

        if self.out_dir.exists():
            shutil.rmtree(self.out_dir, ignore_errors=True)
        p_out = self.out_dir.parent
        if p_out.exists() and not any(p_out.iterdir()):
            p_out.rmdir()

        if self.manifest_path.exists():
            self.manifest_path.unlink()
        self.manifest = None
        if rebuild:
            rebuild_combined(self.cfg)


def validate_ids(cfg: dict, participant_id: str, session_id: str) -> None:
    if not re.fullmatch(cfg["ids"]["participant_pattern"], participant_id or ""):
        raise SessionError(f"participant_id '{participant_id}' tidak sesuai pola "
                           f"{cfg['ids']['participant_pattern']} (gunakan pseudonim, mis. P001)")
    if not re.fullmatch(cfg["ids"]["session_pattern"], session_id or ""):
        raise SessionError(f"session_id '{session_id}' tidak sesuai pola {cfg['ids']['session_pattern']} (mis. S001)")


def _mp_version() -> str | None:
    try:
        from utils.pose_estimator import mediapipe_version
        return mediapipe_version()
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------
# Pemeriksaan sesi staging
# ----------------------------------------------------------------------------
def check_staged_session(cfg: dict, store: SessionStore) -> ValidationReport:
    m = store.load()
    rep = ValidationReport(f"Laporan validasi sesi {store.pid}/{store.sid}")
    rep.summary.update({"participant_id": store.pid, "session_id": store.sid,
                        "source_mode": m.get("source_mode"), "manifest_status": m.get("status")})
    if m.get("status") == STATUS_CANCELLED:
        rep.error("session_cancelled", "Sesi dibatalkan; tidak boleh difinalisasi.",
                  "Rekam ulang dengan session_id baru.")
        return rep
    if m.get("status") == STATUS_IN_PROGRESS:
        rep.error("session_incomplete",
                  "Sesi masih berstatus in_progress (perekaman/pemrosesan belum selesai atau terhenti).",
                  "Selesaikan sesi melalui 01_collect_data.py / 02_extract_features.py, atau rekam ulang.")
    dur = cfg["durations"]
    vcfg = cfg["validation"]

    # --- kalibrasi ---
    calib_df = None
    cpath = store.staging_dir / CALIB_FILE
    if not cpath.exists():
        rep.error("calibration_missing", "Data kalibrasi belum ada.", "Jalankan/ulang fase kalibrasi 30 detik.")
    else:
        calib_df = read_csv_typed(cpath)
        if check_columns(calib_df, DIAGNOSTIC_COLUMNS, rep, CALIB_FILE):
            check_ids(calib_df, cfg, rep, CALIB_FILE)
            check_versions(calib_df, cfg, rep, CALIB_FILE)
            if (calib_df["phase"] != PHASE_CALIBRATION).any() or (calib_df["label"] != "").any():
                rep.error("calibration_phase", "File kalibrasi berisi baris berlabel/non-kalibrasi.")
        try:
            calib = store.load_calibration()
            # Hitung ulang referensi dari file staging -> harus identik (keterlacakan).
            recomputed = compute_reference(calib_df, cfg)
            if recomputed.status != calib.status or any(
                not _close(recomputed.reference.get(f), calib.reference.get(f)) for f in calib.reference
            ):
                rep.error("calibration_reference_mismatch",
                          "Referensi kalibrasi tersimpan tidak cocok dengan perhitungan ulang dari frame kalibrasi.")
            if not calib.passed:
                rep.error("calibration_failed", "Kalibrasi tidak lulus: " + "; ".join(calib.reasons),
                          "Ulangi kalibrasi dengan postur tegak stabil dan pencahayaan cukup.")
            cd = float(m["calibration"].get("actual_duration_seconds", 0.0))
            if cd + DURATION_TOLERANCE_S < float(dur["calibration_seconds"]):
                rep.error("calibration_too_short",
                          f"Durasi kalibrasi {cd:.2f}s < {dur['calibration_seconds']}s (durasi tidak dikurangi diam-diam).")
            rep.summary["calibration"] = (f"{calib.status}, valid {calib.n_valid}/{calib.n_processed} "
                                          f"({calib.valid_ratio:.0%})")
        except Exception as exc:  # noqa: BLE001
            rep.error("calibration_reference_missing", str(exc))

    # --- kelas ---
    rows = []
    class_frames: dict[str, pd.DataFrame] = {}
    for cls in CLASSES:
        entry = m["classes"].get(cls, {})
        f = store.class_file(cls)
        if entry.get("status") != "recorded" or not f.exists():
            rep.error("class_missing", f"Kelas '{cls}' belum direkam/lengkap.", f"Rekam atau proses ulang kelas {cls}.")
            continue
        df = read_csv_typed(f)
        name = f.name
        if not check_columns(df, DIAGNOSTIC_COLUMNS, rep, name):
            continue
        check_dtypes(df, rep, name)
        check_ids(df, cfg, rep, name)
        check_labels(df, rep, name, labeled=True)
        check_timestamps(df, cfg, rep, name)
        check_versions(df, cfg, rep, name)
        if (df["label"] != cls).any():
            rep.error("label_mismatch", f"{name}: berisi label selain '{cls}'.")
        if (df["participant_id"] != store.pid).any() or (df["session_id"] != store.sid).any():
            rep.error("id_mismatch", f"{name}: participant/session tidak cocok dengan manifest.")
        n_proc = len(df)
        n_valid = int((df["is_valid_frame"].astype(int) == 1).sum())
        ratio = n_valid / n_proc if n_proc else 0.0
        d = float(entry.get("actual_duration_seconds", 0.0))
        if n_valid < int(vcfg["min_valid_frames_per_class"]):
            rep.error("too_few_frames", f"Kelas '{cls}': frame valid {n_valid} < {vcfg['min_valid_frames_per_class']}.",
                      f"Ulangi kelas {cls}; periksa pencahayaan & posisi kamera.")
        if ratio < float(vcfg["min_valid_ratio_per_class"]):
            rep.error("low_valid_ratio", f"Kelas '{cls}': rasio valid {ratio:.2f} < {vcfg['min_valid_ratio_per_class']}.",
                      f"Ulangi kelas {cls}.")
        if d + DURATION_TOLERANCE_S < float(dur["class_min_seconds"]):
            rep.error("class_too_short", f"Kelas '{cls}': durasi {d:.2f}s < minimum {dur['class_min_seconds']}s.")
        class_frames[cls] = df
        rows.append({"label": cls, "durasi_s": round(d, 2), "frame_dibaca": entry.get("frames_read"),
                     "frame_diproses": n_proc, "frame_valid": n_valid, "frame_ditolak": n_proc - n_valid,
                     "rasio_valid": round(ratio, 3), "percobaan": entry.get("attempts")})
    if rows:
        rep.tables["Ringkasan kelas"] = pd.DataFrame(rows).set_index("label")

    # --- kebocoran kalibrasi ---
    if calib_df is not None and class_frames:
        all_lab = pd.concat(class_frames.values(), ignore_index=True)
        ck = set(zip(calib_df["source_segment"], calib_df["frame_index"].astype(int)))
        lk = set(zip(all_lab["source_segment"], all_lab["frame_index"].astype(int)))
        overlap = ck & lk
        if overlap:
            rep.error("calibration_leakage", f"{len(overlap)} frame kalibrasi juga muncul sebagai sampel berlabel.")
        if m.get("source_mode") == SOURCE_VIDEO and "tegak" in class_frames:
            teg = class_frames["tegak"]
            cal_end = float(dur["calibration_seconds"])
            early = teg["timestamp_seconds"].astype(float) < cal_end - 1e-9
            if early.any():
                rep.error("calibration_leakage",
                          f"{int(early.sum())} sampel tegak berasal dari {cal_end}s pertama video (fase kalibrasi).")
            same_src = set(calib_df["source_video"]) == set(teg["source_video"])
            if not same_src:
                rep.error("calibration_source", "Mode video: kalibrasi harus dari video tegak.")
        sid_overlap = set(calib_df["sample_id"]) & set(all_lab["sample_id"])
        if sid_overlap:
            rep.error("calibration_leakage", f"{len(sid_overlap)} sample_id kalibrasi berada di data berlabel.")
    rep.notes.extend(METHOD_NOTES)
    return rep


def _close(a, b, tol=1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)))


# ----------------------------------------------------------------------------
# Finalisasi
# ----------------------------------------------------------------------------
def build_final_tables(store: SessionStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Membuat tabel fitur berlabel (hanya frame valid) raw & calibrated."""
    calib = store.load_calibration()
    frames = []
    for cls in CLASSES:
        df = read_csv_typed(store.class_file(cls))
        frames.append(df[df["is_valid_frame"].astype(int) == 1])
    lab = pd.concat(frames, ignore_index=True)
    lab = lab.sort_values(["label", "source_segment", "frame_index"],
                          key=lambda s: s.map({c: i for i, c in enumerate(CLASSES)}) if s.name == "label" else s,
                          kind="stable").reset_index(drop=True)
    raw = lab[RAW_DATASET_COLUMNS].copy()
    cal_feats = apply_calibration(raw, calib)
    cal = pd.concat([lab[METADATA_COLUMNS].reset_index(drop=True), cal_feats.reset_index(drop=True)], axis=1)
    cal = cal[CAL_DATASET_COLUMNS]
    return raw, cal


def finalize_session(cfg: dict, participant_id: str, session_id: str,
                     rebuild: bool = True) -> tuple[bool, ValidationReport, Path]:
    """Validasi sesi staging; jika lulus, tulis CSV partisipan & bangun ulang dataset.

    Idempoten: menjalankan ulang untuk sesi yang sama menimpa file partisipan
    yang sama dan dataset gabungan dibangun ulang dari nol.
    """
    store = SessionStore(cfg, participant_id, session_id)
    rep = check_staged_session(cfg, store)
    raw = cal = None
    if rep.passed:
        try:
            raw, cal = build_final_tables(store)
            check_labeled_frame_table(raw, cfg, rep, RAW_OUT, "raw")
            check_labeled_frame_table(cal, cfg, rep, CAL_OUT, "cal")
            check_raw_cal_relation(raw, cal, rep, "raw vs calibrated")
            class_balance_tables(raw, cfg, rep)
        except Exception as exc:  # noqa: BLE001
            rep.error("build_failed", f"Gagal membangun tabel final: {exc}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = resolve_path(cfg, "validation_reports")
    js, md = rep.save(report_dir, f"session_{participant_id}_{session_id}_{stamp}")
    m = store.manifest
    m["validation"] = {"status": "passed" if rep.passed else "failed", "report": rel(md),
                       "checked_at": now_iso(), "n_errors": len(rep.errors), "n_warnings": len(rep.warnings),
                       "errors": [i.message for i in rep.errors]}
    if not rep.passed:
        if m.get("status") != STATUS_CANCELLED:
            m["status"] = STATUS_FAILED
        store.event("validation_failed", f"{len(rep.errors)} error")
        store.save()
        return False, rep, md
    # Tulis ke folder sementara lalu ganti folder final secara utuh.
    store.out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=store.out_dir.parent, prefix=f".{session_id}."))
    try:
        atomic_write_csv(tmp_dir / RAW_OUT, raw)
        atomic_write_csv(tmp_dir / CAL_OUT, cal)
        shutil.copy2(store.staging_dir / CALIB_FILE, tmp_dir / CALIB_FILE)
        shutil.copy2(store.staging_dir / CALIB_REF_FILE, tmp_dir / CALIB_REF_FILE)
        if store.out_dir.exists():
            shutil.rmtree(store.out_dir)
        os.replace(tmp_dir, store.out_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    m["status"] = STATUS_FINALIZED
    m["finalized_at"] = now_iso()
    m["final_outputs"] = {"features_raw": rel(store.out_dir / RAW_OUT),
                          "features_calibrated": rel(store.out_dir / CAL_OUT),
                          "calibration_frames": rel(store.out_dir / CALIB_FILE),
                          "calibration_reference": rel(store.out_dir / CALIB_REF_FILE),
                          "n_labeled_rows": int(len(raw))}
    store.event("finalized", f"rows={len(raw)}")
    store.save()
    if rebuild:
        rebuild_combined(cfg)
    return True, rep, md


def list_manifests(cfg: dict) -> list[dict]:
    d = resolve_path(cfg, "manifests")
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            raise SessionError(f"Manifest rusak: {rel(p)} ({exc})") from exc
    return out


def delete_participant(cfg: dict, participant_id: str) -> dict:
    """Menghapus bersih seluruh sesi, staging, output, dan manifest milik seorang partisipan."""
    if not re.fullmatch(cfg["ids"]["participant_pattern"], participant_id or ""):
        raise SessionError(
            f"participant_id '{participant_id}' tidak sesuai pola {cfg['ids']['participant_pattern']}"
        )
    p_stage = resolve_path(cfg, "staging") / participant_id
    p_out = resolve_path(cfg, "participants_out") / participant_id
    m_dir = resolve_path(cfg, "manifests")
    removed_manifests = []
    if m_dir.exists():
        for mp in sorted(m_dir.glob(f"{participant_id}_*.json")):
            removed_manifests.append(mp.name)
            mp.unlink()
    if p_stage.exists():
        shutil.rmtree(p_stage, ignore_errors=True)
    if p_out.exists():
        shutil.rmtree(p_out, ignore_errors=True)
    info = rebuild_combined(cfg)
    return {
        "participant_id": participant_id,
        "removed_manifests": removed_manifests,
        "remaining_sessions": info["sessions"],
    }


def purge_unfinished_sessions(cfg: dict) -> list[str]:
    """Menghapus seluruh sesi yang tidak selesai (selain berstatus finalized)."""
    purged: list[str] = []
    for m in list_manifests(cfg):
        if m.get("status") != STATUS_FINALIZED:
            pid, sid = m["participant_id"], m["session_id"]
            SessionStore(cfg, pid, sid).purge(rebuild=False)
            purged.append(f"{pid}/{sid}")
    return purged


def rebuild_combined(cfg: dict) -> dict:
    """Membangun ulang dataset gabungan dari SEMUA sesi berstatus finalized."""
    raws, cals = [], []
    sessions = []
    for m in list_manifests(cfg):
        if m.get("status") != STATUS_FINALIZED:
            continue
        out = resolve_path(cfg, "participants_out") / m["participant_id"] / m["session_id"]
        rp, cp = out / RAW_OUT, out / CAL_OUT
        if not rp.exists() or not cp.exists():
            raise SessionError(f"Sesi final {m['participant_id']}/{m['session_id']} tidak memiliki CSV final.")
        raws.append(read_csv_typed(rp))
        cals.append(read_csv_typed(cp))
        sessions.append(f"{m['participant_id']}/{m['session_id']}")
    raw = pd.concat(raws, ignore_index=True) if raws else pd.DataFrame(columns=RAW_DATASET_COLUMNS)
    cal = pd.concat(cals, ignore_index=True) if cals else pd.DataFrame(columns=CAL_DATASET_COLUMNS)
    for name, df in (("raw", raw), ("calibrated", cal)):
        if df["sample_id"].duplicated().any():
            raise SessionError(f"Duplikasi sample_id saat membangun dataset {name}; dataset tidak ditulis.")
    raw = raw.sort_values(["participant_id", "session_id"], kind="stable").reset_index(drop=True)
    cal = cal.set_index("sample_id").loc[raw["sample_id"]].reset_index()[CAL_DATASET_COLUMNS] if len(cal) else cal
    atomic_write_csv(resolve_path(cfg, "dataset_raw"), raw[RAW_DATASET_COLUMNS])
    atomic_write_csv(resolve_path(cfg, "dataset_calibrated"), cal[CAL_DATASET_COLUMNS])
    return {"sessions": sessions, "rows_raw": int(len(raw)), "rows_calibrated": int(len(cal))}
