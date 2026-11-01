"""Fungsi validasi reusable untuk sesi staging dan dataset final.

Setiap fungsi ``check_*`` menambahkan temuan ke :class:`ValidationReport`
(``error`` = membuat validasi GAGAL, ``warning`` = perlu diperhatikan tetapi
tidak menggagalkan). Tidak ada fungsi di sini yang menghapus atau mengubah
data.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.schema import (
    CAL_DATASET_COLUMNS, CAL_FEATURE_COLUMNS, CLASSES, EAR_FEATURES, FEATURE_NAMES,
    METADATA_COLUMNS, PHASE_CALIBRATION, PHASE_SAMPLE, RAW_DATASET_COLUMNS,
    RAW_FEATURE_COLUMNS, SOURCE_VIDEO, SOURCE_WEBCAM, UNIQUE_FRAME_KEY, VALID_COHORTS,
)


@dataclass
class Issue:
    severity: str        # "error" | "warning"
    code: str
    message: str
    action: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class ValidationReport:
    title: str
    issues: list[Issue] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def error(self, code: str, message: str, action: str = "") -> None:
        self.issues.append(Issue("error", code, message, action))

    def warning(self, code: str, message: str, action: str = "") -> None:
        self.issues.append(Issue("warning", code, message, action))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def has_code(self, code: str) -> bool:
        return any(i.code == code for i in self.issues)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "created_at": self.created_at,
            "status": "PASSED" if self.passed else "FAILED",
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "summary": self.summary,
            "issues": [i.to_dict() for i in self.issues],
            "tables": {k: v.to_dict(orient="split") for k, v in self.tables.items()},
            "notes": self.notes,
        }

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", "",
                 f"- Dibuat: {self.created_at}",
                 f"- **Status: {'LULUS (PASSED)' if self.passed else 'GAGAL (FAILED)'}**",
                 f"- Error: {len(self.errors)} | Peringatan: {len(self.warnings)}", ""]
        if self.summary:
            lines += ["## Ringkasan", ""]
            for k, v in self.summary.items():
                lines.append(f"- {k}: {v}")
            lines.append("")
        for name, df in self.tables.items():
            lines += [f"## {name}", "", _df_to_md(df), ""]
        for sev, title in (("error", "Error (menggagalkan validasi)"),
                           ("warning", "Peringatan")):
            items = [i for i in self.issues if i.severity == sev]
            lines += [f"## {title}", ""]
            if not items:
                lines.append("- (tidak ada)")
            for i in items:
                act = f" — Tindakan: {i.action}" if i.action else ""
                lines.append(f"- `{i.code}`: {i.message}{act}")
            lines.append("")
        if self.notes:
            lines += ["## Catatan metodologis", ""] + [f"- {n}" for n in self.notes] + [""]
        return "\n".join(lines)

    def save(self, directory: Path, stem: str) -> tuple[Path, Path]:
        directory.mkdir(parents=True, exist_ok=True)
        js = directory / f"{stem}.json"
        md = directory / f"{stem}.md"
        js.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str),
                      encoding="utf-8")
        md.write_text(self.to_markdown(), encoding="utf-8")
        return js, md


def _df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "(kosong)"
    d = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------
# Pemeriksaan generik
# ----------------------------------------------------------------------------
def check_columns(df: pd.DataFrame, expected: list[str], rep: ValidationReport, name: str) -> bool:
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        rep.error("missing_columns", f"{name}: kolom wajib hilang {missing}",
                  "Buat ulang CSV dengan pipeline versi yang sama.")
    if extra:
        rep.error("unexpected_columns", f"{name}: kolom tidak dikenal {extra}",
                  "Periksa apakah file berasal dari versi skema lain.")
    if not missing and not extra and list(df.columns) != list(expected):
        rep.warning("column_order", f"{name}: urutan kolom berbeda dari skema")
    return not missing


def check_dtypes(df: pd.DataFrame, rep: ValidationReport, name: str) -> None:
    for c in ("frame_index", "frame_width", "frame_height", "is_valid_frame", "ear_features_valid"):
        if c in df.columns and len(df):
            vals = pd.to_numeric(df[c], errors="coerce")
            if vals.isna().any() or not np.all(np.mod(vals, 1) == 0):
                rep.error("bad_dtype", f"{name}: kolom {c} harus bilangan bulat")
    for c in ["timestamp_seconds", "landmark_quality"] + RAW_FEATURE_COLUMNS + CAL_FEATURE_COLUMNS:
        if c in df.columns and len(df):
            if not pd.api.types.is_numeric_dtype(df[c]):
                coerced = pd.to_numeric(df[c], errors="coerce")
                if (coerced.isna() & df[c].notna() & (df[c].astype(str) != "")).any():
                    rep.error("bad_dtype", f"{name}: kolom {c} berisi nilai non-numerik")
    for c in ("is_valid_frame", "ear_features_valid"):
        if c in df.columns and len(df):
            bad = ~pd.to_numeric(df[c], errors="coerce").isin([0, 1])
            if bad.any():
                rep.error("bad_flag", f"{name}: kolom {c} hanya boleh 0/1 ({int(bad.sum())} baris)")


def check_ids(df: pd.DataFrame, cfg: dict, rep: ValidationReport, name: str) -> None:
    pp = re.compile(cfg["ids"]["participant_pattern"])
    sp = re.compile(cfg["ids"]["session_pattern"])
    for col, pat in (("participant_id", pp), ("session_id", sp)):
        if col not in df.columns:
            continue
        s = df[col].astype(str).fillna("")
        empty = (s.str.strip() == "") | s.isin(["nan", "None"])
        if empty.any():
            rep.error("empty_id", f"{name}: {int(empty.sum())} baris dengan {col} kosong")
        bad = ~s[~empty].str.fullmatch(pat.pattern)
        if bad.any():
            ex = sorted(s[~empty][bad].unique().tolist())[:5]
            rep.error("bad_id_format", f"{name}: format {col} tidak sesuai pola {pat.pattern}: {ex}")


def check_labels(
    df: pd.DataFrame, rep: ValidationReport, name: str, labeled: bool = True, cfg: dict | None = None
) -> None:
    if "label" not in df.columns:
        return
    if labeled:
        bad = ~df["label"].isin(CLASSES)
        if bad.any():
            rep.error("invalid_label",
                      f"{name}: label di luar {list(CLASSES)}: {sorted(df.loc[bad, 'label'].astype(str).unique())[:5]}",
                      "Hanya empat kelas penelitian yang diperbolehkan.")
        if "phase" in df.columns:
            badp = df["phase"] != PHASE_SAMPLE
            if badp.any():
                rep.error("calibration_in_samples",
                          f"{name}: {int(badp.sum())} baris dengan phase != '{PHASE_SAMPLE}' di data berlabel")
    if "source_mode" in df.columns:
        badm = ~df["source_mode"].isin([SOURCE_WEBCAM, SOURCE_VIDEO])
        if badm.any():
            rep.error("bad_source_mode", f"{name}: source_mode tidak valid ({int(badm.sum())} baris)")
    if "cohort" in df.columns and len(df):
        allowed_cohorts = list((cfg or {}).get("cohorts", {}).get("allowed", VALID_COHORTS))
        badc = ~df["cohort"].astype(str).isin(allowed_cohorts)
        if badc.any():
            bad_vals = sorted(df.loc[badc, "cohort"].astype(str).unique())[:5]
            rep.error("invalid_cohort", f"{name}: nilai cohort tidak valid {bad_vals} (diizinkan: {allowed_cohorts})")
    if "condition_tag" in df.columns and len(df) and cfg is not None and "condition_tags" in cfg:
        allowed_tags = list(cfg["condition_tags"])
        badt = ~df["condition_tag"].astype(str).isin(allowed_tags)
        if badt.any():
            bad_vals = sorted(df.loc[badt, "condition_tag"].astype(str).unique())[:5]
            rep.error(
                "invalid_condition_tag",
                f"{name}: condition_tag tidak dikenal {bad_vals} (diizinkan: {allowed_tags})",
            )


def check_cohort_disjoint(
    df: pd.DataFrame, rep: ValidationReport, name: str, other_df: pd.DataFrame | None = None
) -> None:
    """Memastikan kohort dev dan holdout saling lepas per participant_id."""
    frames = [d for d in (df, other_df) if d is not None and len(d) and "cohort" in d.columns and "participant_id" in d.columns]
    if not frames:
        return
    combined = pd.concat(frames, ignore_index=True)
    dev_pids = set(combined.loc[combined["cohort"] == "dev", "participant_id"].astype(str))
    hold_pids = set(combined.loc[combined["cohort"] == "holdout", "participant_id"].astype(str))
    overlap = sorted(dev_pids & hold_pids)
    if overlap:
        rep.error(
            "cohort_overlap",
            f"{name}: participant_id muncul di kohort dev sekaligus holdout: {overlap}",
            "Satu participant_id wajib hanya berada di satu kohort (dev atau holdout).",
        )


def check_participant_class_completeness(
    df: pd.DataFrame,
    cfg: dict,
    rep: ValidationReport,
    name: str,
    manifests: dict[tuple[str, str], dict] | None = None,
) -> None:
    """Memastikan tiap partisipan memiliki 4 kelas lengkap dengan rasio & jumlah frame valid >= ambang."""
    if not len(df) or "participant_id" not in df.columns or "label" not in df.columns:
        return
    min_frames = int(cfg["validation"]["min_valid_frames_per_class"])
    min_ratio = float(cfg["validation"]["min_valid_ratio_per_class"])
    for pid, g in df.groupby("participant_id"):
        missing = [c for c in CLASSES if c not in set(g["label"])]
        if missing:
            rep.error(
                "class_missing_in_dataset",
                f"{name}: partisipan {pid} tidak memiliki 4 kelas lengkap (hilang: {missing})",
            )
        for cls in CLASSES:
            sub = g[g["label"] == cls]
            if not len(sub):
                continue
            n_valid = int((pd.to_numeric(sub["is_valid_frame"], errors="coerce") == 1).sum())
            ratio_df = n_valid / len(sub)
            if n_valid < min_frames:
                rep.error(
                    "too_few_frames",
                    f"{name}: {pid} kelas '{cls}' memiliki {n_valid} frame valid < minimum {min_frames}",
                )
            if ratio_df < min_ratio:
                rep.error(
                    "low_valid_ratio",
                    f"{name}: {pid} kelas '{cls}' rasio frame valid {ratio_df:.2f} < minimum {min_ratio:.2f}",
                )
    if manifests:
        for (pid, sid), m in manifests.items():
            if m.get("status") != "finalized":
                continue
            for cls in CLASSES:
                cinfo = m.get("classes", {}).get(cls, {})
                if "valid_ratio" in cinfo and float(cinfo["valid_ratio"]) < min_ratio:
                    rep.error(
                        "low_valid_ratio",
                        f"{name}: manifest {pid}/{sid} kelas '{cls}' memiliki rasio valid "
                        f"{float(cinfo['valid_ratio']):.2f} < minimum {min_ratio:.2f}",
                    )


def check_duplicates(df: pd.DataFrame, rep: ValidationReport, name: str) -> None:
    if all(c in df.columns for c in UNIQUE_FRAME_KEY):
        dup = df.duplicated(subset=UNIQUE_FRAME_KEY, keep=False)
        if dup.any():
            rep.error("duplicate_frames",
                      f"{name}: {int(dup.sum())} baris duplikat pada kunci {UNIQUE_FRAME_KEY}",
                      "Bangun ulang dataset gabungan (rebuild) dari sesi final.")
    if "sample_id" in df.columns:
        dup = df["sample_id"].duplicated(keep=False)
        if dup.any():
            rep.error("duplicate_sample_id", f"{name}: {int(dup.sum())} baris dengan sample_id duplikat")


def check_timestamps(df: pd.DataFrame, cfg: dict, rep: ValidationReport, name: str) -> None:
    if not len(df) or "timestamp_seconds" not in df.columns:
        return
    ts = pd.to_numeric(df["timestamp_seconds"], errors="coerce")
    fi = pd.to_numeric(df["frame_index"], errors="coerce")
    max_t = float(cfg["validation"]["max_timestamp_seconds"])
    bad_t = ts.isna() | ~np.isfinite(ts) | (ts < 0) | (ts > max_t)
    if bad_t.any():
        rep.error("bad_timestamp", f"{name}: {int(bad_t.sum())} timestamp tidak wajar (NaN/negatif/> {max_t}s)")
    if (fi < 0).any() or fi.isna().any():
        rep.error("bad_frame_index", f"{name}: frame_index negatif/kosong")
    # Dalam satu segmen, timestamp harus naik seiring frame_index.
    keys = [c for c in ("participant_id", "session_id", "source_segment") if c in df.columns]
    tmp = pd.DataFrame({"t": ts, "f": fi})
    for c in keys:
        tmp[c] = df[c].values
    n_bad = 0
    for _, g in tmp.groupby(keys, sort=False) if keys else [(None, tmp)]:
        g = g.sort_values("f")
        if (g["t"].diff().dropna() < 0).any() or g["f"].duplicated().any():
            n_bad += 1
    if n_bad:
        rep.error("non_monotonic_time", f"{name}: {n_bad} segmen dengan timestamp/frame_index tidak monoton")


def check_feature_policy(df: pd.DataFrame, cfg: dict, rep: ValidationReport, name: str,
                         prefix: str) -> None:
    """Kebijakan nilai hilang pada data berlabel final.

    * is_valid_frame wajib 1 (frame ditolak hanya ada di CSV diagnostik staging).
    * Fitur non-telinga wajib finite.
    * Fitur telinga: finite jika ear_features_valid == 1, NaN jika 0.
      Jika landmarks.require_ears = true, ear_features_valid wajib 1.
    * Nilai tak hingga (inf) tidak pernah diperbolehkan.
    """
    if not len(df):
        return
    require_ears = bool(cfg["landmarks"]["require_ears"])
    if "is_valid_frame" in df.columns:
        inval = pd.to_numeric(df["is_valid_frame"], errors="coerce") != 1
        if inval.any():
            rep.error("invalid_frames_in_dataset",
                      f"{name}: {int(inval.sum())} frame tidak valid berada di data berlabel")
    ear_ok = pd.to_numeric(df.get("ear_features_valid", pd.Series(1, index=df.index)),
                           errors="coerce") == 1
    if require_ears and (~ear_ok).any():
        rep.error("ear_required", f"{name}: {int((~ear_ok).sum())} baris tanpa fitur telinga, "
                  "padahal landmarks.require_ears = true")
    for f in FEATURE_NAMES:
        col = f"{prefix}{f}"
        if col not in df.columns:
            continue
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if np.isinf(v).any():
            rep.error("infinite_feature", f"{name}: {col} berisi nilai tak hingga ({int(np.isinf(v).sum())})")
        nan = np.isnan(v)
        if f in EAR_FEATURES:
            bad = nan & ear_ok.to_numpy()
            wrong = ~nan & ~ear_ok.to_numpy()
            if bad.any():
                rep.error("missing_feature", f"{name}: {col} NaN pada {int(bad.sum())} baris dengan ear_features_valid=1")
            if wrong.any():
                rep.error("inconsistent_ear_flag", f"{name}: {col} terisi pada {int(wrong.sum())} baris dengan ear_features_valid=0")
        elif nan.any():
            rep.error("missing_feature", f"{name}: {col} NaN pada {int(nan.sum())} baris",
                      "Fitur inti wajib ada untuk frame valid.")


def check_versions(df: pd.DataFrame, cfg: dict, rep: ValidationReport, name: str) -> None:
    v = cfg["versions"]
    for col in ("schema_version", "feature_version", "calibration_version"):
        if col in df.columns and len(df):
            vals = set(df[col].astype(str).unique())
            if vals != {str(v[col])}:
                rep.error("version_mismatch", f"{name}: {col} {sorted(vals)} != konfigurasi {v[col]}",
                          "Proses ulang sesi dengan versi fitur/skema yang sama.")


def check_labeled_frame_table(df: pd.DataFrame, cfg: dict, rep: ValidationReport, name: str,
                              kind: str) -> bool:
    """Semua pemeriksaan untuk tabel fitur berlabel (kind = 'raw' | 'cal')."""
    expected = RAW_DATASET_COLUMNS if kind == "raw" else CAL_DATASET_COLUMNS
    ok = check_columns(df, expected, rep, name)
    if not ok:
        return False
    check_dtypes(df, rep, name)
    check_ids(df, cfg, rep, name)
    check_labels(df, rep, name, labeled=True, cfg=cfg)
    check_cohort_disjoint(df, rep, name)
    check_duplicates(df, rep, name)
    check_timestamps(df, cfg, rep, name)
    check_feature_policy(df, cfg, rep, name, prefix=f"{kind}_")
    check_versions(df, cfg, rep, name)
    return True


def check_raw_cal_relation(raw: pd.DataFrame, cal: pd.DataFrame, rep: ValidationReport,
                           name: str) -> None:
    """Data mentah & terkalibrasi harus berpasangan 1:1 lewat sample_id."""
    if "sample_id" not in raw.columns or "sample_id" not in cal.columns:
        return
    rs, cs = set(raw["sample_id"]), set(cal["sample_id"])
    if rs != cs:
        rep.error("raw_cal_mismatch",
                  f"{name}: sample_id raw vs calibrated berbeda (hanya raw: {len(rs - cs)}, hanya cal: {len(cs - rs)})",
                  "Finalisasi ulang sesi terkait.")
        return
    meta_cols = [c for c in METADATA_COLUMNS if c != "sample_id"]
    a = raw.set_index("sample_id")[meta_cols]
    b = cal.set_index("sample_id").loc[a.index, a.columns]
    diff = ~((a.astype(str) == b.astype(str)).all(axis=1))
    if diff.any():
        rep.error("raw_cal_metadata_mismatch", f"{name}: {int(diff.sum())} baris metadata raw/cal tidak sama")


def class_balance_tables(df: pd.DataFrame, cfg: dict, rep: ValidationReport) -> None:
    """Ringkasan frame/sesi/partisipan per kelas, per kohort, dan peringatan ketidakseimbangan."""
    if "cohort" in df.columns:
        allowed_cohorts = list(cfg.get("cohorts", {}).get("allowed", VALID_COHORTS))
        cohort_rows = []
        per_cohort_pids: dict[str, int] = {}
        for coh in allowed_cohorts:
            sub = df[df["cohort"] == coh] if len(df) else df
            n_pids = int(sub["participant_id"].nunique()) if len(sub) else 0
            n_sess = int(len(sub[["participant_id", "session_id"]].drop_duplicates())) if len(sub) else 0
            per_cohort_pids[coh] = n_pids
            cohort_rows.append({
                "cohort": coh,
                "participants": n_pids,
                "sessions": n_sess,
                "frames": int(len(sub)),
            })
        rep.summary["partisipan_dev"] = per_cohort_pids.get("dev", 0)
        rep.summary["partisipan_holdout"] = per_cohort_pids.get("holdout", 0)
        rep.summary["partisipan_per_kohort"] = per_cohort_pids
        rep.tables["Ringkasan per kohort"] = pd.DataFrame(cohort_rows).set_index("cohort")
    if not len(df):
        return
    frames = (df.groupby(["participant_id", "session_id", "label"]).size()
              .unstack("label").reindex(columns=list(CLASSES)).fillna(0).astype(int))
    frames["total"] = frames.sum(axis=1)
    rep.tables["Jumlah frame valid per partisipan/sesi dan kelas"] = frames
    per_class = pd.DataFrame({
        "frames": df.groupby("label").size().reindex(CLASSES).fillna(0).astype(int),
        "sessions": df.groupby("label")[["participant_id", "session_id"]].apply(
            lambda g: len(g.drop_duplicates())).reindex(CLASSES).fillna(0).astype(int),
        "participants": df.groupby("label")["participant_id"].nunique().reindex(CLASSES).fillna(0).astype(int),
    })
    per_class.index.name = "label"
    rep.tables["Ringkasan per kelas (frame vs sesi vs partisipan)"] = per_class
    thr = float(cfg["validation"]["imbalance_warning_ratio"])
    for (pid, sid), row in frames[list(CLASSES)].iterrows():
        mn, mx = row.min(), row.max()
        if mn == 0 or mx / mn > thr:
            rep.warning("frame_imbalance",
                        f"{pid}/{sid}: ketidakseimbangan jumlah frame antarkelas (min {mn}, maks {mx}, ambang rasio {thr})",
                        "Laporkan; JANGAN menghapus data otomatis. Pertimbangkan pembobotan kelas saat training.")
    if per_class["participants"].nunique() > 1 or per_class["sessions"].nunique() > 1:
        rep.warning("session_imbalance", "Jumlah sesi/partisipan berbeda antarkelas.")
    pc = df.groupby("participant_id")["session_id"].nunique()
    for pid, n in pc[pc > 1].items():
        rep.warning("multiple_sessions",
                    f"{pid} memiliki {n} sesi final. Pastikan ini disengaja; LOSO tetap mengelompokkan per participant_id.")


METHOD_NOTES = [
    "Satu baris = satu frame. Frame berurutan dari rekaman yang sama saling bergantung "
    "(autokorelasi temporal), sehingga jumlah frame BUKAN jumlah sampel independen. "
    "Unit independen terdekat adalah partisipan (dan sesi).",
    "Bedakan: ketidakseimbangan jumlah frame (per kelas), ketidakseimbangan jumlah sesi/partisipan, "
    "dan ketergantungan antar-frame yang berdekatan.",
    "Evaluasi utama harus Leave-One-Subject-Out berdasarkan participant_id; jangan random split per baris.",
]


# ----------------------------------------------------------------------------
# Validasi dataset final gabungan
# ----------------------------------------------------------------------------
def validate_final_dataset(cfg: dict) -> ValidationReport:
    """Memvalidasi dataset_features_raw*.csv & dataset_features_calibrated*.csv."""
    # Impor lokal untuk menghindari impor melingkar (session -> validation).
    from utils.calibration import CalibrationResult, apply_calibration
    from utils.config import resolve_path
    from utils.schema import read_csv_typed
    from utils.session import (CAL_OUT, CALIB_FILE, CALIB_REF_FILE, RAW_OUT, STATUS_FINALIZED,
                               _check_consent_and_meta, dataset_paths, list_manifests)

    rep = ValidationReport("Laporan validasi dataset final")
    dpaths = dataset_paths(cfg)
    rp, cp = dpaths["raw_all"], dpaths["cal_all"]
    has_all = rp.exists() and cp.exists()
    has_cohort = (
        dpaths["raw_dev"].exists()
        and dpaths["cal_dev"].exists()
        and dpaths["raw_holdout"].exists()
        and dpaths["cal_holdout"].exists()
    )
    if not has_all and not has_cohort:
        for p in (rp, cp):
            if not p.exists():
                rep.error("dataset_missing", f"File dataset tidak ditemukan: {p.name}",
                          "Finalisasi minimal satu sesi atau jalankan: python src/03_validate_dataset.py --rebuild")
        return rep

    cohort_dfs: dict[str, pd.DataFrame] = {}
    if has_cohort:
        for coh in VALID_COHORTS:
            r_coh_p, c_coh_p = dpaths[f"raw_{coh}"], dpaths[f"cal_{coh}"]
            r_coh, c_coh = read_csv_typed(r_coh_p), read_csv_typed(c_coh_p)
            cohort_dfs[f"raw_{coh}"] = r_coh
            cohort_dfs[f"cal_{coh}"] = c_coh
            ok_rc = check_labeled_frame_table(r_coh, cfg, rep, r_coh_p.name, "raw")
            ok_cc = check_labeled_frame_table(c_coh, cfg, rep, c_coh_p.name, "cal")
            if ok_rc and ok_cc:
                check_raw_cal_relation(r_coh, c_coh, rep, f"raw vs calibrated ({coh})")
            if len(r_coh) and (r_coh["cohort"] != coh).any():
                rep.error("cohort_mismatch", f"{r_coh_p.name}: berisi baris dengan cohort != '{coh}'")
        check_cohort_disjoint(
            cohort_dfs["raw_dev"], rep, "dev vs holdout", other_df=cohort_dfs["raw_holdout"]
        )

    if has_all:
        raw, cal = read_csv_typed(rp), read_csv_typed(cp)
        ok_r = check_labeled_frame_table(raw, cfg, rep, rp.name, "raw")
        ok_c = check_labeled_frame_table(cal, cfg, rep, cp.name, "cal")
        if ok_r and ok_c:
            check_raw_cal_relation(raw, cal, rep, "raw vs calibrated")
    else:
        raw = pd.concat([cohort_dfs["raw_dev"], cohort_dfs["raw_holdout"]], ignore_index=True)
        cal = pd.concat([cohort_dfs["cal_dev"], cohort_dfs["cal_holdout"]], ignore_index=True)
        ok_r = ok_c = not rep.errors

    n_dev = int(raw.loc[raw["cohort"] == "dev", "participant_id"].nunique()) if ok_r and len(raw) else 0
    n_hold = int(raw.loc[raw["cohort"] == "holdout", "participant_id"].nunique()) if ok_r and len(raw) else 0
    rep.summary.update({
        "baris_raw": len(raw), "baris_calibrated": len(cal),
        "partisipan": int(raw["participant_id"].nunique()) if ok_r and len(raw) else 0,
        "partisipan_dev": n_dev,
        "partisipan_holdout": n_hold,
        "partisipan_per_kohort": {"dev": n_dev, "holdout": n_hold},
        "sesi": int(len(raw[["participant_id", "session_id"]].drop_duplicates())) if ok_r and len(raw) else 0,
    })
    if not (ok_r and ok_c):
        return rep
    if not len(raw):
        rep.warning("dataset_empty", "Dataset final kosong (belum ada sesi final).")

    manifests = {(m["participant_id"], m["session_id"]): m for m in list_manifests(cfg)}
    # Periksa saling lepas kohort antar manifest
    m_dev_pids = {m["participant_id"] for m in manifests.values() if m.get("cohort", "dev") == "dev"}
    m_hold_pids = {m["participant_id"] for m in manifests.values() if m.get("cohort", "dev") == "holdout"}
    if m_dev_pids & m_hold_pids:
        rep.error("cohort_overlap", f"Manifest memiliki participant_id di dev sekaligus holdout: {sorted(m_dev_pids & m_hold_pids)}")

    finalized = {k for k, m in manifests.items() if m.get("status") == STATUS_FINALIZED}
    in_data = set(map(tuple, raw[["participant_id", "session_id"]].drop_duplicates().to_numpy())) if len(raw) else set()
    for k in sorted(in_data - finalized):
        st = manifests.get(k, {}).get("status", "tanpa manifest")
        rep.error("non_final_session_in_dataset", f"Sesi {k[0]}/{k[1]} ada di dataset tetapi berstatus '{st}'.",
                  "Bangun ulang dataset: python src/03_validate_dataset.py --rebuild")
    for k in sorted(finalized - in_data):
        rep.error("final_session_missing", f"Sesi final {k[0]}/{k[1]} tidak ada di dataset gabungan.",
                  "Bangun ulang dataset: python src/03_validate_dataset.py --rebuild")

    check_participant_class_completeness(raw, cfg, rep, rp.name, manifests=manifests)

    for pid in sorted(set(raw["participant_id"].unique()) if len(raw) else set()):
        _check_consent_and_meta(cfg, str(pid), rep)

    cal_s = float(cfg["durations"]["calibration_seconds"])
    cal_by_id = cal.set_index("sample_id")
    for (pid, sid), g in raw.groupby(["participant_id", "session_id"]):
        missing = [c for c in CLASSES if c not in set(g["label"])]
        if missing and not rep.has_code("class_missing_in_dataset"):
            rep.error("class_missing_in_dataset", f"{pid}/{sid}: kelas hilang {missing}")
        out = resolve_path(cfg, "participants_out") / pid / sid
        refp = out / CALIB_REF_FILE
        if not refp.exists():
            rep.error("calibration_reference_missing", f"{pid}/{sid}: {CALIB_REF_FILE} tidak ditemukan")
            continue
        ref = json.loads(refp.read_text(encoding="utf-8"))
        if ref.get("participant_id") != pid or ref.get("session_id") != sid:
            rep.error("calibration_reference_owner", f"{pid}/{sid}: referensi kalibrasi milik sesi lain")
            continue
        calib = CalibrationResult.from_dict(ref)
        if not calib.passed:
            rep.error("calibration_failed_in_dataset", f"{pid}/{sid}: referensi kalibrasi berstatus gagal")
            continue
        expected = apply_calibration(g, calib)
        got = cal_by_id.loc[g["sample_id"], CAL_FEATURE_COLUMNS].to_numpy(dtype=float)
        exp = expected[CAL_FEATURE_COLUMNS].to_numpy(dtype=float)
        same = np.isclose(got, exp, rtol=1e-9, atol=1e-9, equal_nan=True)
        if not same.all():
            rep.error("calibration_not_reproducible",
                      f"{pid}/{sid}: {int((~same).any(axis=1).sum())} baris fitur terkalibrasi tidak sama dengan raw + referensi")
        # Kebocoran kalibrasi
        cfp = out / CALIB_FILE
        if cfp.exists():
            cdf = read_csv_typed(cfp)
            ck = set(zip(cdf["source_segment"], cdf["frame_index"].astype(int)))
            lk = set(zip(g["source_segment"], g["frame_index"].astype(int)))
            if ck & lk:
                rep.error("calibration_leakage", f"{pid}/{sid}: {len(ck & lk)} frame kalibrasi ada di sampel berlabel")
        else:
            rep.error("calibration_frames_missing", f"{pid}/{sid}: {CALIB_FILE} tidak ditemukan")
        teg_video = g[(g["label"] == "tegak") & (g["source_mode"] == SOURCE_VIDEO)]
        if len(teg_video) and (teg_video["timestamp_seconds"].astype(float) < cal_s - 1e-9).any():
            rep.error("calibration_leakage", f"{pid}/{sid}: sampel tegak dari {cal_s}s pertama video")
        # Konsistensi dengan CSV partisipan (deteksi duplikasi/kedaluwarsa)
        prp = out / RAW_OUT
        if prp.exists():
            n_part = len(read_csv_typed(prp))
            if n_part != len(g):
                rep.error("combined_out_of_sync",
                          f"{pid}/{sid}: {len(g)} baris di dataset gabungan vs {n_part} di CSV partisipan",
                          "Bangun ulang dataset: python src/03_validate_dataset.py --rebuild")
    class_balance_tables(raw, cfg, rep)
    rep.notes.extend(METHOD_NOTES)
    return rep
