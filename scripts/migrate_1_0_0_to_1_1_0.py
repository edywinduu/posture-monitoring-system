"""Skrip Migrasi Skema 1.0.0 -> 1.1.0 (Idempoten, Atomik, Mendukung --dry-run).

Mengisi nilai default untuk sesi lama (schema_version 1.0.0):
  - cohort = 'dev'
  - condition_tag = ''
  - schema_version = '1.1.0'
  - manifest_version = '1.1.0'
  - class_order = ['tegak', 'kepala_maju', 'membungkuk', 'miring']
  - class_order_seed = None
  - participant_meta.json default (consent_given=True) untuk partisipan eksisting

Contoh pemakaian:
    python scripts/migrate_1_0_0_to_1_1_0.py --dry-run
    python scripts/migrate_1_0_0_to_1_1_0.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import ConfigError, load_config, resolve_path  # noqa: E402
from utils.schema import (  # noqa: E402
    CAL_DATASET_COLUMNS,
    CLASSES,
    DIAGNOSTIC_COLUMNS,
    RAW_DATASET_COLUMNS,
    SCHEMA_VERSION,
    read_csv_typed,
)
from utils.session import (  # noqa: E402
    MANIFEST_VERSION,
    atomic_write_csv,
    atomic_write_json,
    dataset_paths,
    ensure_default_participant_meta,
    participant_meta_path,
    rebuild_combined,
    rel,
)


def _target_columns_for_csv(csv_path: Path) -> list[str] | None:
    name = csv_path.name
    if name == "features_raw.csv" or name.startswith("dataset_features_raw"):
        return list(RAW_DATASET_COLUMNS)
    if name == "features_calibrated.csv" or name.startswith("dataset_features_calibrated"):
        return list(CAL_DATASET_COLUMNS)
    if (
        name == "calibration_frames.csv"
        or name == "calibration.csv"
        or name.startswith("class_")
        or name.startswith("frames_")
    ):
        return list(DIAGNOSTIC_COLUMNS)
    return None


def _csv_needs_migration(csv_path: Path, target_cols: list[str], expected_cohort: str) -> bool:
    if not csv_path.exists():
        return False
    try:
        raw_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    except Exception:
        return True
    if list(raw_df.columns) != target_cols:
        return True
    if len(raw_df) == 0:
        return False
    if (raw_df["schema_version"] != SCHEMA_VERSION).any():
        return True
    if (raw_df["cohort"] == "").any() or (raw_df["cohort"] != expected_cohort).any():
        return True
    if "condition_tag" not in raw_df.columns:
        return True
    return False


def _migrate_single_csv(
    csv_path: Path,
    target_cols: list[str],
    cohort: str,
    dry_run: bool,
) -> bool:
    if not _csv_needs_migration(csv_path, target_cols, cohort):
        return False
    if not dry_run:
        df = read_csv_typed(csv_path)
        df["schema_version"] = SCHEMA_VERSION
        df["cohort"] = cohort
        if "condition_tag" not in df.columns:
            df["condition_tag"] = ""
        else:
            df["condition_tag"] = df["condition_tag"].fillna("").astype(str)
        for col in target_cols:
            if col not in df.columns:
                df[col] = pd.NA
        df = df[target_cols]
        atomic_write_csv(csv_path, df)
    return True


def _manifest_needs_migration(data: dict[str, Any]) -> bool:
    if data.get("manifest_version") != MANIFEST_VERSION:
        return True
    if "cohort" not in data or not data.get("cohort"):
        return True
    if "class_order" not in data:
        return True
    if "class_order_seed" not in data:
        return True
    versions = data.get("versions", {})
    if versions.get("schema_version") != SCHEMA_VERSION:
        return True
    return False


def migrate_1_0_0_to_1_1_0(cfg: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    """Jalankan migrasi skema 1.0.0 -> 1.1.0 secara idempoten.

    Mengembalikan ringkasan perubahan yang dilakukan (atau akan dilakukan bila dry_run=True).
    """
    manifests_dir = resolve_path(cfg, "manifests")
    processed_dir = resolve_path(cfg, "participants_out")
    staging_dir = resolve_path(cfg, "staging")

    manifests_migrated: list[str] = []
    participant_meta_created: list[str] = []
    csvs_migrated: list[str] = []
    staging_cleaned: list[str] = []

    session_cohorts: dict[tuple[str, str], str] = {}
    finalized_sessions: set[tuple[str, str]] = set()
    participants: set[str] = set()

    # 1. Periksa & migrasi manifest sesi
    if manifests_dir.exists():
        for mp in sorted(manifests_dir.glob("*.json")):
            data = json.loads(mp.read_text(encoding="utf-8"))
            pid = str(data.get("participant_id", ""))
            sid = str(data.get("session_id", ""))
            cohort = str(data.get("cohort") or "dev")
            if pid and sid:
                session_cohorts[(pid, sid)] = cohort
                participants.add(pid)
                if data.get("status") == "finalized":
                    finalized_sessions.add((pid, sid))

            if _manifest_needs_migration(data):
                manifests_migrated.append(rel(mp))
                if not dry_run:
                    data["manifest_version"] = MANIFEST_VERSION
                    data["cohort"] = cohort
                    data.setdefault("class_order", list(CLASSES))
                    data.setdefault("class_order_seed", None)
                    versions = dict(data.get("versions", {}))
                    versions["schema_version"] = SCHEMA_VERSION
                    data["versions"] = versions
                    atomic_write_json(mp, data)

    # 2. Temukan partisipan dari direktori processed_csv/participants
    if processed_dir.exists():
        for pdir in sorted(processed_dir.iterdir()):
            if pdir.is_dir():
                participants.add(pdir.name)

    # 3. Pastikan participant_meta.json tersedia untuk setiap partisipan lama
    for pid in sorted(participants):
        meta_path = participant_meta_path(cfg, pid)
        if not meta_path.exists():
            participant_meta_created.append(rel(meta_path))
            if not dry_run:
                ensure_default_participant_meta(cfg, pid, consent_given=True)

    # 4. Migrasi CSV di data/processed_csv/participants/<PID>/<SID>/
    if processed_dir.exists():
        for pdir in sorted(processed_dir.iterdir()):
            if not pdir.is_dir():
                continue
            pid = pdir.name
            for sdir in sorted(pdir.iterdir()):
                if not sdir.is_dir():
                    continue
                sid = sdir.name
                cohort = session_cohorts.get((pid, sid), "dev")
                for csv_path in sorted(sdir.glob("*.csv")):
                    target_cols = _target_columns_for_csv(csv_path)
                    if target_cols is None:
                        continue
                    if _migrate_single_csv(csv_path, target_cols, cohort, dry_run=dry_run):
                        csvs_migrated.append(rel(csv_path))

    # 5. Tangani data/staging/<PID>/<SID>/
    delete_staging = bool(cfg.get("privacy", {}).get("delete_staging_after_finalize", True))
    if staging_dir.exists():
        for pdir in sorted(staging_dir.iterdir()):
            if not pdir.is_dir():
                continue
            pid = pdir.name
            for sdir in sorted(pdir.iterdir()):
                if not sdir.is_dir():
                    continue
                sid = sdir.name
                out_raw = processed_dir / pid / sid / "features_raw.csv"
                out_cal = processed_dir / pid / sid / "features_calibrated.csv"
                is_finalized = (pid, sid) in finalized_sessions and out_raw.exists() and out_cal.exists()
                if is_finalized and delete_staging:
                    staging_cleaned.append(rel(sdir))
                    if not dry_run:
                        shutil.rmtree(sdir, ignore_errors=True)
                        if pdir.exists() and not any(pdir.iterdir()):
                            pdir.rmdir()
                else:
                    cohort = session_cohorts.get((pid, sid), "dev")
                    for csv_path in sorted(sdir.glob("*.csv")):
                        target_cols = _target_columns_for_csv(csv_path)
                        if target_cols is None:
                            continue
                        if _migrate_single_csv(csv_path, target_cols, cohort, dry_run=dry_run):
                            csvs_migrated.append(rel(csv_path))

    # 6. Periksa apakah dataset gabungan (termasuk split dev/holdout) perlu dibangun ulang
    ds_paths = dataset_paths(cfg)
    rebuild_needed = bool(manifests_migrated or csvs_migrated)
    if not rebuild_needed:
        for key, path in ds_paths.items():
            target_cols = list(RAW_DATASET_COLUMNS) if "raw" in key else list(CAL_DATASET_COLUMNS)
            if not path.exists():
                rebuild_needed = True
                break
            try:
                raw_df = pd.read_csv(path, dtype=str, keep_default_na=False)
                if list(raw_df.columns) != target_cols:
                    rebuild_needed = True
                    break
                if len(raw_df) > 0 and (raw_df["schema_version"] != SCHEMA_VERSION).any():
                    rebuild_needed = True
                    break
            except Exception:
                rebuild_needed = True
                break

    rebuild_info: dict[str, Any] | None = None
    if rebuild_needed and not dry_run:
        rebuild_info = rebuild_combined(cfg)

    return {
        "dry_run": dry_run,
        "schema_version": SCHEMA_VERSION,
        "manifests_migrated": manifests_migrated,
        "participant_meta_created": participant_meta_created,
        "csvs_migrated": csvs_migrated,
        "staging_cleaned": staging_cleaned,
        "rebuild_needed": rebuild_needed,
        "rebuild_info": rebuild_info,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Migrasi sesi dan dataset dari schema_version 1.0.0 ke 1.1.0 secara idempoten."
    )
    p.add_argument("--config", "-c", default=None, help="Path ke config/settings.yaml.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Tampilkan daftar file yang akan dimigrasi tanpa menulis ke disk.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"[ERROR KONFIGURASI] {exc}", file=sys.stderr)
        return 2

    res = migrate_1_0_0_to_1_1_0(cfg, dry_run=args.dry_run)
    mode_str = "DRY-RUN (tidak ada perubahan ditulis)" if args.dry_run else "APPLY"
    print(f"=== MIGRASI SKEMA -> {res['schema_version']} [{mode_str}] ===")
    print(f"  Manifest dimigrasi         : {len(res['manifests_migrated'])} -> {res['manifests_migrated']}")
    print(f"  participant_meta dibuat    : {len(res['participant_meta_created'])} -> {res['participant_meta_created']}")
    print(f"  CSV sesi dimigrasi         : {len(res['csvs_migrated'])} -> {res['csvs_migrated']}")
    print(f"  Staging final dibersihkan  : {len(res['staging_cleaned'])} -> {res['staging_cleaned']}")
    print(f"  Rebuild dataset gabungan   : {res['rebuild_needed']}")
    if res["rebuild_info"] is not None:
        info = res["rebuild_info"]
        print(
            f"  Hasil rebuild              : {len(info['sessions'])} sesi "
            f"(raw_dev={info['rows_raw_dev']}, raw_holdout={info['rows_raw_holdout']}, "
            f"cal_dev={info['rows_calibrated_dev']}, cal_holdout={info['rows_calibrated_holdout']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
