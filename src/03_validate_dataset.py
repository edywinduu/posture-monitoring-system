"""CLI Validasi Dataset, Pemeriksaan Sesi Staging, dan Finalisasi Ulang.

Contoh pemakaian:
    python src/03_validate_dataset.py
    python src/03_validate_dataset.py --rebuild
    python src/03_validate_dataset.py --check-session P001 S001
    python src/03_validate_dataset.py --finalize-session P001 S001
    python src/03_validate_dataset.py --list-sessions
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import ConfigError, load_config, resolve_path  # noqa: E402
from utils.session import (  # noqa: E402
    SessionError,
    SessionStore,
    check_staged_session,
    delete_participant,
    finalize_session,
    list_manifests,
    purge_unfinished_sessions,
    rebuild_combined,
    rel,
)
from utils.validation import validate_final_dataset  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Validasi dataset penelitian postur laptop, pemeriksaan sesi staging, dan rebuild dataset gabungan."
    )
    p.add_argument("--config", "-c", default=None, help="Path ke config/settings.yaml.")
    p.add_argument(
        "--list-sessions",
        action="store_true",
        help="Tampilkan daftar seluruh manifest sesi beserta statusnya.",
    )
    p.add_argument(
        "--check-session",
        nargs=2,
        metavar=("PID", "SID"),
        help="Periksa kelengkapan dan kualitas satu sesi di data/staging/ tanpa memfinalisasi.",
    )
    p.add_argument(
        "--finalize-session",
        nargs=2,
        metavar=("PID", "SID"),
        help="Validasi sesi staging dan finalisasi ke data/processed_csv/ bila lulus.",
    )
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="Bangun ulang dataset gabungan secara aman dari seluruh sesi berstatus finalized sebelum validasi.",
    )
    p.add_argument(
        "--delete-session",
        nargs=2,
        metavar=("PID", "SID"),
        help="Hapus bersih satu sesi partisipan (staging, output, manifest) dan perbarui dataset gabungan.",
    )
    p.add_argument(
        "--delete-participant",
        metavar="PID",
        help="Hapus bersih seluruh data sesi milik satu partisipan (staging, output, manifest) dan perbarui dataset gabungan.",
    )
    p.add_argument(
        "--purge-unfinished",
        action="store_true",
        help="Hapus bersih semua sesi yang tidak selesai / dibatalkan (selain finalized).",
    )
    return p


def _print_sessions(cfg: dict) -> int:
    manifests = list_manifests(cfg)
    if not manifests:
        print("Belum ada manifest sesi di data/manifests/sessions/.")
        return 0
    print(f"{'PARTICIPANT':<12} {'SESSION':<9} {'COHORT':<9} {'MODE':<8} {'STATUS':<18} {'CALIB':<10} {'UPDATED_AT'}")
    print("-" * 88)
    for m in manifests:
        cal_st = m.get("calibration", {}).get("status", "-")
        print(
            f"{m.get('participant_id', '-'):<12} "
            f"{m.get('session_id', '-'):<9} "
            f"{m.get('cohort', 'dev'):<9} "
            f"{m.get('source_mode', '-'):<8} "
            f"{m.get('status', '-'):<18} "
            f"{cal_st:<10} "
            f"{m.get('updated_at', '-')}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"[ERROR KONFIGURASI] {exc}", file=sys.stderr)
        return 2

    if args.list_sessions:
        return _print_sessions(cfg)

    try:
        if args.check_session:
            pid, sid = args.check_session
            store = SessionStore(cfg, pid, sid)
            rep = check_staged_session(cfg, store)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            _, md = rep.save(resolve_path(cfg, "validation_reports"), f"check_{pid}_{sid}_{stamp}")
            print(rep.to_markdown())
            print(f"Laporan disimpan di: {rel(md)}")
            return 0 if rep.passed else 1

        if args.finalize_session:
            pid, sid = args.finalize_session
            ok, rep, md = finalize_session(cfg, pid, sid, rebuild=True)
            print(rep.to_markdown())
            print(f"Laporan disimpan di: {rel(md)}")
            return 0 if ok else 1

        if args.delete_session:
            pid, sid = args.delete_session
            store = SessionStore(cfg, pid, sid)
            store.purge(rebuild=True)
            print(f"Sesi {pid}/{sid} berhasil dihapus bersih (staging, output, manifest) dan dataset gabungan diperbarui.")
            return 0

        if args.delete_participant:
            info = delete_participant(cfg, args.delete_participant)
            print(
                f"Partisipan {info['participant_id']} berhasil dihapus bersih "
                f"(manifest dihapus: {info['removed_manifests']}). "
                f"Sisa sesi aktif: {len(info['remaining_sessions'])}."
            )
            return 0

        if args.purge_unfinished:
            purged = purge_unfinished_sessions(cfg)
            print(f"Sesi belum selesai yang dihapus bersih ({len(purged)}): {purged}")
            return 0

        if args.rebuild:
            info = rebuild_combined(cfg)
            print(
                f"Rebuild selesai: {len(info['sessions'])} sesi final "
                f"({info['rows_raw']} baris raw [dev={info.get('rows_raw_dev', 0)}, holdout={info.get('rows_raw_holdout', 0)}], "
                f"{info['rows_calibrated']} baris calibrated [dev={info.get('rows_calibrated_dev', 0)}, holdout={info.get('rows_calibrated_holdout', 0)}])."
            )

        rep = validate_final_dataset(cfg)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _, md = rep.save(resolve_path(cfg, "validation_reports"), f"dataset_validation_{stamp}")
        print(rep.to_markdown())
        print(f"Laporan validasi disimpan di: {rel(md)}")
        return 0 if rep.passed else 1
    except SessionError as exc:
        print(f"[ERROR SESI] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
