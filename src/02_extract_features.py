"""CLI Mode B — Ekstraksi fitur dari empat video per partisipan.

Contoh pemakaian:
    python src/02_extract_features.py --participant P001 --session S001
    python src/02_extract_features.py --all --session S001
    python src/02_extract_features.py --participant P001 --session S001 --overwrite
    python src/02_extract_features.py --participant P001 --preflight-only
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import ConfigError, load_config  # noqa: E402
from utils.pipeline import (  # noqa: E402
    list_participant_folders,
    preflight_videos,
    process_participant_videos,
)
from utils.schema import VALID_COHORTS  # noqa: E402
from utils.session import SessionError, validate_ids  # noqa: E402


def _parse_meta_arg(meta_arg: str | None) -> dict | None:
    if not meta_arg:
        return None
    p = Path(meta_arg)
    if p.exists() and p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(meta_arg)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Mode B: Impor empat video per partisipan (tegak, kepala_maju, membungkuk, miring) "
        "dan jalankan ekstraksi fitur + kalibrasi + validasi + finalisasi CSV."
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--participant",
        "-p",
        nargs="+",
        metavar="PID",
        help="Satu atau lebih participant_id (mis. P001 P002).",
    )
    g.add_argument(
        "--all",
        action="store_true",
        help="Proses semua folder partisipan yang tersedia di data/raw_videos/.",
    )
    p.add_argument("--session", "-s", default=None, help="ID sesi (default dari settings.yaml: S001).")
    p.add_argument(
        "--cohort",
        choices=list(VALID_COHORTS),
        default="dev",
        help="Kohort partisipan: 'dev' atau 'holdout' (default: dev).",
    )
    p.add_argument(
        "--condition-tag",
        default="",
        help="Tag kondisi rekaman dari settings.yaml (mis. jarak_dekat, cahaya_normal; default: '').",
    )
    p.add_argument(
        "--meta",
        default=None,
        help="Path ke file JSON atau string JSON berisi participant_meta.json "
        "(jenis_kursi, tinggi_layar_relatif, posisi_duduk, consent_given, model_laptop).",
    )
    p.add_argument("--config", "-c", default=None, help="Path ke config/settings.yaml.")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Timpa sesi dengan participant_id & session_id yang sama secara terkontrol.",
    )
    p.add_argument(
        "--stage-only",
        action="store_true",
        help="Simpan ke data/staging/ tanpa memfinalisasi ke data/processed_csv/.",
    )
    p.add_argument(
        "--preflight-only",
        action="store_true",
        help="Hanya periksa keberadaan, keterbacaan, dan durasi empat video tanpa ekstraksi MediaPipe.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        pmeta = _parse_meta_arg(args.meta)
    except (ConfigError, json.JSONDecodeError, OSError) as exc:
        print(f"[ERROR KONFIGURASI/META] {exc}", file=sys.stderr)
        return 2

    sid = args.session or cfg.get("ids", {}).get("default_session", "S001")
    participants = list_participant_folders(cfg) if args.all else list(args.participant)
    if not participants:
        print("[ERROR] Tidak ada folder partisipan yang ditemukan di data/raw_videos/.", file=sys.stderr)
        return 1

    any_failed = False
    for pid in participants:
        try:
            validate_ids(cfg, pid, sid)
        except SessionError as exc:
            print(f"[{pid}] ID tidak valid: {exc}", file=sys.stderr)
            any_failed = True
            continue

        if args.preflight_only:
            videos, infos, errors = preflight_videos(cfg, pid)
            if errors:
                print(f"[{pid}] PREFLIGHT GAGAL:")
                for err in errors:
                    print(f"  - {err}")
                any_failed = True
            else:
                print(f"[{pid}] PREFLIGHT LULUS:")
                for cls, info in infos.items():
                    print(
                        f"  - {cls}: {Path(info.path).name} | "
                        f"durasi={info.duration_seconds:.2f}s | fps={info.fps:.2f} | "
                        f"res={info.width}x{info.height}"
                    )
            continue

        res = process_participant_videos(
            cfg,
            participant_id=pid,
            session_id=sid,
            overwrite=args.overwrite,
            finalize=not args.stage_only,
            cohort=args.cohort,
            condition_tag=args.condition_tag,
            participant_meta=pmeta,
        )
        status_label = "BERHASIL" if res.ok else "GAGAL"
        print(f"[{pid}/{sid}] Status akhir: {status_label} ({res.status})")
        for msg in res.messages:
            print(f"  - {msg}")
        if res.report_path:
            print(f"  - Laporan validasi: {res.report_path}")
        if not res.ok:
            any_failed = True

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
