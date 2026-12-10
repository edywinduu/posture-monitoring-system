"""CLI Pelatihan & Evaluasi Model Klasifikasi Postur Kerja Laptop (Fase 2 — LOSO).

Membandingkan empat model klasifikasi (Rule-Based Baseline, Random Forest, SVM, MLP)
pada dua skenario fitur: fitur mentah (``raw_*``) dan fitur terkalibrasi (``cal_*``)
menggunakan protokol **Leave-One-Subject-Out (LOSO)** berbasis ``participant_id``.

Contoh pemakaian:
    python src/05_train_models.py --check-only
    python src/05_train_models.py
    python src/05_train_models.py --feature-set calibrated --models random_forest svm
    python src/05_train_models.py --no-plots
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.classification import (  # noqa: E402
    CLASS_DISPLAY_NAMES,
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
    ClassificationError,
    compare_feature_sets,
    evaluate_on_holdout,
    feature_columns_for,
    run_loso_evaluation,
    save_trained_models,
    verify_training_dataframe,
    write_evaluation_reports,
)
from utils.config import ConfigError, load_config, resolve_path, resolve_project_path  # noqa: E402
from utils.schema import CLASSES, read_csv_typed  # noqa: E402
from utils.session import rel  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pelatihan & evaluasi Leave-One-Subject-Out (LOSO) untuk fitur raw vs calibrated."
    )
    p.add_argument("--config", "-c", default=None, help="Path ke config/settings.yaml.")
    p.add_argument(
        "--feature-set",
        choices=["both", "raw", "calibrated"],
        default="both",
        help="Skenario fitur yang dievaluasi (default: both).",
    )
    p.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_NAMES),
        default=list(MODEL_NAMES),
        help="Daftar model yang dijalankan (default: semua 4 model).",
    )
    p.add_argument(
        "--no-save-models",
        action="store_true",
        help="Jangan simpan file model .joblib ke models/classifiers/.",
    )
    p.add_argument(
        "--no-plots",
        action="store_true",
        help="Jangan buat grafik visualisasi PNG.",
    )
    p.add_argument(
        "--evaluate-holdout",
        action="store_true",
        help="Evaluasi satu kali pada dataset holdout (jika tersedia & non-kosong).",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Verifikasi kesiapan pustaka ML dan dataset dev tanpa menjalankan pelatihan.",
    )
    return p


def _selected_feature_sets(arg_val: str) -> list[str]:
    if arg_val == "both":
        return ["raw", "calibrated"]
    return [arg_val]


def _load_dev_datasets(cfg: dict[str, Any], feature_sets: list[str]) -> dict[str, Any]:
    cohort = str(cfg["classification"].get("default_cohort", "dev"))
    path_keys = {"raw": "dataset_raw_dev", "calibrated": "dataset_calibrated_dev"}
    datasets = {}
    for fset in feature_sets:
        p = resolve_path(cfg, path_keys[fset])
        if not p.exists():
            raise ClassificationError(
                f"Dataset '{fset}' tidak ditemukan di {rel(p)}. "
                "Jalankan: python src/03_validate_dataset.py --rebuild"
            )
        df = read_csv_typed(p)
        datasets[fset] = verify_training_dataframe(df, fset, cohort=cohort, min_participants=3)
    return datasets


def _run_check_only(cfg: dict[str, Any], feature_sets: list[str], models: list[str]) -> int:
    import sklearn

    print("=== PEMERIKSAAN KESIAPAN PELATIHAN MODEL (CHECK-ONLY) ===")
    print(f"  scikit-learn : {sklearn.__version__}")
    print(f"  Scaler       : {cfg['classification'].get('scaler', 'standard')}")
    print(f"  Class weight : {cfg['classification'].get('class_weight', 'balanced')}")
    print(f"  Model target : {', '.join(models)}")
    print(f"  Skenario     : {', '.join(feature_sets)}")

    try:
        datasets = _load_dev_datasets(cfg, feature_sets)
    except ClassificationError as exc:
        print(f"[GAGAL] {exc}", file=sys.stderr)
        return 1

    for fset, df in datasets.items():
        n_part = int(df["participant_id"].nunique())
        n_rows = int(len(df))
        counts = {CLASS_DISPLAY_NAMES.get(cls, cls): int((df["label"] == cls).sum()) for cls in CLASSES}
        print(f"\n  [OK] Dataset '{fset}': {n_part} partisipan, {n_rows} frame valid")
        print(f"       Kolom fitur : {feature_columns_for(fset)}")
        print(f"       Distribusi  : {counts}")

    if len(datasets) == 2:
        raw_df = datasets["raw"]
        cal_df = datasets["calibrated"]
        if len(raw_df) != len(cal_df) or not (raw_df["sample_id"].values == cal_df["sample_id"].values).all():
            print("[GAGAL] Baris/sample_id antara raw_dev dan calibrated_dev tidak sinkron.", file=sys.stderr)
            return 1
        print("\n  [OK] Relasi 1-ke-1 sample_id antara raw dan calibrated terverifikasi.")

    print("\nSTATUS: SIAP DIJALANKAN (jalankan tanpa --check-only untuk memulai pelatihan LOSO).")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"[ERROR KONFIGURASI] {exc}", file=sys.stderr)
        return 2

    feature_sets = _selected_feature_sets(args.feature_set)
    models = list(dict.fromkeys(args.models))

    if args.check_only:
        return _run_check_only(cfg, feature_sets, models)

    try:
        datasets = _load_dev_datasets(cfg, feature_sets)
    except ClassificationError as exc:
        print(f"[ERROR DATASET] {exc}", file=sys.stderr)
        return 1

    print("=== MULAI PELATIHAN & EVALUASI LEAVE-ONE-SUBJECT-OUT (LOSO) ===")
    eval_results: dict[str, dict[str, dict[str, Any]]] = {}

    for fset in feature_sets:
        df = datasets[fset]
        n_part = int(df["participant_id"].nunique())
        print(f"\n--- Skenario Fitur: {fset.upper()} ({n_part} partisipan, {len(df)} frame) ---")
        eval_results[fset] = {}
        for mname in models:
            disp = MODEL_DISPLAY_NAMES.get(mname, mname)
            print(f"  Menjalankan {n_part}-fold LOSO untuk {disp}...", flush=True)
            res = run_loso_evaluation(df, mname, cfg, fset)
            eval_results[fset][mname] = res
            ss = res["subject_summary"]
            ps = res["pooled_summary"]
            print(
                f"    -> Subject Acc: {ss['mean_accuracy']*100:.2f}% ± {ss['std_accuracy']*100:.2f}% | "
                f"Subject Macro-F1: {ss['mean_macro_f1']*100:.2f}% ± {ss['std_macro_f1']*100:.2f}% | "
                f"Pooled OOF F1: {ps['macro_f1']*100:.2f}% ({res['total_fit_seconds']:.2f}s)"
            )

    comparisons: list[dict[str, Any]] = []
    if "raw" in eval_results and "calibrated" in eval_results:
        comparisons = compare_feature_sets(eval_results["raw"], eval_results["calibrated"])
        print("\n=== PERBANDINGAN RAW vs CALIBRATED (DELTA = CALIBRATED - RAW) ===")
        for c in comparisons:
            print(
                f"  {c['display_name']:20s} | "
                f"Δ Subject Macro-F1: {c['delta_mean_macro_f1']*100:+6.2f}% | "
                f"Δ Subject Acc: {c['delta_mean_accuracy']*100:+6.2f}% | "
                f"Subjek Membaik: {c['n_improved_macro_f1']}/{c['n_participants']}"
            )

    model_artifacts = None
    if not args.no_save_models:
        print("\nMenyimpan model terlatih pada seluruh kohort dev...")
        model_artifacts = save_trained_models(datasets, eval_results, cfg)
        for fset, info in model_artifacts.get("best_models", {}).items():
            print(
                f"  Model terbaik ({fset}): {info['display_name']} "
                f"(Macro-F1={info['mean_macro_f1']*100:.2f}%) -> {info['path']}"
            )

    holdout_results: list[dict[str, Any]] | None = None
    if args.evaluate_holdout:
        holdout_results = []
        hold_keys = {"raw": "dataset_raw_holdout", "calibrated": "dataset_calibrated_holdout"}
        models_dir = resolve_project_path(cfg["classification"]["models_out_dir"])
        for fset in feature_sets:
            hp = resolve_path(cfg, hold_keys[fset])
            if not hp.exists():
                print(f"[INFO HOLD-OUT] File {rel(hp)} belum ada; dilewati.")
                continue
            hdf = read_csv_typed(hp)
            if len(hdf) == 0:
                print(f"[INFO HOLD-OUT] Kohort holdout untuk '{fset}' kosong (0 baris); dilewati.")
                continue
            hdf = verify_training_dataframe(hdf, fset, cohort="holdout", min_participants=1)
            for mname in eval_results.get(fset, {}):
                bpath = models_dir / f"{fset}_{mname}.joblib"
                if bpath.exists():
                    hr = evaluate_on_holdout(hdf, bpath, fset, mname)
                    holdout_results.append(hr)
                    print(
                        f"  [HOLDOUT {fset}] {hr['display_name']}: "
                        f"Acc={hr['overall']['accuracy']*100:.2f}%, F1={hr['overall']['macro_f1']*100:.2f}%"
                    )

    written = write_evaluation_reports(
        eval_results,
        comparisons,
        model_artifacts,
        holdout_results,
        cfg,
        generate_plots=not args.no_plots,
    )
    print("\n=== ARTEFAK LAPORAN BERHASIL DIBUAT ===")
    print(f"  Laporan utama  : {written.get('report_md')}")
    print(f"  Ringkasan CSV  : {written.get('comparison_csv')}")
    print(f"  Per-partisipan : {written.get('per_participant_csv')}")
    print(f"  Ringkasan JSON : {written.get('summary_json')}")
    if not args.no_plots:
        print(f"  Grafik komparasi: {written.get('comparison_chart')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
