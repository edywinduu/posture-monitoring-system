"""Modul Klasifikasi & Evaluasi Leave-One-Subject-Out (LOSO) — Fase 2.

Mengimplementasikan:
1. Validasi integritas dataset latih (anti-kebocoran kalibrasi & isolasi kohort).
2. Baseline aturan ambang (``RuleBasedPostureClassifier``) dengan nilai absolut
   untuk fitur lateral bertanda (``shoulder_angle_deg``, ``nose_shoulder_hoffset_norm``).
3. Pipeline Machine Learning (Random Forest, SVM, MLP) dengan ``StandardScaler`` /
   ``RobustScaler`` yang di-*fit* ketat di dalam lipatan latih tiap fold LOSO.
4. Evaluasi ``LeaveOneGroupOut`` berbasis ``participant_id`` (metrik per partisipan,
   ringkasan rata-rata ± SD antar-subjek, dan metrik gabungan *out-of-fold*).
5. Komparasi berpasangan skenario fitur mentah (``raw_*``) vs terkalibrasi (``cal_*``).
6. Penyimpanan bundel model terlatih (``.joblib``) dan laporan evaluasi (MD, CSV, JSON, PNG).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

from utils.config import resolve_project_path
from utils.schema import (
    CAL_FEATURE_COLUMNS,
    CLASSES,
    FEATURE_NAMES,
    PHASE_SAMPLE,
    RAW_FEATURE_COLUMNS,
)
from utils.session import _atomic_write_bytes, atomic_write_csv, atomic_write_json, now_iso, rel

MODEL_NAMES: tuple[str, ...] = ("rule_based", "random_forest", "svm", "mlp")
CLASS_DISPLAY_NAMES: dict[str, str] = {
    "tegak": "upright",
    "kepala_maju": "forward_head",
    "membungkuk": "slouching",
    "miring": "leaning",
}
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "rule_based": "Rule-Based Baseline",
    "random_forest": "Random Forest",
    "svm": "SVM (RBF)",
    "mlp": "MLP Neural Net",
}


class ClassificationError(ValueError):
    """Kesalahan pada validasi dataset atau konfigurasi klasifikasi."""


def feature_columns_for(feature_set: str) -> list[str]:
    """Mengembalikan daftar 5 kolom fitur sesuai skenario ('raw' atau 'calibrated')."""
    if feature_set == "raw":
        return list(RAW_FEATURE_COLUMNS)
    if feature_set == "calibrated":
        return list(CAL_FEATURE_COLUMNS)
    raise ClassificationError(f"feature_set tidak dikenal: {feature_set!r} (gunakan 'raw' atau 'calibrated').")


def verify_training_dataframe(
    df: pd.DataFrame,
    feature_set: str,
    cohort: str = "dev",
    min_participants: int = 3,
) -> pd.DataFrame:
    """Memvalidasi dataset sebelum evaluasi/pelatihan LOSO agar bebas kebocoran data."""
    if df is None or len(df) == 0:
        raise ClassificationError(f"Dataset ({feature_set}, cohort={cohort}) kosong.")

    feature_cols = feature_columns_for(feature_set)
    required = ["participant_id", "session_id", "cohort", "label", "phase", "is_valid_frame"] + feature_cols
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ClassificationError(f"Kolom wajib tidak ditemukan pada dataset ({feature_set}): {missing_cols}")

    if (df["phase"] != PHASE_SAMPLE).any():
        n_leak = int((df["phase"] != PHASE_SAMPLE).sum())
        raise ClassificationError(
            f"Kebocoran kalibrasi terdeteksi: {n_leak} baris memiliki phase != '{PHASE_SAMPLE}'."
        )

    if (df["cohort"] != cohort).any():
        bad = sorted(df.loc[df["cohort"] != cohort, "cohort"].astype(str).unique().tolist())
        raise ClassificationError(
            f"Isolasi kohort dilanggar: ditemukan kohort {bad} di dalam dataset '{cohort}'."
        )

    if (df["is_valid_frame"].astype(int) != 1).any():
        n_bad = int((df["is_valid_frame"].astype(int) != 1).sum())
        raise ClassificationError(f"Dataset memuat {n_bad} frame tidak valid (is_valid_frame != 1).")

    unknown_labels = set(df["label"].astype(str).unique()) - set(CLASSES)
    if unknown_labels:
        raise ClassificationError(f"Ditemukan label di luar daftar penelitian: {sorted(unknown_labels)}")

    feat_vals = df[feature_cols].to_numpy(dtype=float)
    if not np.isfinite(feat_vals).all():
        n_nan = int(np.isnan(feat_vals).sum())
        n_inf = int(np.isinf(feat_vals).sum())
        raise ClassificationError(
            f"Kolom fitur ({feature_set}) mengandung nilai tidak berhingga: NaN={n_nan}, Inf={n_inf}."
        )

    n_participants = int(df["participant_id"].nunique())
    if n_participants < min_participants:
        raise ClassificationError(
            f"Jumlah partisipan unik ({n_participants}) kurang dari minimum {min_participants} untuk evaluasi LOSO."
        )

    return df.reset_index(drop=True)


class RuleBasedPostureClassifier(BaseEstimator, ClassifierMixin):
    """Baseline klasifikasi postur berbasis aturan ambang geometris hierarkis.

    Sesuai kontrak penelitian (``NOTES.md`` & ``DESIGN_SYSTEM.md`` §9.3), fitur
    lateral bertanda (``shoulder_angle_deg`` dan ``nose_shoulder_hoffset_norm``)
    dievaluasi menggunakan nilai absolut ``|x|`` agar kemiringan kiri dan kanan
    terdeteksi simetris.
    """

    def __init__(
        self,
        miring_min_abs_angle_deg: float = 3.5,
        miring_min_abs_hoffset_norm: float = 0.09,
        membungkuk_max_vdist_norm: float = 0.71,
        membungkuk_max_ear_vdist_norm: float = -0.105,
        kepala_maju_max_vdist_norm: float = 0.90,
        kepala_maju_min_ear_width_ratio: float = 1.04,
    ) -> None:
        self.miring_min_abs_angle_deg = miring_min_abs_angle_deg
        self.miring_min_abs_hoffset_norm = miring_min_abs_hoffset_norm
        self.membungkuk_max_vdist_norm = membungkuk_max_vdist_norm
        self.membungkuk_max_ear_vdist_norm = membungkuk_max_ear_vdist_norm
        self.kepala_maju_max_vdist_norm = kepala_maju_max_vdist_norm
        self.kepala_maju_min_ear_width_ratio = kepala_maju_min_ear_width_ratio

    def fit(self, X: Any, y: Any = None) -> "RuleBasedPostureClassifier":
        """Menetapkan daftar kelas standar (tidak melakukan fitting statistik lintas subjek)."""
        self.classes_ = np.array(CLASSES, dtype=object)
        return self

    def _extract_vectors(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            prefix = ""
            if all(f"cal_{f}" in cols for f in FEATURE_NAMES):
                prefix = "cal_"
            elif all(f"raw_{f}" in cols for f in FEATURE_NAMES):
                prefix = "raw_"
            arr = X[[f"{prefix}{f}" for f in FEATURE_NAMES]].to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 5:
            raise ValueError(f"Input harus berbentuk (n_samples, 5), diterima {arr.shape}.")
        return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]

    def predict(self, X: Any) -> np.ndarray:
        """Memprediksi kelas postur per baris dengan hierarki: miring -> membungkuk -> kepala_maju -> tegak."""
        vdist, hoffset, ear_width, angle, ear_vdist = self._extract_vectors(X)

        cond_miring = (
            (np.abs(angle) >= float(self.miring_min_abs_angle_deg))
            | (np.abs(hoffset) >= float(self.miring_min_abs_hoffset_norm))
        )
        cond_membungkuk = (
            (vdist <= float(self.membungkuk_max_vdist_norm))
            | (ear_vdist <= float(self.membungkuk_max_ear_vdist_norm))
        )
        cond_kepala_maju = (
            (vdist <= float(self.kepala_maju_max_vdist_norm))
            | (ear_width >= float(self.kepala_maju_min_ear_width_ratio))
        )

        return np.select(
            [cond_miring, cond_membungkuk, cond_kepala_maju],
            ["miring", "membungkuk", "kepala_maju"],
            default="tegak",
        )


def _make_scaler(scaler_name: str | None):
    if scaler_name == "standard":
        return StandardScaler()
    if scaler_name == "robust":
        return RobustScaler()
    if scaler_name in ("none", None, ""):
        return "passthrough"
    raise ClassificationError(f"Scaler tidak dikenal: {scaler_name!r} (pilih: standard, robust, none).")


def build_model_pipeline(model_name: str, cfg: dict[str, Any], feature_set: str) -> Pipeline:
    """Membangun ``sklearn.pipeline.Pipeline`` sesuai nama model dan konfigurasi terpusat."""
    cls_cfg = cfg["classification"]
    seed = int(cls_cfg.get("random_seed", 42))
    raw_cw = cls_cfg.get("class_weight", "balanced")
    class_weight = None if raw_cw in (None, "null", "none", "") else str(raw_cw)

    if model_name == "rule_based":
        rb_params = dict(cls_cfg["rule_based"][feature_set])
        return Pipeline([("clf", RuleBasedPostureClassifier(**rb_params))])

    scaler = _make_scaler(cls_cfg.get("scaler", "standard"))
    models_cfg = cls_cfg["models"]

    if model_name == "random_forest":
        rf = dict(models_cfg["random_forest"])
        clf = RandomForestClassifier(
            n_estimators=int(rf.get("n_estimators", 200)),
            max_depth=rf.get("max_depth", 15),
            min_samples_leaf=int(rf.get("min_samples_leaf", 5)),
            class_weight=class_weight,
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "svm":
        scfg = dict(models_cfg["svm"])
        clf = SVC(
            kernel=str(scfg.get("kernel", "rbf")),
            C=float(scfg.get("C", 1.0)),
            gamma=scfg.get("gamma", "scale"),
            class_weight=class_weight,
            random_state=seed,
        )
    elif model_name == "mlp":
        mcfg = dict(models_cfg["mlp"])
        clf = MLPClassifier(
            hidden_layer_sizes=tuple(int(x) for x in mcfg.get("hidden_layer_sizes", [64, 32])),
            activation=str(mcfg.get("activation", "relu")),
            alpha=float(mcfg.get("alpha", 0.001)),
            learning_rate_init=float(mcfg.get("learning_rate_init", 0.001)),
            max_iter=int(mcfg.get("max_iter", 300)),
            early_stopping=bool(mcfg.get("early_stopping", True)),
            random_state=seed,
        )
    else:
        raise ClassificationError(f"Nama model tidak dikenal: {model_name!r}. Pilihan: {MODEL_NAMES}")

    return Pipeline([("scaler", scaler), ("clf", clf)])


def _compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    labels = list(CLASSES)
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_prec = float(np.mean(prec))
    macro_rec = float(np.mean(rec))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

    per_class = {
        cls: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i, cls in enumerate(labels)
    }

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    return {
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": np.round(cm_norm, 6).tolist(),
    }


def _summarize_subject_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    accs = np.array([r["accuracy"] for r in rows], dtype=float)
    f1s = np.array([r["macro_f1"] for r in rows], dtype=float)
    precs = np.array([r["macro_precision"] for r in rows], dtype=float)
    recs = np.array([r["macro_recall"] for r in rows], dtype=float)
    ddof = 1 if len(rows) > 1 else 0
    return {
        "n_participants": len(rows),
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs, ddof=ddof)),
        "median_accuracy": float(np.median(accs)),
        "mean_macro_f1": float(np.mean(f1s)),
        "std_macro_f1": float(np.std(f1s, ddof=ddof)),
        "median_macro_f1": float(np.median(f1s)),
        "iqr_macro_f1": float(np.percentile(f1s, 75) - np.percentile(f1s, 25)),
        "min_macro_f1": float(np.min(f1s)),
        "max_macro_f1": float(np.max(f1s)),
        "mean_macro_precision": float(np.mean(precs)),
        "mean_macro_recall": float(np.mean(recs)),
    }


def run_loso_evaluation(
    df: pd.DataFrame,
    model_name: str,
    cfg: dict[str, Any],
    feature_set: str,
) -> dict[str, Any]:
    """Menjalankan Leave-One-Subject-Out (LOSO) Cross-Validation untuk satu model & skenario fitur."""
    feature_cols = feature_columns_for(feature_set)
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["label"].astype(str).to_numpy()
    groups = df["participant_id"].astype(str).to_numpy()

    logo = LeaveOneGroupOut()
    oof_preds = np.empty(len(df), dtype=object)
    per_participant: list[dict[str, Any]] = []
    total_fit_s = 0.0
    total_pred_s = 0.0

    for train_idx, test_idx in logo.split(X, y, groups):
        pid = str(groups[test_idx[0]])
        pipe = build_model_pipeline(model_name, cfg, feature_set)

        t0 = time.perf_counter()
        pipe.fit(X[train_idx], y[train_idx])
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = pipe.predict(X[test_idx])
        pred_s = time.perf_counter() - t1

        total_fit_s += fit_s
        total_pred_s += pred_s
        oof_preds[test_idx] = preds

        m = _compute_classification_metrics(y[test_idx], preds)
        row: dict[str, Any] = {
            "feature_set": feature_set,
            "model": model_name,
            "participant_id": pid,
            "n_frames": int(len(test_idx)),
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "fit_seconds": round(fit_s, 4),
            "predict_seconds": round(pred_s, 4),
        }
        for cls in CLASSES:
            row[f"f1_{cls}"] = m["per_class"][cls]["f1"]
        per_participant.append(row)

    per_participant.sort(key=lambda r: r["participant_id"])
    subject_summary = _summarize_subject_metrics(per_participant)
    pooled_metrics = _compute_classification_metrics(y, oof_preds)

    return {
        "model": model_name,
        "display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
        "feature_set": feature_set,
        "feature_columns": feature_cols,
        "n_frames_total": int(len(df)),
        "subject_summary": subject_summary,
        "pooled_summary": pooled_metrics,
        "per_participant": per_participant,
        "total_fit_seconds": round(total_fit_s, 3),
        "total_predict_seconds": round(total_pred_s, 3),
    }


def _paired_stat_tests(raw_vals: np.ndarray, cal_vals: np.ndarray) -> dict[str, float | None]:
    diffs = cal_vals - raw_vals
    out: dict[str, float | None] = {"wilcoxon_p": None, "ttest_p": None}
    if len(diffs) < 3 or np.allclose(diffs, 0.0):
        return out
    try:
        from scipy.stats import ttest_rel, wilcoxon

        _, p_t = ttest_rel(cal_vals, raw_vals)
        out["ttest_p"] = float(p_t) if np.isfinite(p_t) else None
        try:
            _, p_w = wilcoxon(cal_vals, raw_vals)
            out["wilcoxon_p"] = float(p_w) if np.isfinite(p_w) else None
        except ValueError:
            out["wilcoxon_p"] = None
    except ImportError:
        pass
    return out


def compare_feature_sets(
    raw_results: dict[str, dict[str, Any]],
    cal_results: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Menghitung selisih performa (Calibrated - Raw) serta uji signifikansi berpasangan antar-subjek."""
    comparisons: list[dict[str, Any]] = []
    for model_name in MODEL_NAMES:
        if model_name not in raw_results or model_name not in cal_results:
            continue
        r_res = raw_results[model_name]
        c_res = cal_results[model_name]

        r_sub = r_res["subject_summary"]
        c_sub = c_res["subject_summary"]
        r_pool = r_res["pooled_summary"]
        c_pool = c_res["pooled_summary"]

        r_by_pid = {row["participant_id"]: row for row in r_res["per_participant"]}
        c_by_pid = {row["participant_id"]: row for row in c_res["per_participant"]}
        common_pids = sorted(set(r_by_pid) & set(c_by_pid))

        r_accs = np.array([r_by_pid[p]["accuracy"] for p in common_pids], dtype=float)
        c_accs = np.array([c_by_pid[p]["accuracy"] for p in common_pids], dtype=float)
        r_f1s = np.array([r_by_pid[p]["macro_f1"] for p in common_pids], dtype=float)
        c_f1s = np.array([c_by_pid[p]["macro_f1"] for p in common_pids], dtype=float)

        acc_stats = _paired_stat_tests(r_accs, c_accs)
        f1_stats = _paired_stat_tests(r_f1s, c_f1s)

        comparisons.append({
            "model": model_name,
            "display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
            "n_participants": len(common_pids),
            "raw_mean_accuracy": r_sub["mean_accuracy"],
            "raw_std_accuracy": r_sub["std_accuracy"],
            "cal_mean_accuracy": c_sub["mean_accuracy"],
            "cal_std_accuracy": c_sub["std_accuracy"],
            "delta_mean_accuracy": c_sub["mean_accuracy"] - r_sub["mean_accuracy"],
            "raw_mean_macro_f1": r_sub["mean_macro_f1"],
            "raw_std_macro_f1": r_sub["std_macro_f1"],
            "cal_mean_macro_f1": c_sub["mean_macro_f1"],
            "cal_std_macro_f1": c_sub["std_macro_f1"],
            "delta_mean_macro_f1": c_sub["mean_macro_f1"] - r_sub["mean_macro_f1"],
            "raw_pooled_accuracy": r_pool["accuracy"],
            "cal_pooled_accuracy": c_pool["accuracy"],
            "delta_pooled_accuracy": c_pool["accuracy"] - r_pool["accuracy"],
            "raw_pooled_macro_f1": r_pool["macro_f1"],
            "cal_pooled_macro_f1": c_pool["macro_f1"],
            "delta_pooled_macro_f1": c_pool["macro_f1"] - r_pool["macro_f1"],
            "n_improved_accuracy": int(np.sum(c_accs > r_accs + 1e-9)),
            "n_improved_macro_f1": int(np.sum(c_f1s > r_f1s + 1e-9)),
            "wilcoxon_p_macro_f1": f1_stats["wilcoxon_p"],
            "ttest_p_macro_f1": f1_stats["ttest_p"],
            "wilcoxon_p_accuracy": acc_stats["wilcoxon_p"],
            "ttest_p_accuracy": acc_stats["ttest_p"],
        })
    return comparisons


def train_full_and_save(
    df: pd.DataFrame,
    model_name: str,
    cfg: dict[str, Any],
    feature_set: str,
    out_dir: Path,
) -> Path:
    """Melatih model pada seluruh data kohort ``dev`` dan menyimpan bundel ``.joblib``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = feature_columns_for(feature_set)
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["label"].astype(str).to_numpy()

    pipe = build_model_pipeline(model_name, cfg, feature_set)
    pipe.fit(X, y)

    versions = cfg.get("versions", {})
    bundle = {
        "pipeline": pipe,
        "model_name": model_name,
        "display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
        "feature_set": feature_set,
        "feature_columns": feature_cols,
        "classes": list(CLASSES),
        "trained_cohort": str(df["cohort"].iloc[0]),
        "n_participants": int(df["participant_id"].nunique()),
        "n_frames": int(len(df)),
        "trained_at": now_iso(),
        "versions": {
            "schema_version": versions.get("schema_version"),
            "feature_version": versions.get("feature_version"),
            "calibration_version": versions.get("calibration_version"),
        },
        "config_sha256": cfg.get("_config_sha256"),
    }
    target = out_dir / f"{feature_set}_{model_name}.joblib"
    tmp = out_dir / f".{target.name}.tmp"
    joblib.dump(bundle, tmp, compress=3)
    tmp.replace(target)
    return target


def save_trained_models(
    datasets: dict[str, pd.DataFrame],
    eval_results: dict[str, dict[str, dict[str, Any]]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Melatih dan menyimpan seluruh model yang dievaluasi beserta salinan model terbaik."""
    out_dir = resolve_project_path(cfg["classification"]["models_out_dir"])
    saved: dict[str, str] = {}
    best_info: dict[str, Any] = {}

    for fset, df in datasets.items():
        res_map = eval_results.get(fset, {})
        for mname in res_map:
            path = train_full_and_save(df, mname, cfg, fset, out_dir)
            saved[f"{fset}_{mname}"] = rel(path)

        if res_map:
            best_m = max(
                res_map.values(),
                key=lambda r: (r["subject_summary"]["mean_macro_f1"], r["subject_summary"]["mean_accuracy"]),
            )
            src_path = out_dir / f"{fset}_{best_m['model']}.joblib"
            best_path = out_dir / f"best_model_{fset}.joblib"
            _atomic_write_bytes(best_path, src_path.read_bytes())
            best_info[fset] = {
                "model": best_m["model"],
                "display_name": best_m["display_name"],
                "mean_macro_f1": best_m["subject_summary"]["mean_macro_f1"],
                "mean_accuracy": best_m["subject_summary"]["mean_accuracy"],
                "path": rel(best_path),
            }
    return {"saved_paths": saved, "best_models": best_info}


def evaluate_on_holdout(
    holdout_df: pd.DataFrame,
    bundle_path: Path,
    feature_set: str,
    model_name: str,
) -> dict[str, Any]:
    """Mengevaluasi model terlatih satu kali pada dataset kohort ``holdout``."""
    bundle = joblib.load(bundle_path)
    pipe = bundle["pipeline"]
    feature_cols = feature_columns_for(feature_set)
    X = holdout_df[feature_cols].to_numpy(dtype=float)
    y = holdout_df["label"].astype(str).to_numpy()
    preds = pipe.predict(X)
    overall = _compute_classification_metrics(y, preds)

    per_part = []
    for pid, grp in holdout_df.groupby("participant_id"):
        idx = grp.index.to_numpy()
        pm = _compute_classification_metrics(y[idx], preds[idx])
        per_part.append({
            "participant_id": str(pid),
            "n_frames": int(len(idx)),
            "accuracy": pm["accuracy"],
            "macro_f1": pm["macro_f1"],
            "macro_precision": pm["macro_precision"],
            "macro_recall": pm["macro_recall"],
        })

    return {
        "model": model_name,
        "display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
        "feature_set": feature_set,
        "n_participants": int(holdout_df["participant_id"].nunique()),
        "n_frames": int(len(holdout_df)),
        "overall": overall,
        "per_participant": per_part,
    }


def _plot_comparison_chart(
    eval_results: dict[str, dict[str, dict[str, Any]]],
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in MODEL_NAMES if any(m in eval_results.get(fs, {}) for fs in ("raw", "calibrated"))]
    if not models:
        return

    x = np.arange(len(models))
    width = 0.35
    has_raw = "raw" in eval_results and bool(eval_results["raw"])
    has_cal = "calibrated" in eval_results and bool(eval_results["calibrated"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    metrics = [
        ("mean_macro_f1", "std_macro_f1", "Subject-Level Macro-F1 (Mean ± SD)"),
        ("mean_accuracy", "std_accuracy", "Subject-Level Accuracy (Mean ± SD)"),
    ]

    for ax, (mean_k, std_k, title) in zip(axes, metrics):
        if has_raw and has_cal:
            raw_m = [eval_results["raw"][m]["subject_summary"][mean_k] * 100 for m in models]
            raw_s = [eval_results["raw"][m]["subject_summary"][std_k] * 100 for m in models]
            cal_m = [eval_results["calibrated"][m]["subject_summary"][mean_k] * 100 for m in models]
            cal_s = [eval_results["calibrated"][m]["subject_summary"][std_k] * 100 for m in models]

            b1 = ax.bar(x - width / 2, raw_m, width, yerr=raw_s, capsize=4, label="Raw Features", color="#64748b")
            b2 = ax.bar(x + width / 2, cal_m, width, yerr=cal_s, capsize=4, label="Calibrated Features", color="#2563eb")
            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                                ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")
        else:
            fset = "calibrated" if has_cal else "raw"
            vals = [eval_results[fset][m]["subject_summary"][mean_k] * 100 for m in models]
            stds = [eval_results[fset][m]["subject_summary"][std_k] * 100 for m in models]
            bars = ax.bar(x, vals, width * 1.3, yerr=stds, capsize=4, label=f"{fset.capitalize()} Features", color="#2563eb")
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_DISPLAY_NAMES.get(m, m) for m in models], rotation=15, ha="right")
        ax.set_ylim(0, 112)
        ax.set_ylabel("Persentase (%)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")

    fig.suptitle("Evaluasi LOSO Cross-Validation: Raw vs Calibrated Features", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(res: dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(res["pooled_summary"]["confusion_matrix"], dtype=int)
    cm_norm = np.array(res["pooled_summary"]["confusion_matrix_normalized"], dtype=float)
    labels = [CLASS_DISPLAY_NAMES.get(c, c) for c in CLASSES]

    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=150)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Actual Label (Ground Truth)",
        xlabel="Predicted Label",
        title=f"Confusion Matrix (OOF) — {res['display_name']} [{res['feature_set']}]",
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{val * 100:.2f}%"


def _fmt_p(val: float | None) -> str:
    if val is None:
        return "-"
    if val < 0.001:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _build_markdown_report(
    eval_results: dict[str, dict[str, dict[str, Any]]],
    comparisons: list[dict[str, Any]],
    model_artifacts: dict[str, Any] | None,
    holdout_results: list[dict[str, Any]] | None,
    cfg: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# Laporan Evaluasi Klasifikasi Postur Kerja Laptop (LOSO Cross-Validation)",
        "",
        f"- **Dibuat pada**: {now_iso()}",
        f"- **Skema Dataset**: `schema_version={cfg['versions']['schema_version']}`, "
        f"`feature_version={cfg['versions']['feature_version']}`, "
        f"`calibration_version={cfg['versions']['calibration_version']}`",
        f"- **Scaler & Class Weight**: `scaler={cfg['classification']['scaler']}`, "
        f"`class_weight={cfg['classification']['class_weight']}`, "
        f"`seed={cfg['classification']['random_seed']}`",
        "",
        "> [!NOTE]",
        "> **Metodologi Evaluasi Anti-Leakage:** Seluruh model dievaluasi dengan **Leave-One-Subject-Out (LOSO)** "
        "berdasarkan `participant_id`. *Scaler* hanya di-*fit* pada data latih di tiap fold. "
        "**Rata-rata Per Partisipan (Subject-Level Mean ± SD)** adalah metrik utama penelitian karena frame berurutan "
        "dalam satu sesi memiliki autokorelasi temporal.",
        "",
    ]

    if comparisons:
        lines += [
            "## 1. Perbandingan Utama: Fitur Mentah (`raw_*`) vs Terkalibrasi (`cal_*`)",
            "",
            "| Model | Raw Macro-F1 (Mean±SD) | Calibrated Macro-F1 (Mean±SD) | Δ Macro-F1 | "
            "Raw Acc (Mean±SD) | Calibrated Acc (Mean±SD) | Δ Acc | Subjek Membaik (F1) | Wilcoxon p (F1) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in comparisons:
            df1 = c["delta_mean_macro_f1"] * 100
            dacc = c["delta_mean_accuracy"] * 100
            lines.append(
                f"| **{c['display_name']}** | "
                f"{_fmt_pct(c['raw_mean_macro_f1'])} ± {c['raw_std_macro_f1']*100:.2f}% | "
                f"{_fmt_pct(c['cal_mean_macro_f1'])} ± {c['cal_std_macro_f1']*100:.2f}% | "
                f"**{df1:+.2f}%** | "
                f"{_fmt_pct(c['raw_mean_accuracy'])} ± {c['raw_std_accuracy']*100:.2f}% | "
                f"{_fmt_pct(c['cal_mean_accuracy'])} ± {c['cal_std_accuracy']*100:.2f}% | "
                f"**{dacc:+.2f}%** | "
                f"{c['n_improved_macro_f1']}/{c['n_participants']} | "
                f"{_fmt_p(c['wilcoxon_p_macro_f1'])} |"
            )
        lines.append("")

    for fset in ("calibrated", "raw"):
        res_map = eval_results.get(fset, {})
        if not res_map:
            continue
        lines += [
            f"## 2. Ringkasan Detail Skenario Fitur `{fset}`",
            "",
            "| Model | Subject Acc (Mean±SD) | Subject Macro-F1 (Mean±SD) | Median F1 (IQR) | "
            "Pooled OOF Acc | Pooled OOF Macro-F1 | Waktu Latih Total |",
            "|---|---|---|---|---|---|---|",
        ]
        for mname in MODEL_NAMES:
            if mname not in res_map:
                continue
            r = res_map[mname]
            ss = r["subject_summary"]
            ps = r["pooled_summary"]
            lines.append(
                f"| **{r['display_name']}** | "
                f"{_fmt_pct(ss['mean_accuracy'])} ± {ss['std_accuracy']*100:.2f}% | "
                f"{_fmt_pct(ss['mean_macro_f1'])} ± {ss['std_macro_f1']*100:.2f}% | "
                f"{_fmt_pct(ss['median_macro_f1'])} ({ss['iqr_macro_f1']*100:.2f}%) | "
                f"{_fmt_pct(ps['accuracy'])} | "
                f"{_fmt_pct(ps['macro_f1'])} | "
                f"{r['total_fit_seconds']:.2f}s |"
            )
        lines.append("")

        lines.append(f"### Metrik Per Kelas (Pooled OOF) — `{fset}`")
        lines.append("")
        for mname in MODEL_NAMES:
            if mname not in res_map:
                continue
            r = res_map[mname]
            pc = r["pooled_summary"]["per_class"]
            lines.append(f"#### {r['display_name']}")
            lines.append("")
            lines.append("| Kelas | Precision | Recall | F1-Score | Support (Frame) |")
            lines.append("|---|---|---|---|---|")
            for cls in CLASSES:
                m = pc[cls]
                lines.append(
                    f"| `{cls}` | {_fmt_pct(m['precision'])} | {_fmt_pct(m['recall'])} | "
                    f"**{_fmt_pct(m['f1'])}** | {m['support']} |"
                )
            lines.append("")

    if model_artifacts and model_artifacts.get("best_models"):
        lines += ["## 3. Model Terbaik yang Disimpan (`models/classifiers/`)", ""]
        for fset, info in model_artifacts["best_models"].items():
            lines.append(
                f"- **Skenario `{fset}`**: `{info['display_name']}` "
                f"(Subject Macro-F1 = {_fmt_pct(info['mean_macro_f1'])}, "
                f"Accuracy = {_fmt_pct(info['mean_accuracy'])}) -> `{info['path']}`"
            )
        lines.append("")

    if holdout_results:
        lines += [
            "## 4. Evaluasi Akhir Holdout Cohort (Locked Evaluation)",
            "",
            "| Skenario | Model | Partisipan | Frame | Accuracy | Macro-F1 |",
            "|---|---|---|---|---|---|",
        ]
        for hr in holdout_results:
            ov = hr["overall"]
            lines.append(
                f"| `{hr['feature_set']}` | {hr['display_name']} | {hr['n_participants']} | "
                f"{hr['n_frames']} | {_fmt_pct(ov['accuracy'])} | {_fmt_pct(ov['macro_f1'])} |"
            )
        lines.append("")

    return "\n".join(lines)


def write_evaluation_reports(
    eval_results: dict[str, dict[str, dict[str, Any]]],
    comparisons: list[dict[str, Any]],
    model_artifacts: dict[str, Any] | None,
    holdout_results: list[dict[str, Any]] | None,
    cfg: dict[str, Any],
    generate_plots: bool = True,
) -> dict[str, str]:
    """Menulis seluruh artefak hasil eksperimen (MD, CSV, JSON, PNG) ke ``reports_out_dir``."""
    out_dir = resolve_project_path(cfg["classification"]["reports_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = now_iso().replace(":", "").replace("-", "").split("+")[0].replace("T", "_")

    written: dict[str, str] = {}

    # 1. CSV perbandingan ringkasan model
    summary_rows: list[dict[str, Any]] = []
    for fset, res_map in eval_results.items():
        for mname in MODEL_NAMES:
            if mname not in res_map:
                continue
            r = res_map[mname]
            ss = r["subject_summary"]
            ps = r["pooled_summary"]
            row = {
                "feature_set": fset,
                "model": mname,
                "display_name": r["display_name"],
                "n_participants": ss["n_participants"],
                "n_frames_total": r["n_frames_total"],
                "subject_mean_accuracy": round(ss["mean_accuracy"], 6),
                "subject_std_accuracy": round(ss["std_accuracy"], 6),
                "subject_mean_macro_f1": round(ss["mean_macro_f1"], 6),
                "subject_std_macro_f1": round(ss["std_macro_f1"], 6),
                "subject_median_macro_f1": round(ss["median_macro_f1"], 6),
                "subject_iqr_macro_f1": round(ss["iqr_macro_f1"], 6),
                "pooled_accuracy": round(ps["accuracy"], 6),
                "pooled_macro_f1": round(ps["macro_f1"], 6),
                "pooled_macro_precision": round(ps["macro_precision"], 6),
                "pooled_macro_recall": round(ps["macro_recall"], 6),
                "total_fit_seconds": r["total_fit_seconds"],
                "total_predict_seconds": r["total_predict_seconds"],
            }
            for cls in CLASSES:
                row[f"oof_f1_{cls}"] = round(ps["per_class"][cls]["f1"], 6)
            summary_rows.append(row)

    comp_csv = out_dir / "loso_model_comparison.csv"
    atomic_write_csv(comp_csv, pd.DataFrame(summary_rows))
    written["comparison_csv"] = rel(comp_csv)

    # 2. CSV metrik per partisipan
    part_rows: list[dict[str, Any]] = []
    for fset, res_map in eval_results.items():
        for mname in MODEL_NAMES:
            if mname in res_map:
                part_rows.extend(res_map[mname]["per_participant"])
    part_csv = out_dir / "loso_per_participant_metrics.csv"
    atomic_write_csv(part_csv, pd.DataFrame(part_rows))
    written["per_participant_csv"] = rel(part_csv)

    # 3. JSON ringkasan lengkap (gunakan nama kelas bahasa Inggris untuk laporan)
    f1_rename = {f"f1_{k}": f"f1_{v}" for k, v in CLASS_DISPLAY_NAMES.items()}
    eval_results_en: dict[str, dict[str, dict[str, Any]]] = {}
    for fset, res_map in eval_results.items():
        eval_results_en[fset] = {}
        for mname, res in res_map.items():
            res_copy = dict(res)
            ps = dict(res["pooled_summary"])
            ps["per_class"] = {
                CLASS_DISPLAY_NAMES.get(k, k): v for k, v in ps["per_class"].items()
            }
            res_copy["pooled_summary"] = ps
            res_copy["per_participant"] = [
                {f1_rename.get(k, k): v for k, v in row.items()}
                for row in res["per_participant"]
            ]
            eval_results_en[fset][mname] = res_copy

    summary_payload = {
        "generated_at": now_iso(),
        "versions": cfg.get("versions", {}),
        "classification_config": cfg.get("classification", {}),
        "comparisons": comparisons,
        "evaluations": eval_results_en,
        "model_artifacts": model_artifacts,
        "holdout_results": holdout_results,
    }
    json_path = out_dir / "loso_evaluation_summary.json"
    atomic_write_json(json_path, summary_payload)
    written["summary_json"] = rel(json_path)

    # 4. Laporan Markdown (terbaru + arsip ber-timestamp)
    md_text = _build_markdown_report(eval_results, comparisons, model_artifacts, holdout_results, cfg)
    md_latest = out_dir / "loso_evaluation_report.md"
    md_ts = out_dir / f"loso_evaluation_report_{ts}.md"
    _atomic_write_bytes(md_latest, md_text.encode("utf-8"))
    _atomic_write_bytes(md_ts, md_text.encode("utf-8"))
    written["report_md"] = rel(md_latest)
    written["report_md_timestamped"] = rel(md_ts)

    # 5. Grafik visualisasi (PNG)
    if generate_plots:
        chart_path = out_dir / "loso_comparison_chart.png"
        _plot_comparison_chart(eval_results, chart_path)
        written["comparison_chart"] = rel(chart_path)
        for fset, res_map in eval_results.items():
            for mname, res in res_map.items():
                cm_path = out_dir / f"confusion_matrix_{fset}_{mname}.png"
                _plot_confusion_matrix(res, cm_path)
                written[f"cm_{fset}_{mname}"] = rel(cm_path)

    return written
