r"""Server ringan untuk web demo klasifikasi postur (web/demo/).

Yang disajikan:
1. Halaman demo (index.html, style.css, app.js, posture.js) dari folder ini.
2. Model MediaPipe lokal /models/mediapipe/pose_landmarker_full.task (kalau ada).
3. API kecil:
   GET  /api/demo/models   -> model .joblib yang sudah dilatih, model terbaik, dan ambang dari settings.yaml
   POST /api/demo/predict  -> {"model": "auto"|"random_forest"|"svm"|"mlp"|"rule_based",
                               "features": {"cal_<fitur>": angka, ...}}  -> label + probabilitas
   GET  /api/demo/stats    -> ringkasan evaluasi LOSO dari results/classification_reports/

Tidak mengubah file apa pun di luar folder web/demo/. Hanya MEMBACA:
  config/settings.yaml, models/classifiers/*.joblib (hasil src/05_train_models.py),
  results/classification_reports/loso_evaluation_summary.json.

Cara menjalankan (dari root proyek):
    .\.venv\Scripts\python.exe web/demo/demo_server.py --port 8001
(atau `python web/demo/demo_server.py --port 8001`; skrip otomatis beralih ke `.venv` bila ada)
lalu buka http://127.0.0.1:8001
Butuh scikit-learn + joblib (requirements.txt) supaya model .joblib bisa dipakai.
Tanpa itu, halaman tetap jalan memakai baseline aturan dari settings.yaml.
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import re
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEMO_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT_ROOT = DEMO_DIR.parents[1]  # web/demo -> web -> root proyek
if str(DEFAULT_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_PROJECT_ROOT))

CLASSES = ["tegak", "kepala_maju", "membungkuk", "miring"]
ML_MODELS = ["random_forest", "svm", "mlp"]
ALL_MODELS = ["rule_based", *ML_MODELS]
DISPLAY = {
    "rule_based": "Baseline aturan",
    "random_forest": "Random Forest",
    "svm": "SVM (RBF)",
    "mlp": "MLP",
}
FEATURE_SET = "calibrated"  # demo selalu memakai fitur terkalibrasi (fokus penelitian)
DEMO_CALIBRATION_SECONDS = 10.0
DEMO_MIN_VALID_FRAMES = 80

PROJECT_ROOT = DEFAULT_PROJECT_ROOT
_bundle_cache: dict[str, Any] = {}
_cache_lock = threading.Lock()


# ----------------------------------------------------------------------------
# Membaca konfigurasi & artefak
# ----------------------------------------------------------------------------
def load_settings() -> dict[str, Any]:
    path = PROJECT_ROOT / "config" / "settings.yaml"
    if not path.is_file():
        return {}
    try:
        import yaml  # type: ignore
    except ImportError:
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception:  # noqa: BLE001
        return {}


def models_dir(cfg: dict[str, Any]) -> Path:
    rel = (cfg.get("classification") or {}).get("models_out_dir", "models/classifiers")
    return PROJECT_ROOT / rel


def reports_dir(cfg: dict[str, Any]) -> Path:
    rel = (cfg.get("classification") or {}).get("reports_out_dir", "results/classification_reports")
    return PROJECT_ROOT / rel


def sklearn_available() -> bool:
    try:
        import joblib  # noqa: F401
        import sklearn  # noqa: F401
        return True
    except ImportError:
        return False


def load_summary(cfg: dict[str, Any]) -> dict[str, Any] | None:
    path = reports_dir(cfg) / "loso_evaluation_summary.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def best_model_info(cfg: dict[str, Any], summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """Model terbaik (fitur terkalibrasi) menurut laporan, sama aturannya dengan utils/classification.py."""
    if summary:
        arts = summary.get("model_artifacts") or {}
        best = (arts.get("best_models") or {}).get(FEATURE_SET)
        if best and best.get("model"):
            return best
        evals = (summary.get("evaluations") or {}).get(FEATURE_SET) or {}
        if evals:
            name, res = max(
                evals.items(),
                key=lambda kv: (kv[1]["subject_summary"]["mean_macro_f1"], kv[1]["subject_summary"]["mean_accuracy"]),
            )
            return {
                "model": name,
                "display_name": res.get("display_name", DISPLAY.get(name, name)),
                "mean_macro_f1": res["subject_summary"]["mean_macro_f1"],
                "mean_accuracy": res["subject_summary"]["mean_accuracy"],
            }
    if (models_dir(cfg) / f"best_model_{FEATURE_SET}.joblib").is_file():
        return {"model": "best", "display_name": "Model terbaik", "mean_macro_f1": None, "mean_accuracy": None}
    return None


def client_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Ambang yang dipakai halaman (menimpa default di posture.js)."""
    out: dict[str, Any] = {}
    lm = cfg.get("landmarks") or {}
    if lm:
        out["landmarks"] = {k: lm[k] for k in ("visibility_threshold", "require_ears", "min_shoulder_width_px", "in_frame_margin") if k in lm}
    cal = cfg.get("calibration") or {}
    cal_out: dict[str, Any] = {
        "min_valid_frames": DEMO_MIN_VALID_FRAMES,
        "min_valid_ratio": cal.get("min_valid_ratio"),
        "ratio_min_reference": cal.get("ratio_min_reference"),
        "max_mad": cal.get("max_mad"),
    }
    out["calibration"] = {k: v for k, v in cal_out.items() if v is not None}
    rb = ((cfg.get("classification") or {}).get("rule_based") or {}).get(FEATURE_SET)
    if rb:
        out["rule_based_calibrated"] = rb
    fps = (cfg.get("processing") or {}).get("target_fps")
    if fps:
        out["target_fps"] = fps
    out["calibration_seconds"] = DEMO_CALIBRATION_SECONDS
    return out


def model_path(cfg: dict[str, Any], name: str, feature_set: str = FEATURE_SET) -> Path:
    if name == "best":
        return models_dir(cfg) / f"best_model_{feature_set}.joblib"
    return models_dir(cfg) / f"{feature_set}_{name}.joblib"


def load_bundle(path: Path) -> dict[str, Any]:
    key = f"{path}:{path.stat().st_mtime_ns}"
    with _cache_lock:
        if key not in _bundle_cache:
            import joblib  # type: ignore
            _bundle_cache[key] = joblib.load(path)
        return _bundle_cache[key]


def warmup_models(cfg: dict[str, Any]) -> list[str]:
    """Memuat lebih awal seluruh bundel .joblib yang tersedia agar prediksi pertama instan."""
    if not sklearn_available():
        return []
    warmed: list[str] = []
    for name in ("best", *ALL_MODELS):
        p = model_path(cfg, name, FEATURE_SET)
        if p.is_file():
            try:
                load_bundle(p)
                warmed.append(name)
            except Exception as exc:  # noqa: BLE001
                print(f"[PERINGATAN] Gagal memuat {p.name}: {exc}", file=sys.stderr)
    return warmed


def _models_metadata(cfg: dict[str, Any], summary: dict[str, Any] | None) -> dict[str, Any]:
    evals = ((summary or {}).get("evaluations") or {}).get(FEATURE_SET) or {}
    meta: dict[str, Any] = {}
    for name in ALL_MODELS:
        p = model_path(cfg, name, FEATURE_SET)
        entry: dict[str, Any] = {
            "display_name": DISPLAY.get(name, name),
            "path": f"models/classifiers/{p.name}" if p.is_file() else None,
        }
        res = evals.get(name) or {}
        ss = res.get("subject_summary") or {}
        if res:
            entry["display_name"] = res.get("display_name", entry["display_name"])
            entry["mean_macro_f1"] = ss.get("mean_macro_f1")
            entry["mean_accuracy"] = ss.get("mean_accuracy")
        meta[name] = entry
    return meta


def _extract_feature_row(feats: dict[str, Any], cols: list[str]) -> list[float]:
    row: list[float] = []
    for c in cols:
        if c in feats:
            row.append(float(feats[c]))
        else:
            base = c.removeprefix("cal_").removeprefix("raw_")
            if base in feats:
                row.append(float(feats[base]))
            else:
                raise KeyError(c)
    return row


def _softmax_from_decision(scores: Any, pipe_classes: Any, fallback_label: str) -> dict[str, float]:
    import numpy as np  # type: ignore

    arr = np.asarray(scores, dtype=float)
    if arr.ndim == 2:
        arr = arr[0]
    if arr.ndim != 1 or len(arr) != len(pipe_classes):
        return {c: (1.0 if c == fallback_label else 0.0) for c in CLASSES}
    shifted = arr - np.max(arr)
    exp_s = np.exp(shifted)
    denom = float(np.sum(exp_s))
    if not math.isfinite(denom) or denom <= 0.0:
        return {c: (1.0 if c == fallback_label else 0.0) for c in CLASSES}
    probs = exp_s / denom
    proba = {c: 0.0 for c in CLASSES}
    for cls, val in zip(pipe_classes, probs):
        proba[str(cls)] = float(val)
    return proba


# ----------------------------------------------------------------------------
# Handler API
# ----------------------------------------------------------------------------
def handle_models() -> dict[str, Any]:
    cfg = load_settings()
    has_sk = sklearn_available()
    trained = {m: model_path(cfg, m, FEATURE_SET).is_file() for m in ALL_MODELS}
    available = {m: has_sk and ok for m, ok in trained.items()}
    available["best"] = has_sk and model_path(cfg, "best", FEATURE_SET).is_file()
    summary = load_summary(cfg)
    best = best_model_info(cfg, summary)
    if best and best.get("model") not in available:
        available[best["model"]] = has_sk and model_path(cfg, best["model"], FEATURE_SET).is_file()
    return {
        "sklearn": has_sk,
        "feature_set": FEATURE_SET,
        "trained": trained,
        "available": available,
        "best": best,
        "models_meta": _models_metadata(cfg, summary),
        "config": client_config(cfg),
    }


def handle_predict(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    cfg = load_settings()
    name = str(payload.get("model") or "auto")
    feature_set = str(payload.get("feature_set") or FEATURE_SET)
    if feature_set not in ("calibrated", "raw"):
        return HTTPStatus.BAD_REQUEST, {"error": f"feature_set tidak valid: {feature_set}"}

    feats = payload.get("features") or {}
    if name == "auto":
        if model_path(cfg, "best", feature_set).is_file():
            name = "best"
        else:
            best = best_model_info(cfg, load_summary(cfg))
            if not best:
                return HTTPStatus.NOT_FOUND, {"error": "Belum ada model terbaik. Jalankan src/05_train_models.py."}
            name = best["model"]
    if name not in ALL_MODELS and name != "best":
        return HTTPStatus.BAD_REQUEST, {"error": f"Model tidak dikenal: {name}"}
    if not sklearn_available():
        return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "scikit-learn/joblib belum terpasang."}
    path = model_path(cfg, name, feature_set)
    if not path.is_file():
        return HTTPStatus.NOT_FOUND, {"error": f"File model tidak ada: {path.name}"}

    bundle = load_bundle(path)
    cols = list(bundle.get("feature_columns") or [])
    try:
        row = _extract_feature_row(feats, cols)
    except (KeyError, TypeError, ValueError):
        return HTTPStatus.BAD_REQUEST, {"error": f"Fitur wajib: {cols}"}
    if not all(math.isfinite(v) for v in row):
        return HTTPStatus.BAD_REQUEST, {"error": "Ada nilai fitur yang tidak valid (NaN/inf)."}

    import numpy as np  # type: ignore

    pipe = bundle["pipeline"]
    X = np.asarray([row], dtype=float)
    label = str(pipe.predict(X)[0])
    proba = {c: (1.0 if c == label else 0.0) for c in CLASSES}
    if hasattr(pipe, "predict_proba"):
        try:
            p = pipe.predict_proba(X)[0]
            proba = {c: 0.0 for c in CLASSES}
            for cls, val in zip(pipe.classes_, p):
                proba[str(cls)] = float(val)
        except Exception:  # noqa: BLE001  (mis. baseline aturan tanpa probabilitas)
            pass
    elif hasattr(pipe, "decision_function"):
        try:
            proba = _softmax_from_decision(pipe.decision_function(X), pipe.classes_, label)
        except Exception:  # noqa: BLE001
            pass
    model_id = str(bundle.get("model_name", name))
    return HTTPStatus.OK, {
        "label": label,
        "proba": proba,
        "model": model_id,
        "display_name": bundle.get("display_name", DISPLAY.get(model_id, model_id)),
        "artifact": path.name,
    }


def handle_stats() -> dict[str, Any]:
    cfg = load_settings()
    summary = load_summary(cfg)
    if not summary:
        return {
            "available": False,
            "message": "Laporan evaluasi LOSO belum ada (results/classification_reports/loso_evaluation_summary.json). "
                       "Jalankan src/05_train_models.py dulu.",
        }
    evals = summary.get("evaluations") or {}
    models = []
    n_participants = None
    for name in ALL_MODELS:
        entry: dict[str, Any] = {"model": name, "display_name": DISPLAY.get(name, name)}
        found = False
        for fset in ("calibrated", "raw"):
            res = (evals.get(fset) or {}).get(name)
            if not res:
                continue
            found = True
            ss = res.get("subject_summary") or {}
            ps = res.get("pooled_summary") or {}
            n_participants = n_participants or ss.get("n_participants")
            entry["display_name"] = res.get("display_name", entry["display_name"])
            entry[fset] = {
                "mean_accuracy": ss.get("mean_accuracy"),
                "std_accuracy": ss.get("std_accuracy"),
                "mean_macro_f1": ss.get("mean_macro_f1"),
                "std_macro_f1": ss.get("std_macro_f1"),
                "pooled_accuracy": ps.get("accuracy"),
                "pooled_macro_f1": ps.get("macro_f1"),
                "confusion_matrix": ps.get("confusion_matrix"),
                "confusion_matrix_normalized": ps.get("confusion_matrix_normalized"),
            }
        if found:
            models.append(entry)
    best_cal = best_model_info(cfg, summary)
    return {
        "available": bool(models),
        "message": "" if models else "Laporan evaluasi tidak berisi hasil model.",
        "generated_at": summary.get("generated_at"),
        "classes": CLASSES,
        "n_participants": n_participants,
        "models": models,
        "best": {"calibrated": best_cal} if best_cal else {},
        "comparisons": summary.get("comparisons"),
    }


def handle_session_summary(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    if not isinstance(payload, dict):
        return HTTPStatus.BAD_REQUEST, {"error": "Payload harus berupa objek JSON."}
    raw_id = str(payload.get("session_id") or "").strip()
    if not raw_id or not isinstance(payload.get("behavioral_summary"), dict):
        return HTTPStatus.BAD_REQUEST, {"error": "Field wajib: session_id dan behavioral_summary."}
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id).strip("_.") or f"session_{int(time.time())}"
    out_dir = PROJECT_ROOT / "results" / "logs" / "sessions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{safe_id}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return HTTPStatus.OK, {
        "ok": True,
        "session_id": safe_id,
        "saved_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------
class DemoHandler(BaseHTTPRequestHandler):
    server_version = "SikapDemo/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # lebih tenang: sembunyikan log prediksi
        if args and "/api/demo/predict" in str(args[0]):
            return
        super().log_message(fmt, *args)

    def _json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _file(self, path: Path, head_only: bool = False) -> None:
        ctype, _ = mimetypes.guess_type(str(path))
        if path.suffix in (".js", ".mjs"):
            ctype = "application/javascript; charset=utf-8"
        elif path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "public, max-age=86400" if path.suffix == ".task" else "no-store")
        self.send_header("Permissions-Policy", "camera=(self)")
        self.end_headers()
        if not head_only:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _static(self, url_path: str, head_only: bool = False) -> None:
        if url_path.startswith("/models/mediapipe/"):
            root = (PROJECT_ROOT / "models" / "mediapipe").resolve()
            cand = (root / url_path.removeprefix("/models/mediapipe/")).resolve()
            if root in cand.parents and cand.is_file():
                self._file(cand, head_only)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Model tidak ditemukan")
            return
        rel = url_path.lstrip("/") or "index.html"
        cand = (DEMO_DIR / rel).resolve()
        if cand.is_dir():
            cand = cand / "index.html"
        if (DEMO_DIR in cand.parents) and cand.is_file() and cand.suffix != ".py":
            self._file(cand, head_only)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Halaman tidak ditemukan")

    def do_HEAD(self) -> None:  # noqa: N802
        self._static(urlparse(self.path).path, head_only=True)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            if path == "/api/demo/models":
                self._json(HTTPStatus.OK, handle_models())
                return
            if path == "/api/demo/stats":
                self._json(HTTPStatus.OK, handle_stats())
                return
        except Exception as exc:  # noqa: BLE001
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return
        self._static(path)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in ("/api/demo/predict", "/api/demo/session-summary"):
            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint tidak dikenal")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") if length else "{}")
            if path == "/api/demo/session-summary":
                status, data = handle_session_summary(payload)
            else:
                status, data = handle_predict(payload)
            self._json(status, data)
        except Exception as exc:  # noqa: BLE001
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def _maybe_reexec_in_venv() -> None:
    """Beralih otomatis ke .venv proyek bila dijalankan dengan Python sistem tanpa scikit-learn."""
    if sklearn_available():
        return
    rel_py = Path("Scripts/python.exe") if sys.platform == "win32" else Path("bin/python")
    venv_py = PROJECT_ROOT / ".venv" / rel_py
    if not venv_py.is_file():
        return
    try:
        if Path(sys.executable).resolve() == venv_py.resolve():
            return
    except OSError:
        return
    import subprocess

    print(f"[INFO] Beralih otomatis ke environment .venv: {venv_py}")
    raise SystemExit(subprocess.call([str(venv_py), *sys.argv]))


def main(argv: list[str] | None = None) -> int:
    _maybe_reexec_in_venv()
    global PROJECT_ROOT
    p = argparse.ArgumentParser(description="Server web demo klasifikasi postur (Sikap).")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", "-p", type=int, default=8001)
    p.add_argument("--project-root", default=None, help="Root proyek (default: dua folder di atas file ini).")
    p.add_argument("--open-browser", action="store_true")
    args = p.parse_args(argv)
    if args.project_root:
        PROJECT_ROOT = Path(args.project_root).resolve()
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))

    cfg = load_settings()
    warmed = warmup_models(cfg)
    url = f"http://{args.host}:{args.port}"
    info = handle_models()
    ready = [m for m, ok in info["available"].items() if ok and m != "best"]
    print("=" * 64)
    print("  SIKAP · WEB DEMO KLASIFIKASI POSTUR")
    print("=" * 64)
    print(f"  URL           : {url}")
    print(f"  Root proyek   : {PROJECT_ROOT}")
    print(f"  Model dilatih : {', '.join(m for m, ok in info['trained'].items() if ok) or 'belum ada (pakai baseline aturan)'}")
    print(f"  scikit-learn  : {'ada' if info['sklearn'] else 'belum terpasang (baru perlu setelah ada model)'}")
    print(f"  Model siap    : {', '.join(ready) if ready else '-'}")
    print(f"  Preload cache : {len(warmed)} bundel ({', '.join(warmed) if warmed else '-'})")
    print(f"  Model terbaik : {(info['best'] or {}).get('display_name', '-')}")
    print("  Ctrl+C untuk berhenti.")
    print("=" * 64)
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
