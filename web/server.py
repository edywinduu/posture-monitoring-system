r"""Server runner ringan untuk Modul Perekaman Data Postur Berbasis Web (web/).

Fitur utama:
1. Menyajikan antarmuka statis (`web/index.html`, `web/app.js`, `web/style.css`).
2. Menyajikan file model lokal `/models/mediapipe/pose_landmarker_*.task` agar
   MediaPipe Tasks-Vision di browser dapat memuat model secara instan tanpa kuota internet.
3. Menyediakan endpoint API (`/api/config`, `/api/sessions`, `/api/save-session`)
   yang terintegrasi langsung dengan pipeline Python (`utils/session.py`,
   `utils/schema.py`, `utils/calibration.py`, `utils/validation.py`) tanpa mengubah
   satu baris pun kode Python yang sudah ada di luar folder `web/`.
4. Mendukung FastAPI/Flask jika terpasang di environment, serta otomatis menggunakan
   `ThreadingHTTPServer` bawaan Python sebagai default bebas-dependensi tambahan
   agar langsung berjalan di `.venv` proyek.

Cara menjalankan:
    .\.venv\Scripts\python.exe web/server.py --port 8000
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

# Tambahkan root proyek ke sys.path untuk mengimpor modul utils/ tanpa memodifikasinya
WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.calibration import CALIBRATION_METHODS, apply_calibration, compute_reference  # noqa: E402
from utils.config import load_config, resolve_path  # noqa: E402
from utils.schema import (  # noqa: E402
    CAL_DATASET_COLUMNS,
    CLASSES,
    DIAGNOSTIC_COLUMNS,
    FEATURE_NAMES,
    METADATA_COLUMNS,
    PHASE_CALIBRATION,
    PHASE_SAMPLE,
    RAW_DATASET_COLUMNS,
    SOURCE_WEBCAM,
    STR_COLUMNS,
)
from utils.session import (  # noqa: E402
    STATUS_STAGED,
    SessionError,
    SessionStore,
    atomic_write_csv,
    finalize_session,
    list_manifests,
    rel,
    validate_ids,
)
from utils.video_processing import segment_stats  # noqa: E402
from web.demo.demo_server import (  # noqa: E402
    handle_models as handle_demo_models,
    handle_predict as handle_demo_predict,
    handle_session_summary as handle_demo_session_summary,
    handle_stats as handle_demo_stats,
    warmup_models as warmup_demo_models,
)

EXPORTS_DIR = WEB_DIR / "exports"

# 13 Landmark Area Kepala hingga Bahu (Indeks 0..12 MediaPipe Pose)
UPPER_BODY_KEYS = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
)

UPPER_BODY_FULL_LANDMARK_COLUMNS = [
    f"lm_{key}_{axis}"
    for key in UPPER_BODY_KEYS
    for axis in ("x", "y", "z", "vis", "pres")
]

UPPER_BODY_FULL_COLUMNS = (
    METADATA_COLUMNS
    + ["rejection_reason"]
    + [c for c in RAW_DATASET_COLUMNS if c not in METADATA_COLUMNS]
    + UPPER_BODY_FULL_LANDMARK_COLUMNS
)

STRING_COLS_SET = set(STR_COLUMNS) | {"rejection_reason"}
INT_COLS_SET = {"frame_index", "frame_width", "frame_height", "is_valid_frame", "ear_features_valid"}


def _normalize_df_types(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=columns)
    for col in columns:
        if col not in df.columns:
            df[col] = "" if col in STRING_COLS_SET else np.nan
        elif col in STRING_COLS_SET:
            df[col] = df[col].fillna("").astype(str)
        elif col in INT_COLS_SET:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df[columns]


def _rows_to_diagnostic_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=DIAGNOSTIC_COLUMNS)
    return _normalize_df_types(pd.DataFrame(rows), DIAGNOSTIC_COLUMNS)


def _rows_to_upper_body_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=UPPER_BODY_FULL_COLUMNS)
    return _normalize_df_types(pd.DataFrame(rows), UPPER_BODY_FULL_COLUMNS)


def _compute_fallback_calibrated_df(raw_df: pd.DataFrame, cal_source_df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung kolom cal_* menggunakan median frame valid meskipun durasi uji < 30 detik."""
    if raw_df.empty:
        return pd.DataFrame(columns=CAL_DATASET_COLUMNS)
    valid_cal = (
        cal_source_df[cal_source_df["is_valid_frame"].astype(int) == 1]
        if len(cal_source_df)
        else raw_df
    )
    if valid_cal.empty:
        valid_cal = raw_df

    out = raw_df[METADATA_COLUMNS].copy().reset_index(drop=True)
    for f in FEATURE_NAMES:
        raw_vals = pd.to_numeric(raw_df[f"raw_{f}"], errors="coerce").to_numpy(dtype=float)
        ref_vals = pd.to_numeric(valid_cal[f"raw_{f}"], errors="coerce").to_numpy(dtype=float)
        ref_vals = ref_vals[np.isfinite(ref_vals)]
        if ref_vals.size == 0:
            out[f"cal_{f}"] = np.nan
            continue
        ref = float(np.median(ref_vals))
        with np.errstate(all="ignore"):
            if CALIBRATION_METHODS[f] == "difference":
                c_vals = raw_vals - ref
            else:
                c_vals = raw_vals / ref if abs(ref) > 1e-9 else np.full_like(raw_vals, np.nan)
        c_vals[~np.isfinite(c_vals)] = np.nan
        out[f"cal_{f}"] = c_vals
    return out[CAL_DATASET_COLUMNS]


def handle_get_config() -> dict[str, Any]:
    cfg = load_config()
    return {
        "ok": True,
        "versions": cfg["versions"],
        "classes": list(CLASSES),
        "landmarks": cfg["landmarks"],
        "processing": cfg["processing"],
        "durations": cfg["durations"],
        "calibration": cfg["calibration"],
        "validation": cfg["validation"],
    }


def _collect_existing_participants(cfg: dict[str, Any], manifests: list[dict[str, Any]]) -> list[str]:
    """Mengumpulkan semua kode partisipan yang sudah ada di manifest, staging, processed, dan exports."""
    found: set[str] = set()
    pid_re = re.compile(r"^P\d{3}$")

    for m in manifests:
        pid = str(m.get("participant_id") or "").strip().upper()
        if pid_re.match(pid):
            found.add(pid)

    for key in ("participants_out", "staging"):
        base_dir = resolve_path(cfg, key)
        if base_dir.exists() and base_dir.is_dir():
            for child in base_dir.iterdir():
                if child.is_dir():
                    name = child.name.strip().upper()
                    if pid_re.match(name):
                        found.add(name)

    if EXPORTS_DIR.exists() and EXPORTS_DIR.is_dir():
        for child in EXPORTS_DIR.iterdir():
            if child.is_dir():
                m_dir = re.match(r"^(P\d{3})_", child.name.strip().upper())
                if m_dir:
                    found.add(m_dir.group(1))

    return sorted(found)


def handle_get_sessions() -> dict[str, Any]:
    cfg = load_config()
    manifests = list_manifests(cfg)
    summary = [
        {
            "participant_id": m.get("participant_id"),
            "session_id": m.get("session_id"),
            "status": m.get("status"),
            "source_mode": m.get("source_mode"),
            "calibration_status": m.get("calibration", {}).get("status"),
            "updated_at": m.get("updated_at"),
        }
        for m in manifests
    ]
    existing_participants = _collect_existing_participants(cfg, manifests)
    return {
        "ok": True,
        "sessions": summary,
        "existing_participants": existing_participants,
    }


def handle_save_session(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Menyimpan sesi rekaman web ke pipeline Python & folder web/exports/."""
    cfg = load_config()
    pid = str(payload.get("participant_id", "")).strip().upper()
    sid = str(payload.get("session_id", "")).strip().upper()
    overwrite = bool(payload.get("overwrite", True))

    try:
        validate_ids(cfg, pid, sid)
    except SessionError as exc:
        return HTTPStatus.BAD_REQUEST, {"ok": False, "message": str(exc), "issues": []}

    cal_payload = payload.get("calibration") or {}
    cal_rows = cal_payload.get("rows") or []
    classes_payload = payload.get("classes") or {}

    all_rows: list[dict[str, Any]] = list(cal_rows)
    for cls in CLASSES:
        cls_rows = (classes_payload.get(cls) or {}).get("rows") or []
        all_rows.extend(cls_rows)

    if not all_rows:
        return HTTPStatus.BAD_REQUEST, {
            "ok": False,
            "message": "Tidak ada data frame untuk disimpan.",
            "issues": [],
        }

    # 1. Simpan salinan CSV lengkap di web/exports/<PID>_<SID>/
    export_dir = EXPORTS_DIR / f"{pid}_{sid}"
    export_dir.mkdir(parents=True, exist_ok=True)

    diag_all_df = _rows_to_diagnostic_df(all_rows)
    upper_all_df = _rows_to_upper_body_df(all_rows)
    atomic_write_csv(export_dir / f"{pid}_{sid}_diagnostic_frames.csv", diag_all_df)
    atomic_write_csv(export_dir / f"{pid}_{sid}_upper_body_landmarks.csv", upper_all_df)

    # Buat tabel raw & calibrated untuk ekspor
    sample_rows = [r for r in all_rows if r.get("phase") == PHASE_SAMPLE]
    sample_diag_df = _rows_to_diagnostic_df(sample_rows)
    valid_sample_df = (
        sample_diag_df[sample_diag_df["is_valid_frame"].astype(int) == 1].copy()
        if len(sample_diag_df)
        else pd.DataFrame(columns=DIAGNOSTIC_COLUMNS)
    )
    if len(valid_sample_df):
        valid_sample_df = (
            valid_sample_df.sort_values(
                ["label", "source_segment", "frame_index"],
                key=lambda s: s.map({c: i for i, c in enumerate(CLASSES)}) if s.name == "label" else s,
                kind="stable",
            ).reset_index(drop=True)
        )
    raw_export_df = (
        valid_sample_df[RAW_DATASET_COLUMNS].copy()
        if len(valid_sample_df)
        else pd.DataFrame(columns=RAW_DATASET_COLUMNS)
    )
    atomic_write_csv(export_dir / f"{pid}_{sid}_features_raw.csv", raw_export_df)

    # 2. Simpan ke SessionStore pipeline utama (data/staging/<PID>/<SID>/)
    store = SessionStore(cfg, pid, sid)
    store.create(SOURCE_WEBCAM, overwrite=overwrite, extra={"web_recorder": True})

    if cal_rows:
        cal_df = _rows_to_diagnostic_df(cal_rows)
        cal_df["phase"] = PHASE_CALIBRATION
        cal_df["label"] = ""
        n_read = int(cal_payload.get("n_read") or len(cal_rows))
        dur_s = float(cal_payload.get("elapsed_seconds") or 0.0)
        seg_name = str(cal_payload.get("segment_name") or "webcam_calibration_t1")
        stats = segment_stats(cal_df, n_read, dur_s)
        store.save_calibration(cal_df, stats, seg_name, "")

    for cls in CLASSES:
        c_info = classes_payload.get(cls) or {}
        c_rows = c_info.get("rows") or []
        if not c_rows:
            continue
        c_df = _rows_to_diagnostic_df(c_rows)
        c_df["phase"] = PHASE_SAMPLE
        c_df["label"] = cls
        n_read = int(c_info.get("n_read") or len(c_rows))
        dur_s = float(c_info.get("elapsed_seconds") or 0.0)
        seg_name = str(c_info.get("segment_name") or f"webcam_{cls}_t1")
        stats = segment_stats(c_df, n_read, dur_s)
        store.save_class(cls, c_df, stats, seg_name, "")

    # Hitung kalibrasi untuk web/exports/<PID>_<SID>_features_calibrated.csv
    cal_source_df = _rows_to_diagnostic_df(cal_rows) if cal_rows else valid_sample_df
    calib_res = compute_reference(cal_source_df, cfg)
    if calib_res.passed and len(raw_export_df):
        cal_feats = apply_calibration(raw_export_df, calib_res)
        cal_export_df = pd.concat(
            [raw_export_df[METADATA_COLUMNS].reset_index(drop=True), cal_feats.reset_index(drop=True)],
            axis=1,
        )[CAL_DATASET_COLUMNS]
    else:
        cal_export_df = _compute_fallback_calibrated_df(raw_export_df, cal_source_df)
    atomic_write_csv(export_dir / f"{pid}_{sid}_features_calibrated.csv", cal_export_df)

    # 3. Tandai staged & jalankan finalisasi standar bila ke-4 kelas + kalibrasi sudah ada
    store.mark(STATUS_STAGED)
    has_all_segments = bool(cal_rows) and all(
        bool((classes_payload.get(cls) or {}).get("rows")) for cls in CLASSES
    )
    if has_all_segments:
        try:
            ok, rep, md_path = finalize_session(cfg, pid, sid, rebuild=True)
            if ok:
                ds_raw_path = resolve_path(cfg, "dataset_raw")
                n_total_raw = len(pd.read_csv(ds_raw_path)) if ds_raw_path.exists() else len(raw_export_df)
                return HTTPStatus.OK, {
                    "ok": True,
                    "finalized": True,
                    "status": "finalized",
                    "message": "Terkirim",
                    "report_path": rel(md_path),
                    "outputs": {
                        "features_raw": rel(store.out_dir / "features_raw.csv"),
                        "features_calibrated": rel(store.out_dir / "features_calibrated.csv"),
                        "calibration_frames": rel(store.out_dir / "calibration_frames.csv"),
                        "web_exports_dir": rel(export_dir),
                    },
                    "combined": {"rows_raw": n_total_raw},
                    "issues": [f"[{i.severity}] {i.message}" for i in rep.issues],
                }
        except Exception:  # noqa: BLE001
            pass

    return HTTPStatus.OK, {
        "ok": True,
        "finalized": False,
        "status": "staged",
        "message": "Terkirim",
        "outputs": {
            "features_raw": rel(export_dir / f"{pid}_{sid}_features_raw.csv"),
            "features_calibrated": rel(export_dir / f"{pid}_{sid}_features_calibrated.csv"),
            "diagnostic_frames": rel(export_dir / f"{pid}_{sid}_diagnostic_frames.csv"),
            "upper_body_landmarks": rel(export_dir / f"{pid}_{sid}_upper_body_landmarks.csv"),
            "staging_dir": rel(store.staging_dir),
        },
        "combined": {"rows_raw": len(raw_export_df)},
        "issues": [],
    }


# ----------------------------------------------------------------------------
# Helper Cache-Control & Cache-Busting untuk Aset Web (Anti-Stale di Tunnel)
# ----------------------------------------------------------------------------
_NO_STORE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "CDN-Cache-Control": "no-store",
    "Cloudflare-CDN-Cache-Control": "no-store",
    "Pragma": "no-cache",
    "Expires": "0",
}


def _static_cache_headers(suffix: str) -> dict[str, str]:
    """Menentukan header cache: model .task di-cache, file UI selalu no-store."""
    if suffix == ".task":
        return {"Cache-Control": "public, max-age=86400"}
    return _NO_STORE_HEADERS


def _asset_version(filename: str) -> str:
    """Mengambil timestamp modifikasi file aset sebagai query versi cache-busting."""
    target = WEB_DIR / filename
    try:
        return str(int(target.stat().st_mtime_ns // 1_000_000))
    except OSError:
        return "1"


def _inject_asset_versions(html_text: str) -> str:
    """Menyisipkan query versi (?v=<mtime>) ke referensi style.css dan app.js di index.html."""
    css_v = _asset_version("style.css")
    js_v = _asset_version("app.js")
    html_text = re.sub(r'href="style\.css(?:\?[^"]*)?"', f'href="style.css?v={css_v}"', html_text)
    html_text = re.sub(r'src="app\.js(?:\?[^"]*)?"', f'src="app.js?v={js_v}"', html_text)
    return html_text


# ----------------------------------------------------------------------------
# HTTP Request Handler (Zero-dependency built-in server + CORS support)
# ----------------------------------------------------------------------------
class WebRecorderRequestHandler(BaseHTTPRequestHandler):
    server_version = "PostureWebServer/1.0"

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")
        self.send_header("Permissions-Policy", "camera=(self)")

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in _NO_STORE_HEADERS.items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_file(self, file_path: Path, head_only: bool = False) -> None:
        if not file_path.exists() or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File tidak ditemukan")
            return
        ctype, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix in (".js", ".mjs"):
            ctype = "application/javascript; charset=utf-8"
        elif file_path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif file_path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif file_path.suffix == ".task":
            ctype = "application/octet-stream"

        is_index = file_path.resolve() == (WEB_DIR / "index.html").resolve()
        in_memory_body: bytes | None = None
        if is_index:
            html_text = _inject_asset_versions(file_path.read_text(encoding="utf-8"))
            in_memory_body = html_text.encode("utf-8")
            size = len(in_memory_body)
        else:
            size = file_path.stat().st_size

        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(size))
        for k, v in _static_cache_headers(file_path.suffix).items():
            self.send_header(k, v)
        self.end_headers()
        if not head_only:
            try:
                if in_memory_body is not None:
                    self.wfile.write(in_memory_body)
                else:
                    with file_path.open("rb") as fh:
                        while True:
                            chunk = fh.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _route_static(self, path_str: str, head_only: bool = False) -> None:
        if path_str in ("/", "/index.html", "/web", "/web/", "/web/index.html"):
            self._serve_file(WEB_DIR / "index.html", head_only=head_only)
            return

        if path_str.startswith("/models/mediapipe/"):
            rel_name = path_str.removeprefix("/models/mediapipe/")
            candidate = (PROJECT_ROOT / "models" / "mediapipe" / rel_name).resolve()
            models_root = (PROJECT_ROOT / "models" / "mediapipe").resolve()
            if models_root in candidate.parents and candidate.is_file():
                self._serve_file(candidate, head_only=head_only)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Model tidak ditemukan")
            return

        if path_str in ("/demo", "/web/demo"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", f"{path_str}/")
            self.end_headers()
            return

        clean_rel = path_str.removeprefix("/web/").lstrip("/")
        candidate = (WEB_DIR / clean_rel).resolve()
        if candidate == WEB_DIR or WEB_DIR in candidate.parents:
            if candidate.is_dir() and (candidate / "index.html").is_file():
                self._serve_file(candidate / "index.html", head_only=head_only)
                return
            if candidate.is_file():
                self._serve_file(candidate, head_only=head_only)
                return

        self.send_error(HTTPStatus.NOT_FOUND, "Halaman tidak ditemukan")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        self._route_static(parsed.path, head_only=True)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/config":
            self._send_json(HTTPStatus.OK, handle_get_config())
            return
        if parsed.path == "/api/sessions":
            self._send_json(HTTPStatus.OK, handle_get_sessions())
            return
        if parsed.path == "/api/demo/models":
            self._send_json(HTTPStatus.OK, handle_demo_models())
            return
        if parsed.path == "/api/demo/stats":
            self._send_json(HTTPStatus.OK, handle_demo_stats())
            return
        self._route_static(parsed.path, head_only=False)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in ("/api/save-session", "/api/demo/predict", "/api/demo/session-summary"):
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                if parsed.path == "/api/demo/predict":
                    status, resp = handle_demo_predict(payload)
                elif parsed.path == "/api/demo/session-summary":
                    status, resp = handle_demo_session_summary(payload)
                else:
                    status, resp = handle_save_session(payload)
                self._send_json(status, resp)
            except Exception as exc:  # noqa: BLE001
                err_payload = (
                    {"error": str(exc)}
                    if parsed.path.startswith("/api/demo/")
                    else {"ok": False, "message": f"Server error: {exc}", "issues": []}
                )
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, err_payload)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint API tidak dikenal")


# ----------------------------------------------------------------------------
# Dukungan Opsional FastAPI / Flask (Bila tersedia di environment)
# ----------------------------------------------------------------------------
def create_fastapi_app():
    """Membuat instance FastAPI bila paket `fastapi` terpasang."""
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    fapp = FastAPI(title="Posture Web Recorder API", version="1.0.0")
    fapp.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fapp.middleware("http")
    async def cache_headers_middleware(request: Request, call_next):
        resp = await call_next(request)
        suffix = Path(request.url.path).suffix
        for k, v in _static_cache_headers(suffix).items():
            resp.headers[k] = v
        return resp

    @fapp.get("/api/config")
    async def api_config():
        return handle_get_config()

    @fapp.get("/api/sessions")
    async def api_sessions():
        return handle_get_sessions()

    @fapp.get("/api/demo/models")
    async def api_demo_models():
        return handle_demo_models()

    @fapp.get("/api/demo/stats")
    async def api_demo_stats():
        return handle_demo_stats()

    @fapp.post("/api/save-session")
    async def api_save_session(req: Request):
        payload = await req.json()
        status, resp = handle_save_session(payload)
        return JSONResponse(content=resp, status_code=int(status))

    @fapp.post("/api/demo/predict")
    async def api_demo_predict(req: Request):
        payload = await req.json()
        status, resp = handle_demo_predict(payload)
        return JSONResponse(content=resp, status_code=int(status))

    @fapp.post("/api/demo/session-summary")
    async def api_demo_session_summary(req: Request):
        payload = await req.json()
        status, resp = handle_demo_session_summary(payload)
        return JSONResponse(content=resp, status_code=int(status))

    models_dir = PROJECT_ROOT / "models" / "mediapipe"
    if models_dir.exists():
        fapp.mount("/models/mediapipe", StaticFiles(directory=str(models_dir)), name="models")

    @fapp.get("/")
    @fapp.get("/index.html")
    async def index():
        return HTMLResponse(_inject_asset_versions((WEB_DIR / "index.html").read_text(encoding="utf-8")))

    fapp.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return fapp


def create_flask_app():
    """Membuat instance Flask bila paket `flask` terpasang."""
    from flask import Flask, Response, jsonify, request, send_from_directory

    fl_app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")

    @fl_app.after_request
    def add_cors(resp):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, HEAD, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Accept"
        suffix = Path(request.path).suffix
        for k, v in _static_cache_headers(suffix).items():
            resp.headers[k] = v
        return resp

    @fl_app.get("/api/config")
    def api_config():
        return jsonify(handle_get_config())

    @fl_app.get("/api/sessions")
    def api_sessions():
        return jsonify(handle_get_sessions())

    @fl_app.get("/api/demo/models")
    def api_demo_models():
        return jsonify(handle_demo_models())

    @fl_app.get("/api/demo/stats")
    def api_demo_stats():
        return jsonify(handle_demo_stats())

    @fl_app.post("/api/save-session")
    def api_save_session():
        payload = request.get_json(force=True, silent=True) or {}
        status, resp = handle_save_session(payload)
        return jsonify(resp), int(status)

    @fl_app.post("/api/demo/predict")
    def api_demo_predict():
        payload = request.get_json(force=True, silent=True) or {}
        status, resp = handle_demo_predict(payload)
        return jsonify(resp), int(status)

    @fl_app.post("/api/demo/session-summary")
    def api_demo_session_summary():
        payload = request.get_json(force=True, silent=True) or {}
        status, resp = handle_demo_session_summary(payload)
        return jsonify(resp), int(status)

    @fl_app.get("/models/mediapipe/<path:filename>")
    def serve_model(filename: str):
        return send_from_directory(str(PROJECT_ROOT / "models" / "mediapipe"), filename)

    @fl_app.get("/demo/")
    def demo_index():
        return send_from_directory(str(WEB_DIR / "demo"), "index.html")

    @fl_app.get("/")
    @fl_app.get("/index.html")
    def index():
        html_text = _inject_asset_versions((WEB_DIR / "index.html").read_text(encoding="utf-8"))
        return Response(html_text, mimetype="text/html; charset=utf-8")

    return fl_app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Server Web Perekaman Postur Tubuh Bagian Atas (MediaPipe Pose Client-Side)."
    )
    p.add_argument("--host", default="127.0.0.1", help="Host bind address (default: 127.0.0.1)")
    p.add_argument("--port", "-p", type=int, default=8000, help="Port HTTP (default: 8000)")
    p.add_argument("--open-browser", action="store_true", help="Buka browser secara otomatis")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    url = f"http://{args.host}:{args.port}"
    warmed = warmup_demo_models(load_config())
    server = ThreadingHTTPServer((args.host, args.port), WebRecorderRequestHandler)
    print("=" * 72)
    print("  SISTEM PEREKAMAN & DEMO KLASIFIKASI POSTUR BERBASIS WEB")
    print("=" * 72)
    print(f"  URL Perekaman    : {url}")
    print(f"  URL Demo Model   : {url}/demo/")
    print(f"  Folder Statis    : {WEB_DIR}")
    print(f"  Model Lokal      : {PROJECT_ROOT / 'models' / 'mediapipe'}")
    print(f"  Model Klasifikasi: {', '.join(warmed) if warmed else '-'}")
    print(f"  Output Ekspor    : {EXPORTS_DIR}")
    print("  Tekan Ctrl+C untuk menghentikan server.")
    print("=" * 72)
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Menghentikan server web...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
