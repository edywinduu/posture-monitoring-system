"""Pemuatan konfigurasi terpusat (config/settings.yaml).

Semua path di konfigurasi relatif terhadap root proyek dan diubah menjadi
``pathlib.Path`` absolut oleh :func:`resolve_path`.
"""
from __future__ import annotations

import copy
import hashlib
import subprocess
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"

_REQUIRED_SECTIONS = (
    "versions", "classes", "ids", "paths", "mediapipe", "landmarks",
    "processing", "webcam", "video", "durations", "calibration", "validation",
)


class ConfigError(ValueError):
    """Konfigurasi tidak lengkap atau tidak valid."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Memuat dan memvalidasi konfigurasi YAML.

    Menambahkan kunci internal ``_config_path`` dan ``_config_sha256``.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = (PROJECT_ROOT / cfg_path).resolve()
    if not cfg_path.exists():
        raise ConfigError(f"File konfigurasi tidak ditemukan: {cfg_path}")
    raw = cfg_path.read_bytes()
    cfg = yaml.safe_load(raw) or {}
    missing = [s for s in _REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError(f"Bagian konfigurasi hilang: {missing}")
    if list(cfg["classes"]) != ["tegak", "kepala_maju", "membungkuk", "miring"]:
        # Penelitian menetapkan empat kelas ini; urutan boleh sama persis.
        raise ConfigError(
            "classes harus tepat: [tegak, kepala_maju, membungkuk, miring]"
        )
    if cfg["durations"]["class_min_seconds"] > cfg["durations"]["class_target_seconds"]:
        raise ConfigError("class_min_seconds tidak boleh > class_target_seconds")
    cfg["_config_path"] = str(cfg_path)
    cfg["_config_sha256"] = hashlib.sha256(raw).hexdigest()
    return cfg


def override(cfg: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Salinan konfigurasi dengan pembaruan bersarang (dipakai di unit test)."""
    new = copy.deepcopy(cfg)

    def _merge(dst: dict, src: dict) -> None:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                _merge(dst[k], v)
            else:
                dst[k] = v

    _merge(new, updates)
    return new


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """Path absolut untuk ``cfg['paths'][key]`` (relatif root proyek)."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p


def resolve_project_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def code_version() -> dict[str, Any]:
    """Commit git dan status 'dirty' (jika git tersedia)."""
    info: dict[str, Any] = {"git_commit": None, "git_dirty": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, timeout=5,
        )
        if commit.returncode == 0:
            info["git_commit"] = commit.stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                capture_output=True, text=True, timeout=5,
            )
            info["git_dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info
