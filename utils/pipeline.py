"""Orkestrasi Mode B (impor empat video per partisipan).

Protokol:
* ``tegak.<ext>``: [0, calibration_seconds) = KALIBRASI, sisanya = sampel 'tegak'.
* ``kepala_maju``, ``membungkuk``, ``miring``: seluruh video = sampel kelas itu.
Video tegak yang terlalu pendek untuk kalibrasi + durasi minimum sampel
membuat sesi TIDAK VALID (durasi kalibrasi tidak pernah dikurangi).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable

from utils.config import resolve_path
from utils.schema import CLASSES, PHASE_CALIBRATION, PHASE_SAMPLE, SOURCE_VIDEO
from utils.session import (
    PARTICIPANT_META_FILE, STATUS_FAILED, STATUS_STAGED, SessionError, SessionStore,
    finalize_session, load_participant_meta, rel, save_participant_meta,
)
from utils.video_processing import (
    SegmentMeta, SegmentRecorder, VideoError, find_class_videos, probe_video,
    process_video_segments, segment_stats,
)


@dataclass
class VideoRunResult:
    participant_id: str
    session_id: str
    ok: bool
    status: str
    messages: list[str] = field(default_factory=list)
    report_path: str | None = None


def default_estimator_factory(cfg: dict) -> Callable[[], object]:
    from utils.pose_estimator import MediaPipePoseEstimator
    return lambda: MediaPipePoseEstimator(cfg)


def preflight_videos(cfg: dict, participant_id: str) -> tuple[dict[str, Path], dict, list[str]]:
    """Memeriksa keberadaan, keterbacaan, dan durasi keempat video."""
    pdir = resolve_path(cfg, "raw_videos") / participant_id
    videos, errors = find_class_videos(pdir, list(cfg["video"]["extensions"]))
    infos = {}
    cal_s = float(cfg["durations"]["calibration_seconds"])
    min_s = float(cfg["durations"]["class_min_seconds"])
    for cls, path in videos.items():
        try:
            info = probe_video(path)
        except VideoError as exc:
            errors.append(str(exc))
            continue
        infos[cls] = info
        need = cal_s + min_s if cls == "tegak" else min_s
        if info.duration_seconds + 1e-6 < need:
            if cls == "tegak":
                errors.append(
                    f"Video tegak terlalu pendek ({info.duration_seconds:.2f}s). Dibutuhkan >= {need:.0f}s: "
                    f"{cal_s:.0f}s kalibrasi + {min_s:.0f}s sampel tegak. Durasi kalibrasi tidak dikurangi."
                )
            else:
                errors.append(f"Video {cls} terlalu pendek ({info.duration_seconds:.2f}s < {min_s:.0f}s).")
    return videos, infos, errors


def process_participant_videos(cfg: dict, participant_id: str, session_id: str | None = None,
                               estimator_factory: Callable[[], object] | None = None,
                               overwrite: bool = False, finalize: bool = True,
                               cohort: str | None = None,
                               condition_tag: str = "",
                               participant_meta: dict[str, Any] | None = None,
                               log: Callable[[str], None] = print) -> VideoRunResult:
    sid = session_id or cfg.get("ids", {}).get("default_session", "S001")
    res = VideoRunResult(participant_id, sid, False, "not_started")
    try:
        store = SessionStore(cfg, participant_id, sid, cohort=cohort)
        if participant_meta is not None:
            save_participant_meta(cfg, participant_id, participant_meta)
        elif load_participant_meta(cfg, participant_id) is None:
            raw_meta_p = resolve_path(cfg, "raw_videos") / participant_id / PARTICIPANT_META_FILE
            if raw_meta_p.exists():
                save_participant_meta(
                    cfg, participant_id, json.loads(raw_meta_p.read_text(encoding="utf-8"))
                )
    except SessionError as exc:
        res.messages.append(str(exc))
        return res
    videos, infos, errors = preflight_videos(cfg, participant_id)
    if errors:
        # Tidak membuat/menimpa sesi bila input tidak memenuhi protokol.
        res.status = "preflight_failed"
        res.messages.extend(errors)
        return res
    try:
        store.create(SOURCE_VIDEO, overwrite=overwrite, cohort=store.cohort, extra={
            "source_files": {cls: {"path": rel(p), "fps": infos[cls].fps,
                                   "frame_count": infos[cls].frame_count,
                                   "duration_seconds": round(infos[cls].duration_seconds, 3),
                                   "width": infos[cls].width, "height": infos[cls].height}
                             for cls, p in videos.items()},
        })
    except SessionError as exc:
        res.status = "exists"
        res.messages.append(str(exc))
        return res

    factory = estimator_factory or default_estimator_factory(cfg)
    cal_s = float(cfg["durations"]["calibration_seconds"])
    fps_target = float(cfg["processing"]["target_fps"])
    warn_ratio = float(cfg.get("video", {}).get("decode_warning_ratio", 0.95))
    try:
        for cls in CLASSES:
            path = videos[cls]
            log(f"[{participant_id}/{sid}] memproses {path.name} ...")
            seg = f"video_{cls}" if not condition_tag else f"video_{cls}_{condition_tag}"
            sample_meta = SegmentMeta(participant_id, sid, cls, PHASE_SAMPLE,
                                      SOURCE_VIDEO, path.name, seg,
                                      cohort=store.cohort, condition_tag=condition_tag)
            routes = []
            recorders = []
            if cls == "tegak":
                cal_rec = SegmentRecorder(cfg, SegmentMeta(participant_id, sid, "", PHASE_CALIBRATION,
                                                           SOURCE_VIDEO, path.name, seg,
                                                           cohort=store.cohort, condition_tag=condition_tag), factory())
                recorders.append(cal_rec)
                routes.append((0.0, cal_s, cal_rec))
                start = cal_s
            else:
                cal_rec = None
                start = 0.0
            rec = SegmentRecorder(cfg, sample_meta, factory())
            recorders.append(rec)
            routes.append((start, None, rec))
            try:
                info = process_video_segments(path, routes, fps_target)
            finally:
                for r in recorders:
                    r.close()
            fps = info["fps"]
            if cal_rec is not None:
                # Kalibrasi & sampel tegak dari video yang sama memakai source_segment yang sama,
                # tetapi rentang frame-nya terpisah; pengecekan kebocoran memakai (segmen, frame_index).
                cal_df = cal_rec.to_dataframe()
                cal_stats = segment_stats(cal_df, cal_rec.n_read, cal_rec.n_read / fps)
                result = store.save_calibration(cal_df, cal_stats, seg, path.name, condition_tag=condition_tag)
                log(f"  kalibrasi: {result.status}, valid {result.n_valid}/{result.n_processed}")
                if not result.passed:
                    res.messages.append("Kalibrasi gagal: " + "; ".join(result.reasons))
            # Durasi = jumlah frame sumber dalam rentang segmen / FPS video.
            sample_dur = rec.n_read / fps
            df = rec.to_dataframe()
            stats = segment_stats(df, rec.n_read, sample_dur)
            stats["target_duration_seconds"] = round(sample_dur, 3)  # mode video: seluruh sisa video
            store.save_class(cls, df, stats, seg, path.name, condition_tag=condition_tag)
            log(f"  {cls}: valid {stats['frames_valid']}/{stats['frames_processed']} "
                f"(dibaca {stats['frames_read']}, durasi {stats['actual_duration_seconds']}s)")
            if info["frames_decoded"] < warn_ratio * infos[cls].frame_count:
                res.messages.append(f"Peringatan: {path.name} hanya terbaca {info['frames_decoded']} dari "
                                    f"{infos[cls].frame_count} frame (metadata).")
    except (VideoError, SessionError) as exc:
        store.mark(STATUS_FAILED, f"Pemrosesan video gagal: {exc}")
        res.status = STATUS_FAILED
        res.messages.append(str(exc))
        return res

    store.mark(STATUS_STAGED)
    res.status = STATUS_STAGED
    if not finalize:
        res.ok = True
        res.messages.append("Sesi tersimpan di staging (belum difinalisasi).")
        return res
    ok, rep, md = finalize_session(cfg, participant_id, sid)
    res.ok = ok
    res.status = store.load()["status"]
    res.report_path = rel(md)
    res.messages.extend(f"[{i.severity}] {i.message}" for i in rep.issues)
    if ok and bool(cfg.get("delete_raw_video_after_extract", cfg.get("privacy", {}).get("delete_raw_video_after_extract", True))):
        removed_videos = []
        for p in videos.values():
            if p.exists():
                removed_videos.append(p.name)
                p.unlink()
        pdir = resolve_path(cfg, "raw_videos") / participant_id
        if pdir.exists() and not any(pdir.iterdir()):
            pdir.rmdir()
        if removed_videos:
            store.load()
            store.event("raw_videos_deleted", ",".join(sorted(removed_videos)))
            store.save()
    return res


def list_participant_folders(cfg: dict) -> list[str]:
    import re
    root = resolve_path(cfg, "raw_videos")
    if not root.exists():
        return []
    pat = re.compile(cfg["ids"]["participant_pattern"])
    return sorted(p.name for p in root.iterdir() if p.is_dir() and pat.fullmatch(p.name))
