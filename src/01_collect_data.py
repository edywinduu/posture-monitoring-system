"""Mode A — Akuisisi data langsung menggunakan webcam berbasis OpenCV.

Alur sesi:
1. Masukkan/pilih participant_id (mis. P001) dan session_id (mis. S001).
2. Pastikan webcam tersedia dan dapat dibuka.
3. Fase kalibrasi postur netral/tegak selama 30 detik (disimpan terpisah dari sampel berlabel).
4. Rekam empat kelas secara terpisah: tegak, kepala_maju, membungkuk, miring.
5. Kontrol interaktif selama sesi:
   - [SPACE] : Mulai segmen / Jeda (pause) / Lanjutkan (resume)
   - [R]     : Ulangi segmen aktif atau pilih kelas (1..4 / C) untuk diulang
   - [1..4]  : Pilih kelas (1=tegak, 2=kepala_maju, 3=membungkuk, 4=miring) saat siap/ringkasan
   - [C]     : Ulangi kalibrasi saat berada di layar ringkasan/siap
   - [F]     : Finalisasi sesi (hanya aktif di layar ringkasan setelah semua kelas & kalibrasi selesai)
   - [Q/ESC] : Batalkan sesi (sesi ditandai cancelled dan tidak pernah masuk dataset final)

Seluruh hasil sementara ditulis ke ``data/staging/<PID>/<SID>/``. Dataset final
di ``data/processed_csv/`` hanya diperbarui apabila pengguna menekan [F] pada
ringkasan akhir dan sesi lulus validasi.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.config import ConfigError, load_config, override  # noqa: E402
from utils.drawing import (  # noqa: E402
    COLOR_ACCENT,
    COLOR_BAD,
    COLOR_INFO,
    COLOR_MUTED,
    COLOR_OK,
    COLOR_WARN,
    draw_panel,
    draw_progress_bar,
    format_feature_lines,
    prepare_display_frame,
)
from utils.geometry import compute_features_cfg  # noqa: E402
from utils.schema import (  # noqa: E402
    CLASSES,
    PHASE_CALIBRATION,
    PHASE_SAMPLE,
    SOURCE_WEBCAM,
    VALID_COHORTS,
)
from utils.session import (  # noqa: E402
    STATUS_STAGED,
    SessionError,
    SessionStore,
    check_staged_session,
    ensure_default_participant_meta,
    finalize_session,
    load_participant_meta,
    rel,
    save_participant_meta,
    validate_ids,
)
from utils.video_processing import (  # noqa: E402
    FrameSampler,
    SegmentMeta,
    SegmentRecorder,
    segment_stats,
)


def derive_session_seed(base_seed: int, participant_id: str, session_id: str) -> int:
    """Menurunkan seed deterministik per sesi dari base_seed + ID partisipan/sesi."""
    digest = hashlib.sha256(f"{int(base_seed)}:{participant_id}:{session_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def compute_class_order(classes: Sequence[str], seed: int | None, randomize: bool = True) -> list[str]:
    """Menghasilkan urutan kelas per sesi (acak deterministik dengan seed bila randomize=True)."""
    order = list(classes)
    if randomize and seed is not None:
        rng = random.Random(int(seed))
        rng.shuffle(order)
    return order


@dataclass
class StepTarget:
    phase: str          # PHASE_CALIBRATION | PHASE_SAMPLE
    label: str          # "" untuk kalibrasi, atau nama kelas
    target_seconds: float
    condition_tag: str = ""
    sub_index: int = 1
    total_subs: int = 1

    @property
    def title(self) -> str:
        if self.phase == PHASE_CALIBRATION:
            return "KALIBRASI NETRAL/TEGAK"
        sub_txt = f" (segmen {self.sub_index}/{self.total_subs})" if self.total_subs > 1 else ""
        cond_txt = f" [{self.condition_tag}]" if self.condition_tag else ""
        return f"KELAS: {self.label}{sub_txt}{cond_txt}"


def _build_segment_name(step: StepTarget, attempt: int) -> str:
    if step.phase == PHASE_CALIBRATION:
        base = f"webcam_calibration_t{attempt}"
    elif step.total_subs > 1:
        base = f"webcam_{step.label}_t{attempt}_s{step.sub_index}"
    else:
        base = f"webcam_{step.label}_t{attempt}"
    if step.condition_tag:
        return f"{base}_{step.condition_tag}"
    return base


class WebcamCollector:
    """Mesin status pengumpulan data Mode A (dapat diuji tanpa jendela GUI)."""

    def __init__(
        self,
        cfg: dict,
        participant_id: str,
        session_id: str,
        estimator_factory: Callable[[], object] | None = None,
        overwrite: bool = False,
        headless: bool = False,
        cohort: str | None = None,
        seed: int | None = None,
        condition_tag: str = "",
        sub_conditions: Sequence[str] | None = None,
        participant_meta: dict[str, Any] | None = None,
    ):
        self.cfg = cfg
        self.pid = participant_id
        self.sid = session_id
        self.headless = headless
        self.condition_tag = condition_tag
        self.sub_conditions = list(sub_conditions) if sub_conditions else None
        if estimator_factory is None:
            from utils.pose_estimator import MediaPipePoseEstimator

            self.estimator_factory = lambda: MediaPipePoseEstimator(cfg)
        else:
            self.estimator_factory = estimator_factory

        wc = cfg.get("webcam", {})
        randomize = bool(wc.get("randomize_class_order", True))
        if seed is not None:
            self.seed = int(seed)
        elif randomize:
            base_seed = int(wc.get("class_order_seed", 42))
            self.seed = derive_session_seed(base_seed, participant_id, session_id)
        else:
            self.seed = None
        self.class_order = compute_class_order(CLASSES, self.seed, randomize=randomize or (seed is not None))

        if participant_meta is not None:
            save_participant_meta(cfg, participant_id, participant_meta)
        elif headless and load_participant_meta(cfg, participant_id) is None:
            ensure_default_participant_meta(cfg, participant_id, consent_given=True)

        self.store = SessionStore(cfg, participant_id, session_id, cohort=cohort)
        self.store.create(
            SOURCE_WEBCAM,
            overwrite=overwrite,
            cohort=self.store.cohort,
            class_order=self.class_order,
            class_order_seed=self.seed,
        )
        self.cal_target_s = float(cfg["durations"]["calibration_seconds"])
        self.cls_target_s = float(cfg["durations"]["class_target_seconds"])
        self.target_fps = float(cfg["processing"]["target_fps"])
        self.vis_thr = float(cfg["landmarks"]["visibility_threshold"])
        self.mirror = bool(wc["mirror_display"])
        self.countdown_s = float(wc.get("countdown_seconds", 0.0))

    def build_steps(self) -> list[StepTarget]:
        steps = [StepTarget(PHASE_CALIBRATION, "", self.cal_target_s, condition_tag=self.condition_tag)]
        for cls in self.class_order:
            if self.sub_conditions and len(self.sub_conditions) > 1:
                n_sub = len(self.sub_conditions)
                sub_dur = round(self.cls_target_s / n_sub, 3)
                for idx, tag in enumerate(self.sub_conditions, start=1):
                    steps.append(
                        StepTarget(PHASE_SAMPLE, cls, sub_dur, condition_tag=tag, sub_index=idx, total_subs=n_sub)
                    )
            else:
                tag = self.sub_conditions[0] if self.sub_conditions else self.condition_tag
                steps.append(StepTarget(PHASE_SAMPLE, cls, self.cls_target_s, condition_tag=tag))
        return steps

    def _next_pending_step(self) -> StepTarget | None:
        m = self.store.manifest
        if m["calibration"].get("status") != "passed":
            return StepTarget(PHASE_CALIBRATION, "", self.cal_target_s, condition_tag=self.condition_tag)
        for cls in self.class_order:
            entry = m["classes"][cls]
            if self.sub_conditions and len(self.sub_conditions) > 1:
                recorded_segs = len(entry.get("segments", [])) if entry.get("status") == "recorded" else 0
                n_sub = len(self.sub_conditions)
                if recorded_segs < n_sub:
                    idx = recorded_segs + 1
                    sub_dur = round(self.cls_target_s / n_sub, 3)
                    return StepTarget(
                        PHASE_SAMPLE, cls, sub_dur, condition_tag=self.sub_conditions[idx - 1],
                        sub_index=idx, total_subs=n_sub
                    )
            elif entry.get("status") != "recorded":
                tag = self.sub_conditions[0] if self.sub_conditions else self.condition_tag
                return StepTarget(PHASE_SAMPLE, cls, self.cls_target_s, condition_tag=tag)
        return None

    def record_segment_from_iter(
        self,
        step: StepTarget,
        frame_iter,
    ) -> dict:
        """Merekam satu segmen dari iterator ``(frame_bgr, elapsed_s, action)``.

        ``action`` per langkah dapat berupa ``None``, ``"pause"``, ``"resume"``,
        ``"restart"``, atau ``"cancel"``. Dipakai baik oleh loop webcam maupun
        unit test otomatis.
        """
        m = self.store.manifest
        if step.phase == PHASE_CALIBRATION:
            attempt = int(m["calibration"].get("attempts", 0)) + 1
        else:
            base_att = int(m["classes"][step.label].get("attempts", 0))
            attempt = base_att if (step.total_subs > 1 and step.sub_index > 1 and base_att > 0) else base_att + 1
        seg_name = _build_segment_name(step, attempt)

        meta = SegmentMeta(
            self.pid,
            self.sid,
            step.label,
            step.phase,
            SOURCE_WEBCAM,
            "",
            seg_name,
            cohort=self.store.cohort,
            condition_tag=step.condition_tag,
        )
        rec = SegmentRecorder(self.cfg, meta, self.estimator_factory())
        sampler = FrameSampler(self.target_fps)
        paused = False
        active_elapsed = 0.0
        last_wall: float | None = None
        frame_idx = 0

        try:
            for item in frame_iter:
                frame_bgr, wall_s, action = item
                if action == "cancel":
                    self.store.purge()
                    return {"outcome": "cancelled"}
                if action == "restart":
                    if step.phase == PHASE_SAMPLE:
                        self.store.discard_class(step.label)
                    self.store.event("segment_restarted", seg_name)
                    self.store.save()
                    return {"outcome": "restart"}
                if action == "pause" and not paused:
                    paused = True
                    last_wall = None
                    self.store.event("segment_paused", seg_name)
                    continue
                if action == "resume" and paused:
                    paused = False
                    last_wall = float(wall_s)
                    self.store.event("segment_resumed", seg_name)
                    continue
                if paused:
                    continue

                if last_wall is None:
                    dt = 0.0
                else:
                    dt = max(0.0, float(wall_s) - last_wall)
                last_wall = float(wall_s)
                active_elapsed += dt

                rec.n_read += 1
                if sampler.accept(active_elapsed):
                    rec.process(frame_bgr, frame_idx, active_elapsed)
                frame_idx += 1

                if active_elapsed + 1e-9 >= step.target_seconds:
                    break
        finally:
            rec.close()

        df = rec.to_dataframe()
        stats = segment_stats(df, rec.n_read, active_elapsed)
        if step.phase == PHASE_CALIBRATION:
            cal_res = self.store.save_calibration(df, stats, seg_name, "", condition_tag=step.condition_tag)
            return {"outcome": "saved", "calibration": cal_res, "stats": stats}
        append = step.total_subs > 1 and step.sub_index > 1
        self.store.save_class(
            step.label, df, stats, seg_name, "", condition_tag=step.condition_tag, append=append
        )
        return {"outcome": "saved", "stats": stats}

    def stage_and_validate(self):
        """Menandai sesi sebagai staged dan menjalankan pemeriksaan kelengkapan."""
        self.store.mark(STATUS_STAGED)
        return check_staged_session(self.cfg, self.store)

    def confirm_and_finalize(self):
        """Memfinalisasi sesi staging ke dataset final bila lulus validasi."""
        if self.store.status not in (STATUS_STAGED, "validation_failed"):
            self.store.mark(STATUS_STAGED)
        return finalize_session(self.cfg, self.pid, self.sid, rebuild=True)


def _open_webcam(cfg: dict) -> cv2.VideoCapture:
    wc = cfg["webcam"]
    idx = int(wc["camera_index"])
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        raise RuntimeError(
            f"Webcam index {idx} tidak tersedia atau tidak dapat dibuka. "
            "Periksa koneksi kamera, izin privasi Windows, atau ubah webcam.camera_index di config/settings.yaml."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(wc["frame_width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(wc["frame_height"]))
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(f"Webcam index {idx} terbuka tetapi gagal membaca frame pertama.")
    return cap


def _prompt_ids_interactive(cfg: dict, pid: str | None, sid: str | None) -> tuple[str, str]:
    default_sid = cfg.get("ids", {}).get("default_session", "S001")
    while not pid:
        val = input("Masukkan participant_id (format P001, bukan nama pribadi): ").strip()
        if val:
            pid = val
    if not sid:
        val = input(f"Masukkan session_id [default {default_sid}]: ").strip()
        sid = val or default_sid
    validate_ids(cfg, pid, sid)
    return pid, sid


def _prompt_participant_meta_interactive(cfg: dict, pid: str, existing: dict | None = None) -> dict[str, Any]:
    """Input singkat metadata ergonomis partisipan (tanpa PII) & persetujuan (consent)."""
    defaults = dict(
        cfg.get("participant_meta", {}).get(
            "defaults",
            {
                "jenis_kursi": "kursi_kerja",
                "tinggi_layar_relatif": "sejajar",
                "posisi_duduk": "meja_kerja",
                "model_laptop": "laptop_standar",
            },
        )
    )
    if existing:
        defaults.update(existing)
    tinggi_opts = list(cfg.get("participant_meta", {}).get("tinggi_layar_options", ["rendah", "sejajar", "tinggi"]))
    print(f"\n--- Metadata Ergonomis Partisipan {pid} (Tanpa PII / Nama Pribadi) ---")
    kursi = input(f"Jenis kursi [{defaults['jenis_kursi']}]: ").strip() or defaults["jenis_kursi"]
    while True:
        tinggi = (
            input(f"Tinggi layar relatif ({'/'.join(tinggi_opts)}) [{defaults['tinggi_layar_relatif']}]: ").strip()
            or defaults["tinggi_layar_relatif"]
        )
        if tinggi in tinggi_opts:
            break
        print(f"Pilihan tidak valid. Gunakan salah satu: {tinggi_opts}")
    posisi = input(f"Posisi duduk [{defaults['posisi_duduk']}]: ").strip() or defaults["posisi_duduk"]
    laptop = input(f"Model/ukuran laptop [{defaults['model_laptop']}]: ").strip() or defaults["model_laptop"]
    consent_str = input("Apakah partisipan telah menyetujui informed consent? (y/n): ").strip().lower()
    consent = consent_str in ("y", "yes", "ya", "true", "1")
    return {
        "jenis_kursi": kursi,
        "tinggi_layar_relatif": tinggi,
        "posisi_duduk": posisi,
        "consent_given": consent,
        "model_laptop": laptop,
    }


def _parse_meta_arg(meta_arg: str | None) -> dict[str, Any] | None:
    if not meta_arg:
        return None
    p = Path(meta_arg)
    if p.exists() and p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(meta_arg)


def run_interactive_webcam(
    cfg: dict,
    participant_id: str,
    session_id: str,
    overwrite: bool = False,
    cohort: str = "dev",
    seed: int | None = None,
    condition_tag: str = "",
    sub_conditions: Sequence[str] | None = None,
    participant_meta: dict[str, Any] | None = None,
) -> int:
    """Menjalankan antarmuka OpenCV Mode A secara interaktif."""
    if participant_meta is None:
        existing_meta = load_participant_meta(cfg, participant_id)
        if existing_meta is None or existing_meta.get("consent_given") is not True:
            participant_meta = _prompt_participant_meta_interactive(cfg, participant_id, existing=existing_meta)
        else:
            participant_meta = existing_meta
    save_participant_meta(cfg, participant_id, participant_meta)
    if participant_meta.get("consent_given") is not True:
        print(
            f"[ERROR CONSENT] Partisipan {participant_id} belum menyetujui informed consent (consent_given != true). "
            "Akuisisi dibatalkan.",
            file=sys.stderr,
        )
        return 1

    cap = _open_webcam(cfg)
    collector = WebcamCollector(
        cfg,
        participant_id,
        session_id,
        overwrite=overwrite,
        cohort=cohort,
        seed=seed,
        condition_tag=condition_tag,
        sub_conditions=sub_conditions,
        participant_meta=participant_meta,
    )
    win = f"Akuisisi Postur Laptop - {participant_id}/{session_id}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    preview_est = collector.estimator_factory()
    current_step = collector._next_pending_step()

    try:
        while True:
            if current_step is not None:
                outcome = _run_step_ui(cap, collector, preview_est, current_step, win)
                if outcome == "cancelled":
                    collector.store.purge()
                    print(
                        f"[{participant_id}/{session_id}] Sesi dibatalkan oleh pengguna. "
                        "Seluruh data sementara partisipan/sesi ini telah dihapus bersih."
                    )
                    return 1
                if isinstance(outcome, StepTarget):
                    current_step = outcome
                    continue
                current_step = collector._next_pending_step()
                continue

            # Semua segmen sudah direkam -> tampilkan layar ringkasan & pemeriksaan kualitas
            rep = collector.stage_and_validate()
            choice = _run_summary_ui(cap, collector, preview_est, rep, win)
            if choice == "cancel":
                collector.store.purge()
                print(
                    f"[{participant_id}/{session_id}] Sesi dibatalkan pada layar ringkasan. "
                    "Seluruh data sementara partisipan/sesi ini telah dihapus bersih."
                )
                return 1
            if choice == "finalize":
                ok, final_rep, md_path = collector.confirm_and_finalize()
                print(final_rep.to_markdown())
                print(f"Laporan validasi disimpan di: {rel(md_path)}")
                if ok:
                    print(f"[{participant_id}/{session_id}] Sesi BERHASIL difinalisasi ke data/processed_csv/.")
                    return 0
                print(
                    f"[{participant_id}/{session_id}] Finalisasi GAGAL. "
                    "Anda dapat mengulang kelas yang bermasalah atau memperbaiki sesi."
                )
                current_step = collector._next_pending_step()
                continue
            if isinstance(choice, StepTarget):
                if choice.phase == PHASE_SAMPLE:
                    collector.store.discard_class(choice.label)
                current_step = choice
    except KeyboardInterrupt:
        collector.store.purge()
        print(
            f"\n[{participant_id}/{session_id}] Dihentikan mendadak (KeyboardInterrupt). "
            "Data sesi yang belum dilanjutkan telah dihapus bersih."
        )
        return 1
    finally:
        preview_est.close()
        cap.release()
        cv2.destroyAllWindows()


def _run_step_ui(
    cap: cv2.VideoCapture,
    collector: WebcamCollector,
    preview_est,
    step: StepTarget,
    win: str,
):
    """Menjalankan pratinjau SIAP -> COUNTDOWN -> PEREKAMAN untuk satu segmen."""
    state = "ready"  # ready | countdown | recording | paused
    countdown_start = 0.0
    rec: SegmentRecorder | None = None
    sampler = FrameSampler(collector.target_fps)
    active_elapsed = 0.0
    last_wall: float | None = None
    frame_idx = 0
    seg_name = ""

    def _start_recorder():
        nonlocal rec, sampler, active_elapsed, last_wall, frame_idx, seg_name
        m = collector.store.manifest
        if step.phase == PHASE_CALIBRATION:
            att = int(m["calibration"].get("attempts", 0)) + 1
        else:
            base_att = int(m["classes"][step.label].get("attempts", 0))
            att = base_att if (step.total_subs > 1 and step.sub_index > 1 and base_att > 0) else base_att + 1
        seg_name = _build_segment_name(step, att)
        meta = SegmentMeta(
            collector.pid,
            collector.sid,
            step.label,
            step.phase,
            SOURCE_WEBCAM,
            "",
            seg_name,
            cohort=collector.store.cohort,
            condition_tag=step.condition_tag,
        )
        if rec is not None:
            rec.close()
        rec = SegmentRecorder(collector.cfg, meta, collector.estimator_factory())
        sampler = FrameSampler(collector.target_fps)
        active_elapsed = 0.0
        last_wall = time.monotonic()
        frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Aliran webcam terputus saat perekaman.")
            now = time.monotonic()
            h, w = frame.shape[:2]

            if state in ("ready", "countdown", "paused"):
                lm = preview_est.detect(frame, int(round(now * 1000)))
                fres = compute_features_cfg(lm, w, h, collector.cfg)
            else:
                assert rec is not None
                dt = 0.0 if last_wall is None else max(0.0, now - last_wall)
                last_wall = now
                active_elapsed += dt
                rec.n_read += 1
                if sampler.accept(active_elapsed):
                    _, fres, lm = rec.process(frame, frame_idx, active_elapsed)
                else:
                    lm = preview_est.detect(frame, int(round(now * 1000)))
                    fres = compute_features_cfg(lm, w, h, collector.cfg)
                frame_idx += 1

            canvas = prepare_display_frame(frame, lm, vis_threshold=collector.vis_thr, mirror_display=collector.mirror)
            status_lines = [
                (f"Partisipan: {collector.pid} | Sesi: {collector.sid} | Kohort: {collector.store.cohort}", COLOR_INFO),
                (f"Urutan Kelas Sesi (seed={collector.seed}): {' -> '.join(collector.class_order)}", COLOR_MUTED),
                (f"Tahap: {step.title}", COLOR_ACCENT),
            ]
            if state == "ready":
                status_lines.append(("Status: SIAP - Tekan [SPACE] untuk mulai", COLOR_OK))
                status_lines.append(("[1..4] Pilih kelas | [C] Kalibrasi | [Q/ESC] Batal sesi", COLOR_MUTED))
            elif state == "countdown":
                rem = max(0.0, collector.countdown_s - (now - countdown_start))
                status_lines.append((f"Mulai dalam {rem:.1f} detik...", COLOR_WARN))
                if rem <= 0.0:
                    _start_recorder()
                    state = "recording"
            elif state == "recording":
                n_proc = len(rec.rows) if rec else 0
                n_val = sum(r["is_valid_frame"] for r in rec.rows) if rec else 0
                status_lines.append(
                    (f"MEREKAM: {active_elapsed:.1f}s / {step.target_seconds:.1f}s", COLOR_OK)
                )
                status_lines.append(
                    (f"Frame diterima (valid/diproses): {n_val}/{n_proc} (dibaca: {rec.n_read if rec else 0})", COLOR_INFO)
                )
                status_lines.append(("[SPACE] Jeda | [R] Ulangi segmen ini | [Q/ESC] Batal sesi", COLOR_MUTED))
                draw_progress_bar(
                    canvas,
                    16,
                    h - 42,
                    w - 32,
                    24,
                    active_elapsed / step.target_seconds,
                    COLOR_OK if fres.is_valid_frame else COLOR_WARN,
                    f"{step.title}: {active_elapsed:.1f}s / {step.target_seconds:.1f}s",
                )
            elif state == "paused":
                status_lines.append((f"DIJEDA pada {active_elapsed:.1f}s / {step.target_seconds:.1f}s", COLOR_WARN))
                status_lines.append(("[SPACE] Lanjutkan | [R] Ulangi segmen | [Q/ESC] Batal sesi", COLOR_MUTED))

            y_next = draw_panel(canvas, 16, 16, min(620, w - 32), status_lines, title="AKUISISI DATA POSTUR (MODE A)")
            draw_panel(canvas, 16, y_next, min(620, w - 32), format_feature_lines(fres), title="Kualitas Landmark & Fitur Mentah")
            cv2.imshow(win, canvas)

            if state == "recording" and active_elapsed + 1e-9 >= step.target_seconds:
                assert rec is not None
                df = rec.to_dataframe()
                stats = segment_stats(df, rec.n_read, active_elapsed)
                if step.phase == PHASE_CALIBRATION:
                    cal_res = collector.store.save_calibration(
                        df, stats, seg_name, "", condition_tag=step.condition_tag
                    )
                    if not cal_res.passed:
                        print(f"[KALIBRASI GAGAL] {'; '.join(cal_res.reasons)} — silakan ulangi kalibrasi.")
                else:
                    append = step.total_subs > 1 and step.sub_index > 1
                    collector.store.save_class(
                        step.label, df, stats, seg_name, "", condition_tag=step.condition_tag, append=append
                    )
                return "completed"

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                return "cancelled"
            if key == ord(" "):
                if state == "ready":
                    if collector.countdown_s > 0:
                        countdown_start = time.monotonic()
                        state = "countdown"
                    else:
                        _start_recorder()
                        state = "recording"
                elif state == "recording":
                    state = "paused"
                    last_wall = None
                    collector.store.event("segment_paused", seg_name)
                elif state == "paused":
                    state = "recording"
                    last_wall = time.monotonic()
                    collector.store.event("segment_resumed", seg_name)
            elif key in (ord("r"), ord("R")) and state in ("recording", "paused"):
                if step.phase == PHASE_SAMPLE:
                    collector.store.discard_class(step.label)
                collector.store.event("segment_restarted", seg_name)
                collector.store.save()
                state = "ready"
            elif state == "ready" and key in (ord("c"), ord("C")):
                return StepTarget(PHASE_CALIBRATION, "", collector.cal_target_s, condition_tag=collector.condition_tag)
            elif state == "ready" and key in (ord("1"), ord("2"), ord("3"), ord("4")):
                cls = CLASSES[key - ord("1")]
                return StepTarget(PHASE_SAMPLE, cls, collector.cls_target_s, condition_tag=collector.condition_tag)
    finally:
        if rec is not None:
            rec.close()


def _run_summary_ui(
    cap: cv2.VideoCapture,
    collector: WebcamCollector,
    preview_est,
    rep,
    win: str,
):
    """Menampilkan ringkasan kelengkapan & kualitas sesi sebelum finalisasi."""
    m = collector.store.manifest
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Aliran webcam terputus pada layar ringkasan.")
        now = time.monotonic()
        h, w = frame.shape[:2]
        lm = preview_est.detect(frame, int(round(now * 1000)))
        canvas = prepare_display_frame(frame, lm, vis_threshold=collector.vis_thr, mirror_display=collector.mirror)

        cal = m.get("calibration", {})
        lines: list[tuple[str, tuple[int, int, int]]] = [
            (
                f"Status Pemeriksaan Sesi: {'LULUS (SIAP FINALISASI)' if rep.passed else 'BELUM LULUS'}",
                COLOR_OK if rep.passed else COLOR_BAD,
            ),
            (
                f"[C] Kalibrasi: {cal.get('status')} | valid={cal.get('frames_valid', 0)}/{cal.get('frames_processed', 0)} "
                f"| dur={cal.get('actual_duration_seconds', 0):.1f}s (percobaan {cal.get('attempts', 0)})",
                COLOR_OK if cal.get("status") == "passed" else COLOR_BAD,
            ),
        ]
        for idx, cls in enumerate(CLASSES, start=1):
            c = m["classes"].get(cls, {})
            st = c.get("status")
            v = c.get("frames_valid", 0)
            p = c.get("frames_processed", 0)
            dur = c.get("actual_duration_seconds", 0.0)
            col = COLOR_OK if st == "recorded" and v >= int(collector.cfg["validation"]["min_valid_frames_per_class"]) else COLOR_WARN
            lines.append(
                (f"[{idx}] {cls:<12}: status={st} | valid={v}/{p} | dur={dur:.1f}s (percobaan {c.get('attempts', 0)})", col)
            )
        for err in rep.errors[:4]:
            lines.append((f"ERR: {err.message[:72]}", COLOR_BAD))
        lines.append(("", COLOR_MUTED))
        lines.append(("[F] Konfirmasi & Finalisasi Dataset | [1..4] Ulangi Kelas | [C] Ulangi Kalibrasi | [Q/ESC] Batal Sesi", COLOR_ACCENT))

        draw_panel(canvas, 16, 16, min(760, w - 32), lines, title=f"RINGKASAN SESI {collector.pid}/{collector.sid}")
        cv2.imshow(win, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            return "cancel"
        if key in (ord("f"), ord("F")):
            return "finalize"
        if key in (ord("c"), ord("C")):
            return StepTarget(PHASE_CALIBRATION, "", collector.cal_target_s, condition_tag=collector.condition_tag)
        if key in (ord("1"), ord("2"), ord("3"), ord("4")):
            cls = CLASSES[key - ord("1")]
            return StepTarget(PHASE_SAMPLE, cls, collector.cls_target_s, condition_tag=collector.condition_tag)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mode A: Akuisisi data postur langsung melalui webcam (OpenCV + MediaPipe Pose).")
    p.add_argument("--participant", "-p", default=None, help="participant_id pseudonim (mis. P001).")
    p.add_argument("--session", "-s", default=None, help="session_id (mis. S001).")
    p.add_argument(
        "--cohort",
        choices=list(VALID_COHORTS),
        default="dev",
        help="Kohort partisipan: 'dev' atau 'holdout' (default: dev).",
    )
    p.add_argument("--seed", type=int, default=None, help="Seed pengacakan urutan kelas Mode A.")
    p.add_argument(
        "--condition-tag",
        default="",
        help="Tag kondisi rekaman dari settings.yaml (mis. jarak_dekat, cahaya_normal; default: '').",
    )
    p.add_argument(
        "--sub-conditions",
        nargs="+",
        default=None,
        help="Opsional: bagi setiap kelas menjadi beberapa sub-segmen berlabel kondisi (mis. jarak_dekat jarak_sedang).",
    )
    p.add_argument(
        "--meta",
        default=None,
        help="Opsional: path ke file JSON atau string JSON berisi participant_meta.json "
        "(jenis_kursi, tinggi_layar_relatif, posisi_duduk, consent_given, model_laptop).",
    )
    p.add_argument("--config", "-c", default=None, help="Path ke config/settings.yaml.")
    p.add_argument("--camera", type=int, default=None, help="Override indeks kamera webcam.")
    p.add_argument("--overwrite", action="store_true", help="Timpa sesi dengan ID yang sama secara terkontrol.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.camera is not None:
            cfg = override(cfg, {"webcam": {"camera_index": int(args.camera)}})
        pmeta = _parse_meta_arg(args.meta)
        pid, sid = _prompt_ids_interactive(cfg, args.participant, args.session)
        return run_interactive_webcam(
            cfg,
            pid,
            sid,
            overwrite=args.overwrite,
            cohort=args.cohort,
            seed=args.seed,
            condition_tag=args.condition_tag,
            sub_conditions=args.sub_conditions,
            participant_meta=pmeta,
        )
    except (ConfigError, SessionError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
