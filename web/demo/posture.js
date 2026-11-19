/**
 * Logika postur (tanpa UI) untuk web demo klasifikasi.
 *
 * Rumus fitur, kalibrasi, dan baseline aturan disalin dari sumber berikut supaya
 * hasilnya sama dengan data latih:
 *   - fitur geometris  : web/app.js computeFeatures()  == utils/geometry.py
 *   - kalibrasi        : web/app.js computeCalibrationReference() == utils/calibration.py
 *   - baseline aturan  : utils/classification.py RuleBasedPostureClassifier
 *   - ambang & durasi  : config/settings.yaml
 * Kalau salah satu sumber di atas berubah, sesuaikan juga file ini.
 */

export const CLASSES = ["tegak", "kepala_maju", "membungkuk", "miring"];

export const CLASS_INFO = {
  tegak:       { name: "Tegak",       tip: "Pertahankan. Bahu rileks, pandangan lurus ke layar." },
  kepala_maju: { name: "Kepala maju", tip: "Tarik dagu sedikit ke belakang, jauhkan wajah dari layar." },
  membungkuk:  { name: "Membungkuk",  tip: "Tegakkan punggung dan tarik bahu ke belakang pelan-pelan." },
  miring:      { name: "Miring",      tip: "Ratakan bahu dan duduk di tengah kursi." },
};

export const FEATURE_NAMES = [
  "nose_shoulder_vdist_norm",
  "nose_shoulder_hoffset_norm",
  "ear_shoulder_width_ratio",
  "shoulder_angle_deg",
  "ear_shoulder_vdist_norm",
];

const EAR_FEATURES = ["ear_shoulder_width_ratio", "ear_shoulder_vdist_norm"];

export const CALIBRATION_METHODS = {
  nose_shoulder_vdist_norm: "ratio",
  nose_shoulder_hoffset_norm: "difference",
  ear_shoulder_width_ratio: "ratio",
  shoulder_angle_deg: "difference",
  ear_shoulder_vdist_norm: "difference",
};

/* Nilai default = config/settings.yaml. Server demo menimpanya lewat /api/demo/models. */
export const CONFIG = {
  landmarks: { visibility_threshold: 0.5, require_ears: true, min_shoulder_width_px: 30.0, in_frame_margin: 0.0 },
  target_fps: 15.0,
  // Demo: kalibrasi 10 detik (permintaan tim). Data latih memakai 30 detik (settings.yaml),
  // tapi acuannya tetap median per fitur, jadi caranya sama.
  calibration_seconds: 10.0,
  calibration: {
    min_valid_frames: 150,
    min_valid_ratio: 0.70,
    ratio_min_reference: 0.10,
    max_mad: {
      nose_shoulder_vdist_norm: 0.10,
      nose_shoulder_hoffset_norm: 0.10,
      ear_shoulder_width_ratio: 0.10,
      shoulder_angle_deg: 4.0,
      ear_shoulder_vdist_norm: 0.10,
    },
  },
  rule_based_calibrated: {
    miring_min_abs_angle_deg: 3.5,
    miring_min_abs_hoffset_norm: 0.09,
    membungkuk_max_vdist_norm: 0.71,
    membungkuk_max_ear_vdist_norm: -0.105,
    kepala_maju_max_vdist_norm: 0.90,
    kepala_maju_min_ear_width_ratio: 1.04,
  },
};

/* Indeks landmark MediaPipe Pose yang dipakai penelitian. */
export const LANDMARK_INDEX = { NOSE: 0, LEFT_EAR: 7, RIGHT_EAR: 8, LEFT_SHOULDER: 11, RIGHT_SHOULDER: 12 };

/* 13 landmark kepala-bahu (indeks 0..12), sama dengan gambar di web perekaman (web/app.js). */
export const UPPER_BODY_NAMES = [
  "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER", "RIGHT_EYE_INNER", "RIGHT_EYE",
  "RIGHT_EYE_OUTER", "LEFT_EAR", "RIGHT_EAR", "MOUTH_LEFT", "MOUTH_RIGHT", "LEFT_SHOULDER", "RIGHT_SHOULDER",
];
export const UPPER_BODY_CONNECTIONS = [
  ["LEFT_SHOULDER", "RIGHT_SHOULDER"], ["LEFT_EAR", "RIGHT_EAR"],
  ["NOSE", "LEFT_EAR"], ["NOSE", "RIGHT_EAR"],
  ["NOSE", "LEFT_EYE_INNER"], ["LEFT_EYE_INNER", "LEFT_EYE"], ["LEFT_EYE", "LEFT_EYE_OUTER"], ["LEFT_EYE_OUTER", "LEFT_EAR"],
  ["NOSE", "RIGHT_EYE_INNER"], ["RIGHT_EYE_INNER", "RIGHT_EYE"], ["RIGHT_EYE", "RIGHT_EYE_OUTER"], ["RIGHT_EYE_OUTER", "RIGHT_EAR"],
  ["MOUTH_LEFT", "MOUTH_RIGHT"],
];
export const CORE_CONNECTIONS = new Set(["LEFT_SHOULDER|RIGHT_SHOULDER", "LEFT_EAR|RIGHT_EAR", "NOSE|LEFT_EAR", "NOSE|RIGHT_EAR"]);

/** Peta lengkap 13 titik untuk digambar (bukan untuk fitur). */
export function landmarksToDrawMap(landmarks) {
  if (!landmarks) return null;
  const out = {};
  UPPER_BODY_NAMES.forEach((name, idx) => {
    const p = landmarks[idx];
    if (p) out[name] = { x: p.x, y: p.y, visibility: p.visibility ?? 0 };
  });
  return out;
}

/** Kalimat petunjuk dari alasan frame ditolak. */
export function framingHint(reasons) {
  if (!reasons || !reasons.length) return "";
  const r = reasons.join(" ");
  if (r.includes("no_pose_detected")) return "Tubuh belum terdeteksi. Duduk di depan kamera.";
  if (/SHOULDER/.test(r)) return "Kedua bahu belum terlihat. Mundur sedikit atau turunkan layar laptop.";
  if (/EAR/.test(r)) return "Telinga belum terlihat jelas. Hadap lurus ke layar dan rapikan rambut di samping telinga.";
  if (/NOSE/.test(r)) return "Wajah belum terlihat jelas. Hadap lurus ke kamera.";
  if (r.includes("shoulder_width_too_small")) return "Terlalu jauh dari kamera. Maju sedikit.";
  return "Posisi belum terbaca jelas. Pastikan kepala dan kedua bahu masuk ke kamera.";
}

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

export function landmarksToMap(landmarks) {
  if (!landmarks) return null;
  const out = {};
  for (const [name, idx] of Object.entries(LANDMARK_INDEX)) {
    const p = landmarks[idx];
    if (p) out[name] = { x: p.x, y: p.y, visibility: p.visibility ?? 0 };
  }
  return out;
}

function landmarkOk(map, name, visThr, margin) {
  const p = map[name];
  if (!p || !isNum(p.x) || !isNum(p.y)) return `missing:${name}`;
  if (!isNum(p.visibility) || p.visibility < visThr) return `low_visibility:${name}`;
  if (!(p.x >= -margin && p.x <= 1 + margin && p.y >= -margin && p.y <= 1 + margin)) return `out_of_frame:${name}`;
  return null;
}

/** Lima fitur geometris mentah dari satu frame (identik dengan web/app.js). */
export function computeFeatures(map, W, H, cfg = CONFIG) {
  const feats = {};
  for (const f of FEATURE_NAMES) feats[f] = NaN;
  if (!map) return { features: feats, valid: false, reasons: ["no_pose_detected"] };

  const { visibility_threshold: vis, require_ears, min_shoulder_width_px, in_frame_margin } = cfg.landmarks;
  const reasons = [];
  for (const n of ["NOSE", "LEFT_SHOULDER", "RIGHT_SHOULDER"]) {
    const why = landmarkOk(map, n, vis, in_frame_margin);
    if (why) reasons.push(why);
  }
  const earReasons = [];
  for (const n of ["LEFT_EAR", "RIGHT_EAR"]) {
    const why = landmarkOk(map, n, vis, in_frame_margin);
    if (why) earReasons.push(why);
  }
  const earsOk = earReasons.length === 0;
  if (require_ears) reasons.push(...earReasons);

  const px = (n) => (map[n] && isNum(map[n].x) && isNum(map[n].y) ? [map[n].x * W, map[n].y * H] : null);
  const nose = px("NOSE"), ls = px("LEFT_SHOULDER"), rs = px("RIGHT_SHOULDER"), le = px("LEFT_EAR"), re = px("RIGHT_EAR");

  if (ls && rs) {
    const sw = Math.hypot(rs[0] - ls[0], rs[1] - ls[1]);
    const smx = (ls[0] + rs[0]) / 2, smy = (ls[1] + rs[1]) / 2;
    if (sw < min_shoulder_width_px) reasons.push("shoulder_width_too_small");
    if (sw > 0) {
      const [a, b] = ls[0] <= rs[0] ? [ls, rs] : [rs, ls];
      feats.shoulder_angle_deg = (Math.atan2(a[1] - b[1], b[0] - a[0]) * 180) / Math.PI;
      if (nose) {
        feats.nose_shoulder_vdist_norm = (smy - nose[1]) / sw;
        feats.nose_shoulder_hoffset_norm = (nose[0] - smx) / sw;
      }
      if (le && re) {
        feats.ear_shoulder_width_ratio = Math.hypot(re[0] - le[0], re[1] - le[1]) / sw;
        feats.ear_shoulder_vdist_norm = (smy - (le[1] + re[1]) / 2) / sw;
      }
    }
  }
  if (!earsOk) for (const f of EAR_FEATURES) feats[f] = NaN;
  if (reasons.length === 0 && !FEATURE_NAMES.every((f) => isNum(feats[f]))) reasons.push("non_finite_feature");
  return { features: feats, valid: reasons.length === 0, reasons };
}

export function median(arr) {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/**
 * Referensi kalibrasi per pengguna: median + MAD dari frame tegak netral.
 * frames = [{ valid: bool, features: {...} }]
 */
export function computeCalibration(frames, cfg = CONFIG) {
  const cc = cfg.calibration;
  const valid = frames.filter((r) => r.valid);
  // Minimal frame disesuaikan dengan durasi demo: fps x durasi x rasio minimal (15 x 10 x 0.70 = 105).
  const minFrames = Math.min(cc.min_valid_frames, Math.floor(cfg.target_fps * cfg.calibration_seconds * cc.min_valid_ratio));
  const ratio = frames.length ? valid.length / frames.length : 0;
  const reasons = [];
  if (valid.length < minFrames) reasons.push(`Hanya ${valid.length} frame terbaca jelas (minimal ${minFrames}).`);
  if (ratio < cc.min_valid_ratio) reasons.push(`Tubuh sering tidak terlihat (${Math.round(ratio * 100)}% frame jelas, minimal ${Math.round(cc.min_valid_ratio * 100)}%).`);

  const reference = {}, mad = {};
  for (const f of FEATURE_NAMES) {
    const vals = valid.map((r) => r.features[f]).filter(isNum);
    if (!vals.length) { reference[f] = null; mad[f] = null; continue; }
    const ref = median(vals);
    reference[f] = ref;
    mad[f] = median(vals.map((v) => Math.abs(v - ref)));
    if (mad[f] > cc.max_mad[f]) reasons.push(`Badan masih banyak bergerak saat kalibrasi (${f}).`);
    if (CALIBRATION_METHODS[f] === "ratio" && Math.abs(ref) < cc.ratio_min_reference) reasons.push(`Referensi ${f} terlalu kecil.`);
  }
  const complete = FEATURE_NAMES.every((f) => isNum(reference[f]));
  if (!complete) reasons.push("Ada fitur yang tidak terbaca sama sekali.");
  return { passed: complete && reasons.length === 0, reasons, reference, mad, n_valid: valid.length, n_total: frames.length };
}

/** Fitur terkalibrasi: rasio (raw / ref) atau selisih (raw - ref). */
export function applyCalibration(features, reference) {
  const out = {};
  for (const f of FEATURE_NAMES) {
    const ref = reference[f];
    const raw = features[f];
    let v = NaN;
    if (isNum(ref) && isNum(raw)) v = CALIBRATION_METHODS[f] === "difference" ? raw - ref : raw / ref;
    out[`cal_${f}`] = isNum(v) ? v : NaN;
  }
  return out;
}

/** Baseline aturan ambang pada fitur terkalibrasi. Urutan: miring -> membungkuk -> kepala_maju -> tegak. */
export function ruleBasedPredict(cal, t = CONFIG.rule_based_calibrated) {
  const vdist = cal.cal_nose_shoulder_vdist_norm;
  const hoff = cal.cal_nose_shoulder_hoffset_norm;
  const earW = cal.cal_ear_shoulder_width_ratio;
  const ang = cal.cal_shoulder_angle_deg;
  const earV = cal.cal_ear_shoulder_vdist_norm;
  if (Math.abs(ang) >= t.miring_min_abs_angle_deg || Math.abs(hoff) >= t.miring_min_abs_hoffset_norm) return "miring";
  if (vdist <= t.membungkuk_max_vdist_norm || earV <= t.membungkuk_max_ear_vdist_norm) return "membungkuk";
  if (vdist <= t.kepala_maju_max_vdist_norm || earW >= t.kepala_maju_min_ear_width_ratio) return "kepala_maju";
  return "tegak";
}

/** Menghaluskan prediksi: rata-rata probabilitas di jendela waktu terakhir. */
export class Smoother {
  constructor(windowSeconds = 1.0) {
    this.window = windowSeconds;
    this.items = [];
  }
  push(t, proba) {
    this.items.push({ t, proba });
    while (this.items.length && t - this.items[0].t > this.window) this.items.shift();
  }
  reset() { this.items = []; }
  current() {
    if (!this.items.length) return null;
    const avg = Object.fromEntries(CLASSES.map((c) => [c, 0]));
    for (const it of this.items) for (const c of CLASSES) avg[c] += it.proba[c] || 0;
    for (const c of CLASSES) avg[c] /= this.items.length;
    const label = CLASSES.reduce((best, c) => (avg[c] > avg[best] ? c : best), CLASSES[0]);
    return { label, proba: avg };
  }
}

function generateSessionId() {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  const rand = Math.random().toString(36).slice(2, 10);
  return `ses_${Date.now()}_${rand}`;
}

/** Pelacak sesi pemantauan in-memory untuk metrik perilaku dan ekspor JSON. */
export class SessionTracker {
  constructor(classes = CLASSES) {
    this.classes = [...classes];
    this.reset();
  }

  reset() {
    this.sessionId = null;
    this.startTime = null;
    this.endTime = null;
    this.active = false;
    this.calibrationBaseline = null;
    this.startT = 0;
    this.bucketT = 0;
    this.bucketVotes = {};
    this.seconds = Object.fromEntries([...this.classes, "none"].map((c) => [c, 0]));
    this.timeline = [];
    this.totalTransitions = 0;
    this.lastClass = null;
    this.currentBadStreakSec = 0;
    this.maxConsecutiveBadPostureSec = 0;
    this.confidenceSum = 0;
    this.confidenceCount = 0;
    this.classConfidenceSum = Object.fromEntries(this.classes.map((c) => [c, 0]));
    this.classConfidenceCount = Object.fromEntries(this.classes.map((c) => [c, 0]));
  }

  startSession(calibrationBaseline = {}, tNow = performance.now() / 1000, nowDate = new Date()) {
    this.reset();
    this.sessionId = generateSessionId();
    this.startTime = nowDate.toISOString();
    this.calibrationBaseline = calibrationBaseline ? { ...calibrationBaseline } : {};
    this.active = true;
    this.startT = tNow;
    this.bucketT = tNow;
    return this.sessionId;
  }

  resumeTiming(tNow = performance.now() / 1000) {
    this.bucketVotes = {};
    this.bucketT = tNow;
  }

  _commitBucket(tNow) {
    const entries = Object.entries(this.bucketVotes);
    if (!entries.length) {
      this.bucketVotes = {};
      this.bucketT += 1;
      if (tNow - this.bucketT > 1) this.bucketT = tNow;
      return false;
    }
    const winner = entries.sort((a, b) => b[1] - a[1])[0][0];
    this.timeline.push(winner);
    this.seconds[winner] = (this.seconds[winner] || 0) + 1;

    if (winner !== "none") {
      if (this.lastClass !== null && this.lastClass !== winner) {
        this.totalTransitions += 1;
      }
      this.lastClass = winner;
    }

    if (winner !== "tegak" && winner !== "none") {
      this.currentBadStreakSec += 1;
      if (this.currentBadStreakSec > this.maxConsecutiveBadPostureSec) {
        this.maxConsecutiveBadPostureSec = this.currentBadStreakSec;
      }
    } else if (winner === "tegak") {
      this.currentBadStreakSec = 0;
    }

    this.bucketVotes = {};
    this.bucketT += 1;
    if (tNow - this.bucketT > 1) this.bucketT = tNow;
    return true;
  }

  update(tNow, current) {
    if (!this.active) return false;
    const label = current && current.label ? current.label : "none";
    this.bucketVotes[label] = (this.bucketVotes[label] || 0) + 1;

    if (current && label !== "none" && current.proba) {
      const conf = current.proba[label];
      if (typeof conf === "number" && Number.isFinite(conf)) {
        this.confidenceSum += conf;
        this.confidenceCount += 1;
        if (label in this.classConfidenceSum) {
          this.classConfidenceSum[label] += conf;
          this.classConfidenceCount[label] += 1;
        }
      }
    }

    if (tNow - this.bucketT < 1) return false;
    return this._commitBucket(tNow);
  }

  buildSummary(nowDate = new Date()) {
    const distSec = {};
    const distPct = {};
    const avgConfPerClass = {};
    const readSec = this.classes.reduce((acc, c) => acc + (this.seconds[c] || 0), 0);
    const totalSec = readSec + (this.seconds.none || 0);

    for (const c of this.classes) {
      distSec[c] = this.seconds[c] || 0;
      distPct[c] = readSec ? Number(((distSec[c] / readSec) * 100).toFixed(2)) : 0.0;
      const cc = this.classConfidenceCount[c] || 0;
      avgConfPerClass[c] = cc ? Number((this.classConfidenceSum[c] / cc).toFixed(4)) : 0.0;
    }

    const avgConf = this.confidenceCount
      ? Number((this.confidenceSum / this.confidenceCount).toFixed(4))
      : 0.0;

    return {
      session_id: this.sessionId,
      start_time: this.startTime,
      end_time: this.endTime || nowDate.toISOString(),
      total_duration_seconds: totalSec,
      calibration_baseline: this.calibrationBaseline ? { ...this.calibrationBaseline } : {},
      behavioral_summary: {
        distribution_seconds: distSec,
        distribution_percentage: distPct,
        total_transitions: this.totalTransitions,
        max_consecutive_bad_posture_sec: this.maxConsecutiveBadPostureSec,
        average_confidence: avgConf,
        average_confidence_per_class: avgConfPerClass,
      },
    };
  }

  finishSession(nowDate = new Date()) {
    if (this.timeline.length === 0 && Object.keys(this.bucketVotes).length > 0) {
      this._commitBucket(this.bucketT + 1);
    }
    this.active = false;
    this.endTime = nowDate.toISOString();
    return this.buildSummary(nowDate);
  }
}

export function oneHot(label) {
  return Object.fromEntries(CLASSES.map((c) => [c, c === label ? 1 : 0]));
}
