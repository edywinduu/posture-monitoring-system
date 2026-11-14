/**
 * Modul Perekaman Data Postur Tubuh Bagian Atas Berbasis Web (Client-Side)
 * Menggunakan MediaPipe Pose Tasks-Vision langsung di browser.
 *
 * Menghasilkan skema kolom, rumus geometri, dan transformasi kalibrasi yang
 * 100% identik dengan pipeline Python (utils/schema.py, utils/geometry.py,
 * utils/calibration.py, utils/video_processing.py).
 */

// ============================================================================
// 1. KONSTANTA SKEMA & KONFIGURASI PIPELINE (Identik dengan config/settings.yaml)
// ============================================================================
export const CONFIG = {
  versions: {
    schema_version: "1.0.0",
    feature_version: "1.0.0",
    calibration_version: "1.0.0",
  },
  classes: ["tegak", "kepala_maju", "membungkuk", "miring"],
  ids: {
    participant_pattern: /^P(?:0(?:0[1-9]|[1-9][0-9])|100)$/,
    session_pattern: /^S[0-9]{3}$/,
  },
  landmarks: {
    visibility_threshold: 0.5,
    require_ears: true,
    min_shoulder_width_px: 30.0,
    in_frame_margin: 0.0,
  },
  processing: {
    target_fps: 15.0,
    frame_width: 1280,
    frame_height: 720,
  },
  durations: {
    calibration_seconds: 30.0,
    class_target_seconds: 40.0,
    class_min_seconds: 30.0,
    countdown_seconds: 3.0,
  },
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
  validation: {
    min_valid_frames_per_class: 150,
    min_valid_ratio_per_class: 0.60,
  },
};

export const PHASE_CALIBRATION = "calibration";
export const PHASE_SAMPLE = "sample";
export const SOURCE_WEBCAM = "webcam";

export const FEATURE_NAMES = [
  "nose_shoulder_vdist_norm",
  "nose_shoulder_hoffset_norm",
  "ear_shoulder_width_ratio",
  "shoulder_angle_deg",
  "ear_shoulder_vdist_norm",
];

export const EAR_FEATURES = [
  "ear_shoulder_width_ratio",
  "ear_shoulder_vdist_norm",
];

export const CALIBRATION_METHODS = {
  nose_shoulder_vdist_norm: "ratio",
  nose_shoulder_hoffset_norm: "difference",
  ear_shoulder_width_ratio: "ratio",
  shoulder_angle_deg: "difference",
  ear_shoulder_vdist_norm: "difference",
};

// 5 Landmark Kunci Pipeline Python (utils/schema.py)
export const PIPELINE_LANDMARKS = [
  { index: 0, name: "NOSE", key: "nose" },
  { index: 7, name: "LEFT_EAR", key: "left_ear" },
  { index: 8, name: "RIGHT_EAR", key: "right_ear" },
  { index: 11, name: "LEFT_SHOULDER", key: "left_shoulder" },
  { index: 12, name: "RIGHT_SHOULDER", key: "right_shoulder" },
];

// 13 Landmark Area Kepala hingga Bahu (MediaPipe Pose Indeks 0..12)
export const UPPER_BODY_LANDMARKS = [
  { index: 0, name: "NOSE", key: "nose", label: "Nose (0)" },
  { index: 1, name: "LEFT_EYE_INNER", key: "left_eye_inner", label: "L Eye Inner (1)" },
  { index: 2, name: "LEFT_EYE", key: "left_eye", label: "L Eye (2)" },
  { index: 3, name: "LEFT_EYE_OUTER", key: "left_eye_outer", label: "L Eye Outer (3)" },
  { index: 4, name: "RIGHT_EYE_INNER", key: "right_eye_inner", label: "R Eye Inner (4)" },
  { index: 5, name: "RIGHT_EYE", key: "right_eye", label: "R Eye (5)" },
  { index: 6, name: "RIGHT_EYE_OUTER", key: "right_eye_outer", label: "R Eye Outer (6)" },
  { index: 7, name: "LEFT_EAR", key: "left_ear", label: "L Ear (7)" },
  { index: 8, name: "RIGHT_EAR", key: "right_ear", label: "R Ear (8)" },
  { index: 9, name: "MOUTH_LEFT", key: "mouth_left", label: "Mouth L (9)" },
  { index: 10, name: "MOUTH_RIGHT", key: "mouth_right", label: "Mouth R (10)" },
  { index: 11, name: "LEFT_SHOULDER", key: "left_shoulder", label: "L Shoulder (11)" },
  { index: 12, name: "RIGHT_SHOULDER", key: "right_shoulder", label: "R Shoulder (12)" },
];

// Daftar Kolom CSV Identik dengan utils/schema.py
export const METADATA_COLUMNS = [
  "participant_id",
  "session_id",
  "sample_id",
  "label",
  "phase",
  "frame_index",
  "timestamp_seconds",
  "source_mode",
  "source_video",
  "source_segment",
  "frame_width",
  "frame_height",
  "schema_version",
  "feature_version",
  "calibration_version",
  "landmark_quality",
  "is_valid_frame",
  "ear_features_valid",
];

export const RAW_FEATURE_COLUMNS = FEATURE_NAMES.map((f) => `raw_${f}`);
export const CAL_FEATURE_COLUMNS = FEATURE_NAMES.map((f) => `cal_${f}`);

export const LANDMARK_COLUMNS = PIPELINE_LANDMARKS.flatMap((lm) => [
  `lm_${lm.key}_x`,
  `lm_${lm.key}_y`,
  `lm_${lm.key}_vis`,
]);

export const UPPER_BODY_FULL_LANDMARK_COLUMNS = UPPER_BODY_LANDMARKS.flatMap((lm) => [
  `lm_${lm.key}_x`,
  `lm_${lm.key}_y`,
  `lm_${lm.key}_z`,
  `lm_${lm.key}_vis`,
  `lm_${lm.key}_pres`,
]);

export const RAW_DATASET_COLUMNS = [...METADATA_COLUMNS, ...RAW_FEATURE_COLUMNS];
export const CAL_DATASET_COLUMNS = [...METADATA_COLUMNS, ...CAL_FEATURE_COLUMNS];
export const DIAGNOSTIC_COLUMNS = [
  ...METADATA_COLUMNS,
  "rejection_reason",
  ...RAW_FEATURE_COLUMNS,
  ...LANDMARK_COLUMNS,
];
export const UPPER_BODY_FULL_COLUMNS = [
  ...METADATA_COLUMNS,
  "rejection_reason",
  ...RAW_FEATURE_COLUMNS,
  ...UPPER_BODY_FULL_LANDMARK_COLUMNS,
];

// Definisi Langkah Protokol Penelitian (Wajib Berurutan 1 s.d. 5)
export const PROTOCOL_STEPS = [
  {
    id: "calibration",
    order: 1,
    keyHint: "C",
    phase: PHASE_CALIBRATION,
    label: "",
    tabLabel: "1. Kalibrasi",
    title: "Kalibrasi",
    desc: "Tahap 1/5 — Duduk tegak netral dan tenang menghadap layar selama 30 detik.",
    targetSeconds: CONFIG.durations.calibration_seconds,
  },
  {
    id: "tegak",
    order: 2,
    keyHint: "1",
    phase: PHASE_SAMPLE,
    label: "tegak",
    tabLabel: "2. tegak",
    title: "tegak",
    desc: "Tahap 2/5 — Duduk tegak ergonomis, bahu rileks, pandangan lurus ke layar.",
    targetSeconds: CONFIG.durations.class_target_seconds,
  },
  {
    id: "kepala_maju",
    order: 3,
    keyHint: "2",
    phase: PHASE_SAMPLE,
    label: "kepala_maju",
    tabLabel: "3. kepala_maju",
    title: "kepala_maju",
    desc: "Tahap 3/5 — Kepala dan leher condong maju mendekati layar.",
    targetSeconds: CONFIG.durations.class_target_seconds,
  },
  {
    id: "membungkuk",
    order: 4,
    keyHint: "3",
    phase: PHASE_SAMPLE,
    label: "membungkuk",
    tabLabel: "4. membungkuk",
    title: "membungkuk",
    desc: "Tahap 4/5 — Punggung melengkung ke depan dan bahu melorot.",
    targetSeconds: CONFIG.durations.class_target_seconds,
  },
  {
    id: "miring",
    order: 5,
    keyHint: "4",
    phase: PHASE_SAMPLE,
    label: "miring",
    tabLabel: "5. miring",
    title: "miring",
    desc: "Tahap 5/5 — Tubuh atau bahu condong miring ke salah satu sisi.",
    targetSeconds: CONFIG.durations.class_target_seconds,
  },
];

// ============================================================================
// 2. FUNGSI MATEMATIKA GEOMETRI & KALIBRASI (Identik dengan utils/geometry.py)
// ============================================================================
export function makeSampleId(participantId, sessionId, labelForId, sourceSegment, frameIndex) {
  const paddedIdx = String(Math.trunc(frameIndex)).padStart(7, "0");
  return `${participantId}_${sessionId}_${labelForId}_${sourceSegment}_${paddedIdx}`;
}

export class FrameSampler {
  constructor(targetFps = 15.0) {
    this.interval = targetFps && targetFps > 0 ? 1.0 / targetFps : 0.0;
    this._next = null;
  }

  accept(t) {
    if (this.interval === 0.0) return true;
    if (this._next === null || t >= this._next - 1e-9) {
      const base = this._next === null ? t : this._next;
      this._next = base + this.interval;
      while (this._next <= t) {
        this._next += this.interval;
      }
      return true;
    }
    return false;
  }
}

function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function checkLandmarkOk(lmMap, name, visThr, margin) {
  const p = lmMap ? lmMap[name] : null;
  if (!p) return [false, `missing:${name}`];
  if (!isFiniteNum(p.x) || !isFiniteNum(p.y)) return [false, `non_finite:${name}`];
  if (!isFiniteNum(p.visibility) || p.visibility < visThr) return [false, `low_visibility:${name}`];
  if (!(p.x >= -margin && p.x <= 1 + margin && p.y >= -margin && p.y <= 1 + margin)) {
    return [false, `out_of_frame:${name}`];
  }
  return [true, null];
}

export function computeFeatures(
  lmMap,
  frameWidth = CONFIG.processing.frame_width,
  frameHeight = CONFIG.processing.frame_height,
  cfg = CONFIG
) {
  const feats = {};
  for (const f of FEATURE_NAMES) feats[f] = NaN;

  if (!lmMap) {
    return {
      features: feats,
      is_valid_frame: false,
      ear_features_valid: false,
      landmark_quality: NaN,
      rejection_reasons: ["no_pose_detected"],
      rejection_reason: "no_pose_detected",
      shoulder_width_px: NaN,
    };
  }

  const visThr = cfg.landmarks.visibility_threshold;
  const requireEars = cfg.landmarks.require_ears;
  const minSwPx = cfg.landmarks.min_shoulder_width_px;
  const margin = cfg.landmarks.in_frame_margin;

  const coreNames = ["NOSE", "LEFT_SHOULDER", "RIGHT_SHOULDER"];
  const earNames = ["LEFT_EAR", "RIGHT_EAR"];

  const reasons = [];
  let coreOk = true;
  for (const name of coreNames) {
    const [ok, why] = checkLandmarkOk(lmMap, name, visThr, margin);
    if (!ok) {
      coreOk = false;
      reasons.push(why);
    }
  }

  let earsOk = true;
  const earReasons = [];
  for (const name of earNames) {
    const [ok, why] = checkLandmarkOk(lmMap, name, visThr, margin);
    if (!ok) {
      earsOk = false;
      earReasons.push(why);
    }
  }
  if (requireEars) {
    reasons.push(...earReasons);
  }

  const required = [...coreNames, ...(requireEars ? earNames : [])];
  const visList = [];
  for (const n of required) {
    if (lmMap[n] && isFiniteNum(lmMap[n].visibility)) {
      visList.push(lmMap[n].visibility);
    }
  }
  if (visList.length < required.length) {
    visList.push(0.0);
  }
  const quality = Math.min(...visList);

  const W = Number(frameWidth);
  const H = Number(frameHeight);

  const px = (name) => {
    const p = lmMap[name];
    if (!p || !isFiniteNum(p.x) || !isFiniteNum(p.y)) return null;
    return [p.x * W, p.y * H];
  };

  const nose = px("NOSE");
  const ls = px("LEFT_SHOULDER");
  const rs = px("RIGHT_SHOULDER");
  const le = px("LEFT_EAR");
  const re = px("RIGHT_EAR");

  let sw = NaN;
  if (ls && rs) {
    sw = Math.hypot(rs[0] - ls[0], rs[1] - ls[1]);
    const smx = (ls[0] + rs[0]) / 2.0;
    const smy = (ls[1] + rs[1]) / 2.0;

    if (sw < minSwPx) {
      reasons.push("shoulder_width_too_small");
      coreOk = false;
    }
    if (sw > 0) {
      const [a, b] = ls[0] <= rs[0] ? [ls, rs] : [rs, ls];
      feats.shoulder_angle_deg = (Math.atan2(a[1] - b[1], b[0] - a[0]) * 180.0) / Math.PI;
      if (nose) {
        feats.nose_shoulder_vdist_norm = (smy - nose[1]) / sw;
        feats.nose_shoulder_hoffset_norm = (nose[0] - smx) / sw;
      }
      if (le && re) {
        feats.ear_shoulder_width_ratio = Math.hypot(re[0] - le[0], re[1] - le[1]) / sw;
        const emy = (le[1] + re[1]) / 2.0;
        feats.ear_shoulder_vdist_norm = (smy - emy) / sw;
      }
    }
  }

  if (!earsOk) {
    for (const f of EAR_FEATURES) {
      feats[f] = NaN;
    }
  }

  const mandatory = FEATURE_NAMES.filter((f) => !EAR_FEATURES.includes(f) || requireEars);
  if (coreOk && (earsOk || !requireEars)) {
    if (!mandatory.every((f) => isFiniteNum(feats[f]))) {
      reasons.push("non_finite_feature");
    }
  }

  const earValid = earsOk && EAR_FEATURES.every((f) => isFiniteNum(feats[f]));
  const isValid = reasons.length === 0;

  return {
    features: feats,
    is_valid_frame: isValid,
    ear_features_valid: earValid,
    landmark_quality: quality,
    rejection_reasons: reasons,
    rejection_reason: reasons.join(";"),
    shoulder_width_px: sw,
  };
}

export function median(arr) {
  if (!arr || arr.length === 0) return null;
  const sorted = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2.0;
}

export function computeCalibrationReference(rows, cfg = CONFIG) {
  const cc = cfg.calibration;
  const nProcessed = rows.length;
  const validRows = rows.filter((r) => Number(r.is_valid_frame) === 1);
  const nValid = validRows.length;
  const ratio = nProcessed > 0 ? nValid / nProcessed : 0.0;
  const reasons = [];

  if (nValid < cc.min_valid_frames) {
    reasons.push(`frame kalibrasi valid ${nValid} < minimum ${cc.min_valid_frames}`);
  }
  if (ratio < cc.min_valid_ratio) {
    reasons.push(`rasio frame valid ${ratio.toFixed(2)} < minimum ${cc.min_valid_ratio.toFixed(2)}`);
  }

  const reference = {};
  const mad = {};
  const nValidPerFeature = {};

  for (const f of FEATURE_NAMES) {
    const col = `raw_${f}`;
    const vals = validRows.map((r) => Number(r[col])).filter((v) => isFiniteNum(v));
    nValidPerFeature[f] = vals.length;

    if (vals.length === 0) {
      reference[f] = null;
      mad[f] = null;
      reasons.push(`${f}: tidak ada nilai valid`);
      continue;
    }

    const ref = median(vals);
    const absDevs = vals.map((v) => Math.abs(v - ref));
    const m = median(absDevs);
    reference[f] = ref;
    mad[f] = m;

    if (vals.length < cc.min_valid_frames) {
      reasons.push(`${f}: nilai valid ${vals.length} < minimum ${cc.min_valid_frames}`);
    }
    const maxMad = cc.max_mad[f];
    if (maxMad !== undefined && m > maxMad) {
      reasons.push(`${f}: postur tidak stabil (MAD ${m.toFixed(4)} > ${maxMad.toFixed(4)})`);
    }
    if (CALIBRATION_METHODS[f] === "ratio" && Math.abs(ref) < cc.ratio_min_reference) {
      reasons.push(
        `${f}: |referensi| ${Math.abs(ref).toFixed(4)} < ${cc.ratio_min_reference} (transformasi rasio tidak aman)`
      );
    }
  }

  const hasAllRefs = FEATURE_NAMES.every((f) => isFiniteNum(reference[f]));
  return {
    status: reasons.length === 0 && hasAllRefs ? "passed" : "failed",
    passed: reasons.length === 0 && hasAllRefs,
    has_usable_reference: hasAllRefs,
    reasons,
    n_processed: nProcessed,
    n_valid: nValid,
    valid_ratio: Number(ratio.toFixed(6)),
    reference,
    mad,
    n_valid_per_feature: nValidPerFeature,
    methods: { ...CALIBRATION_METHODS },
    calibration_version: cfg.versions.calibration_version,
    feature_version: cfg.versions.feature_version,
  };
}

export function calibrateValue(feature, rawVal, refVal) {
  if (!isFiniteNum(rawVal) || !isFiniteNum(refVal)) return NaN;
  const method = CALIBRATION_METHODS[feature];
  if (method === "difference") return rawVal - refVal;
  if (method === "ratio") {
    if (refVal === 0) return NaN;
    return rawVal / refVal;
  }
  return NaN;
}

// ============================================================================
// 3. FORMATTER CSV (Identik dengan pandas.DataFrame.to_csv(index=False))
// ============================================================================
function formatCsvCell(val) {
  if (val === null || val === undefined) return "";
  if (typeof val === "number") {
    if (!Number.isFinite(val)) return "";
    return String(val);
  }
  const str = String(val);
  if (str.includes(",") || str.includes('"') || str.includes("\n")) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function rowsToCsv(rows, columns) {
  const header = columns.join(",");
  const lines = [header];
  for (const row of rows) {
    const line = columns.map((col) => formatCsvCell(row[col])).join(",");
    lines.push(line);
  }
  return lines.join("\n") + "\n";
}

// ============================================================================
// 4. STATE APLIKASI & PEREKAMAN BERURUTAN
// ============================================================================
const appState = {
  participantId: "",
  sessionId: "S001",
  activeStepId: "calibration",
  recordingState: "idle", // "idle" | "countdown" | "recording" | "paused"
  mirrorDisplay: true,
  useCountdown: true,
  autoStop: true,
  apiBaseUrl: "",
  existingParticipants: new Set(),
  participantError: "",
  isCheckingStart: false,

  // MediaPipe & Camera
  poseLandmarker: null,
  mpRunningMode: "VIDEO",
  lastVideoTimeMs: -1,
  stream: null,
  cameraStatus: "idle", // "idle" | "starting" | "ready" | "error"
  cameraError: "",
  mpStatus: "idle", // "idle" | "loading" | "ready" | "error"
  mpError: "",

  // Data per stepId
  segments: {},
  calibrationResult: null,

  // Active recording variables
  currentSampler: null,
  currentRows: [],
  currentReadCount: 0,
  currentFrameIdx: 0,
  currentElapsed: 0.0,
  lastFrameWallMs: null,
  currentSegmentName: "",
  countdownStartMs: 0,
  pendingSendTimer: null,
  pendingSendInterval: null,
  sendAbortController: null,
};

for (const step of PROTOCOL_STEPS) {
  appState.segments[step.id] = {
    rows: [],
    attempts: 0,
    nRead: 0,
    elapsedSeconds: 0.0,
    segmentName: "",
    status: "pending",
  };
}

// ============================================================================
// 5. INISIALISASI DOM & NAVIGASI TAHAP BERURUTAN
// ============================================================================
const dom = {};

function bindDom() {
  dom.video = document.getElementById("webcam-video");
  dom.canvas = document.getElementById("overlay-canvas");
  dom.ctx = dom.canvas.getContext("2d");

  dom.badgeCamera = document.getElementById("badge-camera");
  dom.badgeMp = document.getElementById("badge-mp");
  dom.badgeServer = document.getElementById("badge-server");
  dom.badgeCalibActive = document.getElementById("badge-calib-active");
  dom.idValidationBadge = document.getElementById("id-validation-badge");

  dom.hudIdentity = document.getElementById("hud-identity");
  dom.hudSegment = document.getElementById("hud-segment");
  dom.hudQualityStatus = document.getElementById("hud-quality-status");
  dom.hudVisMin = document.getElementById("hud-vis-min");
  dom.hudSwPx = document.getElementById("hud-sw-px");
  dom.recIndicator = document.getElementById("rec-indicator");
  dom.recStateText = document.getElementById("rec-state-text");

  dom.countdownOverlay = document.getElementById("countdown-overlay");
  dom.countdownNumber = document.getElementById("countdown-number");
  dom.countdownSub = document.getElementById("countdown-sub");
  dom.cameraOverlay = document.getElementById("camera-overlay");
  dom.cameraOverlayText = document.getElementById("camera-overlay-text");
  dom.btnCameraEnable = document.getElementById("btn-camera-enable");

  dom.progressFill = document.getElementById("progress-fill");
  dom.progressLabel = document.getElementById("progress-label");
  dom.progressTime = document.getElementById("progress-time");

  dom.metricDuration = document.getElementById("metric-duration");
  dom.metricTarget = document.getElementById("metric-target");
  dom.metricFramesValid = document.getElementById("metric-frames-valid");
  dom.metricValidRatio = document.getElementById("metric-valid-ratio");
  dom.metricTotalSession = document.getElementById("metric-total-session");
  dom.metricClassesDone = document.getElementById("metric-classes-done");
  dom.metricFps = document.getElementById("metric-fps");

  dom.btnStart = document.getElementById("btn-start");
  dom.btnPause = document.getElementById("btn-pause");
  dom.btnStop = document.getElementById("btn-stop");
  dom.btnResetStep = document.getElementById("btn-reset-step");
  dom.btnExportMain = document.getElementById("btn-export-main");
  dom.btnCameraRestart = document.getElementById("btn-camera-restart");
  dom.btnClearAll = document.getElementById("btn-clear-all");

  dom.inputParticipant = document.getElementById("input-participant");
  dom.inputSession = document.getElementById("input-session");
  dom.participantValidationMsg = document.getElementById("participant-validation-msg");
  dom.selectCamera = document.getElementById("select-camera");
  dom.selectModel = document.getElementById("select-model");
  dom.chkMirror = document.getElementById("chk-mirror");
  dom.chkCountdown = document.getElementById("chk-countdown");
  dom.chkAutostop = document.getElementById("chk-autostop");

  dom.stepsContainer = document.getElementById("steps-container");
  dom.stepActiveDesc = document.getElementById("step-active-desc");
  dom.tbodyFeatures = document.getElementById("tbody-features");
  dom.tbodyLandmarks = document.getElementById("tbody-landmarks");

  dom.btnDownloadBundle = document.getElementById("btn-download-bundle");
  dom.btnDownloadRaw = document.getElementById("btn-download-raw");
  dom.btnDownloadCal = document.getElementById("btn-download-cal");
  dom.btnDownloadDiag = document.getElementById("btn-download-diag");
  dom.btnDownloadLandmarks = document.getElementById("btn-download-landmarks");
  dom.btnSaveServer = document.getElementById("btn-save-server");
  dom.exportStatus = document.getElementById("export-status");
  dom.btnRetrySend = document.getElementById("btn-retry-send");
}

function getActiveStep() {
  return PROTOCOL_STEPS.find((s) => s.id === appState.activeStepId) || PROTOCOL_STEPS[0];
}

function isStepUnlocked(stepIndex) {
  if (stepIndex === 0) return true;
  for (let i = 0; i < stepIndex; i++) {
    const prevId = PROTOCOL_STEPS[i].id;
    if (appState.segments[prevId].rows.length === 0) {
      return false;
    }
  }
  return true;
}

function areAllStepsCompleted() {
  return PROTOCOL_STEPS.every((s) => appState.segments[s.id].rows.length > 0);
}

function hasAnyRecordedData() {
  return PROTOCOL_STEPS.some((s) => appState.segments[s.id].rows.length > 0);
}

function validateIds() {
  const pid = dom.inputParticipant.value.trim().toUpperCase();
  const sid = dom.inputSession.value.trim().toUpperCase();
  const pidPatternOk = CONFIG.ids.participant_pattern.test(pid);
  const pidDuplicate =
    pidPatternOk && !hasAnyRecordedData() && appState.existingParticipants.has(pid);
  const pidOk = pidPatternOk && !pidDuplicate;
  const sidOk = CONFIG.ids.session_pattern.test(sid);

  let msgText = "Isi kode partisipan baru pada rentang P001 - P100.";
  let msgClass = "validation-msg";

  if (!pid) {
    appState.participantError = "Isi kode partisipan dalam rentang P001 - P100.";
  } else if (!pidPatternOk) {
    appState.participantError =
      "Kode partisipan harus berada dalam rentang P001 - P100 (contoh: P004).";
    msgText = appState.participantError;
    msgClass = "validation-msg error";
  } else if (pidDuplicate) {
    appState.participantError =
      `Kode partisipan ${pid} sudah ada. Silakan ganti dengan kode lain antara P001 - P100.`;
    msgText = appState.participantError;
    msgClass = "validation-msg error";
  } else {
    appState.participantError = "";
    msgText = `Kode ${pid} tersedia.`;
    msgClass = "validation-msg ok";
  }

  if (dom.participantValidationMsg) {
    dom.participantValidationMsg.textContent = msgText;
    dom.participantValidationMsg.className = msgClass;
  }

  dom.inputParticipant.classList.toggle("invalid", !pidOk);
  dom.inputSession.classList.toggle("invalid", !sidOk);

  appState.participantId = pidOk ? pid : "";
  appState.sessionId = sidOk ? sid : "";

  return pidOk && sidOk;
}

function renderStepsList() {
  const isBusy =
    appState.recordingState !== "idle" ||
    appState.pendingSendTimer !== null ||
    appState.sendAbortController !== null;

  dom.stepsContainer.innerHTML = PROTOCOL_STEPS.map((step, idx) => {
    const isActive = step.id === appState.activeStepId;
    const isDone = appState.segments[step.id].rows.length > 0;
    const unlocked = isStepUnlocked(idx);
    const labelText = isDone ? `${step.tabLabel} ✓` : step.tabLabel;
    return `
      <button
        type="button"
        role="tab"
        aria-selected="${isActive ? "true" : "false"}"
        class="step-tab ${isActive ? "active" : ""}"
        data-step-id="${step.id}"
        ${isBusy || !unlocked ? "disabled" : ""}
      >${labelText}</button>
    `;
  }).join("");

  const activeStep = getActiveStep();
  if (dom.stepActiveDesc) {
    dom.stepActiveDesc.textContent = activeStep.desc;
  }

  dom.stepsContainer.querySelectorAll(".step-tab").forEach((el) => {
    el.addEventListener("click", () => {
      if (appState.recordingState !== "idle") return;
      selectStep(el.getAttribute("data-step-id"));
    });
  });
}

function selectStep(stepId) {
  if (appState.recordingState !== "idle") return;
  const idx = PROTOCOL_STEPS.findIndex((s) => s.id === stepId);
  if (idx === -1 || !isStepUnlocked(idx)) return;

  appState.activeStepId = stepId;
  const step = getActiveStep();
  const seg = appState.segments[stepId];

  if (dom.stepActiveDesc) {
    dom.stepActiveDesc.textContent = step.desc;
  }
  updateActiveMetricsDisplay(seg.elapsedSeconds, step.targetSeconds);
  updateRecordingControlsUI();
}

function updateActiveMetricsDisplay(elapsed, target) {
  if (dom.progressTime) {
    dom.progressTime.textContent = `${elapsed.toFixed(1)}s / ${target.toFixed(0)}s`;
  }
}

// ============================================================================
// 6. MEDIAPIPE POSE LANDMARKER & KAMERA WEBCAM
// ============================================================================
function getCandidateApiBases() {
  if (typeof window !== "undefined" && window.location && window.location.protocol === "https:") {
    return [""];
  }
  return ["", "http://127.0.0.1:8000", "http://localhost:8000"];
}

function updateCameraOverlay() {
  if (!dom.cameraOverlay || !dom.cameraOverlayText || !dom.btnCameraEnable) return;

  if (appState.cameraStatus === "ready") {
    dom.cameraOverlay.classList.add("hidden");
    dom.btnCameraEnable.classList.add("hidden");
    return;
  }

  if (appState.cameraStatus === "starting") {
    dom.cameraOverlay.classList.remove("hidden");
    dom.cameraOverlayText.textContent = "Menghubungkan kamera...";
    dom.btnCameraEnable.classList.add("hidden");
    return;
  }

  if (appState.cameraStatus === "error") {
    dom.cameraOverlay.classList.remove("hidden");
    dom.cameraOverlayText.textContent =
      appState.cameraError || "Kamera tidak dapat diakses. Klik tombol di bawah untuk mencoba lagi.";
    dom.btnCameraEnable.classList.remove("hidden");
    return;
  }

  dom.cameraOverlay.classList.add("hidden");
}

function describeCameraError(err) {
  const name = err && err.name ? err.name : "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return "Izin kamera ditolak. Izinkan akses kamera di ikon gembok/kamera address bar browser, lalu klik Aktifkan Kamera.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "Kamera tidak ditemukan pada perangkat ini. Pastikan webcam terhubung lalu klik Aktifkan Kamera.";
  }
  if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
    return "Kamera sedang digunakan tab atau aplikasi lain (misalnya tab localhost, Zoom, atau OBS). Tutup yang lain lalu klik Aktifkan Kamera.";
  }
  if (name === "OverconstrainedError" || name === "ConstraintNotSatisfiedError") {
    return "Resolusi kamera tidak didukung oleh perangkat ini.";
  }
  if (name === "SecurityError") {
    return "Akses kamera diblokir oleh kebijakan keamanan browser. Pastikan membuka melalui HTTPS.";
  }
  return `Gagal mengakses kamera${name ? ` (${name})` : ""}. Pastikan izin kamera aktif lalu coba lagi.`;
}

async function resolveApiBaseUrl() {
  for (const base of getCandidateApiBases()) {
    try {
      const res = await fetch(`${base}/api/config`, { method: "GET", cache: "no-store" });
      if (res.ok) {
        const data = await res.json();
        if (data && data.ok) {
          appState.apiBaseUrl = base;
          return base;
        }
      }
    } catch (_) {
      // Coba kandidat berikutnya
    }
  }
  return "";
}

async function loadExistingParticipants(timeoutMs = 4000) {
  const candidates = getCandidateApiBases()
    .map((base) => `${base}/api/sessions`)
    .concat([`${appState.apiBaseUrl}/api/sessions`, "/api/sessions"])
    .filter((v, i, a) => a.indexOf(v) === i);

  for (const url of candidates) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(url, {
        method: "GET",
        cache: "no-store",
        signal: controller.signal,
      });
      if (res.ok) {
        const data = await res.json();
        if (data && data.ok) {
          const updated = new Set();
          if (Array.isArray(data.existing_participants)) {
            for (const pid of data.existing_participants) {
              const norm = String(pid || "").trim().toUpperCase();
              if (norm) updated.add(norm);
            }
          }
          if (Array.isArray(data.sessions)) {
            for (const s of data.sessions) {
              const norm = String((s && s.participant_id) || "").trim().toUpperCase();
              if (norm) updated.add(norm);
            }
          }
          appState.existingParticipants = updated;
          validateIds();
          updateRecordingControlsUI();
          return true;
        }
      }
    } catch (_) {
      // Coba kandidat berikutnya
    } finally {
      clearTimeout(timer);
    }
  }
  return false;
}

async function createPoseLandmarkerWithFallback(PoseLandmarker, vision, assetUrls) {
  let lastErr = null;
  for (const modelAssetPath of assetUrls) {
    for (const delegate of ["GPU", "CPU"]) {
      try {
        return await PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath, delegate },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      } catch (err) {
        lastErr = err;
      }
    }
  }
  throw lastErr || new Error("PoseLandmarker gagal diinisialisasi");
}

async function initMediaPipe(modelVariant = "full") {
  appState.mpStatus = "loading";
  appState.mpError = "";
  if (appState.recordingState === "idle" && !hasAnyRecordedData()) {
    setSendStatus("Memuat model deteksi postur...");
  }

  try {
    const visionModule = await import(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs"
    );
    const { FilesetResolver, PoseLandmarker } = visionModule;

    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    const cdnModelUrl = `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_${modelVariant}/float16/1/pose_landmarker_${modelVariant}.task`;
    const isLocalOrigin =
      typeof window !== "undefined" &&
      window.location &&
      (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost");
    const assetUrls = [];

    if (isLocalOrigin) {
      for (const base of getCandidateApiBases()) {
        const candidateUrl = `${base}/models/mediapipe/pose_landmarker_${modelVariant}.task`;
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 4000);
        try {
          const headRes = await fetch(candidateUrl, { method: "HEAD", signal: controller.signal });
          if (headRes.ok) {
            assetUrls.push(candidateUrl);
            break;
          }
        } catch (_) {
          // Lanjut ke kandidat lain
        } finally {
          clearTimeout(timer);
        }
      }
      assetUrls.push(cdnModelUrl);
    } else {
      // Di domain publik (seperti Cloudflare Tunnel), prioritaskan CDN Google agar tunnel tidak terbebani file 9.4 MB
      assetUrls.push(cdnModelUrl, `/models/mediapipe/pose_landmarker_${modelVariant}.task`);
    }

    if (appState.poseLandmarker) {
      appState.poseLandmarker.close();
      appState.poseLandmarker = null;
    }

    appState.poseLandmarker = await createPoseLandmarkerWithFallback(PoseLandmarker, vision, assetUrls);
    appState.lastVideoTimeMs = -1;
    appState.mpStatus = "ready";
    appState.mpError = "";

    if (
      appState.recordingState === "idle" &&
      !hasAnyRecordedData() &&
      dom.exportStatus &&
      dom.exportStatus.textContent === "Memuat model deteksi postur..."
    ) {
      setSendStatus("");
    }
  } catch (err) {
    console.warn("MediaPipe Tasks-Vision gagal dimuat:", err);
    appState.mpStatus = "error";
    appState.mpError = err && err.message ? err.message : String(err);
    if (appState.recordingState === "idle" && !hasAnyRecordedData()) {
      setSendStatus(
        "Model deteksi postur gagal dimuat. Periksa koneksi internet/CDN lalu muat ulang halaman.",
        "bad"
      );
    }
  }
}

async function requestCameraStream(deviceId = "") {
  const attempts = [];
  if (deviceId) {
    attempts.push({
      width: { ideal: CONFIG.processing.frame_width },
      height: { ideal: CONFIG.processing.frame_height },
      frameRate: { ideal: 30 },
      deviceId: { exact: deviceId },
    });
    attempts.push({ deviceId: { exact: deviceId } });
  } else {
    attempts.push({
      width: { ideal: CONFIG.processing.frame_width },
      height: { ideal: CONFIG.processing.frame_height },
      frameRate: { ideal: 30 },
      facingMode: "user",
    });
    attempts.push({ facingMode: "user" });
  }
  attempts.push(true);

  let lastErr = null;
  for (let i = 0; i < attempts.length; i += 1) {
    try {
      return await navigator.mediaDevices.getUserMedia({
        video: attempts[i],
        audio: false,
      });
    } catch (err) {
      lastErr = err;
      const name = err && err.name ? err.name : "";
      // Jika user menolak izin atau kamera dikunci aplikasi lain, jangan retry sia-sia
      if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
        throw err;
      }
      if (i === attempts.length - 1) {
        throw err;
      }
    }
  }
  throw lastErr;
}

async function initCamera(deviceId = "") {
  if (appState.stream) {
    appState.stream.getTracks().forEach((t) => t.stop());
    appState.stream = null;
  }

  appState.cameraStatus = "starting";
  appState.cameraError = "";
  updateCameraOverlay();

  if (
    typeof window !== "undefined" &&
    (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
  ) {
    appState.cameraStatus = "error";
    appState.cameraError =
      "Browser memblokir akses kamera karena halaman tidak dibuka melalui HTTPS (atau dibuka lewat in-app browser). Gunakan URL https:// di Chrome, Edge, atau Safari.";
    updateCameraOverlay();
    return;
  }

  try {
    dom.video.muted = true;
    dom.video.playsInline = true;
    dom.video.setAttribute("playsinline", "");
    dom.video.setAttribute("muted", "");

    const stream = await requestCameraStream(deviceId);
    appState.stream = stream;
    dom.video.srcObject = stream;

    const [videoTrack] = stream.getVideoTracks();
    if (videoTrack) {
      videoTrack.addEventListener("ended", () => {
        if (appState.stream === stream) {
          appState.stream = null;
          appState.cameraStatus = "error";
          appState.cameraError = "Koneksi kamera terputus. Klik Aktifkan Kamera untuk menyambungkan ulang.";
          updateCameraOverlay();
        }
      });
    }

    try {
      await dom.video.play();
    } catch (playErr) {
      console.warn("Autoplay video tertahan browser:", playErr);
      appState.cameraStatus = "error";
      appState.cameraError = "Browser menahan preview otomatis. Klik Aktifkan Kamera untuk menampilkan video.";
      updateCameraOverlay();
      return;
    }

    appState.cameraStatus = "ready";
    appState.cameraError = "";
    updateCameraOverlay();
  } catch (err) {
    console.warn("Kamera tidak dapat diakses:", err);
    appState.cameraStatus = "error";
    appState.cameraError = describeCameraError(err);
    updateCameraOverlay();
  }
}

// ============================================================================
// 7. DETEKSI POSE & VISUALISASI OVERLAY CANVAS (Hitam Putih)
// ============================================================================
function detectPoseOnCurrentFrame(nowMs) {
  if (
    appState.poseLandmarker &&
    appState.cameraStatus === "ready" &&
    dom.video &&
    dom.video.readyState >= 2 &&
    dom.video.videoWidth > 0
  ) {
    let tsMs = Math.round(nowMs);
    if (tsMs <= appState.lastVideoTimeMs) {
      tsMs = appState.lastVideoTimeMs + 1;
    }
    appState.lastVideoTimeMs = tsMs;

    try {
      const result = appState.poseLandmarker.detectForVideo(dom.video, tsMs);
      if (!result || !result.landmarks || result.landmarks.length === 0) {
        return null;
      }
      const pose = result.landmarks[0];
      const lmByName = {};
      for (const item of UPPER_BODY_LANDMARKS) {
        const p = pose[item.index];
        if (p) {
          lmByName[item.name] = {
            x: Number(p.x),
            y: Number(p.y),
            z: p.z !== undefined ? Number(p.z) : NaN,
            visibility: p.visibility !== undefined ? Number(p.visibility) : 1.0,
            presence: p.presence !== undefined ? Number(p.presence) : 1.0,
          };
        }
      }
      return lmByName;
    } catch (_) {
      return null;
    }
  }
  return null;
}

const UPPER_BODY_CONNECTIONS = [
  ["LEFT_SHOULDER", "RIGHT_SHOULDER"],
  ["LEFT_EAR", "RIGHT_EAR"],
  ["NOSE", "LEFT_EAR"],
  ["NOSE", "RIGHT_EAR"],
  ["NOSE", "LEFT_EYE_INNER"],
  ["LEFT_EYE_INNER", "LEFT_EYE"],
  ["LEFT_EYE", "LEFT_EYE_OUTER"],
  ["LEFT_EYE_OUTER", "LEFT_EAR"],
  ["NOSE", "RIGHT_EYE_INNER"],
  ["RIGHT_EYE_INNER", "RIGHT_EYE"],
  ["RIGHT_EYE", "RIGHT_EYE_OUTER"],
  ["RIGHT_EYE_OUTER", "RIGHT_EAR"],
  ["MOUTH_LEFT", "MOUTH_RIGHT"],
];

function drawFrameAndLandmarks(lmMap) {
  const ctx = dom.ctx;
  const W = dom.canvas.width;
  const H = dom.canvas.height;
  const mirror = appState.mirrorDisplay;
  const visThr = CONFIG.landmarks.visibility_threshold;

  ctx.clearRect(0, 0, W, H);

  if (dom.video && dom.video.readyState >= 2 && dom.video.videoWidth > 0 && appState.stream) {
    ctx.save();
    if (mirror) {
      ctx.translate(W, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(dom.video, 0, 0, W, H);
    ctx.restore();
  } else {
    ctx.fillStyle = "#1a1a1a";
    ctx.fillRect(0, 0, W, H);
  }

  if (!lmMap) return;

  const toCanvasPt = (name) => {
    const p = lmMap[name];
    if (!p || !isFiniteNum(p.x) || !isFiniteNum(p.y)) return null;
    const xNorm = mirror ? 1.0 - p.x : p.x;
    return {
      x: xNorm * W,
      y: p.y * H,
      vis: isFiniteNum(p.visibility) ? p.visibility : 0.0,
    };
  };

  for (const [aName, bName] of UPPER_BODY_CONNECTIONS) {
    const a = toCanvasPt(aName);
    const b = toCanvasPt(bName);
    if (!a || !b) continue;
    const isCoreConnection =
      (aName === "LEFT_SHOULDER" && bName === "RIGHT_SHOULDER") ||
      (aName === "LEFT_EAR" && bName === "RIGHT_EAR") ||
      (aName === "NOSE" && (bName === "LEFT_EAR" || bName === "RIGHT_EAR"));

    const ok = a.vis >= visThr && b.vis >= visThr;
    ctx.strokeStyle = ok
      ? isCoreConnection
        ? "#ffffff"
        : "rgba(255, 255, 255, 0.55)"
      : "#8a8a8a";
    ctx.lineWidth = isCoreConnection ? 2.5 : 1.5;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  const ls = toCanvasPt("LEFT_SHOULDER");
  const rs = toCanvasPt("RIGHT_SHOULDER");
  const nose = toCanvasPt("NOSE");
  if (ls && rs) {
    const smx = (ls.x + rs.x) / 2.0;
    const smy = (ls.y + rs.y) / 2.0;
    if (nose) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(smx, smy);
      ctx.lineTo(nose.x, nose.y);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(smx, smy, 5, 0, Math.PI * 2);
    ctx.fill();
  }

  const coreSet = new Set(["NOSE", "LEFT_EAR", "RIGHT_EAR", "LEFT_SHOULDER", "RIGHT_SHOULDER"]);
  for (const item of UPPER_BODY_LANDMARKS) {
    const pt = toCanvasPt(item.name);
    if (!pt) continue;
    const isCore = coreSet.has(item.name);
    const radius = isCore ? 5.5 : 3.5;
    ctx.fillStyle = pt.vis >= visThr ? (isCore ? "#ffffff" : "#cccccc") : "#6e6e6e";
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#111111";
    ctx.lineWidth = 1.25;
    ctx.stroke();
  }
}

// ============================================================================
// 8. PEMBUATAN BARIS DATA PER FRAME (Identik dengan SegmentRecorder.process)
// ============================================================================
function buildFrameRow(step, segmentName, frameIndex, timestampSeconds, fres, lmMap) {
  const pid = appState.participantId;
  const sid = appState.sessionId;
  const labelForId = step.phase === PHASE_SAMPLE ? step.label : "calibration";

  const row = {
    participant_id: pid,
    session_id: sid,
    sample_id: makeSampleId(pid, sid, labelForId, segmentName, frameIndex),
    label: step.label,
    phase: step.phase,
    frame_index: Math.trunc(frameIndex),
    timestamp_seconds: Number(timestampSeconds.toFixed(6)),
    source_mode: SOURCE_WEBCAM,
    source_video: "",
    source_segment: segmentName,
    frame_width: CONFIG.processing.frame_width,
    frame_height: CONFIG.processing.frame_height,
    schema_version: CONFIG.versions.schema_version,
    feature_version: CONFIG.versions.feature_version,
    calibration_version: CONFIG.versions.calibration_version,
    landmark_quality: fres.landmark_quality,
    is_valid_frame: fres.is_valid_frame ? 1 : 0,
    ear_features_valid: fres.ear_features_valid ? 1 : 0,
    rejection_reason: fres.rejection_reason,
  };

  for (const f of FEATURE_NAMES) {
    row[`raw_${f}`] = fres.features[f];
  }

  for (const lm of UPPER_BODY_LANDMARKS) {
    const p = lmMap ? lmMap[lm.name] : null;
    row[`lm_${lm.key}_x`] = p && isFiniteNum(p.x) ? p.x : NaN;
    row[`lm_${lm.key}_y`] = p && isFiniteNum(p.y) ? p.y : NaN;
    row[`lm_${lm.key}_z`] = p && isFiniteNum(p.z) ? p.z : NaN;
    row[`lm_${lm.key}_vis`] = p && isFiniteNum(p.visibility) ? p.visibility : NaN;
    row[`lm_${lm.key}_pres`] = p && isFiniteNum(p.presence) ? p.presence : NaN;
  }

  return row;
}

// ============================================================================
// 9. KONTROL REKAMAN BERURUTAN, ULANGI TAHAP, & RESET SESI
// ============================================================================
function updateRecordingControlsUI() {
  const st = appState.recordingState;
  const isIdle = st === "idle";
  const isRec = st === "recording";
  const isPaused = st === "paused";
  const isCountdown = st === "countdown";
  const hasPendingSend =
    appState.pendingSendTimer !== null || appState.sendAbortController !== null;
  const step = getActiveStep();
  const activeStepHasData = appState.segments[step.id].rows.length > 0;

  const idsOk =
    CONFIG.ids.participant_pattern.test(appState.participantId) &&
    CONFIG.ids.session_pattern.test(appState.sessionId);

  dom.btnStart.disabled = !isIdle || hasPendingSend || !idsOk || appState.isCheckingStart;
  dom.btnPause.disabled = !(isRec || isPaused);
  dom.btnStop.disabled = !(isRec || isPaused || isCountdown);

  if (dom.btnResetStep) {
    dom.btnResetStep.disabled = isIdle && !hasPendingSend && !activeStepHasData;
  }
  if (dom.btnClearAll) {
    dom.btnClearAll.disabled = !hasAnyRecordedData() && isIdle && !hasPendingSend;
  }

  dom.inputParticipant.disabled = !isIdle || hasPendingSend || hasAnyRecordedData();
  dom.inputSession.disabled = !isIdle || hasPendingSend || hasAnyRecordedData();

  dom.btnPause.textContent = isPaused ? "Lanjutkan" : "Jeda";

  dom.recIndicator.className = "rec-pill";
  if (isRec) {
    dom.recIndicator.classList.add("recording");
    dom.recStateText.textContent = "REC";
  } else if (isPaused) {
    dom.recIndicator.classList.add("paused");
    dom.recStateText.textContent = "JEDA";
  } else {
    dom.recStateText.textContent = "SIAP";
  }

  renderStepsList();
}

function setSendStatus(text, state = "", showDownload = false) {
  if (dom.exportStatus) {
    dom.exportStatus.textContent = text;
    dom.exportStatus.className = `send-status-text ${state}`;
  }
  if (dom.btnRetrySend) {
    dom.btnRetrySend.classList.toggle("hidden", state !== "bad");
  }
  if (dom.btnDownloadBundle) {
    dom.btnDownloadBundle.classList.toggle("hidden", !(state === "bad" || showDownload));
  }
}

function clearPendingSend() {
  if (appState.pendingSendTimer !== null) {
    clearTimeout(appState.pendingSendTimer);
    appState.pendingSendTimer = null;
  }
  if (appState.pendingSendInterval !== null) {
    clearInterval(appState.pendingSendInterval);
    appState.pendingSendInterval = null;
  }
  if (appState.sendAbortController !== null) {
    appState.sendAbortController.abort();
    appState.sendAbortController = null;
  }
}

function resetCurrentStep() {
  const step = getActiveStep();
  const seg = appState.segments[step.id];
  const wasSending =
    appState.pendingSendTimer !== null || appState.sendAbortController !== null;

  clearPendingSend();

  if (appState.recordingState !== "idle") {
    dom.countdownOverlay.classList.add("hidden");
    appState.recordingState = "idle";
    appState.lastFrameWallMs = null;
    appState.currentRows = [];
    appState.currentReadCount = 0;
    appState.currentFrameIdx = 0;
    appState.currentElapsed = 0.0;
  }

  // Hapus data tahap aktif
  seg.rows = [];
  seg.nRead = 0;
  seg.elapsedSeconds = 0.0;
  seg.status = "pending";
  if (step.phase === PHASE_CALIBRATION) {
    appState.calibrationResult = null;
  }

  updateActiveMetricsDisplay(0.0, step.targetSeconds);
  updateRecordingControlsUI();
  setSendStatus(
    wasSending
      ? `Pengiriman dibatalkan. Data tahap '${step.title}' dihapus untuk direkam ulang.`
      : `Data tahap '${step.title}' dihapus. Silakan rekam ulang.`
  );
}

function resetEntireSession() {
  clearPendingSend();
  if (appState.recordingState !== "idle") {
    dom.countdownOverlay.classList.add("hidden");
    appState.recordingState = "idle";
    appState.lastFrameWallMs = null;
  }
  for (const step of PROTOCOL_STEPS) {
    appState.segments[step.id] = {
      rows: [],
      attempts: 0,
      nRead: 0,
      elapsedSeconds: 0.0,
      segmentName: "",
      status: "pending",
    };
  }
  appState.calibrationResult = null;
  appState.activeStepId = PROTOCOL_STEPS[0].id;
  const firstStep = getActiveStep();
  updateActiveMetricsDisplay(0.0, firstStep.targetSeconds);
  validateIds();
  updateRecordingControlsUI();
  setSendStatus("Seluruh data sesi dihapus. Kembali ke Tahap 1/5 (Kalibrasi).");
  loadExistingParticipants();
}

async function startRecordingFlow() {
  if (appState.isCheckingStart || appState.recordingState !== "idle") return;

  if (!validateIds()) {
    setSendStatus(
      appState.participantError || "Isi Kode Partisipan dalam rentang P001 - P100!",
      "bad"
    );
    if (dom.btnRetrySend) dom.btnRetrySend.classList.add("hidden");
    if (dom.btnDownloadBundle) dom.btnDownloadBundle.classList.add("hidden");
    return;
  }
  if (appState.cameraStatus !== "ready") {
    setSendStatus("Kamera belum aktif. Klik tombol 'Aktifkan Kamera' pada layar video.", "bad");
    return;
  }
  if (appState.mpStatus === "loading") {
    setSendStatus("Model deteksi postur masih dimuat, mohon tunggu sebentar...");
    return;
  }

  // Pastikan daftar partisipan terbaru dari server diperiksa sebelum mulai sesi baru
  if (!hasAnyRecordedData()) {
    appState.isCheckingStart = true;
    updateRecordingControlsUI();
    try {
      await loadExistingParticipants(2500);
    } finally {
      appState.isCheckingStart = false;
    }
    if (!validateIds()) {
      updateRecordingControlsUI();
      setSendStatus(
        appState.participantError || "Kode partisipan sudah ada. Ganti ke P001 - P100.",
        "bad"
      );
      return;
    }
    updateRecordingControlsUI();
  }

  clearPendingSend();
  setSendStatus("");

  if (appState.useCountdown && CONFIG.durations.countdown_seconds > 0) {
    appState.recordingState = "countdown";
    appState.countdownStartMs = performance.now();
    dom.countdownOverlay.classList.remove("hidden");
    updateRecordingControlsUI();
  } else {
    beginActiveSegmentRecording();
  }
}

function beginActiveSegmentRecording() {
  dom.countdownOverlay.classList.add("hidden");
  const step = getActiveStep();
  const seg = appState.segments[step.id];
  const nextAttempt = seg.attempts + 1;

  appState.currentSegmentName =
    step.phase === PHASE_CALIBRATION
      ? `webcam_calibration_t${nextAttempt}`
      : `webcam_${step.label}_t${nextAttempt}`;

  appState.currentSampler = new FrameSampler(CONFIG.processing.target_fps);
  appState.currentRows = [];
  appState.currentReadCount = 0;
  appState.currentFrameIdx = 0;
  appState.currentElapsed = 0.0;
  appState.lastFrameWallMs = performance.now();
  appState.recordingState = "recording";

  updateRecordingControlsUI();
}

function togglePauseRecording() {
  if (appState.recordingState === "recording") {
    appState.recordingState = "paused";
    appState.lastFrameWallMs = null;
    updateRecordingControlsUI();
  } else if (appState.recordingState === "paused") {
    appState.recordingState = "recording";
    appState.lastFrameWallMs = performance.now();
    updateRecordingControlsUI();
  }
}

function finishActiveSegmentRecording() {
  if (appState.recordingState === "countdown") {
    dom.countdownOverlay.classList.add("hidden");
    appState.recordingState = "idle";
    updateRecordingControlsUI();
    return;
  }
  if (appState.recordingState !== "recording" && appState.recordingState !== "paused") {
    return;
  }

  const step = getActiveStep();
  const seg = appState.segments[step.id];

  seg.attempts += 1;
  seg.rows = [...appState.currentRows];
  seg.nRead = appState.currentReadCount;
  seg.elapsedSeconds = Number(appState.currentElapsed.toFixed(3));
  seg.segmentName = appState.currentSegmentName;
  seg.status = "recorded";

  appState.recordingState = "idle";
  appState.lastFrameWallMs = null;

  if (step.phase === PHASE_CALIBRATION) {
    appState.calibrationResult = computeCalibrationReference(seg.rows, CONFIG);
  }

  // Cek apakah masih ada tahap yang belum direkam
  const nextPendingStep = PROTOCOL_STEPS.find((s) => appState.segments[s.id].rows.length === 0);
  if (nextPendingStep) {
    selectStep(nextPendingStep.id);
    setSendStatus(
      `Tahap ${step.order}/5 (${step.title}) tersimpan. Silakan klik Mulai untuk Tahap ${nextPendingStep.order}/5 (${nextPendingStep.title}).`
    );
    return;
  }

  // Seluruh 5 tahap telah selesai direkam -> jadwalkan pengiriman otomatis
  updateRecordingControlsUI();
  scheduleSendToServer(3);
}

function scheduleSendToServer(delaySeconds = 3) {
  clearPendingSend();
  let remaining = delaySeconds;
  setSendStatus(
    `Semua tahap (5/5) selesai. Mengirim dalam ${remaining} dtk... (klik Ulangi Tahap untuk batal)`
  );
  updateRecordingControlsUI();

  appState.pendingSendInterval = setInterval(() => {
    remaining -= 1;
    if (remaining > 0) {
      setSendStatus(
        `Semua tahap (5/5) selesai. Mengirim dalam ${remaining} dtk... (klik Ulangi Tahap untuk batal)`
      );
    }
  }, 1000);

  appState.pendingSendTimer = setTimeout(() => {
    if (appState.pendingSendInterval !== null) {
      clearInterval(appState.pendingSendInterval);
      appState.pendingSendInterval = null;
    }
    appState.pendingSendTimer = null;
    saveSessionToServer();
  }, delaySeconds * 1000);
}

// ============================================================================
// 10. PENYUSUNAN TABEL FINAL, UNDUH FALLBACK, & PENGIRIMAN SERVER
// ============================================================================
export function collectSessionTables() {
  const calRows = appState.segments.calibration.rows;
  const sampleRowsAll = [];
  const validSampleRows = [];

  for (const cls of CONFIG.classes) {
    const segRows = [...appState.segments[cls].rows].sort((a, b) => a.frame_index - b.frame_index);
    for (const r of segRows) {
      sampleRowsAll.push(r);
      if (Number(r.is_valid_frame) === 1) {
        validSampleRows.push(r);
      }
    }
  }

  let activeCalib = appState.calibrationResult;
  let usedFallbackCalib = false;
  if (!activeCalib || !activeCalib.has_usable_reference) {
    const fallbackSource =
      appState.segments.tegak.rows.filter((r) => r.is_valid_frame === 1).length > 0
        ? appState.segments.tegak.rows
        : validSampleRows;
    if (fallbackSource.length > 0) {
      activeCalib = computeCalibrationReference(fallbackSource, CONFIG);
      usedFallbackCalib = true;
    }
  }

  const calibratedRows = validSampleRows.map((row) => {
    const out = {};
    for (const col of METADATA_COLUMNS) {
      out[col] = row[col];
    }
    for (const f of FEATURE_NAMES) {
      const refVal = activeCalib && activeCalib.reference ? activeCalib.reference[f] : null;
      out[`cal_${f}`] = calibrateValue(f, row[`raw_${f}`], refVal);
    }
    return out;
  });

  const allDiagnosticRows = [...calRows, ...sampleRowsAll];
  return {
    rawRows: validSampleRows,
    calibratedRows,
    diagnosticRows: allDiagnosticRows,
    calibrationRows: calRows,
    activeCalib,
    usedFallbackCalib,
  };
}

function triggerCsvDownload(filename, csvContent) {
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadAllSessionCsvs() {
  const { rawRows, calibratedRows, diagnosticRows } = collectSessionTables();
  if (diagnosticRows.length === 0) return;
  const pid = appState.participantId;
  const sid = appState.sessionId;

  triggerCsvDownload(`${pid}_${sid}_features_raw.csv`, rowsToCsv(rawRows, RAW_DATASET_COLUMNS));
  setTimeout(() => {
    triggerCsvDownload(
      `${pid}_${sid}_features_calibrated.csv`,
      rowsToCsv(calibratedRows, CAL_DATASET_COLUMNS)
    );
  }, 200);
  setTimeout(() => {
    triggerCsvDownload(
      `${pid}_${sid}_diagnostic_frames.csv`,
      rowsToCsv(diagnosticRows, DIAGNOSTIC_COLUMNS)
    );
  }, 400);
  setTimeout(() => {
    triggerCsvDownload(
      `${pid}_${sid}_upper_body_landmarks.csv`,
      rowsToCsv(diagnosticRows, UPPER_BODY_FULL_COLUMNS)
    );
  }, 600);
}

async function saveSessionToServer() {
  if (!validateIds()) {
    setSendStatus("Gagal kirim (Isi Kode Partisipan Diatas Sesuai Panduan!)", "bad", true);
    return;
  }

  const { rawRows, calibratedRows, diagnosticRows } = collectSessionTables();
  if (diagnosticRows.length === 0) {
    return;
  }

  const csvFiles = {
    features_raw: rowsToCsv(rawRows, RAW_DATASET_COLUMNS),
    features_calibrated: rowsToCsv(calibratedRows, CAL_DATASET_COLUMNS),
    diagnostic_frames: rowsToCsv(diagnosticRows, DIAGNOSTIC_COLUMNS),
    upper_body_landmarks: rowsToCsv(diagnosticRows, UPPER_BODY_FULL_COLUMNS),
  };

  const payload = {
    participant_id: appState.participantId,
    session_id: appState.sessionId,
    overwrite: true,
    csv_files: csvFiles,
    calibration: {
      segment_name: appState.segments.calibration.segmentName || "webcam_calibration_t1",
      n_read: appState.segments.calibration.nRead,
      elapsed_seconds: appState.segments.calibration.elapsedSeconds,
      rows: appState.segments.calibration.rows,
    },
    classes: {},
  };

  for (const cls of CONFIG.classes) {
    const seg = appState.segments[cls];
    payload.classes[cls] = {
      segment_name: seg.segmentName || `webcam_${cls}_t1`,
      n_read: seg.nRead,
      elapsed_seconds: seg.elapsedSeconds,
      rows: seg.rows,
    };
  }

  setSendStatus("Mengirim...");
  const abortController = new AbortController();
  appState.sendAbortController = abortController;
  updateRecordingControlsUI();

  const endpointsToTry = getCandidateApiBases()
    .map((base) => `${base}/api/save-session`)
    .concat([`${appState.apiBaseUrl}/api/save-session`, "/api/save-session"])
    .filter((v, i, a) => a.indexOf(v) === i);

  for (const url of endpointsToTry) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: abortController.signal,
      });
      if (res.ok) {
        const data = await res.json();
        if (
          data &&
          (data.ok ||
            data.status === "finalized" ||
            data.status === "staged" ||
            data.status === "staged_with_warnings")
        ) {
          if (appState.participantId) {
            appState.existingParticipants.add(appState.participantId);
          }
          appState.sendAbortController = null;
          updateRecordingControlsUI();
          setSendStatus("Terkirim", "ok", true);
          return;
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        appState.sendAbortController = null;
        updateRecordingControlsUI();
        setSendStatus("Pengiriman dibatalkan");
        return;
      }
    }
  }

  appState.sendAbortController = null;
  updateRecordingControlsUI();
  setSendStatus("Gagal kirim ke server. Silakan Coba lagi atau Unduh CSV.", "bad", true);
}

// ============================================================================
// 11. MAIN ANIMATION LOOP (requestAnimationFrame)
// ============================================================================
function mainLoop(nowMs) {
  try {
    const lmMap = detectPoseOnCurrentFrame(nowMs);
    const fres = computeFeatures(
      lmMap,
      CONFIG.processing.frame_width,
      CONFIG.processing.frame_height,
      CONFIG
    );

    if (appState.recordingState === "countdown") {
      const elapsedCountdown = (nowMs - appState.countdownStartMs) / 1000.0;
      const rem = Math.max(0.0, CONFIG.durations.countdown_seconds - elapsedCountdown);
      dom.countdownNumber.textContent = Math.ceil(rem);
      if (rem <= 0.0) {
        beginActiveSegmentRecording();
      }
    } else if (appState.recordingState === "recording") {
      const step = getActiveStep();
      const dt =
        appState.lastFrameWallMs === null ? 0.0 : Math.max(0.0, (nowMs - appState.lastFrameWallMs) / 1000.0);
      appState.lastFrameWallMs = nowMs;
      appState.currentElapsed += dt;
      appState.currentReadCount += 1;

      if (appState.currentSampler.accept(appState.currentElapsed)) {
        const row = buildFrameRow(
          step,
          appState.currentSegmentName,
          appState.currentFrameIdx,
          appState.currentElapsed,
          fres,
          lmMap
        );
        appState.currentRows.push(row);
      }
      appState.currentFrameIdx += 1;

      updateActiveMetricsDisplay(appState.currentElapsed, step.targetSeconds);

      if (appState.autoStop && appState.currentElapsed + 1e-9 >= step.targetSeconds) {
        finishActiveSegmentRecording();
      }
    }

    drawFrameAndLandmarks(lmMap);
  } finally {
    requestAnimationFrame(mainLoop);
  }
}

// ============================================================================
// 12. BOOTSTRAP APLIKASI
// ============================================================================
async function bootstrap() {
  bindDom();
  validateIds();
  renderStepsList();
  selectStep("calibration");
  updateRecordingControlsUI();

  const handleIdInput = () => {
    validateIds();
    updateRecordingControlsUI();
  };
  dom.inputParticipant.addEventListener("input", handleIdInput);
  dom.inputSession.addEventListener("input", handleIdInput);

  dom.btnStart.addEventListener("click", startRecordingFlow);
  dom.btnPause.addEventListener("click", togglePauseRecording);
  dom.btnStop.addEventListener("click", finishActiveSegmentRecording);

  if (dom.btnCameraEnable) {
    dom.btnCameraEnable.addEventListener("click", () => initCamera());
  }
  if (dom.btnCameraRestart) {
    dom.btnCameraRestart.addEventListener("click", () => initCamera());
  }
  if (dom.btnResetStep) {
    dom.btnResetStep.addEventListener("click", resetCurrentStep);
  }
  if (dom.btnClearAll) {
    dom.btnClearAll.addEventListener("click", resetEntireSession);
  }
  if (dom.btnRetrySend) {
    dom.btnRetrySend.addEventListener("click", saveSessionToServer);
  }
  if (dom.btnDownloadBundle) {
    dom.btnDownloadBundle.addEventListener("click", downloadAllSessionCsvs);
  }
  if (dom.btnSaveServer) {
    dom.btnSaveServer.addEventListener("click", saveSessionToServer);
  }

  requestAnimationFrame(mainLoop);
  initCamera();
  resolveApiBaseUrl().then(() => loadExistingParticipants());
  initMediaPipe("full");
}

if (typeof window !== "undefined" && typeof document !== "undefined") {
  window.addEventListener("DOMContentLoaded", bootstrap);
}
