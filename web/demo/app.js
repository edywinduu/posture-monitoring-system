/**
 * Sikap · web demo klasifikasi postur tubuh bagian atas.
 *
 * Alur: izin -> kamera + MediaPipe Pose -> kalibrasi tegak netral -> klasifikasi 4 kelas real-time.
 * Prediksi memakai model .joblib lewat demo_server.py (/api/demo/predict) bila tersedia;
 * kalau server/model belum ada, otomatis memakai baseline aturan dari config/settings.yaml.
 */
import {
  CLASSES, CLASS_INFO, CONFIG,
  landmarksToMap, computeFeatures, computeCalibration, applyCalibration,
  ruleBasedPredict, Smoother, SessionTracker, oneHot,
  landmarksToDrawMap, framingHint, UPPER_BODY_NAMES, UPPER_BODY_CONNECTIONS, CORE_CONNECTIONS,
} from "./posture.js";

const MP_VERSION = "0.10.14";
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const POSE_CDN = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";
const POSE_LOCAL = "/models/mediapipe/pose_landmarker_full.task";
const PREDICT_INTERVAL_MS = 150;     // ~6-7 prediksi per detik ke server
const NO_BODY_GRACE_S = 1.5;         // tubuh hilang lebih lama dari ini -> "tidak terbaca"
const RECOVER_S = 2.0;               // tegak selama ini -> peringatan ditutup
const COUNTDOWN_S = 3;

const $ = (id) => document.getElementById(id);
const dom = {
  consent: $("consent"), consentCheck: $("consentCheck"), consentAccept: $("consentAccept"), consentError: $("consentError"),
  modelSelect: $("modelSelect"), alertSelect: $("alertSelect"), modelNote: $("modelNote"),
  video: $("video"), overlay: $("overlay"), cameraMsg: $("cameraMsg"), cameraMsgText: $("cameraMsgText"), camHint: $("camHint"),
  calibLabel: $("calibLabel"), calibCount: $("calibCount"), calibFill: $("calibFill"), calibHint: $("calibHint"), calibReasons: $("calibReasons"),
  btnCalibrate: $("btnCalibrate"), btnPause: $("btnPause"), btnStop: $("btnStop"), btnDownloadJson: $("btnDownloadJson"),
  kanji: $("kanji"), nowName: $("nowName"), nowTimer: $("nowTimer"), nowTip: $("nowTip"),
  alert: $("alert"), alertTitle: $("alertTitle"), alertBody: $("alertBody"),
  bars: $("bars"), ribbon: $("ribbon"), sessionSummary: $("sessionSummary"),
  sessionStats: $("sessionStats"), sessionShare: $("sessionShare"),
  modelTable: $("modelTable"), compareNote: $("compareNote"), cmModel: $("cmModel"), cmSet: $("cmSet"), cmGrid: $("cmGrid"),
};

const state = {
  phase: "consent",            // consent | loading | ready | countdown | calibrating | running | paused
  pose: null,
  stream: null,
  lastVideoTime: -1,
  nextSampleT: 0,
  calibFrames: [],
  calibStart: 0,
  countdownEnd: 0,
  reference: null,
  smoother: new Smoother(1.0),
  lastValidT: 0,
  predictInflight: false,
  lastPredictAt: 0,
  serverFailCount: 0,
  pendingCal: null,
  server: { ok: false, available: {}, best: null, models_meta: {}, sklearn: false, message: "" },
  current: null,               // { label, proba }
  riskSince: null,
  tegakSince: null,
  alertShown: false,
  alerts: 0,
  tracker: new SessionTracker(),
  lastSessionReport: null,
  stats: null,
};

/* ====================================================================== */
/* 1. Izin                                                                */
/* ====================================================================== */
function openConsent() {
  if (typeof dom.consent.showModal === "function") dom.consent.showModal();
  else dom.consent.setAttribute("open", "");
}
dom.consent.addEventListener("cancel", (e) => e.preventDefault()); // wajib dijawab
dom.consentCheck.addEventListener("change", () => { dom.consentError.hidden = true; });
dom.consentAccept.addEventListener("click", () => {
  if (!dom.consentCheck.checked) { dom.consentError.hidden = false; return; }
  ensureAudioContext();
  dom.consent.close();
  start();
});

/* ====================================================================== */
/* 2. Server model (opsional)                                             */
/* ====================================================================== */
async function fetchJson(url, opts = {}, timeoutMs = 4000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...opts, signal: ctrl.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

const BASE_OPTION_LABELS = {
  auto: "Otomatis",
  random_forest: "Random Forest",
  svm: "SVM",
  mlp: "MLP",
  rule_based: "Baseline aturan",
};

async function loadServerInfo() {
  try {
    const info = await fetchJson("/api/demo/models");
    state.server = { ok: true, models_meta: {}, ...info };
    state.serverFailCount = 0;
    if (info.config) mergeConfig(info.config);
  } catch {
    state.server = { ok: false, available: {}, best: null, models_meta: {}, sklearn: false, message: "server demo tidak aktif" };
  }
  const metaMap = state.server.models_meta || {};
  for (const opt of dom.modelSelect.options) {
    const val = opt.value;
    const base = BASE_OPTION_LABELS[val] || opt.textContent.replace(/\s*\(.*\)$/, "");
    if (val === "auto") {
      const b = state.server.best;
      if (state.server.ok && b && (state.server.available?.best || state.server.available?.[b.model])) {
        const f1Txt = typeof b.mean_macro_f1 === "number" ? ` · ${(b.mean_macro_f1 * 100).toFixed(1)}% F1` : "";
        opt.textContent = `Otomatis (${b.display_name}${f1Txt})`;
      } else {
        opt.textContent = "Otomatis (terbaik)";
      }
      continue;
    }
    const ready = !!state.server.available?.[val];
    const trained = state.server.trained?.[val];
    const m = metaMap[val];
    if (ready && m && typeof m.mean_macro_f1 === "number") {
      opt.textContent = `${base} (${(m.mean_macro_f1 * 100).toFixed(1)}% F1)`;
    } else if (ready) {
      opt.textContent = base;
    } else if (val === "rule_based") {
      const f1 = m && typeof m.mean_macro_f1 === "number" ? ` (${(m.mean_macro_f1 * 100).toFixed(1)}% F1 · lokal)` : " (lokal)";
      opt.textContent = `${base}${f1}`;
    } else if (!state.server.ok) {
      opt.textContent = `${base} (butuh demo_server.py)`;
    } else if (!state.server.sklearn && (m?.path || trained)) {
      opt.textContent = `${base} (butuh .venv / sklearn)`;
    } else {
      opt.textContent = `${base} (belum dilatih)`;
    }
  }
  updateModelNote();
}

function mergeConfig(cfg) {
  if (cfg.landmarks) Object.assign(CONFIG.landmarks, cfg.landmarks);
  if (cfg.calibration) {
    const { max_mad, ...rest } = cfg.calibration;
    Object.assign(CONFIG.calibration, rest);
    if (max_mad) Object.assign(CONFIG.calibration.max_mad, max_mad);
  }
  if (cfg.rule_based_calibrated) Object.assign(CONFIG.rule_based_calibrated, cfg.rule_based_calibrated);
  if (cfg.target_fps) CONFIG.target_fps = cfg.target_fps;
  if (cfg.calibration_seconds) {
    CONFIG.calibration_seconds = cfg.calibration_seconds;
    if (["consent", "loading", "ready"].includes(state.phase) && !state.reference) {
      dom.calibCount.textContent = `0 / ${Math.round(CONFIG.calibration_seconds)}`;
    }
  }
}

/** Model yang benar-benar dipakai untuk pilihan dropdown saat ini. */
function resolveModel() {
  const choice = dom.modelSelect.value;
  const s = state.server;
  const meta = (s.models_meta || {})[choice];
  if (choice === "auto") {
    if (s.ok && (s.available?.best || (s.best && s.available?.[s.best.model]))) {
      const bestMeta = s.best || {};
      return {
        kind: "server",
        name: "auto",
        label: bestMeta.display_name || "Model terbaik",
        artifact: bestMeta.path ? bestMeta.path.split("/").pop() : "best_model_calibrated.joblib",
        meta: bestMeta,
      };
    }
    return { kind: "rule", name: "rule_based", label: "Baseline aturan (lokal)", fallback: true };
  }
  if (s.ok && s.available?.[choice]) {
    return {
      kind: "server",
      name: choice,
      label: (meta && meta.display_name) || BASE_OPTION_LABELS[choice] || choice,
      artifact: (meta && meta.path) ? meta.path.split("/").pop() : `calibrated_${choice}.joblib`,
      meta,
    };
  }
  return {
    kind: "rule",
    name: "rule_based",
    label: "Baseline aturan (lokal)",
    fallback: choice !== "rule_based" || s.ok,
  };
}

function updateModelNote() {
  const m = resolveModel();
  const s = state.server;
  let text;
  if (m.kind === "server") {
    const f1 = m.meta && typeof m.meta.mean_macro_f1 === "number"
      ? ` · F1 LOSO ${(m.meta.mean_macro_f1 * 100).toFixed(1)}%` : "";
    const art = m.artifact ? ` (${m.artifact})` : "";
    text = `memakai ${m.label}${art} · fitur terkalibrasi${f1}`;
  } else if (m.fallback) {
    const anyTrained = Object.values(s.trained || {}).some(Boolean)
      || Object.values(s.models_meta || {}).some((x) => x && x.path);
    const why = !s.ok ? "server demo_server.py tidak aktif"
      : !s.sklearn ? (anyTrained ? "model sudah ada, tapi scikit-learn belum terpasang di Python ini" : "scikit-learn belum terpasang")
      : "model .joblib belum tersedia (jalankan src/05_train_models.py)";
    text = `${why} · sementara memakai baseline aturan dari settings.yaml`;
  } else {
    text = "memakai baseline aturan ambang lokal · fitur terkalibrasi";
  }
  dom.modelNote.textContent = text;
  dom.modelNote.classList.toggle("warn", !!m.fallback);
}

dom.modelSelect.addEventListener("change", () => {
  state.smoother.reset();
  updateModelNote();
});

/* ====================================================================== */
/* 3. Kamera + MediaPipe                                                  */
/* ====================================================================== */
function showCameraMsg(text) {
  dom.cameraMsgText.textContent = text;
  dom.cameraMsg.hidden = !text;
}

async function initCamera() {
  const tries = [
    { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
    true,
  ];
  let lastErr;
  for (const video of tries) {
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
      dom.video.srcObject = state.stream;
      await dom.video.play();
      return;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr;
}

async function initPose() {
  const { FilesetResolver, PoseLandmarker } = await import(`${MP_BASE}/vision_bundle.mjs`);
  const vision = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
  const urls = [];
  try {
    const head = await fetch(POSE_LOCAL, { method: "HEAD" });
    if (head.ok) urls.push(POSE_LOCAL);
  } catch { /* pakai CDN */ }
  urls.push(POSE_CDN);

  let lastErr;
  for (const modelAssetPath of urls) {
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
  throw lastErr || new Error("PoseLandmarker gagal dimuat");
}

async function start() {
  state.phase = "loading";
  showCameraMsg("Menyalakan kamera…");
  try {
    await initCamera();
  } catch (err) {
    showCameraMsg(err && err.name === "NotAllowedError"
      ? "Izin kamera ditolak. Izinkan kamera di pengaturan browser, lalu muat ulang halaman."
      : "Kamera tidak bisa dibuka. Pastikan tidak dipakai aplikasi lain, lalu muat ulang halaman.");
    return;
  }
  showCameraMsg("Memuat model pembaca pose (MediaPipe)…");
  try {
    state.pose = await initPose();
  } catch (err) {
    console.error(err);
    showCameraMsg("Model MediaPipe gagal dimuat. Periksa koneksi internet, lalu muat ulang halaman.");
    return;
  }
  showCameraMsg("");
  state.phase = "ready";
  dom.btnCalibrate.disabled = false;
  dom.calibCount.textContent = `0 / ${Math.round(CONFIG.calibration_seconds)}`;
  requestAnimationFrame(loop);
}

/* ====================================================================== */
/* 4. Loop per frame                                                      */
/* ====================================================================== */
function loop() {
  requestAnimationFrame(loop);
  const v = dom.video;
  if (!state.pose || v.readyState < 2 || state.phase === "paused") return;
  if (v.currentTime === state.lastVideoTime) return;

  const nowMs = performance.now();
  const t = nowMs / 1000;
  const interval = 1 / CONFIG.target_fps;
  if (t < state.nextSampleT) return;
  state.nextSampleT = Math.max(state.nextSampleT + interval, t);
  state.lastVideoTime = v.currentTime;

  let result;
  try {
    result = state.pose.detectForVideo(v, nowMs);
  } catch (err) {
    console.warn(err);
    return;
  }
  const W = v.videoWidth, H = v.videoHeight;
  const lm = result.landmarks && result.landmarks[0];
  const map = landmarksToMap(lm);
  const feat = computeFeatures(map, W, H);
  draw(landmarksToDrawMap(lm), W, H);
  const hint = feat.valid ? "" : framingHint(feat.reasons);
  if (dom.camHint.textContent !== hint) dom.camHint.textContent = hint;
  dom.camHint.hidden = !hint;

  if (state.phase === "countdown") tickCountdown(t);
  else if (state.phase === "calibrating") tickCalibration(t, feat);
  else if (state.phase === "running") tickRunning(t, feat);
}

/**
 * Kerangka kepala-bahu, sama susunannya dengan web perekaman Edy (web/app.js drawFrameAndLandmarks):
 * 13 titik, garis inti (bahu, telinga, hidung-telinga) lebih tebal, titik tengah bahu, dan garis
 * putus-putus bahu -> hidung. Titik yang kurang jelas (visibility < 0.5) tetap digambar, warna abu.
 */
function draw(map, W, H) {
  const c = dom.overlay;
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const g = c.getContext("2d");
  g.clearRect(0, 0, W, H);
  if (!map) return;
  const visThr = CONFIG.landmarks.visibility_threshold;
  const s = Math.max(1, W / 960);
  const P = (n) => (map[n] ? { x: map[n].x * W, y: map[n].y * H, vis: map[n].visibility } : null);

  for (const [a, b] of UPPER_BODY_CONNECTIONS) {
    const pa = P(a), pb = P(b);
    if (!pa || !pb) continue;
    const core = CORE_CONNECTIONS.has(`${a}|${b}`);
    const ok = pa.vis >= visThr && pb.vis >= visThr;
    g.strokeStyle = !ok ? "rgba(167,163,149,.8)" : core ? "#f4f1ea" : "rgba(244,241,234,.55)";
    g.lineWidth = (core ? 2.5 : 1.5) * s;
    g.beginPath(); g.moveTo(pa.x, pa.y); g.lineTo(pb.x, pb.y); g.stroke();
  }

  const ls = P("LEFT_SHOULDER"), rs = P("RIGHT_SHOULDER"), nose = P("NOSE");
  if (ls && rs) {
    const mx = (ls.x + rs.x) / 2, my = (ls.y + rs.y) / 2;
    if (nose) {
      g.strokeStyle = "#f4f1ea";
      g.lineWidth = 1.5 * s;
      g.setLineDash([5 * s, 4 * s]);
      g.beginPath(); g.moveTo(mx, my); g.lineTo(nose.x, nose.y); g.stroke();
      g.setLineDash([]);
    }
    g.fillStyle = "#5b7a6c";
    g.beginPath(); g.arc(mx, my, 5 * s, 0, Math.PI * 2); g.fill();
  }

  const core = new Set(["NOSE", "LEFT_EAR", "RIGHT_EAR", "LEFT_SHOULDER", "RIGHT_SHOULDER"]);
  for (const name of UPPER_BODY_NAMES) {
    const p = P(name);
    if (!p) continue;
    const isCore = core.has(name);
    const ok = p.vis >= visThr;
    g.fillStyle = !ok ? "#8a877e" : name === "NOSE" ? "#c8432b" : isCore ? "#f4f1ea" : "#d8d4c8";
    g.beginPath(); g.arc(p.x, p.y, (isCore ? 5.5 : 3.5) * s, 0, Math.PI * 2); g.fill();
    g.strokeStyle = "#2a2a28";
    g.lineWidth = 1.25 * s;
    g.stroke();
  }
}

/* ====================================================================== */
/* 5. Kalibrasi                                                           */
/* ====================================================================== */
dom.btnCalibrate.addEventListener("click", () => {
  if (!["ready", "running", "paused"].includes(state.phase) && !dom.calibReasons.childElementCount) return;
  ensureAudioContext();
  state.reference = null;
  state.calibFrames = [];
  state.smoother.reset();
  resetRisk();
  dom.calibReasons.hidden = true;
  dom.calibReasons.innerHTML = "";
  dom.btnCalibrate.disabled = true;
  dom.btnPause.disabled = true;
  dom.btnPause.textContent = "Jeda";
  dom.btnStop.disabled = true;
  dom.btnDownloadJson.hidden = true;
  state.countdownEnd = performance.now() / 1000 + COUNTDOWN_S;
  state.phase = "countdown";
  dom.calibLabel.textContent = "BERSIAP · DUDUK TEGAK";
  dom.calibHint.textContent = "Duduk tegak seperti biasa dan tetap diam. Kalibrasi dimulai sebentar lagi.";
  dom.calibFill.style.width = "0%";
  setNow(null, "Bersiap kalibrasi");
});

function tickCountdown(t) {
  const left = Math.ceil(state.countdownEnd - t);
  dom.calibCount.textContent = left > 0 ? `mulai dalam ${left}` : "mulai";
  if (t >= state.countdownEnd) {
    state.phase = "calibrating";
    state.calibStart = t;
    dom.calibLabel.textContent = "KALIBRASI · TAHAN POSISI";
    dom.calibHint.textContent = "Tahan posisi tegak. Jangan banyak bergerak sampai garis penuh.";
  }
}

function tickCalibration(t, feat) {
  state.calibFrames.push({ valid: feat.valid, features: feat.features });
  const dur = CONFIG.calibration_seconds;
  const elapsed = Math.min(t - state.calibStart, dur);
  dom.calibFill.style.width = `${(elapsed / dur) * 100}%`;
  dom.calibCount.textContent = `${Math.floor(elapsed)} / ${Math.round(dur)}`;
  if (elapsed < dur) return;

  const calib = computeCalibration(state.calibFrames);
  dom.btnCalibrate.disabled = false;
  if (!calib.passed) {
    state.phase = "ready";
    dom.calibLabel.textContent = "KALIBRASI BELUM BERHASIL";
    dom.calibHint.textContent = "Coba lagi: pastikan kepala, telinga, dan kedua bahu terlihat, cahaya cukup, dan badan diam.";
    dom.calibReasons.innerHTML = [...new Set(calib.reasons)].map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    dom.calibReasons.hidden = false;
    dom.btnCalibrate.textContent = "Ulangi kalibrasi";
    setNow(null, "Kalibrasi belum berhasil");
    return;
  }
  state.reference = calib.reference;
  state.phase = "running";
  state.lastValidT = t;
  dom.calibLabel.textContent = "KALIBRASI SELESAI";
  dom.calibCount.textContent = `${calib.n_valid} frame`;
  dom.calibHint.textContent = "Postur tegak kamu sudah jadi acuan. Sekarang duduk seperti biasa.";
  dom.btnCalibrate.textContent = "Kalibrasi ulang";
  startSession(calib.reference, t);
}

/* ====================================================================== */
/* 6. Klasifikasi                                                         */
/* ====================================================================== */
function tickRunning(t, feat) {
  if (feat.valid) {
    state.lastValidT = t;
    const cal = applyCalibration(feat.features, state.reference);
    const model = resolveModel();
    if (model.kind === "rule") {
      state.smoother.push(t, oneHot(ruleBasedPredict(cal)));
    } else {
      requestServerPrediction(t, cal, model.name);
    }
  }

  const bodyLost = t - state.lastValidT > NO_BODY_GRACE_S;
  if (bodyLost) state.smoother.reset();
  state.current = bodyLost ? null : state.smoother.current();
  if (state.tracker.update(t, state.current)) {
    drawRibbon();
    renderSessionStats();
  }
  updateRisk(t);
  render(t, bodyLost);
}

async function requestServerPrediction(t, cal, modelName) {
  const now = performance.now();
  if (state.predictInflight || now - state.lastPredictAt < PREDICT_INTERVAL_MS) return;
  state.predictInflight = true;
  state.lastPredictAt = now;
  try {
    const res = await fetchJson("/api/demo/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: modelName, features: cal }),
    }, 2000);
    state.serverFailCount = 0;
    if (res && res.label) state.smoother.push(t, res.proba || oneHot(res.label));
  } catch (err) {
    state.serverFailCount += 1;
    state.smoother.push(t, oneHot(ruleBasedPredict(cal)));
    if (state.serverFailCount >= 3) {
      console.warn("Prediksi server gagal berulang kali, beralih ke baseline aturan lokal:", err);
      state.server.ok = false;
      updateModelNote();
    }
  } finally {
    state.predictInflight = false;
  }
}

let audioCtx = null;

function ensureAudioContext() {
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    if (!audioCtx) audioCtx = new Ctx();
    if (audioCtx.state === "suspended") audioCtx.resume();
    return audioCtx;
  } catch {
    return null;
  }
}

function playAlertBeep() {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    [0, 0.18].forEach((offset) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(880, now + offset);
      gain.gain.setValueAtTime(0.0001, now + offset);
      gain.gain.exponentialRampToValueAtTime(0.25, now + offset + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.13);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + offset);
      osc.stop(now + offset + 0.14);
    });
  } catch {
    // Abaikan jika perangkat audio tidak tersedia
  }
}

function resetRisk() {
  state.riskSince = null;
  state.tegakSince = null;
  state.alertShown = false;
  dom.alert.hidden = true;
}

function updateRisk(t) {
  const label = state.current ? state.current.label : null;
  const limit = Number(dom.alertSelect.value);
  if (label && label !== "tegak") {
    if (state.riskSince === null) state.riskSince = t;
    state.tegakSince = null;
    if (!state.alertShown && t - state.riskSince >= limit) {
      state.alertShown = true;
      state.alerts += 1;
      const info = CLASS_INFO[label];
      dom.alertTitle.textContent = `Sudah ${limit} detik ${info.name.toLowerCase()}`;
      dom.alertBody.textContent = info.tip;
      dom.alert.hidden = false;
      playAlertBeep();
    }
  } else if (label === "tegak") {
    if (state.tegakSince === null) state.tegakSince = t;
    if (t - state.tegakSince >= RECOVER_S) {
      state.riskSince = null;
      if (state.alertShown) { state.alertShown = false; dom.alert.hidden = true; }
    }
  }
}

/* ====================================================================== */
/* 7. Tampilan                                                            */
/* ====================================================================== */
function buildBars() {
  dom.bars.innerHTML = CLASSES.map((c) => `
    <div class="bar" data-c="${c}">
      <span class="label">${CLASS_INFO[c].name}</span>
      <span class="track"><i></i></span>
      <span class="pct">0</span>
    </div>`).join("");
}

function setNow(label, text, timer = "—") {
  const info = label ? CLASS_INFO[label] : null;
  dom.kanji.className = "sun-mark" + (info ? (label === "tegak" ? " ok" : " bad") : "");
  dom.nowName.textContent = info ? info.name : text;
  dom.nowTimer.textContent = timer;
  dom.nowTip.textContent = info ? info.tip : (text === "Tubuh tidak terbaca"
    ? "Pastikan kepala, kedua telinga, dan kedua bahu masuk ke kamera."
    : "Setelah kalibrasi, postur kamu dibaca setiap saat.");
  dom.nowTip.classList.toggle("bad", !!info && label !== "tegak");
}

function render(t, bodyLost) {
  const cur = state.current;
  if (bodyLost || !cur) {
    setNow(null, bodyLost ? "Tubuh tidak terbaca" : "Membaca postur…");
  } else {
    const limit = Number(dom.alertSelect.value);
    const timer = cur.label === "tegak"
      ? "postur aman"
      : `${Math.floor(t - (state.riskSince ?? t))} dtk · ingatkan di ${limit}`;
    setNow(cur.label, "", timer);
  }
  for (const el of dom.bars.children) {
    const c = el.dataset.c;
    const p = cur ? cur.proba[c] || 0 : 0;
    el.querySelector("i").style.width = `${(p * 100).toFixed(1)}%`;
    el.querySelector(".pct").textContent = Math.round(p * 100);
    const active = !!cur && cur.label === c;
    el.classList.toggle("active", active);
    el.classList.toggle("bad", active && c !== "tegak");
  }
}

/* ---------- riwayat & pelacakan sesi ---------- */
function startSession(reference, t = performance.now() / 1000) {
  state.tracker.startSession(reference, t);
  state.alerts = 0;
  state.lastSessionReport = null;
  dom.btnPause.disabled = false;
  dom.btnPause.textContent = "Jeda";
  dom.btnStop.disabled = false;
  dom.btnDownloadJson.hidden = true;
  drawRibbon();
  renderSessionStats();
}

function downloadSessionJson(report = state.lastSessionReport) {
  if (!report) return;
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${report.session_id || `session_${Date.now()}`}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function finishSession({ sendToServer = true, download = false } = {}) {
  const report = state.tracker.finishSession();
  state.lastSessionReport = report;
  state.phase = "ready";
  state.current = null;
  state.smoother.reset();
  resetRisk();
  dom.btnPause.disabled = true;
  dom.btnPause.textContent = "Jeda";
  dom.btnStop.disabled = true;
  dom.btnDownloadJson.hidden = false;
  dom.calibLabel.textContent = "SESI SELESAI";
  dom.calibHint.textContent = "Ringkasan sesi siap. Klik Unduh JSON untuk menyimpan metadata atau Kalibrasi ulang untuk sesi baru.";
  setNow(null, "Sesi selesai", `${fmtDur(report.total_duration_seconds)} · klik Unduh JSON`);
  drawRibbon();
  renderSessionStats();

  if (sendToServer && state.server.ok) {
    try {
      await fetchJson("/api/demo/session-summary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(report),
      }, 4000);
    } catch (err) {
      console.warn("Gagal menyimpan ringkasan sesi ke server:", err);
    }
  }
  if (download) downloadSessionJson(report);
  return report;
}

function drawRibbon() {
  const c = dom.ribbon;
  const w = c.clientWidth || 600;
  if (c.width !== w) c.width = w;
  const g = c.getContext("2d");
  const tl = state.tracker.timeline;
  g.clearRect(0, 0, c.width, c.height);
  if (!tl.length) return;
  const n = Math.max(tl.length, 60);
  const bw = c.width / n;
  tl.forEach((lab, i) => {
    g.fillStyle = lab === "none" ? "#dcd8cc" : lab === "tegak" ? "#5b7a6c" : "#c8432b";
    g.fillRect(i * bw, 0, Math.ceil(bw), c.height);
  });
}

function fmtDur(sec) {
  const m = Math.floor(sec / 60), s = sec % 60;
  return m ? `${m} mnt ${s} dtk` : `${s} dtk`;
}

function renderSessionStats() {
  const tr = state.tracker;
  const report = state.lastSessionReport && !tr.active ? state.lastSessionReport : tr.buildSummary();
  const bs = report.behavioral_summary;
  const s = tr.seconds;
  const total = report.total_duration_seconds;
  const read = total - (s.none || 0);
  const pct = (k) => (bs.distribution_percentage[k] ?? 0);
  const confPct = (v) => (v > 0 ? `${(v * 100).toFixed(1)}%` : "—");

  dom.sessionSummary.textContent = total
    ? `${fmtDur(total)} · tegak ${Math.round(pct("tegak"))}% · ${state.alerts} peringatan`
    : "belum ada data";
  dom.sessionStats.innerHTML = [
    ["ID Sesi", report.session_id || "—"],
    ["Lama sesi", fmtDur(total)],
    ...CLASSES.map((c) => [
      CLASS_INFO[c].name,
      `${fmtDur(bs.distribution_seconds[c])} (${pct(c).toFixed(1)}%) · conf ${confPct(bs.average_confidence_per_class[c])}`,
    ]),
    ["Tidak terbaca", fmtDur(s.none || 0)],
    ["Transisi postur", `${bs.total_transitions} kali`],
    ["Postur buruk terlama", fmtDur(bs.max_consecutive_bad_posture_sec)],
    ["Rata-rata confidence", confPct(bs.average_confidence)],
    ["Peringatan", String(state.alerts)],
    ["Model", resolveModel().label],
  ].map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(v)}</dd>`).join("");
  dom.sessionShare.innerHTML = read
    ? CLASSES.filter((c) => s[c]).map((c) =>
        `<i style="flex:${s[c]};background:${c === "tegak" ? "var(--sage)" : "var(--red)"};opacity:${c === "tegak" ? 1 : 0.55 + 0.15 * CLASSES.indexOf(c)}" title="${CLASS_INFO[c].name}"></i>`).join("")
    : "";
}

/* ---------- jeda, akhiri, & unduh ---------- */
dom.btnPause.addEventListener("click", () => {
  if (state.phase === "running") {
    state.phase = "paused";
    dom.btnPause.textContent = "Lanjutkan";
    setNow(null, "Dijeda");
    resetRisk();
  } else if (state.phase === "paused") {
    state.phase = "running";
    state.lastValidT = performance.now() / 1000;
    state.tracker.resumeTiming(state.lastValidT);
    state.smoother.reset();
    dom.btnPause.textContent = "Jeda";
  }
});

dom.btnStop.addEventListener("click", () => {
  if (["running", "paused"].includes(state.phase)) finishSession();
});

dom.btnDownloadJson.addEventListener("click", () => downloadSessionJson());

window.postureSession = {
  startSession,
  finishSession,
  downloadSessionJson,
  getSummary: () => state.tracker.buildSummary(),
};

/* ====================================================================== */
/* 8. Statistik evaluasi model (dari laporan LOSO)                        */
/* ====================================================================== */
const LABEL_SHORT = { tegak: "Tegak", kepala_maju: "K. maju", membungkuk: "Bungkuk", miring: "Miring" };
const pct1 = (v) => (typeof v === "number" ? `${(v * 100).toFixed(1)}` : "—");

async function loadStats() {
  try {
    state.stats = await fetchJson("/api/demo/stats", {}, 6000);
  } catch {
    state.stats = null;
  }
  const st = state.stats;
  if (!st || !st.available) {
    dom.modelTable.innerHTML = `<p class="hint">${escapeHtml(st?.message ||
      "Laporan evaluasi belum tersedia. Jalankan demo lewat web/demo/demo_server.py setelah src/05_train_models.py selesai.")}</p>`;
    dom.cmModel.innerHTML = "";
    dom.cmGrid.innerHTML = `<p class="hint">Belum ada data.</p>`;
    return;
  }
  renderModelTable(st);
  dom.cmModel.innerHTML = st.models.map((m) => `<option value="${m.model}">${escapeHtml(m.display_name)}</option>`).join("");
  if (st.best?.calibrated?.model) dom.cmModel.value = st.best.calibrated.model;
  renderCm();
}

function renderModelTable(st) {
  const rows = st.models.map((m) => {
    const cal = m.calibrated || {}, raw = m.raw || {};
    const d = typeof cal.mean_macro_f1 === "number" && typeof raw.mean_macro_f1 === "number" ? cal.mean_macro_f1 - raw.mean_macro_f1 : null;
    const best = st.best?.calibrated?.model === m.model;
    const dTxt = d === null ? "—" : `${d >= 0 ? "+" : ""}${(d * 100).toFixed(1)}`;
    return `<tr class="${best ? "best" : ""}">
      <td>${escapeHtml(m.display_name)}</td>
      <td>${pct1(cal.mean_accuracy)}</td>
      <td>${pct1(cal.mean_macro_f1)}<span class="hint"> ±${pct1(cal.std_macro_f1)}</span></td>
      <td>${pct1(raw.mean_macro_f1)}</td>
      <td class="${d === null ? "" : d >= 0 ? "up" : "down"}">${dTxt}</td>
    </tr>`;
  }).join("");
  dom.modelTable.innerHTML = `
    <table class="models">
      <thead><tr><th>MODEL</th><th>AKURASI KAL.</th><th>F1 KAL.</th><th>F1 MENTAH</th><th>Δ F1</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
  const n = st.n_participants ? `${st.n_participants} partisipan, ` : "";
  dom.compareNote.textContent = `Rata-rata per partisipan dengan validasi Leave-One-Subject-Out (${n}kohort dev), dalam persen. ` +
    `Δ F1 = selisih F1 fitur terkalibrasi dan mentah. Titik merah = model terbaik yang dipakai pilihan "Otomatis".`;
}

function renderCm() {
  const st = state.stats;
  if (!st || !st.available) return;
  const m = st.models.find((x) => x.model === dom.cmModel.value);
  const block = m && m[dom.cmSet.value];
  const cm = block && block.confusion_matrix_normalized;
  if (!cm) { dom.cmGrid.innerHTML = `<p class="hint">Tidak ada data untuk kombinasi ini.</p>`; return; }
  const labels = st.classes || CLASSES;
  const cols = labels.length + 1;
  dom.cmGrid.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
  let html = `<span class="h"></span>` + labels.map((l) => `<span class="h" title="${l}">${LABEL_SHORT[l] || l}</span>`).join("");
  cm.forEach((row, i) => {
    html += `<span class="h" title="${labels[i]}">${LABEL_SHORT[labels[i]] || labels[i]}</span>`;
    row.forEach((v, j) => {
      const a = Math.max(0, Math.min(1, v));
      const color = i === j ? `rgba(91,122,108,${0.12 + a * 0.75})` : `rgba(200,67,43,${a * 0.8})`;
      const ink = a > 0.55 ? "#f4f1ea" : "#2a2a28";
      html += `<span class="c${i === j ? " diag" : ""}" style="background:${color};color:${ink}">${Math.round(v * 100)}</span>`;
    });
  });
  dom.cmGrid.innerHTML = html;
}
dom.cmModel.addEventListener("change", renderCm);
dom.cmSet.addEventListener("change", renderCm);

/* ====================================================================== */
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

buildBars();
renderSessionStats();
loadServerInfo();
loadStats();
window.addEventListener("resize", drawRibbon);
openConsent();
