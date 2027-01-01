// Runs the browser side of on-device analysis: decodes the chosen file frame by frame, finds the poses,
// and sends only each shot's landmarks to the server to be scored. The video itself never leaves the device.
import { buildResult, findShots, parseTime, sampleTimes, shotPayload, videoAngle } from "./device.mjs";
import { Eyes, fromBounds, grow, paint, toDetections } from "./live/detect.mjs";
import { createLandmarkers } from "./live/pose.mjs";
import { ShooterLock } from "./live/tracker.mjs";
import { look, plan } from "./live/trajectory.mjs";

const MAX_SIDE = 960;                       // as app/pose.py
const LOAD_S = 20, SEEK_S = 10, MODEL_S = 90, SCORE_S = 180;
const KEYFRAME = 5;                        // the tapped player is looked for by the detector this often
const CHECK_S = 1, CROWD_HOLD_S = 3;        // when to look past the locked shooter, as the live screen
const HASH_LIMIT = 500 * 1024 * 1024;

// Failures of this browser to read or track the video: the caller uploads it to the server instead.
export class DeviceError extends Error {}

let landmarkers = null;
let loading = null; // the promise of them, so a cancelled analysis does not load them twice
let clock = 0; // MediaPipe needs timestamps that only move forward, across videos too

// Resolve with the promise, unless it takes too long or the analysis is cancelled.
function guard(promise, seconds, signal, what) {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const stop = () => reject(signal.reason);
    const timer = setTimeout(() => reject(new DeviceError(`${what} took too long`)), seconds * 1000);
    signal.addEventListener("abort", stop, { once: true });
    promise.then(resolve, reject).finally(() => {
      clearTimeout(timer);
      signal.removeEventListener("abort", stop);
    });
  });
}

// The next `name` event of a video; a decoding error rejects.
const next = (video, name) => new Promise((resolve, reject) => {
  const done = (event) => {
    video.removeEventListener(name, done);
    video.removeEventListener("error", done);
    if (event.type === "error") reject(new DeviceError("this browser can't play the video's format"));
    else resolve();
  };
  video.addEventListener(name, done);
  video.addEventListener("error", done);
});

async function open(video, url, signal) {
  const ready = next(video, "loadedmetadata");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;
  await guard(ready, LOAD_S, signal, "Opening the video");
  if (!video.videoWidth || !Number.isFinite(video.duration)) throw new DeviceError("this browser can't decode the video");
  // iPhones decode nothing until a video has played.
  await guard(video.play().then(() => video.pause(), () => {}), LOAD_S, signal, "Starting the video");
}

async function seek(video, t, signal) {
  const done = next(video, "seeked");
  video.currentTime = t;
  await guard(done, SEEK_S, signal, "Reading a frame");
}

// A blank frame makes a tracker forget whoever it was following.
function forget(canvas) {
  canvas.width = canvas.height = 256;
  for (const landmarker of [landmarkers.solo, landmarkers.crowd]) landmarker.detectForVideo(canvas, clock += 1000);
  clock += 1000;
}

async function track(file, { hand, start, end, lock, signal, onProgress }) {
  const video = document.createElement("video");
  const url = URL.createObjectURL(file);
  try {
    await open(video, url, signal);
    let times;
    try { times = sampleTimes(video.duration, start, end); }
    catch (error) { throw Object.assign(error, { user: true }); }
    loading ??= createLandmarkers();
    landmarkers = await guard(loading, MODEL_S, signal, "Loading the pose model");
    const scale = Math.min(1, MAX_SIDE / Math.max(video.videoWidth, video.videoHeight));
    const canvas = document.createElement("canvas");
    forget(canvas);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext("2d");
    const base = clock;
    const samples = [];
    // A tapped player: find them in keyframes first, then pose only their box in every frame.
    let boxes = null;
    if (lock) {
      const keys = [];
      for (let i = 0; i < times.length; i += KEYFRAME) {
        await seek(video, times[i] + 0.001, signal);
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const people = toDetections(landmarkers.detector.detect(canvas), canvas.width, canvas.height).people;
        const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
        keys.push({ i, t: times[i], boxes: people.map((p) => p.box), looks: people.map((p) => look(pixels, p.box)) });
        onProgress(0.2 * i / times.length);
      }
      boxes = plan(keys, times, canvas.width / canvas.height, lock);
    }
    if (boxes) {
      const masked = document.createElement("canvas");
      for (const [i, t] of times.entries()) {
        let poses = [];
        if (boxes[i]) {
          await seek(video, t + 0.001, signal);
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          clock = Math.max(base + Math.round(t * 1000), clock + 1);
          const posed = [grow(boxes[i])];
          const bounds = paint(masked, canvas, canvas.width, canvas.height, posed);
          poses = fromBounds(landmarkers.solo.detectForVideo(masked, clock), bounds, posed).slice(0, 1);
        }
        samples.push({ t, poses });
        onProgress(0.2 + 0.8 * samples.length / times.length);
      }
      return { samples, tracked: true, aspect: canvas.width / canvas.height, duration: video.duration };
    }
    // Who is locked, so that once someone is, only their box is posed (with a look around every so often).
    const eyes = new Eyes(landmarkers);
    const shooter = new ShooterLock(hand, canvas.width / canvas.height);
    if (lock) shooter.tap(lock.x, lock.y);
    let checkAt = 0, crowdUntil = 0;
    for (const t of times) {
      await seek(video, t + 0.001, signal); // just past the frame boundary
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      clock = Math.max(base + Math.round(t * 1000), clock + 1);
      const waiting = lock && t < lock.t;
      const all = waiting || t >= checkAt || t < crowdUntil;
      const poses = eyes.look(canvas, canvas.width, canvas.height, clock, t,
        { target: waiting ? null : shooter.target, all, tap: lock && !shooter.byTap ? lock : null });
      if (t >= checkAt) {
        checkAt = t + CHECK_S;
        if (eyes.crowded) crowdUntil = t + CROWD_HOLD_S;
      }
      if (!waiting) shooter.select(poses, t);
      samples.push({ t, poses });
      onProgress(samples.length / times.length);
    }
    return { samples, aspect: canvas.width / canvas.height, duration: video.duration };
  } finally {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  }
}

const hex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");

// Load fresh models next time: after a failure in them or in loading them, they cannot be trusted.
function discard() {
  for (const landmarker of Object.values(landmarkers ?? {})) landmarker.close();
  landmarkers = loading = null;
}

// Names the clip for its training labels: the SHA-1 the server would compute for an upload, so that
// relabelling replaces. Without crypto.subtle (plain http) it is made from the file's name, size and date.
async function fingerprint(file) {
  if (crypto.subtle && file.size <= HASH_LIMIT) {
    return hex(new Uint8Array(await crypto.subtle.digest("SHA-1", await file.arrayBuffer())));
  }
  const text = `${file.name}|${file.size}|${file.lastModified}`;
  return Array.from({ length: 5 }, (_, seed) => {
    let h = 2166136261 ^ seed;
    for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
    return (h >>> 0).toString(16).padStart(8, "0");
  }).join("");
}

async function send(url, body, signal) {
  const limit = new AbortController();
  const stop = () => limit.abort(signal.reason);
  const timer = setTimeout(() => limit.abort(new Error("The server took too long to answer. Try again.")), SCORE_S * 1000);
  signal.addEventListener("abort", stop, { once: true });
  try {
    signal.throwIfAborted();
    const response = await fetch(url, {
      signal: limit.signal,
      ...(body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`);
    return data;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", stop);
  }
}

// options: hand, angle ("auto" to have it detected), start and end (as typed), slowmo, lock, signal, onStep(step, text).
// Returns {result, path, sessionId, start, end}; start and end are seconds of the video.
export async function analyseOnDevice(file, { hand, angle, start, end, slowmo, lock, personal, signal, onStep }) {
  const from = parseTime(start) ?? 0, to = parseTime(end);
  onStep(0, "Opening the video on this device…");
  let samples, tracked, aspect, duration, shots;
  try {
    ({ samples, tracked, aspect, duration } = await track(file, {
      hand, start: from, end: to, lock, signal,
      onProgress: (share) => onStep(1, `Tracking 3D pose ${Math.round(share * 100)}%`),
    }));
  } catch (error) {
    if (signal.aborted || error.user) throw error;
    // Anything but a video this browser cannot read may have broken the models.
    if (!(error instanceof DeviceError) || /model|Reading a frame/.test(error.message)) discard();
    throw error instanceof DeviceError ? error : new DeviceError(error.message);
  }
  try { shots = findShots(samples, { hand, aspect, start: from, slowmo, lock, tracked }); }
  catch (error) { throw new DeviceError(error.message); } // e.g. the tapped player is too small to see here
  onStep(2, "Scoring form…");
  const model = await send("/api/warmup", null, signal);
  const session = hex(crypto.getRandomValues(new Uint8Array(16)));
  const clip = { digest: await fingerprint(file), start, end };
  const view = angle === "auto" ? videoAngle(shots.events) : angle; // one camera: one view for all its shots
  const scored = [];
  for (const event of shots.events.filter((e) => e.status === "rep")) {
    const body = { session_id: session, hand, angle: view, aspect, clip, personal, ...shotPayload(event),
      ...(hand === "auto" && { detected: event.hand }) };
    scored.push({ event, scored: await send("/api/score-rep", body, signal) });
  }
  return {
    result: buildResult(scored, shots.events, {
      angle: view, angleDetected: angle === "auto", model, start: from, slowmo, found: shots.found,
    }),
    path: shots.path, sessionId: session, start: from, end: Math.min(to ?? duration, duration),
  };
}
