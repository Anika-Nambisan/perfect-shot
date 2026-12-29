// Hands-free rep counting from the selfie camera.
import { element, request, say, settings } from "../settings.mjs";
import { RepDetector } from "./detector.mjs";
import { findBall, MakeJudge, WINDOW_S } from "./rim.mjs";

const VISION = "/vendor/tasks-vision";
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28]];
const FLASH_MS = 2600, LEAVE_MS = 300;
const $ = (id) => document.getElementById(id);
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

let landmarker = null;
let session = null; // everything about the session in progress

async function loadPose() {
  if (landmarker) return landmarker;
  const vision = await import(`${VISION}/vision_bundle.mjs`);
  const files = await vision.FilesetResolver.forVisionTasks(`${VISION}/wasm`);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: "/models/pose.task", delegate }, runningMode: "VIDEO", numPoses: 1,
  });
  try { landmarker = await vision.PoseLandmarker.createFromOptions(files, options("GPU")); }
  catch { landmarker = await vision.PoseLandmarker.createFromOptions(files, options("CPU")); }
  return landmarker;
}

async function openCamera(video, current) {
  if (!navigator.mediaDevices?.getUserMedia) throw new Failure("insecure");
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: "user", width: { ideal: 720 }, height: { ideal: 1280 }, frameRate: { ideal: 30 } },
  });
  if (session !== current) { stream.getTracks().forEach((track) => track.stop()); return; } // arrived after giving up
  video.srcObject = stream;
  await video.play();
}

// ---- loader and error recovery ------------------------------------------------------------------
class Failure extends Error {
  constructor(name) { super(name); this.name = name; }
}

const within = (seconds, promise) => new Promise((resolve, reject) => {
  const timer = setTimeout(() => reject(new Failure("timeout")), seconds * 1000);
  promise.then(resolve, reject).finally(() => clearTimeout(timer));
});

function loading(text) {
  $("loader").classList.toggle("hidden", !text);
  $("loader").classList.toggle("flex", Boolean(text));
  $("loading").classList.remove("hidden");
  $("loaderror").classList.replace("flex", "hidden");
  $("loadtext").textContent = text;
}

function failed(error) {
  const [title, text] = {
    insecure: ["Camera needs https", "Open the https address printed by scripts/serve_https.py (see README, phone setup)."],
    NotAllowedError: ["Camera is blocked", "Allow camera access for this site, then try again. On iPhone: the aA menu in Safari, Website Settings, Camera."],
    NotFoundError: ["No camera found", "This device has no camera the browser can use."],
    NotReadableError: ["Camera is busy", "Close other apps that are using the camera, then try again."],
    timeout: ["This is taking too long", "Check that the computer running the app is on and on the same network, then try again."],
  }[error.name] ?? ["Could not start", error.message];
  $("errortitle").textContent = title;
  $("errortext").textContent = text;
  $("loading").classList.add("hidden");
  $("loaderror").classList.replace("hidden", "flex");
  $("loader").classList.replace("hidden", "flex");
}

async function keepAwake() {
  try { session.lock = await navigator.wakeLock?.request("screen"); } catch { /* not supported or low battery */ }
}
document.addEventListener("visibilitychange", () => {
  if (session && document.visibilityState === "visible") keepAwake();
});

function banner(text) {
  // A fresh node each time so the entrance animation replays for every countdown number.
  $("banner").replaceChildren(element("span", "banner-plate pop", text));
  $("banner").classList.toggle("hidden", !text);
}

function counter() {
  const target = Number(session.target);
  const made = session.reps.filter((r) => r.result === "make").length;
  const judged = session.reps.filter((r) => r.result === "make" || r.result === "miss").length;
  $("livecount").textContent = target ? `${session.reps.length}/${target}` : `${session.reps.length}`;
  $("livemakes").textContent = session.angle === "90" ? `${made} of ${judged} in` : "Form Only";
}

// The result card. parts: [class, text] pairs.
function flash(parts, ms = FLASH_MS) {
  const box = $("flash");
  const card = element("div", "flash-card");
  card.append(...parts.map(([name, text]) => element("div", `flash-${name}`, text)));
  clearTimeout(flash.timer);
  clearTimeout(flash.leave);
  box.className = "flash";
  box.replaceChildren(card);
  if (!ms) return;
  flash.timer = setTimeout(() => {
    box.classList.add("leaving");
    flash.leave = setTimeout(() => box.classList.add("hidden"), LEAVE_MS);
  }, ms);
}

function hideFlash() {
  clearTimeout(flash.timer);
  clearTimeout(flash.leave);
  $("flash").classList.add("hidden");
}

const colourFor = (score) => (score >= 85 ? "green" : score >= 65 ? "amber" : "red");
const STATUS = { green: "Great form", amber: "Adjust", red: "Fix this" };

// ---- drawing: mirrored, like a selfie ----------------------------------------------------------
function draw(video, pose) {
  const canvas = $("stage");
  if (canvas.width !== video.videoWidth) [canvas.width, canvas.height] = [video.videoWidth, video.videoHeight];
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.setTransform(-1, 0, 0, 1, width, 0);
  ctx.drawImage(video, 0, 0, width, height);
  const points = pose?.landmarks?.[0];
  if (points) {
    ctx.lineCap = "round";
    ctx.lineWidth = Math.max(width / 130, 3);
    ctx.strokeStyle = "#4ade80";
    for (const [a, b] of BONES) {
      if (Math.min(points[a].visibility, points[b].visibility) < 0.5) continue;
      ctx.beginPath();
      ctx.moveTo(points[a].x * width, points[a].y * height);
      ctx.lineTo(points[b].x * width, points[b].y * height);
      ctx.stroke();
    }
  }
  const rim = session.rim;
  if (rim) {
    ctx.strokeStyle = "#f97316";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(rim.x - rim.width / 2, rim.y);
    ctx.lineTo(rim.x + rim.width / 2, rim.y);
    ctx.stroke();
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}

// Two taps on the rim's edges, converted from the mirrored screen back to camera pixels.
function markRim() {
  const canvas = $("stage");
  const taps = [];
  banner("Tap the LEFT edge of the rim, then the RIGHT edge");
  say("Tap both edges of the rim");
  return new Promise((resolve) => {
    const onTap = (event) => {
      const box = canvas.getBoundingClientRect();
      const fit = getComputedStyle(canvas).objectFit === "contain" ? Math.min : Math.max;
      const scale = fit(box.width / canvas.width, box.height / canvas.height);
      const x = (event.clientX - box.left - (box.width - canvas.width * scale) / 2) / scale;
      const y = (event.clientY - box.top - (box.height - canvas.height * scale) / 2) / scale;
      taps.push({ x: canvas.width - x, y });
      if (taps.length < 2) return;
      const width = Math.abs(taps[1].x - taps[0].x);
      if (width < 8) { taps.pop(); return; }
      canvas.removeEventListener("pointerdown", onTap);
      resolve({ x: (taps[0].x + taps[1].x) / 2, y: (taps[0].y + taps[1].y) / 2, width });
    };
    canvas.addEventListener("pointerdown", onTap);
    session.cancelRim = () => { canvas.removeEventListener("pointerdown", onTap); resolve(null); };
  });
}

// ---- make tracking ------------------------------------------------------------------------------
const patch = document.createElement("canvas");
function watchRim(video, t) {
  const { rim } = session;
  if (!rim || !session.judges.length) { session.previousPatch = null; return; }
  const expired = session.judges.filter(({ judge }) => t - judge.tRelease > WINDOW_S);
  expired.forEach(({ rep }) => record(rep, "unknown"));
  session.judges = session.judges.filter((entry) => !expired.includes(entry));
  const scale = Math.min(1, 40 / rim.width); // rim about 40 px wide is plenty
  const region = { x: rim.x - 3 * rim.width, y: rim.y - 4 * rim.width, w: 6 * rim.width, h: 6.5 * rim.width };
  patch.width = Math.round(region.w * scale);
  patch.height = Math.round(region.h * scale);
  const ctx = patch.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(video, region.x, region.y, region.w, region.h, 0, 0, patch.width, patch.height);
  const now = ctx.getImageData(0, 0, patch.width, patch.height).data;
  if (session.previousPatch?.length === now.length) {
    const rimPixels = rim.width * scale;
    const found = findBall(now, session.previousPatch, patch.width, Math.max(6, 0.06 * rimPixels ** 2));
    const ball = found && { x: found.x / scale + region.x, y: found.y / scale + region.y };
    session.judges = session.judges.filter(({ judge, rep }) => {
      const outcome = judge.sample(t, ball);
      if (outcome) record(rep, outcome);
      return !outcome;
    });
  }
  session.previousPatch = now;
}

function record(rep, outcome) {
  rep.result = outcome;
  if (session) counter();
  if (outcome !== "unknown") say(outcome === "make" ? "Good" : "Miss", true);
  sendResult(rep);
}

async function sendResult(rep) {
  if (rep.id === undefined) return; // scoring still in flight; handle() sends it when it lands
  try { await request("/api/rep-result", json({ session_id: rep.session, rep_id: rep.id, result: rep.result })); }
  catch (error) { console.warn(error.message); }
}

const json = (body) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ---- reps ----------------------------------------------------------------------------------------
async function handle(event) {
  const current = session;
  if (event.status === "rejected") {
    flash([["status status-grey", "Not counted"], ["cue", event.reason]], 2000);
    say(event.reason);
    return;
  }
  const rep = { number: current.reps.length + 1, session: current.id, result: null, assessment: null };
  current.reps.push(rep);
  counter();
  if (current.rim) current.judges.push({ rep, judge: new MakeJudge(current.rim, event.tRelease) });
  const goal = Number(current.target) === rep.number;
  if (goal) current.done = true; // stop counting while the last rep is scored

  const title = current.target !== "0" ? `Rep ${rep.number} of ${current.target}` : `Rep ${rep.number}`;
  try {
    const scored = await request("/api/score-rep", json({
      session_id: current.id, hand: current.hand, angle: current.angle, aspect: current.aspect,
      frames: event.frames, dip: event.dip, set_point: event.set_point, release: event.release,
    }));
    rep.id = scored.rep_id;
    rep.assessment = scored;
    current.recurring = scored.recurring;
    if (rep.result) sendResult(rep);
    if (session !== current) return; // stopped while this shot was being scored
    const colour = colourFor(scored.similarity);
    flash([["title", title], [`status status-${colour}`, STATUS[colour]], ["cue", scored.fix.cue],
      ["number", `${scored.make_probability}%`], ["note", `Make %  ·  ${scored.similarity}% form`]]);
    say(`${rep.number}. ${scored.fix.cue}`);
  } catch (error) {
    console.warn(error.message);
    if (session !== current) return;
    flash([["title", title], ["status status-grey", "No score"]]);
    say(`${rep.number}`);
  }
  if (goal && session === current) setTimeout(() => session === current && finish(true), FLASH_MS);
}

// ---- main loop -----------------------------------------------------------------------------------
function loop() {
  if (!session) return;
  const video = $("camera");
  if (video.readyState >= 2 && video.currentTime !== session.lastVideoTime) {
    session.lastVideoTime = video.currentTime;
    const now = performance.now();
    let pose;
    try { pose = landmarker.detectForVideo(video, now); }
    catch (error) {
      console.warn(error.message);
      stopCamera();
      failed(new Error("Pose tracking stopped unexpectedly. Try again."));
      return;
    }
    session.aspect = video.videoWidth / video.videoHeight;
    watchRim(video, now / 1000);
    draw(video, pose);
    session.seen.push(now);
    while (now - session.seen[0] > 2000) session.seen.shift();
    if (session.seen.length > 1) $("livefps").textContent = `${Math.round((session.seen.length - 1) / ((now - session.seen[0]) / 1000))} fps`;
    if (session.tracking && !session.done) {
      const world = pose.worldLandmarks?.[0], image = pose.landmarks?.[0];
      const zeros = (n) => Array.from({ length: 33 }, () => Array(n).fill(0));
      const event = session.detector.push({
        t: now / 1000,
        valid: Boolean(world),
        world: world ? world.map((p) => [p.x, p.y, p.z]) : zeros(3),
        image: image ? image.map((p) => [p.x, p.y]) : zeros(2),
        vis: world ? world.map((p) => p.visibility ?? 0) : Array(33).fill(0),
      });
      if (event) handle(event);
    }
  }
  requestAnimationFrame(loop);
}

async function start() {
  say("Get ready"); // phones only allow speech that was first started by a tap
  const current = session = {
    id: Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join(""),
    hand: settings.hand, angle: settings.angle, target: settings.target,
    reps: [], judges: [], rim: null, tracking: false, done: false, recurring: null,
    detector: new RepDetector(settings.hand), seen: [],
  };
  $("livefps").textContent = "";
  $("stage").classList.toggle("object-contain", current.angle === "90"); // the rim may sit near the edge
  $("stage").classList.toggle("object-cover", current.angle !== "90");
  banner("");
  $("summary").classList.add("hidden");
  $("court").classList.remove("hidden");
  counter();
  loading("Opening camera…");
  keepAwake();
  try {
    const video = $("camera");
    await within(30, openCamera(video, current));
    if (session !== current) return;
    loading("Loading pose model…");
    await within(60, loadPose());
    if (session !== current) return;
    loading("Preparing coach…");
    await within(180, request("/api/warmup")); // the very first run trains the model
    if (session !== current) return;
    requestAnimationFrame(loop);
    // The pose model's first few frames are very slow; get them done before the countdown.
    await within(30, (async () => { while (session === current && current.seen.length < 4) await wait(100); })());
    if (session !== current) return;
    loading("");
    if (current.angle === "90") {
      current.rim = await markRim();
      if (session !== current) return;
    }
    say("Step back. Ready");
    banner("STEP BACK");
    await wait(1800);
    for (let n = 5; n > 0 && session === current; n--) {
      banner(String(n));
      say(String(n));
      await wait(1000);
    }
    if (session !== current) return;
    banner("");
    say("Shoot");
    current.tracking = true;
  } catch (error) {
    if (session !== current) return;
    console.warn(error.name, error.message);
    stopCamera();
    failed(error);
  }
}

// Release the camera but keep the screen up (for errors). Ends the session's loop.
function stopCamera(current = session) {
  session = current === session ? null : session;
  current?.cancelRim?.();
  current?.lock?.release().catch(() => {});
  const video = $("camera");
  video.srcObject?.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
}

function close() {
  const current = session;
  if (current) stopCamera(current);
  $("court").classList.add("hidden");
  $("loader").classList.replace("flex", "hidden");
  hideFlash();
  return current;
}

async function finish(goalReached) {
  const current = session;
  if (!current || current.finishing) return;
  current.finishing = true;
  current.done = true;
  if (goalReached) { // keep watching the rim until the last ball has landed
    while (session === current && current.judges.length) await wait(200);
    if (session !== current) return;
  }
  const done = close();
  if (!done) return;
  done.judges.forEach(({ rep }) => record(rep, "unknown"));
  const flaw = done.recurring;
  const words = !done.reps.length ? "No reps counted."
    : flaw ? `Work on this: ${flaw.text}` : "Every scored rep was in range.";
  if (goalReached) {
    flash([["status status-green", "Goal reached"], ["number", `${done.reps.length}`], ["note", "reps"],
      ["cue", flaw ? flaw.cue : "Clean form"]], 6000);
    say(`Goal reached. ${done.reps.length} reps. ${words}`, true);
  } else {
    say(words);
  }
  summary(done, words);
}

// ---- summary, with make/miss correction ------------------------------------------------------------
const RESULT_LABEL = { make: "Make", miss: "Miss", unknown: "Unsure", null: "Unsure" };

function summary(done, words) {
  const box = $("summary");
  const scored = done.reps.filter((r) => r.assessment);
  const mean = (key) => Math.round(scored.reduce((s, r) => s + r.assessment[key], 0) / scored.length);
  box.replaceChildren(
    element("h2", "label", "Session summary"),
    element("p", "hero text-4xl", `${done.reps.length} ${done.reps.length === 1 ? "rep" : "reps"}`),
    element("p", "hero text-xl tabular-nums", scored.length ? `${mean("make_probability")}% make · ${mean("similarity")}% form` : ""),
    element("p", "text-[17px] text-slate", words),
  );
  if (done.angle === "90" && scored.length) {
    box.append(element("p", "text-xs text-slate", "Tap a result to correct it. Makes and misses are saved to fine-tune the model."));
  }
  for (const rep of done.reps) {
    const row = element("div", "flex min-h-12 items-center justify-between gap-2 border-t border-smoke pt-3 text-sm");
    row.append(element("span", "font-semibold", `${rep.number}. ${rep.assessment?.fix.cue ?? "No score"}`));
    const right = element("div", "flex items-center gap-2");
    right.append(element("span", "tabular-nums", rep.assessment ? `${rep.assessment.make_probability}%` : ""));
    if (done.angle === "90" && rep.id !== undefined) {
      const toggle = element("button", "pill-button min-h-11 rounded-full bg-charcoal px-4 font-semibold", RESULT_LABEL[rep.result]);
      toggle.addEventListener("click", async () => {
        const next = { make: "miss", miss: "unknown" }[rep.result] ?? "make";
        rep.result = next;
        toggle.textContent = RESULT_LABEL[next];
        try { await request("/api/rep-result", json({ session_id: rep.session, rep_id: rep.id, result: next })); }
        catch (error) { toggle.textContent = error.message; }
      });
      right.append(toggle);
    }
    row.append(right);
    box.append(row);
  }
  box.classList.remove("hidden");
  box.classList.add("flex");
}

$("start").addEventListener("click", start);
$("stop").addEventListener("click", () => (session ? finish(false) : close()));
$("back").addEventListener("click", close);
$("retry").addEventListener("click", start);
export const stopLive = () => close();
