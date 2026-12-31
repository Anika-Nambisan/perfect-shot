// Hands-free rep counting from the selfie camera.
import { personalShots, remember, targetsNote } from "../personal.mjs";
import { element, request, say, settings } from "../settings.mjs";
import { toNormalised } from "../tap.mjs";
import { heldBall } from "./ball.mjs";
import { RepDetector } from "./detector.mjs";
import { createLandmarkers } from "./pose.mjs";
import { findBall, MakeJudge, WINDOW_S } from "./rim.mjs";
import { drawBones } from "./skeleton.mjs";
import { feedReps, ShooterLock } from "./tracker.mjs";
import { missNote } from "../wording.mjs";

const FLASH_MS = 2600, LEAVE_MS = 300;
// Tracking three people costs about 3x as much as one, so only do it while others are in view.
const PEOPLE_CHECK_MS = 1000, CROWD_HOLD_MS = 3000;
const JOINT_COLOUR_MS = 4000; // how long the skeleton shows how the last shot went
const BALL_CHECK_MS = 100; // how often to look for who has the ball, while there is a choice
const $ = (id) => document.getElementById(id);
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

let landmarkers = null; // {solo, crowd}
let session = null; // everything about the session in progress

async function loadPose() {
  landmarkers ??= await createLandmarkers();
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
  $("repring").style.strokeDashoffset = target ? 100 - 100 * Math.min(session.reps.length / target, 1) : 100;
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
  if (ms) {
    flash.timer = setTimeout(() => {
      box.classList.add("leaving");
      flash.leave = setTimeout(() => box.classList.add("hidden"), LEAVE_MS);
    }, ms);
  }
  return card;
}

function hideFlash() {
  clearTimeout(flash.timer);
  clearTimeout(flash.leave);
  $("flash").classList.add("hidden");
}

const colourFor = (score) => (score >= 85 ? "green" : score >= 65 ? "amber" : "red");
const STATUS = { green: "Great form", amber: "Adjust", red: "Fix this" };

// ---- drawing: mirrored, like a selfie ----------------------------------------------------------
function draw(video, points) {
  const canvas = $("stage");
  if (canvas.width !== video.videoWidth) [canvas.width, canvas.height] = [video.videoWidth, video.videoHeight];
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.setTransform(-1, 0, 0, 1, width, 0);
  ctx.drawImage(video, 0, 0, width, height);
  if (points) { // for a few seconds after a shot, coloured by how each part did
    const joints = performance.now() < session.jointsUntil ? session.joints : null;
    drawBones(ctx, points, { left: 0, top: 0, width, height }, Math.max(width / 130, 3), session.hand, joints);
  }
  const rim = session.rim;
  if (rim) {
    ctx.strokeStyle = "#FF4D00";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(rim.x - rim.width / 2, rim.y);
    ctx.lineTo(rim.x + rim.width / 2, rim.y);
    ctx.stroke();
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (session.tap && performance.now() < session.tap.until) { // where the last tap landed
    ctx.strokeStyle = "#FF4D00";
    ctx.lineWidth = Math.max(width / 100, 4);
    ctx.beginPath();
    ctx.arc((1 - session.tap.x) * width, session.tap.y * height, width / 18, 0, 2 * Math.PI);
    ctx.stroke();
  }
}

// Tap yourself to make sure the app follows you and not someone else in view.
function tapToLock(event) {
  const canvas = $("stage");
  if (!session || session.settingRim) return;
  const box = canvas.getBoundingClientRect();
  const point = toNormalised(event.clientX - box.left, event.clientY - box.top, box.width, box.height,
    canvas.width, canvas.height, { fit: getComputedStyle(canvas).objectFit, mirrored: true });
  if (!point) return;
  session.lockOn.tap(point.x, point.y);
  session.crowdUntil = performance.now() + CROWD_HOLD_MS; // the tapped person may be one of several
  session.tap = { ...point, until: performance.now() + 1200 };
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

// ---- who has the ball ----------------------------------------------------------------------------
// The frame is copied off the video once, however many people are then looked at.
const still = document.createElement("canvas");
function findBalls(video, people) {
  const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
  still.width = Math.round(video.videoWidth * scale);
  still.height = Math.round(video.videoHeight * scale);
  still.getContext("2d", { willReadFrequently: true }).drawImage(video, 0, 0, still.width, still.height);
  for (const person of people) person.ball = heldBall(still, person.landmarks, still.width, still.height);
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
  remember(rep.angle, rep.assessment, rep.result === "make");
  try { await request("/api/rep-result", json({ session_id: rep.session, rep_id: rep.id, result: rep.result })); }
  catch (error) { console.warn(error.message); }
}

const json = (body) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ---- reps ----------------------------------------------------------------------------------------
async function handle(event) {
  const current = session;
  if (event.status === "rejected") {
    flash([["status status-grey", "Not counted"], ["cue", event.reason]], 2000);
    if (!event.quiet) say(event.reason); // catches come between shots: show it, do not talk over them
    return;
  }
  const rep = { number: current.reps.length + 1, session: current.id, angle: current.angle, result: null, assessment: null };
  current.reps.push(rep);
  counter();
  if (current.rim) current.judges.push({ rep, judge: new MakeJudge(current.rim, event.tRelease) });
  const goal = Number(current.target) === rep.number;
  if (goal) current.done = true; // stop counting while the last rep is scored

  const title = current.target !== "0" ? `Rep ${rep.number} of ${current.target}` : `Rep ${rep.number}`;
  try {
    const scored = await request("/api/score-rep", json({
      session_id: current.id, hand: current.hand, angle: current.angle, aspect: current.aspect, personal: current.personal,
      frames: event.frames, dip: event.dip, set_point: event.set_point, release: event.release,
    }));
    rep.id = scored.rep_id;
    current.joints = scored.joints;
    current.jointsUntil = performance.now() + JOINT_COLOUR_MS;
    rep.assessment = scored;
    current.recurring = scored.recurring;
    if (rep.result) sendResult(rep);
    if (session !== current) return; // stopped while this shot was being scored
    const colour = colourFor(scored.similarity);
    const card = flash([["title", title], [`status status-${colour}`, STATUS[colour]], ["cue", scored.fix.cue],
      ["number", `${scored.similarity}`], ["note", "Form Score"],
      ["note", `AI Make Estimate ${scored.make_probability}%`],
      ...(missNote(scored) ? [["note", missNote(scored)]] : [])]);
    const outOf = element("span", "", " / 100"); // smaller, so the score stays on one line of a phone
    outOf.style.fontSize = "0.35em";
    card.querySelector(".flash-number").append(outOf);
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
    const look = now < session.crowdUntil || now >= session.checkAt;
    try { pose = landmarkers[look ? "crowd" : "solo"].detectForVideo(video, now); }
    catch (error) {
      console.warn(error.message);
      stopCamera();
      failed(new Error("Pose tracking stopped unexpectedly. Try again."));
      return;
    }
    if (look) {
      session.checkAt = now + PEOPLE_CHECK_MS;
      if (pose.landmarks.length > 1) session.crowdUntil = now + CROWD_HOLD_MS;
    }
    session.aspect = video.videoWidth / video.videoHeight;
    session.lockOn.aspect = session.aspect;
    const people = (pose.landmarks ?? []).map((landmarks, i) => ({ landmarks, worldLandmarks: pose.worldLandmarks[i] }));
    if (people.length > 1 && !session.lockOn.byTap && now >= session.ballAt) {
      session.ballAt = now + BALL_CHECK_MS;
      findBalls(video, people);
    }
    const counting = session.tracking && !session.done;
    if (!counting) session.detectors.clear();
    const event = feedReps(session.detectors, session.lockOn, people, now / 1000, () => new RepDetector(session.hand));
    const chosen = people[session.lockOn.found.find(({ track }) => track.id === session.lockOn.trackId)?.index];
    watchRim(video, now / 1000);
    draw(video, chosen?.landmarks);
    session.seen.push(now);
    while (now - session.seen[0] > 2000) session.seen.shift();
    if (session.seen.length > 1) $("livefps").textContent = `${Math.round((session.seen.length - 1) / ((now - session.seen[0]) / 1000))} fps`;
    if (counting && event) handle(event);
  }
  requestAnimationFrame(loop);
}

async function start() {
  say("Get ready"); // phones only allow speech that was first started by a tap
  const current = session = {
    id: Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join(""),
    hand: settings.hand, angle: settings.angle, target: settings.target, personal: personalShots(),
    reps: [], judges: [], rim: null, tracking: false, done: false, recurring: null,
    detectors: new Map(), seen: [], checkAt: 0, crowdUntil: 0, ballAt: 0,
    lockOn: new ShooterLock(settings.hand),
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
      current.settingRim = true;
      current.rim = await markRim();
      current.settingRim = false;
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
  document.querySelectorAll(".targetsnote").forEach((note) => { note.textContent = targetsNote(done.angle); });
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
    element("p", "hero text-xl tabular-nums", scored.length ? `Form Score ${mean("similarity")} / 100 · AI Make Estimate ${mean("make_probability")}%` : ""),
    element("p", "text-[17px] text-slate", words),
  );
  if (done.angle === "90" && scored.length) {
    box.append(element("p", "text-xs text-slate", "Tap a result to correct it. Saved results train the model, and makes count towards My Baseline."));
  }
  for (const rep of done.reps) {
    const row = element("div", "flex min-h-12 items-center justify-between gap-2 border-t border-line pt-3 text-sm");
    row.append(element("span", "font-semibold", `${rep.number}. ${rep.assessment?.fix.cue ?? "No score"}`));
    const right = element("div", "flex items-center gap-2");
    right.append(element("span", "tabular-nums", rep.assessment ? `Form ${rep.assessment.similarity}` : ""));
    if (done.angle === "90" && rep.id !== undefined) {
      const toggle = element("button", "pill-button min-h-11 rounded-full bg-charcoal px-4 font-semibold", RESULT_LABEL[rep.result]);
      toggle.addEventListener("click", async () => {
        const next = { make: "miss", miss: "unknown" }[rep.result] ?? "make";
        rep.result = next;
        toggle.textContent = RESULT_LABEL[next];
        remember(rep.angle, rep.assessment, next === "make");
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
$("stage").addEventListener("pointerdown", tapToLock);
$("stop").addEventListener("click", () => (session ? finish(false) : close()));
$("back").addEventListener("click", close);
$("retry").addEventListener("click", start);
export const stopLive = () => close();
