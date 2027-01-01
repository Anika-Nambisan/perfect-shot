// Slump-Buster: analyse a video file (on this device, else on the server) or a YouTube link.
import { analyseOnDevice, DeviceError } from "./device-run.mjs";
import { element, onSettingsChange, paint, request, say, settings } from "./settings.mjs";
import { stopLive } from "./live/live.mjs";
import { ANGLE_NAMES, personalShots, remember, sync, targetsNote } from "./personal.mjs";
import { missNote, modelLine, trainedOn } from "./wording.mjs";
import { createReplay } from "./replay.mjs";
import { lockValue, toBox, toNormalised } from "./tap.mjs";
import { createPicker } from "./picker.mjs";
import { parseTime } from "./device.mjs";

const $ = (id) => document.getElementById(id);
let result = null;
let jobId = null;
let run = 0; // bumped by every new analysis, so older polling loops stop touching the page
let analysis = null; // AbortController of the analysis in progress
const replay = createReplay($("video"), $("overlay"));
let lock = null; // the tapped player: {x, y, t}
let model = null; // last answer from /api/model-status
let modelTimer = null;

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// ---- "X real shots learned" ----------------------------------------------------------------------
async function refreshModel() {
  clearTimeout(modelTimer);
  try { model = await request("/api/model-status"); }
  catch { model = null; }
  const known = Number.isFinite(model?.real_shots);
  $("modelpill").classList.toggle("hidden", !known);
  if (known) $("modelpill").textContent = modelLine(model);
  $("learned").textContent = known ? $("modelpill").textContent : "";
  showOutcomesCard();
  if (model?.training) modelTimer = setTimeout(refreshModel, 4000);
}

// ---- tap-to-lock ---------------------------------------------------------------------------------
const preview = $("preview");
const box = () => [preview.clientWidth, preview.clientHeight, preview.videoWidth, preview.videoHeight];
let previewFrom = 0; // where in the source video the preview starts: a YouTube preview is only the chosen window
let previewRun = 0;  // bumped whenever the preview's source changes

const picker = createPicker({
  video: preview, layer: $("people"),
  onPick: (spot) => {
    setLock({ ...spot, t: spot.t + previewFrom });
    if (!analysis) $("form").requestSubmit();
  },
  onPeople: (count) => {
    if (lock) return;
    $("lockhint").textContent = count === null ? "Scrub to a clear moment and tap the shooter."
      : count ? "Tap your shooter to lock tracking." : "Nobody here yet. Seek to where your shooter appears.";
  },
});

function paintLock() {
  const shown = lock && Math.abs(preview.currentTime + previewFrom - lock.t) < 0.25;
  const spot = shown && toBox(lock.x, lock.y, ...box());
  $("lockring").classList.toggle("hidden", !spot);
  if (spot) Object.assign($("lockring").style, { left: `${spot.left}px`, top: `${spot.top}px` });
  $("lockclear").classList.toggle("hidden", !lock);
  $("lockhint").textContent = lock ? `Player locked at ${lock.t.toFixed(1)}s. Tap again to change.`
    : "Tap your shooter to lock tracking.";
}

function setLock(next) {
  lock = next;
  paintLock();
}

// Stop an analysis in progress and free the form.
function cancelAnalysis() {
  if (!analysis) return;
  analysis.abort();
  analysis = null;
  run++;
  progress(null);
  $("status").textContent = "";
  $("go").disabled = false;
}

// Show a video to pick the shooter on; null takes the preview away.
function showPreview(src, from = 0) {
  picker.clear();
  previewRun++;
  previewFrom = from;
  if (preview.src.startsWith("blob:")) URL.revokeObjectURL(preview.src);
  if (src) preview.src = src;
  else preview.removeAttribute("src");
  preview.load();
  $("previewscrub").value = 0;
  $("lockpanel").classList.toggle("hidden", !src);
  $("lockpanel").classList.toggle("flex", Boolean(src));
  setLock(null);
}

$("file").addEventListener("change", () => {
  cancelAnalysis();
  const file = $("file").files[0];
  showPreview(file ? URL.createObjectURL(file) : null);
});

// A YouTube link: fetch the clip first, so that the shooter can be tapped before it is analyzed.
async function previewYouTube() {
  if ($("file").files[0]) return;
  showPreview(null);
  const url = $("url").value.trim();
  if (!/^https?:\/\/\S*youtu/.test(url)) return;
  const mine = previewRun;
  const fields = new FormData($("form"));
  const body = new FormData();
  for (const key of ["youtube_url", "start", "end"]) body.set(key, fields.get(key).trim());
  try {
    const job = await request("/api/preview", { method: "POST", body });
    $("status").textContent = "Fetching the clip so you can tap your shooter…";
    for (;;) {
      await pause(500);
      const state = await request(`/api/jobs/${job.job_id}`);
      if (mine !== previewRun) return;
      if (state.status === "error") throw new Error(state.error);
      if (state.status === "done") {
        $("status").textContent = "";
        showPreview(state.preview_url, parseTime(body.get("start")) ?? 0);
        return;
      }
    }
  } catch (error) {
    if (mine === previewRun) $("status").textContent = `No preview: ${error.message}`;
  }
}
for (const field of [$("url"), $("form").elements.start, $("form").elements.end]) {
  field.addEventListener("change", previewYouTube);
}
preview.addEventListener("loadedmetadata", () => {
  $("previewscrub").max = Number.isFinite(preview.duration) ? preview.duration : 0;
  picker.start($("previewscrub")); // seeks, which iPhones need before they show anything
});
preview.addEventListener("error", () => {
  if (preview.getAttribute("src")) $("lockhint").textContent = "This video can't be previewed here. You can still analyze it.";
});
preview.addEventListener("seeked", paintLock);
preview.addEventListener("pointerup", (event) => {
  const rect = preview.getBoundingClientRect();
  const point = toNormalised(event.clientX - rect.left, event.clientY - rect.top, ...box());
  if (point) setLock({ ...point, t: preview.currentTime + previewFrom });
});
$("previewscrub").addEventListener("input", () => {
  picker.stopSearching();
  preview.currentTime = Number($("previewscrub").value);
});
$("lockclear").addEventListener("click", () => setLock(null));
new ResizeObserver(paintLock).observe(preview);

const HINTS = {
  "90": "90° Side (Preferred): side on, far enough back that you and the rim both fit.",
  "45": "45° Water Bottle: phone against a bottle, 45° to your side.",
  front: "Under the Basket: phone at the hoop base, facing you.",
};

const paintTargets = () => {
  const angle = settings.mode === "reps" ? settings.angle : null; // Slump-Buster finds the angle itself
  document.querySelectorAll(".targetsnote").forEach((note) => { note.textContent = targetsNote(angle); });
};

onSettingsChange(() => {
  paintTargets();
  refreshModel();
  const live = settings.mode === "reps";
  $("setup").classList.toggle("hidden", !live); // Slump-Buster tells the hand and angle by itself
  $("livepanel").classList.toggle("hidden", !live);
  $("form").classList.toggle("hidden", live);
  if (!live) { $("summary").classList.add("hidden"); stopLive(); }
  if (live) { cancelAnalysis(); $("video").pause(); }
  if (live) $("results").classList.replace("flex", "hidden");
  else if (result) $("results").classList.replace("hidden", "flex");
  $("anglehint").textContent = HINTS[settings.angle];
});

const format = (value, unit) => unit === "deg" ? `${Math.round(value)}°` : unit === "s" ? `${value.toFixed(2)}s`
  : unit === "score" ? value.toFixed(2) : `${value.toFixed(2)}×`;

// One shot's measurements against their targets.
function measurements(rep) {
  const rows = [...Object.entries(rep.metrics), ["mechanics"], ...Object.entries(rep.mechanics)];
  return rows.map(([key, m]) => {
    if (!m) return element("h4", "label pt-2", "Shot mechanics");
    const row = element("div", "flex items-start justify-between gap-3 border-t border-line pt-3");
    const left = element("div", "");
    const shaky = result.angle === "front" && (key === "elbow_release" || key === "knee_dip");
    left.append(element("div", "text-sm font-semibold", m.label),
      element("div", "text-xs text-slate",
        `target ${format(m.window[0], m.unit)} – ${format(m.window[1], m.unit)} · ${m.source}${shaky ? " · less reliable from under the basket" : ""}`));
    const right = element("div", "shrink-0 whitespace-nowrap text-right");
    const delta = m.delta === 0 ? "in range" : `${m.delta > 0 ? "+" : "−"}${format(Math.abs(m.delta), m.unit)}`;
    right.append(element("div", "hero text-xl", format(m.value, m.unit)),
      element("div", `text-sm font-semibold ${m.delta === 0 ? "text-go" : "text-warn"}`, delta));
    row.append(left, right);
    return row;
  });
}

// A shot's row, which opens in place to show its cue and measurements.
function shotCard(rep, open) {
  const card = element("div", "shot");
  const button = element("button", "rep-row flex min-h-12 w-full items-center gap-3 rounded-[18px] px-4 py-2 text-left text-sm tabular-nums");
  const panel = element("div", "shot-panel");
  const clip = element("div", "min-h-0 overflow-hidden");
  const body = element("div", "flex flex-col gap-3 px-4 pt-1 pb-4");
  button.type = "button";
  button.id = `shot-${rep.number}`;
  button.dataset.number = rep.number;
  panel.id = `${button.id}-detail`;
  panel.setAttribute("role", "region");
  panel.setAttribute("aria-labelledby", button.id);
  button.setAttribute("aria-controls", panel.id);
  button.setAttribute("aria-expanded", open);
  const chevron = element("span", "chevron", "");
  chevron.setAttribute("aria-hidden", "true");
  const title = element("span", "flex-1 font-semibold", `${rep.number}. ${rep.fix.cue}`);
  if (rep.hand_detected) {
    title.append(element("span", "block text-xs font-normal text-slate", `Detected: ${rep.hand === "left" ? "Left" : "Right"}-hand`));
  }
  button.append(title,
    element("span", "shrink-0", `${rep.similarity} / 100`), chevron);
  body.append(element("p", "font-semibold", rep.fix.text),
    element("p", "text-xs text-slate", `AI Make Estimate for this shot: ${rep.make_probability}%`),
    element("p", "text-xs text-slate empty:hidden", missNote(rep)),
    ...measurements(rep));
  clip.append(body);
  panel.append(clip);
  button.addEventListener("click", () => {
    const opening = button.getAttribute("aria-expanded") !== "true";
    button.setAttribute("aria-expanded", opening);
    if (!opening) return;
    document.querySelectorAll("#replist .rep-row").forEach((row) => row.setAttribute("aria-current", row === button));
    $("video").currentTime = rep.dip_time;
  });
  card.append(button, panel);
  return card;
}

// The three models' spread, in words.
const agreement = (spread) => spread <= 5 ? "The AI's models agree closely on this one."
  : spread <= 12 ? "The AI's models differ a little on this one." : "The AI's models disagree, so treat this as a rough guess.";

function show(data) {
  result = data;
  const first = data.reps[0];
  const has = Boolean(first);
  const several = data.reps.length > 1;
  // Results never cover Rep-Counter.
  if (settings.mode === "slump") $("results").classList.replace("hidden", "flex");
  const notes = [data.notice, data.message].filter(Boolean).join(" ");
  $("message").textContent = notes;
  $("message").classList.toggle("hidden", !notes);
  for (const id of ["scoreboard", "fix"]) $(id).classList.toggle("hidden", !has);
  $("replist").classList.toggle("hidden", !has);
  $("replist").classList.toggle("flex", has);
  $("rejected").replaceChildren(...data.rejected.map((r) => element("li", "", `Skipped a shot at ${r.time}s: ${r.reason}`)));
  const model = data.model;
  $("disclaimer").textContent = `The AI Make Estimate is not a tracked result. ${trainedOn(model)}`;
  $("anglepill").textContent = data.angle_detected && ANGLE_NAMES[data.angle] ? `Detected angle: ${ANGLE_NAMES[data.angle]}` : "";
  $("anglepill").classList.toggle("hidden", !$("anglepill").textContent);
  showOutcomes(data);
  if (!has) { $("replist").replaceChildren(); return; }

  const summary = data.summary;
  $("make").textContent = `${several ? summary.make_probability : first.make_probability}%`;
  $("similarity").textContent = several ? summary.similarity : first.similarity;
  $("scorenote").textContent = several ? `Average of ${data.reps.length} shots` : "";
  $("samples").textContent = trainedOn(model);
  $("misstype").textContent = missNote(first, several ? data.reps : null);
  const mine = data.reps.filter((r) => r.targets === "mine").length;
  $("targetsused").textContent = mine ? "Scored against your made shots" : settings.targets === "mine"
    ? "Scored against Pro Benchmark: not enough made shots at this angle yet" : "";
  const spread = several ? Math.round(data.reps.reduce((sum, r) => sum + r.uncertainty, 0) / data.reps.length) : first.uncertainty;
  $("spread").textContent = agreement(spread);
  const flaw = several ? summary.recurring : null;
  $("fixlabel").textContent = flaw ? "#1 recurring flaw" : "#1 fix";
  $("fixtext").textContent = flaw ? `${flaw.text} (${flaw.count} of ${flaw.total} shots)` : first.fix.text;
  // A single shot starts open; several start closed, so the list can be scanned.
  $("replist").replaceChildren(element("h2", "label", "Shots (tap for detail)"), ...data.reps.map((rep) => shotCard(rep, !several)));
}

// ---- shot outcomes -------------------------------------------------------------------------------
const OUTCOMES = [["make", "Make"], ["miss", "Miss"], ["skip", "Skip"]];

function showOutcomesCard() {
  const show = Boolean(result?.reps.length);
  $("outcomes").classList.toggle("hidden", !show);
  $("outcomes").classList.toggle("flex", show);
  $("jump").classList.toggle("hidden", !show);
  $("jump").textContent = `Log outcome ${model?.enabled === false ? "for My Baseline" : "to train model"} ↓`;
}

$("jump").addEventListener("click", () => {
  const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  $("outcomes").focus({ preventScroll: true });
  $("outcomes").scrollIntoView({ behavior: smooth ? "smooth" : "auto" });
});

function outcomeRow(job, rep, index, angle) {
  const row = element("div", "flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3");
  const pills = element("div", "pills");
  const error = element("p", "w-full text-sm text-stop empty:hidden", "");
  error.setAttribute("role", "alert");
  pills.setAttribute("role", "group");
  pills.setAttribute("aria-label", `Shot ${rep.number} outcome`);
  let saved = "skip";
  const press = (value) => [...pills.children].forEach((b) => b.setAttribute("aria-pressed", b.value === value));
  pills.append(...OUTCOMES.map(([value, label]) => {
    const button = element("button", "", label);
    button.type = "button";
    button.value = value;
    button.addEventListener("click", async () => {
      if (value === saved) return;
      press(value);
      error.textContent = "";
      [...pills.children].forEach((b) => { b.disabled = true; }); // one save at a time, in order
      try {
        if (model?.enabled !== false) { // a server with training off keeps nothing
          await request("/api/label", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ job_id: job, rep: index, outcome: value }),
          });
        }
        saved = value;
        remember(angle, rep, value === "make");
        paintTargets();
      } catch (failure) {
        press(saved);
        error.textContent = failure.message;
      }
      [...pills.children].forEach((b) => { b.disabled = false; });
      refreshModel(); // saving may start a training run, and a 403 means labels are off
    });
    return button;
  }));
  press(saved);
  row.append(element("span", "text-sm font-semibold", `Shot ${rep.number}`), pills, error);
  return row;
}

function showOutcomes(data) {
  $("outcomerows").replaceChildren(...data.reps.map((rep, index) => outcomeRow(jobId, rep, index, data.angle)));
  showOutcomesCard();
}

// ---- replay video, which may arrive after the numbers --------------------------------------------
function showVideo(state) {
  const ready = state === "ready";
  $("videobox").classList.toggle("hidden", !ready);
  $("play").classList.toggle("hidden", !ready);
  $("videowait").classList.toggle("hidden", ready);
  $("videowait").classList.toggle("flex", !ready);
  $("videospin").classList.toggle("hidden", state === "failed");
  $("videowaittext").textContent = state === "failed" ? "The replay video couldn't be made. Your scores are still good."
    : "Drawing your replay…";
}

async function awaitVideo(mine, job) {
  let errors = 0;
  while (mine === run) {
    await pause(1000);
    let state;
    try { state = await request(`/api/jobs/${job}`); errors = 0; }
    catch { if (++errors < 5) continue; state = { video: "failed" }; }
    if (mine !== run) return;
    if (state.status === "error" || state.video === "failed") { showVideo("failed"); return; }
    if (state.video === "rendering") continue;
    $("video").src = state.result.video_url;
    showVideo("ready");
    return;
  }
}

// step: 0 sending, downloading or opening, 1 tracking, 2 scoring; null hides the progress block.
function progress(step, text = "", local = false) {
  $("progress").classList.toggle("hidden", step === null);
  $("progress").classList.toggle("flex", step !== null);
  document.querySelectorAll("#progress li").forEach((item, i) => {
    item.dataset.state = i < step ? "done" : i === step ? "now" : "";
  });
  $("firststep").textContent = local ? "Opening video" : "Downloading / Uploading";
  $("progresstext").textContent = text;
}

const STEPS = { "Tracking 3D pose": 1, "Scoring form": 2 };

// fetch cannot report how much of a video has been sent; XMLHttpRequest can.
const upload = (body, sent, signal) => new Promise((resolve, reject) => {
  const xhr = new XMLHttpRequest();
  const fail = (message) => reject(new Error(message));
  xhr.open("POST", "/api/analyze");
  xhr.responseType = "json";
  xhr.upload.onprogress = (event) => event.lengthComputable && sent(event.loaded / event.total);
  xhr.onload = () => (xhr.status < 300 && xhr.response ? resolve(xhr.response)
    : fail(typeof xhr.response?.detail === "string" ? xhr.response.detail : `Request failed (${xhr.status})`));
  xhr.onerror = () => fail("The upload was interrupted. Check the connection and try again.");
  xhr.onabort = () => fail("Cancelled");
  signal.addEventListener("abort", () => xhr.abort(), { once: true });
  xhr.send(body);
});

const spokenFix = () => (result.summary.recurring && result.reps.length > 1 ? result.summary.recurring : result.reps[0].fix).text;

$("play").addEventListener("click", () => {
  const video = $("video");
  video.currentTime = replay.clip?.start ?? 0;
  video.play();
  if (result.reps.length) say(spokenFix());
});

function present(data, job) {
  jobId = job;
  show(data);
  if (result.reps.length && settings.mode === "slump") say(spokenFix());
}

// The file is read here; only the landmarks of each shot are sent.
async function onDevice(file, fields, signal) {
  const done = await analyseOnDevice(file, {
    ...fields, signal, onStep: (step, text) => { if (!signal.aborted) progress(step, text, true); },
  });
  signal.throwIfAborted();
  replay.show(file, { path: done.path, reps: done.result.reps, hand: fields.hand, slowmo: fields.slowmo,
    start: done.start, end: done.end });
  showVideo("ready");
  present(done.result, done.sessionId);
}

// "Downloading clip... 64%" and "Loaded from cache" read as they are; other stages get an ellipsis.
function stageText({ stage, frames, cached }) {
  if (stage === "Loaded from cache") return stage;
  const text = stage.includes("...") ? stage : `${stage}${frames ? ` (${frames} frames)` : ""}…`;
  return cached ? `Loaded from cache · ${text}` : text;
}

async function onServer(body, mine, signal, notice) {
  progress(0, body.has("file") ? "Uploading…" : "Starting…");
  const job = await upload(body, (share) => mine === run && progress(0, `Uploading ${Math.round(share * 100)}%`), signal);
  for (let errors = 0; mine === run;) {
    await pause(400);
    let state;
    try { state = await request(`/api/jobs/${job.job_id}`, { signal }); errors = 0; }
    catch (error) { if (!signal.aborted && ++errors < 5) continue; throw error; } // a phone's network can blink
    if (mine !== run) return;
    if (state.status === "error") throw new Error(state.error);
    if (state.status === "done") {
      const video = state.video ?? "ready";
      if (video === "ready") $("video").src = state.result.video_url;
      showVideo(video);
      present({ ...state.result, notice }, job.job_id);
      if (video === "rendering") awaitVideo(mine, job.job_id); // not awaited: results are usable now
      return;
    }
    progress(STEPS[state.stage] ?? 0, stageText(state));
  }
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = new FormData(event.target);
  const file = $("file").files[0];
  if (!file) body.delete("file");
  if (Boolean(file) === Boolean($("url").value.trim())) {
    $("status").textContent = "Choose a video or paste a YouTube link (not both).";
    return;
  }
  const fields = {
    hand: "auto", angle: "auto", lock, personal: personalShots(),
    start: body.get("start").trim(), end: body.get("end").trim(), slowmo: Number(body.get("slowmo")),
  };
  body.set("hand", fields.hand);
  body.set("angle", fields.angle);
  if (fields.personal) body.set("personal", JSON.stringify(fields.personal));
  if (fields.lock) body.set("lock", lockValue(fields.lock));
  say(" "); // phones only allow speech that was first started by a tap
  cancelAnalysis();
  const mine = ++run;
  const { signal } = analysis = new AbortController();
  result = null; // switching modes must not bring back the previous review
  showOutcomesCard();
  $("go").disabled = true;
  preview.pause();
  $("results").classList.replace("flex", "hidden");
  replay.clear();
  $("status").textContent = "";
  try {
    let notice = "";
    if (file) {
      try { await onDevice(file, fields, signal); }
      catch (error) {
        if (!(error instanceof DeviceError) || mine !== run) throw error;
        console.warn(error.message);
        notice = `Couldn't analyze on this device (${error.message}), so the video was uploaded to the server.`;
        $("status").textContent = notice.replace("was uploaded", "is being uploaded");
        await onServer(body, mine, signal, notice);
      }
    } else await onServer(body, mine, signal, notice);
    if (mine !== run) return;
    $("status").textContent = "";
    $("results").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    if (mine === run) $("status").textContent = error.message;
  } finally {
    if (mine === run) {
      analysis = null;
      progress(null);
      $("go").disabled = false;
    }
  }
});

fetch("/api/config").then((r) => r.json()).then((c) => $("youtube").classList.toggle("hidden", !c.youtube));
$("play").textContent = "Replay with coach";
paint();
sync().then(paintTargets); // pick up made shots another browser saved on a private server
