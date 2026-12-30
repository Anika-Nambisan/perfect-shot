// Slump-Buster: analyse an uploaded video or a YouTube link.
import { element, onSettingsChange, paint, request, say, settings } from "./settings.mjs";
import { stopLive } from "./live/live.mjs";
import { lockValue, toBox, toNormalised } from "./tap.mjs";

const $ = (id) => document.getElementById(id);
let result = null;
let jobId = null;
let run = 0; // bumped by every new analysis, so older polling loops stop touching the page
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
  if (known) {
    $("modelpill").textContent = `Model: ${model.real_shots} real ${model.real_shots === 1 ? "shot" : "shots"} learned${model.training ? " · learning…" : ""}`;
  }
  showOutcomesCard();
  if (model?.training) modelTimer = setTimeout(refreshModel, 4000);
}

// ---- tap-to-lock ---------------------------------------------------------------------------------
const preview = $("preview");
const box = () => [preview.clientWidth, preview.clientHeight, preview.videoWidth, preview.videoHeight];

function paintLock() {
  const shown = lock && Math.abs(preview.currentTime - lock.t) < 0.25;
  const spot = shown && toBox(lock.x, lock.y, ...box());
  $("lockring").classList.toggle("hidden", !spot);
  if (spot) Object.assign($("lockring").style, { left: `${spot.left}px`, top: `${spot.top}px` });
  $("lockclear").classList.toggle("hidden", !lock);
  $("lockhint").textContent = lock ? `Player locked at ${lock.t.toFixed(1)}s. Tap again to change.`
    : "Others in the shot? Scrub to a clear moment and tap the shooter.";
}

function setLock(next) {
  lock = next;
  paintLock();
}

$("file").addEventListener("change", () => {
  const file = $("file").files[0];
  if (preview.src) URL.revokeObjectURL(preview.src);
  if (file) preview.src = URL.createObjectURL(file);
  else preview.removeAttribute("src");
  preview.load();
  $("previewscrub").value = 0;
  $("lockpanel").classList.toggle("hidden", !file);
  $("lockpanel").classList.toggle("flex", Boolean(file));
  setLock(null);
});
preview.addEventListener("loadedmetadata", () => {
  $("previewscrub").max = Number.isFinite(preview.duration) ? preview.duration : 0;
  preview.currentTime = 0.001; // iPhones show a blank box until the first seek
});
preview.addEventListener("error", () => {
  if (preview.getAttribute("src")) $("lockhint").textContent = "This video can't be previewed here. You can still analyze it.";
});
preview.addEventListener("seeked", paintLock);
preview.addEventListener("pointerup", (event) => {
  const rect = preview.getBoundingClientRect();
  const point = toNormalised(event.clientX - rect.left, event.clientY - rect.top, ...box());
  if (point) setLock({ ...point, t: preview.currentTime });
});
$("previewscrub").addEventListener("input", () => { preview.currentTime = Number($("previewscrub").value); });
$("lockclear").addEventListener("click", () => setLock(null));
new ResizeObserver(paintLock).observe(preview);

const HINTS = {
  "90": "Side on, far enough back that you and the rim both fit.",
  "45": "Phone against a bottle, 45° to your side.",
  front: "Phone at the hoop base, facing you.",
};

onSettingsChange(() => {
  refreshModel();
  const live = settings.mode === "reps";
  $("livepanel").classList.toggle("hidden", !live);
  $("form").classList.toggle("hidden", live);
  if (!live) { $("summary").classList.add("hidden"); stopLive(); }
  if (live) $("results").classList.replace("flex", "hidden");
  else if (result) $("results").classList.replace("hidden", "flex");
  $("anglehint").textContent = HINTS[settings.angle];
  $("hint").textContent = "Upload a video or paste a link. You get a skeleton replay and the one thing to fix.";
});

const format = (value, unit) => unit === "deg" ? `${Math.round(value)}°` : unit === "s" ? `${value.toFixed(2)}s`
  : unit === "score" ? value.toFixed(2) : `${value.toFixed(2)}×`;

function showMetrics(rep) {
  document.querySelectorAll("#replist .rep-row").forEach((row) => row.setAttribute("aria-current", row.dataset.number === String(rep.number)));
  const box = $("metrics");
  box.replaceChildren(element("h2", "label", `Rep ${rep.number} measurements`));
  const rows = [...Object.entries(rep.metrics), ["mechanics"], ...Object.entries(rep.mechanics)];
  for (const [key, m] of rows) {
    if (!m) {
      box.append(element("h2", "label pt-3", "Shot mechanics"));
      continue;
    }
    const row = element("div", "flex items-start justify-between gap-3 border-t border-line pt-3");
    const left = element("div", "");
    const shaky = result.angle === "front" && (key === "elbow_release" || key === "knee_dip");
    left.append(element("div", "font-semibold", m.label),
      element("div", "text-xs text-slate",
        `target ${format(m.window[0], m.unit)} – ${format(m.window[1], m.unit)} · ${m.source}${shaky ? " · less reliable from the front" : ""}`));
    const right = element("div", "shrink-0 whitespace-nowrap text-right");
    const delta = m.delta === 0 ? "in range" : `${m.delta > 0 ? "+" : "−"}${format(Math.abs(m.delta), m.unit)}`;
    right.append(element("div", "hero text-xl", format(m.value, m.unit)),
      element("div", `text-sm font-semibold ${m.delta === 0 ? "text-go" : "text-warn"}`, delta));
    row.append(left, right);
    box.append(row);
  }
}

function show(data) {
  result = data;
  const first = data.reps[0];
  const has = Boolean(first);
  const several = data.reps.length > 1;
  // A review that finishes after switching to Rep-Counter waits until Slump-Buster is opened again.
  if (settings.mode === "slump") $("results").classList.replace("hidden", "flex");
  $("message").textContent = data.message || "";
  $("message").classList.toggle("hidden", !data.message);
  for (const id of ["scoreboard", "fix", "metrics"]) $(id).classList.toggle("hidden", !has);
  $("replist").classList.toggle("hidden", !several);
  $("replist").classList.toggle("flex", several);
  $("rejected").replaceChildren(...data.rejected.map((r) => element("li", "", `Skipped a shot at ${r.time}s: ${r.reason}`)));
  const model = data.model;
  $("disclaimer").textContent = `Make probability is a form-based estimate, not a tracked result. Model trained on ${model.synthetic_reps} synthetic reps plus ${model.real_makes} real makes and ${model.real_misses} real misses.`;
  showOutcomes(data);
  if (!has) return;

  const summary = data.summary;
  $("make").textContent = `${several ? summary.make_probability : first.make_probability}%`;
  $("similarity").textContent = several ? summary.similarity : first.similarity;
  const spread = several ? Math.round(data.reps.reduce((sum, r) => sum + r.uncertainty, 0) / data.reps.length) : first.uncertainty;
  $("spread").textContent = `±${spread} model disagreement`;
  const flaw = several ? summary.recurring : null;
  $("fixlabel").textContent = flaw ? "#1 recurring flaw" : "#1 fix";
  $("fixtext").textContent = flaw ? `${flaw.text} (${flaw.count} of ${flaw.total} shots)` : first.fix.text;
  $("replist").replaceChildren(element("h2", "label", "Shots (tap for detail)"), ...data.reps.map((rep) => {
    const button = element("button", "pill-button rep-row flex min-h-11 items-center justify-between gap-2 rounded-full bg-charcoal px-4 text-left text-sm tabular-nums");
    button.type = "button";
    button.dataset.number = rep.number;
    button.append(element("span", "font-semibold", `${rep.number}. ${rep.fix.cue}`), element("span", "", `${rep.make_probability}%`));
    button.addEventListener("click", () => { showMetrics(rep); $("video").currentTime = rep.dip_time; });
    return button;
  }));
  showMetrics(first);
}

// ---- shot outcomes -------------------------------------------------------------------------------
const OUTCOMES = [["make", "Make"], ["miss", "Miss"], ["skip", "Skip"]];

function showOutcomesCard() {
  const show = Boolean(result?.reps.length) && model?.enabled !== false;
  $("outcomes").classList.toggle("hidden", !show);
  $("outcomes").classList.toggle("flex", show);
}

function outcomeRow(job, rep, index) {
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
        await request("/api/label", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job_id: job, rep: index, outcome: value }),
        });
        saved = value;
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
  $("outcomes").replaceChildren(element("h2", "label", "Shot outcome (helps the model learn)"),
    ...data.reps.map((rep, index) => outcomeRow(jobId, rep, index)));
  showOutcomesCard();
}

// ---- replay video, which may arrive after the numbers --------------------------------------------
function showVideo(state) {
  const ready = state === "ready";
  $("video").classList.toggle("hidden", !ready);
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

// step: 0 sending or downloading, 1 tracking, 2 scoring; null hides the progress block.
function progress(step, text = "") {
  $("progress").classList.toggle("hidden", step === null);
  $("progress").classList.toggle("flex", step !== null);
  document.querySelectorAll("#progress li").forEach((item, i) => {
    item.dataset.state = i < step ? "done" : i === step ? "now" : "";
  });
  $("progresstext").textContent = text;
}

const STEPS = { "Tracking 3D pose": 1, "Scoring form": 2 };

// fetch cannot report how much of a video has been sent; XMLHttpRequest can.
const upload = (body, sent) => new Promise((resolve, reject) => {
  const xhr = new XMLHttpRequest();
  const fail = (message) => reject(new Error(message));
  xhr.open("POST", "/api/analyze");
  xhr.responseType = "json";
  xhr.upload.onprogress = (event) => event.lengthComputable && sent(event.loaded / event.total);
  xhr.onload = () => (xhr.status < 300 && xhr.response ? resolve(xhr.response)
    : fail(typeof xhr.response?.detail === "string" ? xhr.response.detail : `Request failed (${xhr.status})`));
  xhr.onerror = () => fail("The upload was interrupted. Check the connection and try again.");
  xhr.send(body);
});

const spokenFix = () => (result.summary.recurring && result.reps.length > 1 ? result.summary.recurring : result.reps[0].fix).text;

$("play").addEventListener("click", () => {
  const video = $("video");
  video.currentTime = 0;
  video.play();
  if (result.reps.length) say(spokenFix());
});

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = new FormData(event.target);
  const hasFile = $("file").files.length > 0;
  if (!hasFile) body.delete("file");
  if (hasFile === Boolean($("url").value.trim())) {
    $("status").textContent = "Choose a video or paste a YouTube link (not both).";
    return;
  }
  body.set("hand", settings.hand);
  body.set("angle", settings.angle);
  if (hasFile && lock) body.set("lock", lockValue(lock));
  say(" "); // phones only allow speech that was first started by a tap
  const mine = ++run;
  result = null; // switching modes must not bring back the previous review
  showOutcomesCard();
  $("go").disabled = true;
  preview.pause();
  $("results").classList.replace("flex", "hidden");
  $("video").removeAttribute("src");
  $("video").load();
  $("status").textContent = "";
  progress(0, hasFile ? "Uploading…" : "Starting…");
  try {
    const job = await upload(body, (share) => progress(0, `Uploading ${Math.round(share * 100)}%`));
    for (let errors = 0; ;) {
      await pause(400);
      let state;
      try { state = await request(`/api/jobs/${job.job_id}`); errors = 0; }
      catch (error) { if (++errors < 5) continue; throw error; } // a phone's network can blink
      if (state.status === "error") throw new Error(state.error);
      if (state.status === "done") {
        jobId = job.job_id;
        const video = state.video ?? "ready";
        if (video === "ready") $("video").src = state.result.video_url;
        showVideo(video);
        show(state.result);
        if (result.reps.length && settings.mode === "slump") say(spokenFix());
        if (video === "rendering") awaitVideo(mine, job.job_id); // not awaited: results are usable now
        break;
      }
      progress(STEPS[state.stage] ?? 0, `${state.stage}${state.frames ? ` (${state.frames} frames)` : ""}…`);
    }
    $("results").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    progress(null);
    $("go").disabled = false;
  }
});

fetch("/api/config").then((r) => r.json()).then((c) => $("youtube").classList.toggle("hidden", !c.youtube));
$("play").textContent = "Replay with coach";
paint();
