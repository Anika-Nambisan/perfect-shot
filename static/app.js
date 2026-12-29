const $ = (id) => document.getElementById(id);
const STORE = "perfect-shot-setup";
const DEFAULTS = { hand: "right", angle: "45", audio: "on", mode: "slump", target: "10" };
const settings = load();
let result = null;
let spoken = 0; // reps already announced during playback

function load() {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(STORE)) }; }
  catch { return { ...DEFAULTS }; }
}

function paint() {
  document.querySelectorAll("[data-setting]").forEach((group) => {
    group.querySelectorAll("button").forEach((button) => {
      const on = settings[group.dataset.setting] === button.dataset.value;
      button.setAttribute("aria-pressed", on);
    });
  });
  const reps = settings.mode === "reps";
  $("goal").classList.toggle("hidden", !reps);
  $("hint").textContent = (reps
    ? "Upload one video with several shots. Reps are counted as you play it back."
    : "Upload one shot. You get a skeleton replay and the one thing to fix.")
    + (settings.angle === "front" ? " Phone at the hoop base, facing you." : " Phone against a bottle, 45° to your side.");
}

document.querySelectorAll("[data-setting] button").forEach((button) => {
  button.addEventListener("click", (event) => {
    event.preventDefault();
    settings[button.parentElement.dataset.setting] = button.dataset.value;
    try { localStorage.setItem(STORE, JSON.stringify(settings)); } catch { /* private mode */ }
    paint();
    if (result) show(result);
  });
});

function say(text) {
  if (settings.audio !== "on" || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const format = (value, unit) => unit === "deg" ? `${Math.round(value)}°` : unit === "s" ? `${value.toFixed(2)}s`
  : unit === "score" ? value.toFixed(2) : `${value.toFixed(2)}×`;

function showMetrics(rep) {
  const box = $("metrics");
  box.replaceChildren(element("h2", "label", `Rep ${rep.number} measurements`));
  const rows = [...Object.entries(rep.metrics), ["mechanics"], ...Object.entries(rep.mechanics)];
  for (const [key, m] of rows) {
    if (!m) {
      box.append(element("h2", "label pt-3", "Shot mechanics"));
      continue;
    }
    const row = element("div", "flex items-start justify-between gap-3 border-t border-neutral-800 pt-2");
    const left = element("div", "");
    const shaky = result.angle === "front" && (key === "elbow_release" || key === "knee_dip");
    left.append(element("div", "font-semibold", m.label),
      element("div", "text-xs text-neutral-400",
        `target ${format(m.window[0], m.unit)} – ${format(m.window[1], m.unit)} · ${m.source}${shaky ? " · less reliable from the front" : ""}`));
    const right = element("div", "shrink-0 whitespace-nowrap text-right");
    const delta = m.delta === 0 ? "in range" : `${m.delta > 0 ? "+" : "−"}${format(Math.abs(m.delta), m.unit)}`;
    right.append(element("div", "text-lg font-black", format(m.value, m.unit)),
      element("div", `text-sm font-bold ${m.delta === 0 ? "text-green-400" : "text-orange-400"}`, delta));
    row.append(left, right);
    box.append(row);
  }
}

function show(data) {
  result = data;
  spoken = 0;
  const reps = settings.mode === "reps";
  const first = data.reps[0];
  const has = Boolean(first);
  $("results").classList.replace("hidden", "flex");
  $("message").textContent = data.message || "";
  $("message").classList.toggle("hidden", !data.message);
  $("scoreboard").classList.toggle("hidden", !has);
  $("fix").classList.toggle("hidden", !has);
  $("metrics").classList.toggle("hidden", !has);
  $("counter").classList.toggle("hidden", !reps);
  $("replist").classList.toggle("hidden", !(reps && has));
  $("replist").classList.toggle("flex", reps && has);
  $("play").textContent = reps ? "▶ Play session with coach" : "▶ Replay with coach";
  $("rejected").replaceChildren(...data.rejected.map((r) => element("li", "", `Skipped a shot at ${r.time}s: ${r.reason}`)));
  const model = data.model;
  $("disclaimer").textContent = `Make probability is a form-based estimate, not a tracked result. Model trained on ${model.synthetic_reps} synthetic reps plus ${model.real_makes} real makes and ${model.real_misses} real misses.`;
  updateCount(0);
  if (!has) return;

  const summary = data.summary;
  $("make").textContent = `${reps ? summary.make_probability : first.make_probability}%`;
  $("similarity").textContent = reps ? summary.similarity : first.similarity;
  const spread = reps ? Math.round(data.reps.reduce((sum, r) => sum + r.uncertainty, 0) / data.reps.length) : first.uncertainty;
  $("spread").textContent = `±${spread} model disagreement`;
  if (reps) {
    $("fixlabel").textContent = "#1 recurring flaw";
    $("fixtext").textContent = summary.recurring
      ? `${summary.recurring.text} (${summary.recurring.count} of ${summary.recurring.total} reps)`
      : "No recurring flaw. Every rep was in range.";
    $("replist").replaceChildren(element("h2", "label", "Reps (tap for detail)"), ...data.reps.map((rep) => {
      const button = element("button", "flex justify-between gap-2 rounded-lg bg-neutral-800 px-3 py-2 text-left text-sm");
      button.append(element("span", "font-bold", `${rep.number}. ${rep.fix.cue}`), element("span", "", `${rep.make_probability}%`));
      button.addEventListener("click", () => { showMetrics(rep); $("video").currentTime = rep.dip_time; });
      return button;
    }));
  } else {
    $("fixlabel").textContent = data.reps.length > 1 ? `#1 fix (first of ${data.reps.length} shots)` : "#1 fix";
    $("fixtext").textContent = first.fix.text;
  }
  showMetrics(first);
}

function updateCount(n) {
  const target = Number(settings.target);
  $("count").textContent = target ? `${n}/${target}` : n;
  $("goaltext").textContent = target && n >= target ? "Goal reached!" : "reps";
}

// Announce reps as playback passes each release.
function follow() {
  const video = $("video");
  if (!result || settings.mode !== "reps" || video.paused) return;
  const passed = result.reps.filter((r) => r.video_time <= video.currentTime).length;
  if (passed > spoken) {
    const rep = result.reps[passed - 1];
    const goal = Number(settings.target) === passed;
    say(goal ? `${passed}. Goal reached. Great work.` : `${passed}. ${rep.fix.cue}`);
    showMetrics(rep);
  }
  spoken = passed;
  updateCount(passed);
  requestAnimationFrame(follow);
}

$("video").addEventListener("play", () => {
  spoken = result.reps.filter((r) => r.video_time < $("video").currentTime).length;
  requestAnimationFrame(follow);
});
$("video").addEventListener("ended", () => {
  if (settings.mode !== "reps" || !result.reps.length) return;
  const flaw = result.summary.recurring;
  const done = `${result.reps.length} reps. ${flaw ? "Work on this: " + flaw.text : "Every rep in range."}`;
  setTimeout(() => say(done), 900);
});
$("play").addEventListener("click", () => {
  const video = $("video");
  video.currentTime = 0;
  video.play();
  if (settings.mode === "slump" && result.reps.length) say(result.reps[0].fix.text);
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
  say(" "); // phones only allow speech that was first started by a tap
  $("go").disabled = true;
  $("results").classList.replace("flex", "hidden");
  $("status").textContent = "Uploading…";
  try {
    const job = await request("/api/analyze", { method: "POST", body });
    for (;;) {
      await new Promise((resolve) => setTimeout(resolve, 800));
      const state = await request(`/api/jobs/${job.job_id}`);
      if (state.status === "error") throw new Error(state.error);
      if (state.status === "done") {
        $("video").src = state.result.video_url;
        show(state.result);
        if (settings.mode === "slump" && state.result.reps.length) say(state.result.reps[0].fix.text);
        break;
      }
      $("status").textContent = `${state.stage}${state.frames ? ` (${state.frames} frames)` : ""}…`;
    }
    $("status").textContent = "";
    $("results").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    $("go").disabled = false;
  }
});

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`);
  return data;
}

fetch("/api/config").then((r) => r.json()).then((c) => $("youtube").classList.toggle("hidden", !c.youtube));
paint();
