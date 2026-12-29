// Slump-Buster: analyse an uploaded video or a YouTube link.
import { element, onSettingsChange, paint, request, say, settings } from "./settings.mjs";
import { stopLive } from "./live/live.mjs";

const $ = (id) => document.getElementById(id);
let result = null;

const HINTS = {
  "90": "Side on, far enough back that you and the rim both fit.",
  "45": "Phone against a bottle, 45° to your side.",
  front: "Phone at the hoop base, facing you.",
};

onSettingsChange(() => {
  const live = settings.mode === "reps";
  $("livepanel").classList.toggle("hidden", !live);
  $("form").classList.toggle("hidden", live);
  if (!live) { $("summary").classList.add("hidden"); stopLive(); }
  if (live) $("results").classList.replace("flex", "hidden");
  else if (result) $("results").classList.replace("hidden", "flex");
  $("anglehint").textContent = HINTS[settings.angle];
  $("hint").textContent = `Upload a video or paste a link. You get a skeleton replay and the one thing to fix. ${HINTS[settings.angle]}`;
});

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
  const first = data.reps[0];
  const has = Boolean(first);
  const several = data.reps.length > 1;
  $("results").classList.replace("hidden", "flex");
  $("message").textContent = data.message || "";
  $("message").classList.toggle("hidden", !data.message);
  for (const id of ["scoreboard", "fix", "metrics"]) $(id).classList.toggle("hidden", !has);
  $("replist").classList.toggle("hidden", !several);
  $("replist").classList.toggle("flex", several);
  $("rejected").replaceChildren(...data.rejected.map((r) => element("li", "", `Skipped a shot at ${r.time}s: ${r.reason}`)));
  const model = data.model;
  $("disclaimer").textContent = `Make probability is a form-based estimate, not a tracked result. Model trained on ${model.synthetic_reps} synthetic reps plus ${model.real_makes} real makes and ${model.real_misses} real misses.`;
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
    const button = element("button", "flex justify-between gap-2 rounded-lg bg-neutral-800 px-3 py-2 text-left text-sm");
    button.append(element("span", "font-bold", `${rep.number}. ${rep.fix.cue}`), element("span", "", `${rep.make_probability}%`));
    button.addEventListener("click", () => { showMetrics(rep); $("video").currentTime = rep.dip_time; });
    return button;
  }));
  showMetrics(first);
}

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
        if (result.reps.length) say(spokenFix());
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

fetch("/api/config").then((r) => r.json()).then((c) => $("youtube").classList.toggle("hidden", !c.youtube));
$("play").textContent = "▶ Replay with coach";
paint();
