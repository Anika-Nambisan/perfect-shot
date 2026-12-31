// My Baseline: the measurements of the player's own made shots, kept in this browser. The windows are worked
// out by app/personal.py from what each analysis sends; a private server also keeps a copy of the shots.
import { request, settings } from "./settings.mjs";

const STORE = "perfect-shot-made-shots";
export const MIN_SHOTS = 8, MAX_SHOTS = 50; // as app/personal.py
export const ANGLE_NAMES = { "90": "90° Side", "45": "~45°", front: "Front" };
const KEYS = ["elbow_release", "knee_dip", "alignment", "release_height", "dip_to_release"];
let memory = { shots: {} }; // used if the browser will not store anything (private mode)

function load() {
  try { memory = JSON.parse(localStorage.getItem(STORE)) ?? memory; } catch { /* keep what we have */ }
  return memory;
}

function store(state) {
  memory = state;
  try { localStorage.setItem(STORE, JSON.stringify(state)); } catch { /* private mode */ }
}

// Made shots by angle, oldest first.
export function madeShots() {
  const byAngle = { "90": [], "45": [], front: [] };
  for (const { angle, values } of Object.values(load().shots).sort((a, b) => a.at - b.at)) {
    if (values) byAngle[angle]?.push(values);
  }
  for (const angle of Object.keys(byAngle)) byAngle[angle] = byAngle[angle].slice(-MAX_SHOTS);
  return byAngle;
}

// What to send with a shot to be scored: null for the Pro Benchmark.
export const personalShots = () => (settings.targets === "mine" ? madeShots() : null);

// Keep a shot's measurements if it went in, or take them back. The measurements themselves name the shot,
// so analysing the same clip again does not count it twice.
export function remember(angle, assessment, made) {
  if (!ANGLE_NAMES[angle] || !assessment?.metrics) return;
  const values = Object.fromEntries(KEYS.map((key) => [key, assessment.metrics[key]?.value]));
  if (!Object.values(values).every(Number.isFinite)) return;
  const id = `${angle}:${KEYS.map((key) => values[key]).join(",")}`;
  const state = load();
  if (!made && !state.shots[id]?.values) return;
  state.shots[id] = { angle, values: made ? values : null, at: Date.now() };
  store(state);
  sync();
}

// Match up with the private server's copy. A public server keeps none, so nothing is sent to it.
export async function sync() {
  try {
    if ((await request("/api/model-status")).enabled === false) return false;
    const merged = await request("/api/personal", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(load()),
    });
    const now = load(); // it may have changed while we waited
    for (const [id, entry] of Object.entries(merged.shots)) {
      if (!now.shots[id] || entry.at > now.shots[id].at) now.shots[id] = entry;
    }
    store(now);
    return true;
  } catch { return false; }
}

// One line for under the toggle. `angle` is the one about to be used, when it is known.
export function targetsNote(angle) {
  if (settings.targets !== "mine") return "Targets from the pro benchmark and coaching conventions.";
  const shots = madeShots();
  const count = (a) => shots[a].length;
  if (angle) {
    const more = MIN_SHOTS - count(angle);
    return more > 0 ? `${more} more made ${more === 1 ? "shot" : "shots"} at ${ANGLE_NAMES[angle]} to turn on My Baseline. Using Pro Benchmark until then.`
      : `Using your form at ${ANGLE_NAMES[angle]} (${count(angle)} made shots).`;
  }
  const each = Object.keys(ANGLE_NAMES).map((a) => `${ANGLE_NAMES[a]} ${
    count(a) >= MIN_SHOTS ? "ready" : `needs ${MIN_SHOTS - count(a)} more`}`);
  return `Made shots, ${MIN_SHOTS} per angle: ${each.join(" · ")}. Angles not ready use Pro Benchmark. Mark shots Make to add them.`;
}
