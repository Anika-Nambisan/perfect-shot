// Quick-setup toggles kept in localStorage, and the voice coach. Shared by both modes.
const STORE = "perfect-shot-setup";
const DEFAULTS = { hand: "right", angle: "45", audio: "on", mode: "reps", target: "10" };
export const settings = load();
const listeners = [];

function load() {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(STORE)) }; }
  catch { return { ...DEFAULTS }; }
}

export function onSettingsChange(listener) {
  listeners.push(listener);
}

export function paint() {
  document.querySelectorAll("[data-setting]").forEach((group) => {
    group.querySelectorAll("button").forEach((button) => {
      button.setAttribute("aria-pressed", settings[group.dataset.setting] === button.dataset.value);
    });
  });
  listeners.forEach((listener) => listener());
}

document.querySelectorAll("[data-setting] button").forEach((button) => {
  button.addEventListener("click", (event) => {
    event.preventDefault();
    settings[button.parentElement.dataset.setting] = button.dataset.value;
    try { localStorage.setItem(STORE, JSON.stringify(settings)); } catch { /* private mode */ }
    paint();
  });
});

// queue: add after what is being said instead of cutting it off.
export function say(text, queue = false) {
  if (settings.audio !== "on" || !("speechSynthesis" in window)) return;
  if (!queue) speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

export function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`);
  return data;
}
