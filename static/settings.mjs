// Quick-setup toggles kept in localStorage, and the voice coach. Shared by both modes.
const STORE = "perfect-shot-setup";
const DEFAULTS = { hand: "right", angle: "45", audio: "on", mode: "reps", target: "10", targets: "pro" };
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
  document.querySelectorAll(".seg").forEach(slide);
}

// Move a segmented control's indicator under its pressed button.
function slide(group) {
  const button = group.querySelector('[aria-pressed="true"]');
  if (!button?.offsetWidth) { group.classList.remove("ready"); return; } // hidden: place it, unanimated, when shown
  for (const [name, value] of [["--x", button.offsetLeft], ["--y", button.offsetTop], ["--w", button.offsetWidth], ["--h", button.offsetHeight]]) {
    group.style.setProperty(name, `${value}px`);
  }
  if (!group.classList.contains("ready")) requestAnimationFrame(() => group.classList.add("ready"));
}
const resized = new ResizeObserver((entries) => entries.forEach((entry) => slide(entry.target)));
document.querySelectorAll(".seg").forEach((group) => resized.observe(group));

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
