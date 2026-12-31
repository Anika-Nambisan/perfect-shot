// Words about the model: what it was trained on, and how a shot would tend to miss. No DOM, so it can be tested.
const MISSES = { short: "Short", flat: "Flat", off_line: "Off-line" };
const key = (name) => String(name).toLowerCase().replace(/[- ]/g, "_");
const count = (n, one) => `${n.toLocaleString("en-US")} ${n === 1 ? one : `${one}s`}`;

// "" when the model says nothing about misses. With several shots, the most common tendency.
export function missNote(rep, reps = null) {
  if (reps) {
    const modes = reps.map((r) => key(r.miss_mode)).filter((mode) => MISSES[mode]);
    if (!modes.length) return "";
    const top = modes.reduce((best, mode) => (modes.filter((m) => m === mode).length
      > modes.filter((m) => m === best).length ? mode : best));
    return `Likely miss tendency: ${MISSES[top]} (${modes.filter((m) => m === top).length} of ${reps.length} shots). `
      + "A model guess, not a measured result.";
  }
  const mode = key(rep?.miss_mode);
  if (!MISSES[mode]) return "";
  const shares = Object.entries(rep.miss_modes ?? {}).filter(([name, v]) => MISSES[key(name)] && Number.isFinite(v));
  const total = shares.reduce((sum, [, v]) => sum + v, 0);
  const split = total > 0
    ? ` (${shares.map(([name, v]) => `${MISSES[key(name)]} ${Math.round((100 * v) / total)}%`).join(" · ")})` : "";
  return `If it misses, likely tendency: ${MISSES[mode]}${split}. A model guess, not a measured result.`;
}

// How many shots the model was trained on, if the server says.
const total = (info) => (Number.isFinite(info?.training_samples) ? info.training_samples : null);

// For results: info is the model's own (synthetic_reps, real_makes, real_misses).
export function trainedOn(info) {
  const real = (info?.real_makes ?? 0) + (info?.real_misses ?? 0);
  const all = total(info);
  const base = all ? `Trained on ${count(all, "shot")}, mostly simulated` : "Trained on simulated shots";
  if (!real) return `${base}. No real makes or misses learned yet.`;
  return `${base}; learned from ${count(real, "real shot")}${
    real < 50 ? ", so the estimate still leans on your form until 50" : ""}.`;
}

// The pill in Quick setup: status is the answer of /api/model-status.
export function modelLine(status) {
  const all = total(status);
  const real = status.real_shots ? `${count(status.real_shots, "real shot")} learned` : "no real makes or misses learned yet";
  return `Model: ${all ? `${count(all, "training shot")} · ` : ""}${real}${status.training ? " · learning…" : ""}`;
}
