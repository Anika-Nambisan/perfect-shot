// Live port of app/pose.py smoothing and app/events.py shot detection.
// tests/test_live.py checks that it finds the same shots as the Python version.
export const COOLDOWN_S = 2.5;
const DIP_LOOKBACK_S = 1.5, MIN_DRIVE_S = 0.15, RELEASE_SEARCH_S = 1.5, MIN_EXTENSION_SPEED = 90;
const MIN_RELEASE_ELBOW = 130, MIN_VISIBILITY = 0.5;
// A shot is driven by the legs (see app/events.py).
const MIN_HIP_RISE = 0.15, MIN_KNEE_EXTENSION = 30, FOLLOW_S = 0.3;
const NO_DRIVE = "No leg drive: looks like a catch or a practice motion";
const MAX_SET_ELBOW = 115; // deg: the gather before release, as app/events.py
const CHEST = -0.5;        // torso lengths from the shoulder down to where the gather may be
const NO_SET = "No set point: the arm went up without gathering the ball, like a contest or a reach";
const SIGMA_S = 0.04, MAX_GAP_S = 0.25, BUFFER_S = 6;
const CONFIRM_S = 0.45; // wait this long after the fastest frame, so the release is final
// The follow-through hold is measured on the server over at most HOLD_S after release (app/metrics.py), so a
// shot is reported once the arm has come down or that long has passed, with the frames to show which.
const HOLD_S = 0.5, HOLD_GAP_S = 0.15;
const SEND_BEFORE_S = 0.6, SEND_AFTER_S = HOLD_S + 0.15;

// Telling the shooting hand from the guide hand (see pickHand).
const HAND_AROUND_S = 0.35, HAND_FOLLOW_S = 0.45, HAND_LOADED_S = [0.27, 0.06];
const CLEAR_ARM = 0.7;
export const UNSURE_HAND = "Couldn't tell the shooting hand: one arm was hidden. Film from your shooting side";

const NOSE = 0;
const SIDE = {
  left: { shoulder: 11, elbow: 13, wrist: 15, hip: 23, knee: 25, ankle: 27 },
  right: { shoulder: 12, elbow: 14, wrist: 16, hip: 24, knee: 26, ankle: 28 },
};
const JOINTS = [NOSE, ...Object.values(SIDE.left), ...Object.values(SIDE.right)];

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (v) => { const n = Math.max(Math.hypot(...v), 1e-9); return v.map((x) => x / n); };
const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const angle = (a, b, c) => Math.acos(Math.min(1, Math.max(-1, dot(unit(sub(a, b)), unit(sub(c, b)))))) * 180 / Math.PI;

// Visibility-weighted Gaussian smoothing in time; bridges short gaps.
export function smooth(frames) {
  let from = 0, to = 0; // the frames within MAX_GAP_S, moved along so that a whole video stays quick
  return frames.map((frame, i) => {
    while (frame.t - frames[from].t > MAX_GAP_S) from++;
    while (to < frames.length && frames[to].t - frame.t <= MAX_GAP_S) to++;
    const near = frames.slice(from, to);
    const before = near.some((f) => f.valid && f.t <= frame.t), after = near.some((f) => f.valid && f.t >= frame.t);
    if (!frame.valid && !(before && after)) return frames[i];
    let weights = near.map((f) => (f.valid ? Math.exp(-0.5 * ((f.t - frame.t) / SIGMA_S) ** 2) : 0));
    if (weights.reduce((s, w) => s + w, 0) < 1e-12) weights = near.map((f) => (f.valid ? 1 : 0));
    const world = frame.world.slice(), vis = frame.vis.slice(), image = frame.image.slice();
    for (const j of JOINTS) {
      let total = 0; const sum = [0, 0, 0], seen = [0, 0];
      near.forEach((f, k) => {
        const w = weights[k] * Math.max(f.vis[j], 0.05);
        total += w;
        for (let axis = 0; axis < 3; axis++) sum[axis] += w * f.world[j][axis];
        for (let axis = 0; axis < 2; axis++) seen[axis] += w * f.image[j][axis];
      });
      world[j] = sum.map((x) => x / total);
      image[j] = seen.map((x) => x / total);
      if (!frame.valid) vis[j] = near.reduce((s, f, k) => s + weights[k] * f.vis[j], 0) / weights.reduce((s, w) => s + w, 0);
    }
    return { ...frame, world, image, vis, valid: true };
  });
}

function interpolate(times, values, valid) {
  const known = times.map((_, i) => i).filter((i) => valid[i]);
  if (!known.length) return values;
  let k = 0;
  return values.map((value, i) => {
    if (valid[i]) return value;
    while (k < known.length && times[known[k]] < times[i]) k++;
    if (k === 0) return values[known[0]];
    if (k === known.length) return values[known[k - 1]];
    const a = known[k - 1], b = known[k];
    return values[a] + (values[b] - values[a]) * (times[i] - times[a]) / (times[b] - times[a]);
  });
}

// Same formula as numpy.gradient for unevenly spaced samples.
function gradient(values, t) {
  const n = values.length;
  return values.map((value, i) => {
    if (i === 0) return (values[1] - value) / (t[1] - t[0]);
    if (i === n - 1) return (value - values[n - 2]) / (t[n - 1] - t[n - 2]);
    const s = t[i] - t[i - 1], d = t[i + 1] - t[i];
    return (s * s * values[i + 1] + (d * d - s * s) * value - d * d * values[i - 1]) / (s * d * (d + s));
  });
}

export function signals(frames, hand) {
  const t = frames.map((f) => f.t), valid = frames.map((f) => f.valid), side = SIDE[hand];
  const overHead = [], overShoulder = [], elbow = [], knee = [], hipY = [], shoulderY = [];
  for (const { world: w, image, vis } of frames) {
    hipY.push((image[23][1] + image[24][1]) / 2);
    shoulderY.push((image[11][1] + image[12][1]) / 2);
    const up = unit(sub(mid(w[11], w[12]), mid(w[23], w[24])));
    overHead.push(dot(sub(w[side.wrist], w[NOSE]), up));
    overShoulder.push(dot(sub(w[side.wrist], w[side.shoulder]), up));
    elbow.push(angle(w[side.shoulder], w[side.elbow], w[side.wrist]));
    let total = 0, sum = 0;
    for (const s of [SIDE.left, SIDE.right]) {
      const weight = Math.min(vis[s.knee], vis[s.ankle]) + 1e-6;
      total += weight;
      sum += weight * angle(w[s.hip], w[s.knee], w[s.ankle]);
    }
    knee.push(sum / total);
  }
  const filled = (values) => interpolate(t, values, valid);
  return {
    t, valid, overHead, overShoulder, elbow: filled(elbow), knee: filled(knee), hipY: filled(hipY), shoulderY: filled(shoulderY),
  };
}

function segments(t, mask, maxGap = 0.2) {
  const out = [];
  mask.forEach((on, i) => {
    if (!on) return;
    const last = out[out.length - 1];
    if (last && t[i] - t[last[1]] <= maxGap) last[1] = i;
    else out.push([i, i]);
  });
  return out;
}

const argBest = (indices, score) => indices.reduce((best, i) => (score(i) > score(best) ? i : best), indices[0]);
const range = (a, b) => Array.from({ length: Math.max(b - a + 1, 0) }, (_, i) => a + i);

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b), at = (sorted.length - 1) / 2;
  return (sorted[Math.floor(at)] + sorted[Math.ceil(at)]) / 2;
};

// True if the hand came to a set point on the way up: at chest height or above, elbow still bent.
function gathered({ valid, overShoulder, elbow }, dip, release) {
  for (let i = Math.max(dip - 4, 0); i <= release; i++) {
    if (valid[i] && overShoulder[i] >= CHEST && elbow[i] <= MAX_SET_ELBOW) return true;
  }
  return false;
}

function legDrive({ t, valid, knee, hipY, shoulderY }, dip, release) {
  const after = range(dip, t.length - 1).filter((i) => valid[i] && t[i] <= t[release] + FOLLOW_S);
  const torso = Math.max(median(after.map((i) => Math.abs(hipY[i] - shoulderY[i]))), 1e-6);
  const rise = (hipY[dip] - Math.min(...after.map((i) => hipY[i]))) / torso;
  return rise >= MIN_HIP_RISE || Math.max(...after.map((i) => knee[i])) - knee[dip] >= MIN_KNEE_EXTENSION;
}

function stillHolding({ t, valid, overHead, elbow }, release, now) {
  if (now - t[release] >= HOLD_S) return false;
  let lastHeld = t[release];
  for (let i = release + 1; i < t.length; i++) {
    if (!valid[i]) continue;
    if (overHead[i] > 0 && elbow[i] >= MIN_RELEASE_ELBOW) lastHeld = t[i];
    else if (t[i] - lastHeld > HOLD_GAP_S) return false;
  }
  return true;
}

function visibilityProblem(frames, hand, dip, release) {
  const side = SIDE[hand];
  if (Math.min(...[side.shoulder, side.elbow, side.wrist].map((j) => frames[release].vis[j])) < MIN_VISIBILITY)
    return "Shooting arm was hidden";
  const legs = ["hip", "knee", "ankle"].map((k) => Math.max(frames[dip].vis[SIDE.left[k]], frames[dip].vis[SIDE.right[k]]));
  return Math.min(...legs) < MIN_VISIBILITY ? "Keep your feet in the frame" : null;
}

const mean = (values) => values.reduce((sum, v) => sum + v, 0) / values.length;

// Which arm shot the ball released at t0. The same rules as pick_hand in app/events.py, where they are explained.
export function pickHand(frames, t0) {
  const t = frames.map((f) => f.t);
  const where = (test) => t.map((_, i) => i).filter((i) => frames[i].valid && test(t[i]));
  const around = where((x) => Math.abs(x - t0) <= HAND_AROUND_S);
  const follow = where((x) => x >= t0 && x <= t0 + HAND_FOLLOW_S);
  const loaded = where((x) => x >= t0 - HAND_LOADED_S[0] && x <= t0 - HAND_LOADED_S[1]);
  if (!around.length || !follow.length) return "right";
  const torso = Math.max(median(where(() => true).map((i) => Math.abs(
    (frames[i].image[23][1] + frames[i].image[24][1]) / 2 - (frames[i].image[11][1] + frames[i].image[12][1]) / 2))), 1e-6);
  const arms = {};
  for (const name of ["right", "left"]) {
    const side = SIDE[name], { elbow } = signals(frames, name), speed = gradient(elbow, t);
    const above = (i) => (frames[i].image[NOSE][1] - frames[i].image[side.wrist][1]) / torso;
    arms[name] = {
      seen: mean(around.map((i) => Math.min(...[side.shoulder, side.elbow, side.wrist].map((j) => frames[i].vis[j])))),
      height: Math.max(...around.map(above)) + mean(follow.map(above)),
      bend: loaded.length ? mean(loaded.map((i) => elbow[i])) : 0,
      speed: Math.max(...around.map((i) => speed[i])),
    };
  }
  const { right, left } = arms;
  if (Math.min(right.seen, left.seen) < MIN_VISIBILITY) {
    const clearest = right.seen >= left.seen ? "right" : "left";
    return arms[clearest].seen >= CLEAR_ARM ? clearest : null;
  }
  const score = right.height - left.height + (left.bend - right.bend) / 200 + (right.speed - left.speed) * 1e-4;
  return score >= 0 ? "right" : "left";
}

// [fastest, release] frames of the arm's extension while its wrist is over the head, or null.
function releaseOf({ t, elbow }, above, first, last) {
  const speed = gradient(elbow, t);
  const span = range(first, last).filter((i) => above[i] && t[i] - t[first] <= RELEASE_SEARCH_S);
  if (!span.length) return null;
  const fastest = argBest(span, (i) => speed[i]);
  if (speed[fastest] < MIN_EXTENSION_SPEED) return null;
  const follow = range(fastest, t.length - 1).filter((i) => t[i] - t[fastest] <= 0.3 && above[i]);
  const most = Math.max(...follow.map((i) => elbow[i]));
  const release = follow.find((i) => elbow[i] >= most - 5);
  return elbow[release] >= MIN_RELEASE_ELBOW ? [fastest, release] : null;
}

export class RepDetector {
  // hand: "right", "left", or "auto" to tell it for each shot.
  constructor(hand) {
    this.hand = hand;
    this.frames = [];
    this.lastRelease = -Infinity;
    this.ignored = -Infinity; // the last arm raise turned down for having no leg drive
  }

  // frame: {t, valid, world: 33x[x,y,z], image: 33x[x,y], vis: 33}. Returns an event or null.
  push(frame) {
    this.frames.push(frame);
    while (frame.t - this.frames[0].t > BUFFER_S) this.frames.shift();
    return this.find(frame.t);
  }

  // The video has ended: report a shot that was still waiting for later frames to confirm it.
  flush() {
    return this.find(Infinity);
  }

  find(now) {
    if (this.frames.length < 5) return null;
    const clean = smooth(this.frames);
    const sigs = Object.fromEntries((this.hand === "auto" ? ["right", "left"] : [this.hand])
      .map((side) => [side, signals(clean, side)]));
    const overBy = Object.fromEntries(Object.entries(sigs)
      .map(([side, { t, valid, overHead }]) => [side, t.map((_, i) => valid[i] && overHead[i] > 0)]));
    const { t, valid } = Object.values(sigs)[0];
    const above = t.map((_, i) => Object.values(overBy).some((over) => over[i]));

    for (const [first, last] of segments(t, above)) {
      if (t[first] - this.lastRelease < COOLDOWN_S || t[first] <= this.ignored) continue;
      const found = Object.entries(sigs)
        .map(([side, sig]) => [side, releaseOf(sig, overBy[side], first, last)]).filter(([, frames]) => frames);
      if (!found.length || found.some(([, [fastest]]) => now - t[fastest] < CONFIRM_S)) continue;
      let hand = this.hand;
      if (hand === "auto") {
        const t0 = Math.min(...found.map(([, [, release]]) => t[release]));
        if (now - t0 < HAND_FOLLOW_S) continue; // the follow-through tells the arms apart
        hand = pickHand(clean, t0);
      }
      const unsure = hand === null;
      if (unsure) [[hand]] = found; // still a shot: the checks below run on either arm that extended
      const release = found.find(([side]) => side === hand)?.[1][1];
      if (release === undefined) continue; // the shooting arm never extended; the other one's motion is not a shot
      const sig = sigs[hand];
      const { overShoulder, elbow, knee } = sig;

      const from = Math.max(t[release] - DIP_LOOKBACK_S, this.lastRelease);
      const window = range(0, release).filter((i) => t[i] >= from && t[i] <= t[release] - MIN_DRIVE_S && valid[i]);
      const lowest = Math.min(...window.map((i) => knee[i]));
      const dip = window.filter((i) => knee[i] <= lowest + 2).pop() ?? 0;
      const problem = dip === 0 ? "Start a moment before your dip"
        : unsure ? UNSURE_HAND : visibilityProblem(clean, hand, dip, release);
      if (!problem && !legDrive(sig, dip, release)) {
        if (now - t[release] < FOLLOW_S) continue; // the legs may not have finished
        this.ignored = t[release]; // no cooldown: a shot often follows a catch straight away
        return { status: "rejected", reason: NO_DRIVE, quiet: true, tRelease: t[release] };
      }
      if (!problem && stillHolding(sig, release, now)) continue;
      if (!problem && !gathered(sig, dip, release)) {
        this.ignored = t[release];
        return { status: "rejected", reason: NO_SET, quiet: true, tRelease: t[release] };
      }
      this.lastRelease = t[release];
      if (problem) return { status: "rejected", reason: problem, tRelease: t[release] };

      const rising = range(dip, release);
      const loaded = rising.filter((i) => overShoulder[i] >= 0);
      const setPoint = argBest(loaded.length ? loaded : rising, (i) => -elbow[i]);
      const start = t.findIndex((x) => x >= t[dip] - SEND_BEFORE_S);
      const sent = this.frames.slice(start).filter((f) => f.t <= t[release] + SEND_AFTER_S);
      return {
        status: "rep", hand, tDip: t[dip], tSet: t[setPoint], tRelease: t[release],
        frames: sent, dip: dip - start, set_point: setPoint - start, release: release - start,
      };
    }
    return null;
  }
}
