// The logic of analysing a video file on the device: which frames to look at, which of them are shots,
// and the result the page shows. No DOM here; tests/device.test.mjs runs it in Node.
import { detectAngle } from "./live/angle.mjs";
import { RepDetector, signals, smooth } from "./live/detector.mjs";
import { feedReps, OneEuro, person, ShooterLock, toFrame } from "./live/tracker.mjs";

export const FPS = 15;            // as app/pose.py
export const MAX_SECONDS = 600;
const MAX_FRAMES = 300;           // as app/live.py
const TAP_WAIT_S = 1;
const FOLLOW_S = 1;               // as app/overlay.py: a shot's colours stay this long after release
const BRIDGE_S = 0.2;             // longest gap the skeleton is drawn across
const RELEASE_BEFORE_S = 0.04, RELEASE_AFTER_S = 0.2, SET_BEFORE_S = 0.08, DIP_HOLD_S = 0.1; // as app/overlay.py

// The same forms as ingest.parse_time: seconds, M:SS or H:MM:SS. Empty is null.
export function parseTime(value) {
  const text = String(value ?? "").trim();
  if (!text) return null;
  if (!/^(\d+:){0,2}\d+(\.\d+)?$/.test(text)) throw new Error(`Bad timestamp '${text}'; use seconds or M:SS`);
  return text.split(":").reduce((seconds, part) => seconds * 60 + Number(part), 0);
}

// The video times to look at, FPS of them a second from start to end.
export function sampleTimes(duration, start, end) {
  const from = start ?? 0, to = Math.min(end ?? duration, duration);
  if (end !== null && end !== undefined && end <= from) throw new Error("end must be after start");
  if (to - from > MAX_SECONDS) throw new Error(`Clip is longer than ${MAX_SECONDS / 60} minutes; pass start/end.`);
  const times = [];
  for (let k = 0; from + k / FPS < to - 0.001; k++) times.push(from + k / FPS);
  if (!times.length) throw new Error("No frames found in the selected time range.");
  return times;
}

// samples: [{t: video seconds, poses: [{landmarks, worldLandmarks}]}]. lock: the tap {x, y, t} or null.
// Returns the finished shots (RepDetector events, in real seconds from start), and the shooter's skeleton per sample.
export function findShots(samples, { hand, aspect, start = 0, slowmo = 1, lock = null, tracked = false }) {
  const real = (t) => (t - start) / slowmo;
  const events = [];
  const keep = (event) => event && events.push(event);
  const lockOn = new ShooterLock(hand, aspect);
  let chosen;
  if (lock) {
    // tracked: each sample already holds only the tapped player (live/trajectory.mjs)
    chosen = tracked ? samples.map((s) => s.poses[0]) : followTap(samples, lock, lockOn);
    const detector = new RepDetector(hand);
    const filter = new OneEuro();
    samples.forEach((s, i) => keep(detector.push(filter.push(toFrame(chosen[i], real(s.t))))));
    keep(detector.flush());
  } else {
    const detectors = new Map();
    chosen = samples.map((s) => {
      keep(feedReps(detectors, lockOn, s.poses, real(s.t), () => new RepDetector(hand)));
      return s.poses[lockOn.found.find(({ track }) => track.id === lockOn.trackId)?.index];
    });
    keep(detectors.get(lockOn.trackId)?.flush());
  }
  const filter = new OneEuro();
  const frames = smooth(samples.map((s, i) => filter.push(toFrame(chosen[i], real(s.t)))));
  const readout = readouts(frames, events.filter((e) => e.status === "rep"), hand);
  const path = samples.map((s, i) => ({ t: s.t, points: chosen[i]?.landmarks ?? null, ...readout[i] }));
  return { events, path, found: chosen.some(Boolean) };
}

// numpy.percentile: linear between the two nearest ranks.
function percentile(values, share) {
  const sorted = [...values].sort((a, b) => a - b), at = (sorted.length - 1) * share, low = Math.floor(at);
  return sorted[low] + (sorted[Math.min(low + 1, sorted.length - 1)] - sorted[low]) * (at - low);
}

// What the replay shows beside the skeleton at each frame, as app/overlay.py draws it: the elbow and knee
// angles, the phase, how many shots have left the hand, and which shot the frame belongs to.
// reps: {tDip, tRelease, tSet} in the frames' time.
export function readouts(frames, reps, hand) {
  if (!frames.length) return [];
  const sigs = {};
  const armOf = (side) => (sigs[side] ??= signals(frames, side));
  const other = hand === "auto" ? "right" : hand;
  const { t, knee } = armOf(other); // the knees are the same whichever hand shoots
  const n = t.length, phase = Array(n).fill(""), owner = Array(n).fill(null);
  const indexOf = (time) => t.reduce((best, x, i) => (Math.abs(x - time) < Math.abs(t[best] - time) ? i : best), 0);
  let previous = -Infinity;
  reps.forEach((rep, k) => {
    const { overShoulder } = armOf(rep.hand ?? other);
    const dip = indexOf(rep.tDip);
    const straight = percentile(knee.filter((_, i) => t[i] >= rep.tDip - 1 && t[i] <= rep.tRelease), 0.95);
    const bent = Math.min(knee[dip] + 0.4 * (straight - knee[dip]), straight - 10);
    // A one-motion shooter reaches the set position at the dip itself: let the dip show first.
    const setStart = Math.max(rep.tSet - SET_BEFORE_S, rep.tDip + DIP_HOLD_S);
    // DIP is the unbroken stretch of bent knees that contains the dip frame.
    let first = dip, last = dip;
    while (first > 0 && t[first - 1] > previous && knee[first - 1] <= bent) first--;
    while (last + 1 < n && knee[last + 1] <= bent) last++;
    for (let i = 0; i < n; i++) {
      if (t[i] <= previous || t[i] < rep.tDip - 1 || t[i] > rep.tRelease + FOLLOW_S) continue;
      const after = t[i] - rep.tRelease;
      if (after > RELEASE_AFTER_S) {
        if (overShoulder[i] > 0) phase[i] = "FOLLOW-THROUGH";
      } else if (after >= -RELEASE_BEFORE_S) phase[i] = "RELEASE";
      else if (t[i] >= setStart) phase[i] = "SET";
      else if (first <= i && i <= last) phase[i] = "DIP";
    }
    previous = rep.tRelease + RELEASE_AFTER_S;
    let start = dip;
    while (start > 0 && phase[start - 1] === "DIP") start--;
    for (let i = start; i < n && t[i] <= rep.tRelease + FOLLOW_S; i++) owner[i] = k;
  });
  // The arm of each frame: its shot's, else the next shot's (the last one's after that), as app/overlay.py.
  return frames.map((_, i) => {
    const shot = reps[owner[i]] ?? reps.find((r) => r.tRelease >= t[i] - 1e-6) ?? reps.at(-1);
    const side = shot?.hand ?? other;
    return {
      hand: side, elbow: armOf(side).elbow[i], knee: knee[i], phase: phase[i], rep: owner[i],
      count: reps.filter((r) => r.tRelease <= t[i] + 1e-6).length,
    };
  });
}

// The tapped person in every sample: found at the tap, then followed by where they were, both ways in time.
function followTap(samples, lock, lockOn) {
  const describe = (pose) => person(pose, lockOn.hand, lockOn.aspect);
  let at = -1, first = null;
  for (let i = 0; i < samples.length && !first; i++) {
    if (samples[i].t < lock.t - 1 / FPS || samples[i].t > lock.t + TAP_WAIT_S) continue;
    const found = samples[i].poses.map((pose) => ({ pose, person: describe(pose) }));
    first = lockOn.underTap(found, lock);
    if (first) at = i;
  }
  if (!first) throw new Error("No player found where you tapped");
  const chosen = Array(samples.length);
  chosen[at] = first.pose;
  for (const step of [1, -1]) {
    let where = first.person, lost = 0;
    for (let i = at + step; i >= 0 && i < samples.length; i += step) {
      const reach = Math.max(0.35 * (where.box[3] - where.box[1]), where.torso) * (1 + Math.min(lost, 30) / 15);
      let best = null;
      for (const pose of samples[i].poses) {
        const now = describe(pose);
        const moved = lockOn.distance(now.hip, where.hip), size = now.torso / where.torso;
        if (moved <= reach && size >= 0.6 && size <= 1.7 && (!best || moved < best.moved)) best = { moved, pose, now };
      }
      lost = best ? 0 : lost + 1;
      if (best) { chosen[i] = best.pose; where = best.now; }
    }
  }
  return chosen;
}

// The body of /api/score-rep for one shot. Long slow-motion shots are thinned to what the server accepts.
export function shotPayload(event, max = MAX_FRAMES) {
  const { frames, dip, set_point, release } = event;
  if (frames.length <= max) return { frames, dip, set_point, release };
  const step = Math.ceil(frames.length / (max - 3)), marks = [dip, set_point, release];
  const kept = frames.map((_, i) => i).filter((i) => i % step === 0 || marks.includes(i));
  return {
    frames: kept.map((i) => frames[i]),
    dip: kept.indexOf(dip), set_point: kept.indexOf(set_point), release: kept.indexOf(release),
  };
}

const mean = (rows, key) => (rows.length ? Math.round(rows.reduce((sum, r) => sum + r[key], 0) / rows.length) : null);

// The camera view of a video, from dip to release of all its shots ("45" if it has none).
export const videoAngle = (events) => detectAngle(
  events.filter((e) => e.status === "rep").flatMap((e) => e.frames.slice(e.dip, e.release + 1)));

// The same shape as app/pipeline.py's result, from the answers of /api/score-rep.
// shots: [{event, scored}]. Times are in seconds of the video file, which is what the replay plays.
export function buildResult(shots, events, { angle, angleDetected = false, model, start = 0, slowmo = 1, found = true }) {
  const reps = shots.map(({ event, scored }, i) => {
    const { rep_id, recurring, angle: _, angle_detected: __, ...assessment } = scored; // hand, hand_detected too
    return {
      number: i + 1, rep_id,
      dip_time: start + event.tDip * slowmo, video_time: start + event.tRelease * slowmo,
      ...assessment,
    };
  });
  const message = !found ? "No person was found. Keep your whole body in frame and try again."
    : !reps.length ? "No shot detected. Start recording before your dip and keep feet and hands in frame." : null;
  return {
    message,
    reps,
    rejected: events.filter((e) => e.status === "rejected")
      .map((e) => ({ time: Number(e.tRelease.toFixed(2)), reason: e.reason })),
    summary: {
      count: reps.length, make_probability: mean(reps, "make_probability"),
      similarity: mean(reps, "similarity"), recurring: shots.at(-1)?.scored.recurring ?? null,
    },
    model,
    angle,
    angle_detected: angleDetected,
  };
}

// The skeleton at video time t, interpolated between samples; null when the shooter was not seen.
export function poseAt(path, t) {
  let low = 0, high = path.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (path[middle].t <= t) low = middle + 1;
    else high = middle;
  }
  const before = path[low - 1], after = path[low];
  if (!before?.points) return after?.points && after.t - t <= 1 / FPS ? after.points : null;
  if (!after?.points || after.t - before.t > BRIDGE_S) return t - before.t <= 1 / FPS + 0.001 ? before.points : null;
  const share = (t - before.t) / (after.t - before.t);
  return before.points.map((a, j) => {
    const b = after.points[j];
    return {
      x: a.x + (b.x - a.x) * share, y: a.y + (b.y - a.y) * share,
      visibility: Math.min(a.visibility ?? 1, b.visibility ?? 1),
    };
  });
}

// The sample on screen at video time t: the latest one not after it.
export function sampleAt(path, t) {
  let low = 0, high = path.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (path[middle].t <= t + 0.002) low = middle + 1;
    else high = middle;
  }
  return path[Math.max(low - 1, 0)] ?? null;
}
