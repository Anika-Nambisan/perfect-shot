// The logic of analysing a video file on the device: which frames to look at, which of them are shots,
// and the result the page shows. No DOM here; tests/device.test.mjs runs it in Node.
import { RepDetector } from "./live/detector.mjs";
import { feedReps, person, ShooterLock, toFrame } from "./live/tracker.mjs";

export const FPS = 15;            // as app/pose.py
export const MAX_SECONDS = 600;
const MAX_FRAMES = 300;           // as app/live.py
const TAP_WAIT_S = 1;
const FOLLOW_S = 1;               // as app/overlay.py: a shot's colours stay this long after release
const BRIDGE_S = 0.2;             // longest gap the skeleton is drawn across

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
export function findShots(samples, { hand, aspect, start = 0, slowmo = 1, lock = null }) {
  const real = (t) => (t - start) / slowmo;
  const events = [];
  const keep = (event) => event && events.push(event);
  const lockOn = new ShooterLock(hand, aspect);
  let chosen;
  if (lock) {
    chosen = followTap(samples, lock, lockOn);
    const detector = new RepDetector(hand);
    samples.forEach((s, i) => keep(detector.push(toFrame(chosen[i], real(s.t)))));
    keep(detector.flush());
  } else {
    const detectors = new Map();
    chosen = samples.map((s) => {
      keep(feedReps(detectors, lockOn, s.poses, real(s.t), () => new RepDetector(hand)));
      return s.poses[lockOn.found.find(({ track }) => track.id === lockOn.trackId)?.index];
    });
    keep(detectors.get(lockOn.trackId)?.flush());
  }
  const path = samples.map((s, i) => ({ t: s.t, points: chosen[i]?.landmarks ?? null }));
  return { events, path, found: chosen.some(Boolean) };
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

// The same shape as app/pipeline.py's result, from the answers of /api/score-rep.
// shots: [{event, scored}]. Times are in seconds of the video file, which is what the replay plays.
export function buildResult(shots, events, { angle, model, start = 0, slowmo = 1, found = true }) {
  const reps = shots.map(({ event, scored }, i) => {
    const { rep_id, recurring, ...assessment } = scored;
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

// The shot being made at video time t (from its dip through the follow-through), else null.
export function repAt(reps, t, slowmo = 1) {
  return reps.findLast((rep) => t >= rep.dip_time && t <= rep.video_time + FOLLOW_S * slowmo) ?? null;
}
