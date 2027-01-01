// Follow one tapped person through keyframe detections, and never hand the lock to someone else.
// The same rules and numbers as app/trajectory.py; tests/test_trajectory.py holds the two together.
import { iou } from "./tracker.mjs";

const BINS = 4, SHORTS = 0.7, LOOK_MATCH = 0.5, LOOK_REFIND = 0.36, LOOK_WEIGHT = 2, LOOK_LEARN = 0.2;
const COAST_S = 1, GLIDE_S = 0.5, REACH = 0.6, SIZE_RANGE = [0.6, 1.6], MARGIN = 0.06, CLEAR = 0.15;
const ALONE = [2, 1, 1], CROWDED = [1, 0.5, 0.25], HEADROOM = 0.15;

// Colour histograms of the shirt and the shorts inside a person box. image: ImageData.
export function look({ data, width, height }, [x0, y0, x1, y1]) {
  const out = [];
  for (const [top, bottom] of [[0.18, 0.48], [0.48, 0.72]]) {
    const counts = Array(BINS ** 3).fill(0);
    const rows = [Math.trunc((y0 + top * (y1 - y0)) * height), Math.trunc((y0 + bottom * (y1 - y0)) * height) + 1];
    const cols = [Math.trunc((x0 + 0.25 * (x1 - x0)) * width), Math.trunc((x0 + 0.75 * (x1 - x0)) * width) + 1];
    let total = 0;
    for (let y = rows[0]; y < Math.min(rows[1], height); y++) {
      for (let x = cols[0]; x < Math.min(cols[1], width); x++) {
        const at = (y * width + x) * 4;
        // blue first, as the server's frames are BGR
        counts[((data[at + 2] >> 6) * BINS + (data[at + 1] >> 6)) * BINS + (data[at] >> 6)]++;
        total++;
      }
    }
    out.push(...counts.map((c) => c / Math.max(total, 1)));
  }
  return out;
}

// 0 for the same clothing, 1 for nothing in common.
export function unlike(a, b) {
  const part = (from) => 1 - a.slice(from, from + BINS ** 3).reduce((s, v, i) => s + Math.sqrt(v * b[from + i]), 0);
  return (1 - SHORTS) * part(0) + SHORTS * part(BINS ** 3);
}

// Hungarian algorithm: the [row, column] pairs of least total cost.
export function assign(cost) {
  if (!cost.length || !cost[0].length) return [];
  const flipped = cost.length > cost[0].length;
  const a = flipped ? cost[0].map((_, c) => cost.map((row) => row[c])) : cost;
  const n = a.length, m = a[0].length;
  const u = Array(n + 1).fill(0), v = Array(m + 1).fill(0), owner = Array(m + 1).fill(0), way = Array(m + 1).fill(0);
  for (let i = 1; i <= n; i++) {
    owner[0] = i;
    let j0 = 0;
    const low = Array(m + 1).fill(Infinity), used = Array(m + 1).fill(false);
    while (owner[j0]) {
      used[j0] = true;
      const i0 = owner[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const reduced = a[i0 - 1][j - 1] - u[i0] - v[j];
        if (reduced < low[j]) { low[j] = reduced; way[j] = j0; }
        if (low[j] < delta) { delta = low[j]; j1 = j; }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) { u[owner[j]] += delta; v[j] -= delta; } else low[j] -= delta;
      }
      j0 = j1;
    }
    while (j0) { owner[j0] = owner[way[j0]]; j0 = way[j0]; }
  }
  const pairs = [];
  for (let j = 1; j <= m; j++) if (owner[j]) pairs.push(flipped ? [j - 1, owner[j] - 1] : [owner[j] - 1, j - 1]);
  return pairs;
}

const state = (b) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]];
const toBox = ([x, y, w, h]) => [Math.max(x - w / 2, 0), Math.max(y - h / 2, 0), Math.min(x + w / 2, 1), Math.min(y + h / 2, 1)];

// A constant-velocity Kalman filter on a person box, each of x, y, width and height on its own.
class Track {
  constructor(t, box, colours) {
    this.x = state(box);
    this.v = [0, 0, 0, 0];
    this.p = this.x.map(() => [[0.002, 0], [0, 0.05]]);
    this.t = this.seen = t;
    this.colours = this.first = colours;
  }

  predict(t) {
    const dt = t - this.t;
    this.t = t;
    const glide = Math.max(Math.min(t, this.seen + GLIDE_S) - (t - dt), 0);
    this.x = this.x.map((x, k) => (k < 2 ? x + this.v[k] * glide : Math.max(x + this.v[k] * glide, 0.02)));
    this.p = this.p.map(([[a, b], [c, d]]) => [
      [a + dt * (b + c) + dt * dt * d + dt ** 3 / 3 * 0.05, b + dt * d + dt ** 2 / 2 * 0.05],
      [c + dt * d + dt ** 2 / 2 * 0.05, d + dt * 0.05],
    ]);
    return toBox(this.x);
  }

  update(box, colours, clear) {
    state(box).forEach((seen, k) => {
      const residual = seen - this.x[k], [top, bottom] = this.p[k];
      const gain = [this.p[k][0][0] / (this.p[k][0][0] + 0.001), this.p[k][1][0] / (this.p[k][0][0] + 0.001)];
      this.x[k] += gain[0] * residual;
      this.v[k] += gain[1] * residual;
      this.p[k] = [top.map((x, j) => x - gain[0] * top[j]), bottom.map((x, j) => x - gain[1] * top[j])];
    });
    this.seen = this.t;
    // never learn the clothes of someone passing in front
    if (clear) this.colours = this.colours.map((c, i) => (1 - LOOK_LEARN) * c + LOOK_LEARN * colours[i]);
  }
}

// How badly a sighting fits a track, or null when it cannot be that person.
function cost(track, predicted, box, colours, aspect) {
  const high = Math.max(predicted[3] - predicted[1], 1e-3);
  const [px, py] = state(predicted), [bx, by] = state(box);
  const away = Math.hypot((px - bx) * aspect, py - by) / high;
  const size = (box[3] - box[1]) / high, different = unlike(track.colours, colours);
  if (different > LOOK_MATCH || size < SIZE_RANGE[0] || size > SIZE_RANGE[1]) return null;
  if (iou(predicted, box) < 0.1 && away > REACH * (1 + 2 * Math.min(track.t - track.seen, COAST_S))) return null;
  return 1 - iou(predicted, box) + away + LOOK_WEIGHT * different;
}

function walk(keys, order, start, chosen, aspect, step) {
  const first = keys[start];
  const shooter = new Track(first.t, first.boxes[chosen], first.looks[chosen]);
  let others = first.boxes.map((box, k) => new Track(first.t, box, first.looks[k])).filter((_, k) => k !== chosen);
  const found = new Map([[start, first.boxes[chosen]]]);
  for (const i of order) {
    const { t, boxes, looks } = keys[i];
    const tracks = [shooter, ...others.filter((o) => Math.abs(t - o.seen) <= COAST_S)];
    // walking backwards, time is mirrored so that the filter always moves forward
    const clock = step > 0 ? t : 2 * first.t - t;
    const predicted = tracks.map((track) => track.predict(clock));
    let taken = null;
    const lost = clock - shooter.seen > COAST_S;
    if (lost) { // only their own clothes bring them back, and they are looked for first
      const like = looks.map((seen, c) => [Math.min(unlike(shooter.colours, seen), unlike(shooter.first, seen)), c])
        .sort((a, b) => a[0] - b[0]);
      if (like.length && like[0][0] <= LOOK_REFIND && (like.length === 1 || like[1][0] - like[0][0] >= MARGIN)) {
        taken = like[0][1];
        shooter.x = state(boxes[taken]);
        shooter.v = [0, 0, 0, 0];
        predicted[0] = boxes[taken];
      }
    }
    const costs = tracks.map((track, r) => boxes.map((box, c) => (
      c === taken || (r === 0 && lost) ? null : cost(track, predicted[r], box, looks[c], aspect))));
    const pairs = assign(costs.map((row) => row.map((c) => c ?? 1e6))).filter(([r, c]) => costs[r][c] !== null);
    if (taken !== null) pairs.push([0, taken]);
    for (const [r, c] of pairs) {
      const clear = boxes.every((other, k) => k === c || iou(boxes[c], other) < CLEAR);
      tracks[r].update(boxes[c], looks[c], clear);
      if (r === 0) found.set(i, boxes[c]);
    }
    const used = new Set(pairs.map(([, c]) => c));
    others = others.concat(boxes.map((box, c) => used.has(c) ? null : new Track(clock, box, looks[c])).filter(Boolean));
  }
  return found;
}

// keys: [{t, boxes, looks}] per keyframe; the person is keys[start] box number `chosen`.
// Returns a Map of keyframe index to their box.
export function follow(keys, start, chosen, aspect) {
  const ahead = keys.map((_, i) => i).slice(start + 1);
  const behind = keys.map((_, i) => i).slice(0, start).reverse();
  return new Map([...walk(keys, behind, start, chosen, aspect, -1), ...walk(keys, ahead, start, chosen, aspect, 1)]);
}

// The box in every frame: interpolated between sightings, held briefly past them, else null.
// indices: the frame number of each keyframe; others: times of keyframes showing someone else.
export function between(found, indices, times, others = []) {
  const out = times.map(() => null);
  const seen = [...found].map(([k, box]) => [indices[k], box]).sort((a, b) => a[0] - b[0]);
  const limits = (from, to) => (others.some((t) => t >= from && t <= to) ? CROWDED : ALONE);
  for (let n = 1; n < seen.length; n++) {
    const [a, first] = seen[n - 1], [b, second] = seen[n];
    if (times[b] - times[a] > limits(times[a], times[b])[0]) continue;
    for (let i = a; i <= b; i++) {
      const share = (i - a) / Math.max(b - a, 1);
      const mix = (k) => (1 - share) * first[k] + share * second[k];
      out[i] = [mix(0), Math.min(first[1], second[1]), mix(2), Math.max(first[3], second[3])]; // arms may be up
    }
  }
  return out.map((filled, i) => {
    let box = filled;
    if (!box && seen.length) {
      const t = times[i];
      const [j, near] = seen.reduce((best, s) => (Math.abs(times[s[0]] - t) < Math.abs(times[best[0]] - t) ? s : best));
      const after = t >= times[j];
      if (Math.abs(times[j] - t) <= limits(Math.min(t, times[j]), Math.max(t, times[j]))[after ? 1 : 2]) box = near;
    }
    return box && [box[0], Math.max(box[1] - HEADROOM * (box[3] - box[1]), 0), box[2], box[3]];
  });
}

// The box a tap means: {x, y, t} and, when a numbered box was tapped, {box}.
export function underTapBox(boxes, { x, y, box }) {
  if (box) {
    const overlaps = boxes.map((b, k) => [iou(b, box), k]).sort((a, b) => b[0] - a[0]);
    if (overlaps.length && overlaps[0][0] >= 0.3) return overlaps[0][1];
  }
  const inside = boxes.map((b, k) => [(b[2] - b[0]) * (b[3] - b[1]), k, b])
    .filter(([, , b]) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]).sort((a, b) => a[0] - b[0]);
  return inside.length ? inside[0][1] : -1;
}

// The tapped person's box in every frame, or null if no box was detected under the tap.
// keys: [{i, t, boxes, looks}] per keyframe (i: its frame number); times: every frame's time.
export function plan(keys, times, aspect, tap, waitS = 1) {
  const near = keys.map((_, k) => k).filter((k) => Math.abs(keys[k].t - tap.t) <= waitS)
    .sort((a, b) => Math.abs(keys[a].t - tap.t) - Math.abs(keys[b].t - tap.t));
  const start = near.find((k) => underTapBox(keys[k].boxes, tap) >= 0);
  if (start === undefined) return null;
  const found = follow(keys, start, underTapBox(keys[start].boxes, tap), aspect);
  const theirs = (k) => found.get(k)
    ?? found.get([...found.keys()].reduce((a, b) => (Math.abs(keys[b].t - keys[k].t) < Math.abs(keys[a].t - keys[k].t) ? b : a)));
  const others = keys.filter(({ boxes }, k) => boxes.some((box) => iou(box, theirs(k)) < 0.3)).map((key) => key.t);
  return between(found, keys.map((key) => key.i), times, others);
}
