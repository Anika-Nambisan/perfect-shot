// People and basketballs from MediaPipe's ObjectDetector, and which of the picture the pose model may see.
// The same rules as app/detect.py and app/tracking.py; the pose model never gets bare background.
import { iou } from "./tracker.mjs";

export const PERSON_SCORE = 0.2, BALL_SCORE = 0.2;
const BOX_PAD = 0.15;     // a person box is grown by this share of its width and height before posing
const COAST_S = 1;        // a person the detector misses is assumed to stay put this long
const MAX_POSED = 3;      // the crowd landmarker poses this many
const MAX_SIDE = 960;     // as app/pose.py

// result: an ObjectDetector result for a width x height picture. Boxes are [x0, y0, x1, y1] in 0..1.
export function toDetections(result, width, height) {
  const people = [], balls = [];
  for (const { categories: [{ categoryName, score }], boundingBox: b } of result.detections) {
    const box = [Math.max(b.originX / width, 0), Math.max(b.originY / height, 0),
      Math.min((b.originX + b.width) / width, 1), Math.min((b.originY + b.height) / height, 1)];
    if (categoryName === "person" && score >= PERSON_SCORE) people.push({ box, score });
    else if (categoryName === "sports ball" && score >= BALL_SCORE) {
      balls.push([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]);
    }
  }
  return { people, balls };
}

export function grow(box, share = BOX_PAD) {
  const w = box[2] - box[0], h = box[3] - box[1];
  return [Math.max(box[0] - share * w, 0), Math.max(box[1] - share * h, 0),
    Math.min(box[2] + share * w, 1), Math.min(box[3] + share * h, 1)];
}

const distance = (a, b, aspect) => Math.hypot((a[0] - b[0]) * aspect, a[1] - b[1]);
const centre = (box) => [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];

// Index of the box that continues `last`, by overlap and centre distance, else -1.
export function matchBox(last, boxes, aspect) {
  let best = 0, found = -1;
  const high = Math.max(last[3] - last[1], 1e-3);
  boxes.forEach((box, k) => {
    const away = distance(centre(last), centre(box), aspect) / high;
    const overlap = iou(last, box), size = (box[3] - box[1]) / high;
    if ((overlap > 0.1 || away < 0.35) && size >= 0.5 && size <= 2) {
      const score = overlap + Math.max(0, 1 - away);
      if (score > best) { best = score; found = k; }
    }
  });
  return found;
}

// Index of the person box with a ball in its upper part (the one nearest its chest), else -1.
export function ballBox(boxes, balls, aspect) {
  let best = null;
  boxes.forEach(([x0, y0, x1, y1], k) => {
    const w = x1 - x0, h = y1 - y0;
    for (const [x, y] of balls) {
      if (x < x0 - 0.15 * w || x > x1 + 0.15 * w || y < y0 - 0.15 * h || y > y0 + 0.6 * h) continue;
      const away = distance([(x0 + x1) / 2, y0 + 0.3 * h], [x, y], aspect) / Math.max(h, 1e-3);
      if (!best || away < best.away) best = { away, k };
    }
  });
  return best ? best.k : -1;
}

// Sets pose.ball on each pose: the ball at their wrists or chest, if any. Each ball goes to one person.
export function giveBalls(poses, balls, aspect) {
  const taken = new Map();
  for (const pose of poses) pose.ball = null;
  for (const ball of balls) {
    let best = null;
    poses.forEach((pose, k) => {
      const points = pose.landmarks;
      const mid = (a, b) => [(points[a].x + points[b].x) / 2, (points[a].y + points[b].y) / 2];
      const chest = mid(11, 12), hip = mid(23, 24);
      const torso = Math.max(distance(chest, hip, aspect), 1e-3);
      const near = Math.min(...[15, 16].filter((w) => (points[w].visibility ?? 1) > 0.5)
        .map((w) => distance([points[w].x, points[w].y], ball, aspect) / torso), Infinity);
      const zone = Math.abs(ball[0] - chest[0]) * aspect <= 0.8 * torso
        && ball[1] >= chest[1] - 0.8 * torso && ball[1] <= (chest[1] + hip[1]) / 2;
      if (near <= 0.8 || zone) {
        const rank = Math.min(near, distance(chest, ball, aspect) / torso);
        if (!best || rank < best.rank) best = { rank, k };
      }
    });
    if (best && (!taken.has(best.k) || best.rank < taken.get(best.k))) {
      taken.set(best.k, best.rank);
      poses[best.k].ball = { x: ball[0], y: ball[1] };
    }
  }
}

// Which person boxes to pose, frame after frame. target: the locked shooter's last box, or null.
export class Boxes {
  constructor() { this.reset(); }

  reset() {
    this.people = [];
    this.balls = [];
    this.last = []; // the boxes posed last time, and when they were last detected
    this.seen = -Infinity;
  }

  // A new detector result (a keyframe).
  see({ people, balls }) {
    this.people = people;
    this.balls = balls;
  }

  // Grown boxes to show the pose model at time t; none means do not run it.
  // all: look at everyone, even with a target. tap: {x, y} of a pending tap.
  choose(t, aspect, { target = null, all = false, tap = null } = {}) {
    const boxes = this.people.map((p) => p.box);
    const area = (p) => (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]) * p.score;
    const holder = ballBox(boxes, this.balls, aspect);
    let chosen = [];
    if (target && !all) {
      const k = matchBox(target, boxes, aspect);
      if (k >= 0) chosen = [boxes[k]];
    } else {
      chosen = this.people.slice().sort((a, b) => area(b) - area(a)).map((p) => p.box);
      const first = [];
      if (tap) {
        first.push(...chosen.filter(([x0, y0, x1, y1]) => tap.x >= x0 && tap.x <= x1 && tap.y >= y0 && tap.y <= y1));
      }
      if (target) first.push(...[boxes[matchBox(target, boxes, aspect)]].filter(Boolean));
      if (holder >= 0) first.push(boxes[holder]);
      chosen = [...new Set([...first, ...chosen])].slice(0, MAX_POSED);
    }
    if (chosen.length) {
      this.last = chosen;
      this.seen = t;
    } else if (t - this.seen <= COAST_S) {
      // A missed detection: stay where they were (a locked shooter: where they were last posed).
      chosen = target && !all ? [target] : this.last;
    }
    return chosen.map((box) => grow(box));
  }
}

// Blanks all of the picture but the boxes, cut to their common bounds. Returns those bounds.
export function paint(canvas, source, width, height, boxes) {
  const bounds = [Math.min(...boxes.map((b) => b[0])), Math.min(...boxes.map((b) => b[1])),
    Math.max(...boxes.map((b) => b[2])), Math.max(...boxes.map((b) => b[3]))];
  canvas.width = Math.max(Math.round((bounds[2] - bounds[0]) * width), 16);
  canvas.height = Math.max(Math.round((bounds[3] - bounds[1]) * height), 16);
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (const [x0, y0, x1, y1] of boxes) {
    const [x, y, w, h] = [x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height];
    ctx.drawImage(source, x, y, w, h, x - bounds[0] * width, y - bounds[1] * height, w, h);
  }
  return bounds;
}

// Landmarks found in the cut, back in the whole picture; bodies whose hips are outside every box are dropped.
export function fromBounds(result, bounds, boxes) {
  const [x0, y0, x1, y1] = bounds;
  return (result.landmarks ?? []).map((points, i) => ({
    landmarks: points.map((p) => ({ ...p, x: x0 + p.x * (x1 - x0), y: y0 + p.y * (y1 - y0) })),
    worldLandmarks: result.worldLandmarks[i],
  })).filter(({ landmarks }) => {
    const x = (landmarks[23].x + landmarks[24].x) / 2, y = (landmarks[23].y + landmarks[24].y) / 2;
    return boxes.some((b) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]);
  });
}

// Detector -> boxes -> pose, for one stream of pictures. landmarkers: {solo, crowd, detector} of pose.mjs.
export class Eyes {
  constructor(landmarkers, { every = 0 } = {}) {
    this.landmarkers = landmarkers;
    this.every = every; // seconds between detector keyframes; 0 looks at every frame
    this.boxes = new Boxes();
    this.seenAt = -Infinity;
    this.copy = document.createElement("canvas");
    this.masked = document.createElement("canvas");
    this.crowded = false; // two or more boxes were posed last time
  }

  // source: a video or canvas of width x height. Returns [{landmarks, worldLandmarks, ball}].
  look(source, width, height, timestampMs, t, want = {}) {
    const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
    const w = Math.round(width * scale), h = Math.round(height * scale);
    this.copy.width = w;
    this.copy.height = h;
    this.copy.getContext("2d").drawImage(source, 0, 0, w, h);
    if (t - this.seenAt >= this.every) {
      this.boxes.see(toDetections(this.landmarkers.detector.detect(this.copy), w, h));
      this.seenAt = t;
    }
    const boxes = this.boxes.choose(t, w / h, want);
    this.crowded = boxes.length > 1;
    if (!boxes.length) return [];
    const bounds = paint(this.masked, this.copy, w, h, boxes);
    const landmarker = this.landmarkers[this.crowded ? "crowd" : "solo"];
    const poses = fromBounds(landmarker.detectForVideo(this.masked, timestampMs), bounds, boxes);
    giveBalls(poses, this.boxes.balls, w / h);
    return poses;
  }
}
