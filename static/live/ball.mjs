// Is someone holding a basketball? An orange, ball-sized, roughly round blob next to a wrist.
// The same rules as app/ball.py. Sizes are in torso lengths (shoulder to hip).
export const SIZE = 24; // pixels a torso is scaled to before looking
export const HALF = 26; // half the patch around a wrist: 1.1 torsos
export const PATCH = 2 * HALF + 1;
const MIN_TORSO_PX = 12, NEAR = 0.65, SMALLEST = 0.45, LARGEST = 0.85, MAX_STRETCH = 1.7, MIN_FILL = 0.45, HEAD = 0.3;

// Hue 5..40 degrees, with red the strongest and at least half saturated (skin mostly is not).
const isBallOrange = (r, g, b) => {
  const spread = r - Math.min(g, b);
  return r >= 70 && r >= g && g >= b && 2 * spread >= r && 12 * (g - b) >= spread && 3 * (g - b) <= 2 * spread;
};

// data: RGBA of a PATCH x PATCH picture centred on a wrist. head: the nose in patch pixels, or null.
// Returns the ball's centre [x, y] in patch pixels, or null.
export function ballInPatch(data, head = null) {
  const orange = new Uint8Array(PATCH * PATCH), mask = new Uint8Array(PATCH * PATCH);
  for (let y = 0, i = 0; y < PATCH; y++) {
    for (let x = 0; x < PATCH; x++, i++) {
      if (head && Math.hypot(x - head[0], y - head[1]) <= HEAD * SIZE) continue;
      orange[i] = isBallOrange(data[4 * i], data[4 * i + 1], data[4 * i + 2]) ? 1 : 0;
    }
  }
  const around = (i, visit) => {
    const x = i % PATCH, y = (i - x) / PATCH;
    for (let v = Math.max(y - 1, 0); v <= Math.min(y + 1, PATCH - 1); v++) {
      for (let u = Math.max(x - 1, 0); u <= Math.min(x + 1, PATCH - 1); u++) visit(v * PATCH + u, u, v);
    }
  };
  orange.forEach((on, i) => on && around(i, (j) => { mask[j] = 1; })); // seams and fingers split a ball
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start]) continue;
    let area = 0, sumX = 0, sumY = 0, left = PATCH, right = 0, top = PATCH, bottom = 0;
    const stack = [start];
    mask[start] = 0;
    while (stack.length) {
      const i = stack.pop(), x = i % PATCH, y = (i - x) / PATCH;
      area++; sumX += x; sumY += y;
      left = Math.min(left, x); right = Math.max(right, x);
      top = Math.min(top, y); bottom = Math.max(bottom, y);
      around(i, (j) => { if (mask[j]) { mask[j] = 0; stack.push(j); } });
    }
    if (left === 0 || top === 0 || right >= PATCH - 1 || bottom >= PATCH - 1) continue; // bigger than a ball
    const w = right - left + 1, h = bottom - top + 1;
    if (Math.min(w, h) < SMALLEST * SIZE || Math.max(w, h) > LARGEST * SIZE) continue;
    if (Math.max(w, h) > MAX_STRETCH * Math.min(w, h) || area < MIN_FILL * w * h) continue;
    const centre = [sumX / area, sumY / area];
    if (Math.hypot(centre[0] - HALF, centre[1] - HALF) <= NEAR * SIZE) return centre;
  }
  return null;
}

let shared = null;
function patchContext() {
  if (!shared) {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = PATCH;
    shared = canvas.getContext("2d", { willReadFrequently: true });
  }
  return shared;
}

// source: a video or canvas of width x height pixels. Returns the ball in this person's hands as
// {x, y} in 0..1 of the picture, or null.
export function heldBall(source, landmarks, width, height, ctx = patchContext()) {
  const at = (j) => [landmarks[j].x * width, landmarks[j].y * height];
  const seen = (j) => (landmarks[j].visibility ?? 1) > 0.5;
  const mid = (a, b) => [(at(a)[0] + at(b)[0]) / 2, (at(a)[1] + at(b)[1]) / 2];
  const shoulders = mid(11, 12), hips = mid(23, 24);
  const torso = Math.hypot(shoulders[0] - hips[0], shoulders[1] - hips[1]);
  if (!(torso >= MIN_TORSO_PX)) return null;
  const step = torso / SIZE; // picture pixels per pixel looked at
  for (const wrist of [16, 15]) {
    if (!seen(wrist)) continue;
    const [x, y] = at(wrist);
    const reach = (HALF + 0.5) * step;
    ctx.clearRect(0, 0, PATCH, PATCH);
    ctx.drawImage(source, x - reach, y - reach, 2 * reach, 2 * reach, 0, 0, PATCH, PATCH);
    const head = seen(0) ? [(at(0)[0] - x) / step + HALF, (at(0)[1] - y) / step + HALF] : null;
    const found = ballInPatch(ctx.getImageData(0, 0, PATCH, PATCH).data, head);
    if (found) return { x: (x + (found[0] - HALF) * step) / width, y: (y + (found[1] - HALF) * step) / height };
  }
  return null;
}
