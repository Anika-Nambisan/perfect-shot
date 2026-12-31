// Which camera view the frames were filmed from. The same rules as app/angle.py.
const FRONT_BELOW = 30, SIDE_FROM = 50, MIN_VISIBILITY = 0.5, MIN_FRAMES = 3, DEFAULT = "45";
const LINES = [[11, 12], [23, 24]]; // shoulders, hips

function handRaised(w) {
  const up = [0, 1, 2].map((k) => w[11][k] + w[12][k] - w[23][k] - w[24][k]);
  return [[15, 11], [16, 12]].some(([wrist, shoulder]) =>
    up.reduce((sum, u, k) => sum + (w[wrist][k] - w[shoulder][k]) * u, 0) > 0);
}

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b), at = (sorted.length - 1) / 2;
  return (sorted[Math.floor(at)] + sorted[Math.ceil(at)]) / 2;
};

// frames: RepDetector frames {world, vis, valid}. Returns "90", "45" or "front".
export function detectAngle(frames) {
  const valid = frames.filter((f) => f.valid);
  let seen = valid.filter((f) => LINES.every((line) => line.every((j) => f.vis[j] >= MIN_VISIBILITY)));
  if (!seen.length) seen = valid;
  if (!seen.length) return DEFAULT;
  const raised = seen.filter((f) => handRaised(f.world));
  const turns = (raised.length >= MIN_FRAMES ? raised : seen).map(({ world: w }) => {
    const [across, depth] = [0, 2].map((k) => LINES.reduce((sum, [a, b]) => sum + Math.abs(w[a][k] - w[b][k]), 0));
    return Math.atan2(depth, across) * 180 / Math.PI;
  });
  const turn = median(turns);
  return turn < FRONT_BELOW ? "front" : turn >= SIDE_FROM ? "90" : "45";
}
