// Make/miss detection from a side view: watch for an orange, moving ball passing down through the rim.
// It answers "unknown" whenever it did not clearly see the ball cross rim height.
export const WINDOW_S = 3.5;   // after release
const START_S = 0.25, CROSS_S = 0.6;

function isOrange(r, g, b) {
  const max = Math.max(r, g, b), min = Math.min(r, g, b);
  if (max < 64 || max !== r || max - min < 0.45 * max) return false;
  const hue = 60 * (g - b) / (max - min);
  return hue >= 8 && hue <= 38;
}

// Centre of the orange pixels that changed since the previous picture (the static rim cancels out).
export function findBall(now, before, width, minPixels) {
  let count = 0, x = 0, y = 0;
  for (let p = 0; p < now.length; p += 4) {
    if (!isOrange(now[p], now[p + 1], now[p + 2])) continue;
    const change = Math.abs(now[p] - before[p]) + Math.abs(now[p + 1] - before[p + 1]) + Math.abs(now[p + 2] - before[p + 2]);
    if (change < 45) continue;
    count++;
    x += (p / 4) % width;
    y += Math.floor(p / 4 / width);
  }
  return count >= minPixels ? { x: x / count, y: y / count } : null;
}

export class MakeJudge {
  // rim: {x, y, width} in the same pixels as the ball positions.
  constructor(rim, tRelease) {
    this.rim = rim;
    this.tRelease = tRelease;
    this.above = null;
    this.outcome = null;
  }

  // Returns null while undecided, then "make", "miss" or "unknown".
  sample(t, ball) {
    if (this.outcome) return this.outcome;
    const { x, y, width } = this.rim;
    const since = t - this.tRelease;
    if (ball && since >= START_S) {
      if (ball.y < y - 0.3 * width) {
        if (Math.abs(ball.x - x) < 2 * width) this.above = { ...ball, t };
      } else if (ball.y > y + 0.3 * width && this.above && t - this.above.t <= CROSS_S) {
        const share = (y - this.above.y) / (ball.y - this.above.y);
        const crossing = this.above.x + (ball.x - this.above.x) * share;
        const off = Math.abs(crossing - x);
        if (off <= 0.45 * width && Math.abs(ball.x - x) <= 0.75 * width) this.outcome = "make";
        else if (off < 2 * width) this.outcome = "miss";
      }
    }
    if (!this.outcome && since > WINDOW_S) this.outcome = "unknown";
    return this.outcome;
  }
}
