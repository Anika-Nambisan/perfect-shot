// Who has the ball, in the browser (static/live/ball.mjs and tracker.mjs), on drawn frames.
import assert from "node:assert/strict";
import test from "node:test";
import { ballInPatch, HALF, heldBall, PATCH } from "../static/live/ball.mjs";
import { ShooterLock } from "../static/live/tracker.mjs";

const ORANGE = [220, 110, 30], SKIN = [224, 172, 125], GREY = [90, 90, 90];
const disc = (cx, cy, r) => (x, y) => Math.hypot(x - cx, y - cy) <= r;
const box = (x0, y0, x1, y1) => (x, y) => x >= x0 && x <= x1 && y >= y0 && y <= y1;

function paint(width, height, colourAt) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) data.set([...colourAt(x, y), 255], (y * width + x) * 4);
  }
  return data;
}
const patch = (shape, colour = ORANGE) => paint(PATCH, PATCH, (x, y) => (shape?.(x, y) ? colour : GREY));

test("only a ball-sized round orange blob by the wrist counts", () => {
  const found = ballInPatch(patch(disc(HALF + 6, HALF - 3, 6)));
  assert.ok(Math.hypot(found[0] - HALF - 6, found[1] - HALF + 3) < 1);
  assert.equal(ballInPatch(patch(null)), null);
  assert.equal(ballInPatch(patch(box(0, 10, PATCH, 40))), null); // a jersey, seats or floor
  assert.equal(ballInPatch(patch(box(5, HALF - 2, PATCH - 6, HALF + 2))), null); // a rim
  assert.equal(ballInPatch(patch(disc(HALF, HALF, 3))), null); // a hand
  assert.equal(ballInPatch(patch(disc(HALF, HALF, 7), SKIN)), null);
  assert.equal(ballInPatch(patch(disc(8, 8, 6))), null); // too far from the wrist
  assert.equal(ballInPatch(patch(disc(HALF, HALF, 7)), [HALF, HALF]), null); // the head is left out
});

test("heldBall maps the patch back onto the picture", () => {
  const ball = disc(348, 172, 19);
  let region;
  const ctx = { // nearest-pixel drawImage of a synthetic 640 x 360 picture
    clearRect() {},
    drawImage(_, sx, sy, sw) { region = [sx, sy, sw / PATCH]; },
    getImageData: () => ({
      data: paint(PATCH, PATCH, (x, y) => (ball(region[0] + (x + 0.5) * region[2], region[1] + (y + 0.5) * region[2]) ? ORANGE : GREY)),
    }),
  };
  const landmarks = Array.from({ length: 33 }, () => ({ x: 300 / 640, y: 250 / 360, visibility: 1 }));
  const put = (j, x, y) => { landmarks[j] = { x: x / 640, y: y / 360, visibility: 1 }; };
  put(0, 300, 90); put(11, 290, 130); put(12, 310, 130); put(23, 290, 210); put(24, 310, 210);
  put(15, 330, 180); put(16, 330, 180);
  const found = heldBall(null, landmarks, 640, 360, ctx);
  assert.ok(Math.abs(found.x * 640 - 348) < 3 && Math.abs(found.y * 360 - 172) < 3);
});

// As tests/tracker.test.mjs: hips at (x, 0.6), the right wrist `lift` torso lengths above the nose.
function pose(x, lift, ball = false) {
  const torso = 0.1, y = 0.6, wrist = y - 1.5 * torso - lift * torso;
  const landmarks = Array.from({ length: 33 }, () => ({ x, y, visibility: 1 }));
  const put = (j, px, py) => { landmarks[j] = { x: px, y: py, visibility: 1 }; };
  put(0, x, y - 1.5 * torso);
  put(11, x - 0.02, y - torso);
  put(12, x + 0.02, y - torso);
  put(16, x, wrist);
  return { landmarks, ball: ball ? { x: x + 0.02, y: ball === "still" ? 0.45 : wrist } : null };
}

// Feeds lifts for a shooter at x=0.3 and a rebounder at x=0.8; returns which was chosen last.
function play(lock, shooter, rebounder, from = 0) {
  let chosen;
  shooter.forEach(([lift, ball], i) => {
    const poses = [pose(0.3, lift, ball), pose(0.8, ...rebounder[i])];
    chosen = lock.select(poses, from + i / 10);
  });
  return chosen;
}
const shot = (ball) => [[-1, ball], [-0.5, ball], [0.4, ball], [0.8, false]];
const reach = (ball = false) => [[-1, false], [-0.2, false], [0.9, ball], [1.6, ball]];
const idle = [[-1, false], [-1, false], [-1, false], [-1, false]];

test("locks on to whoever takes the ball up, not a rebounder reaching higher", () => {
  assert.equal(play(new ShooterLock("right"), shot(true), reach(true)), 0);
  assert.equal(play(new ShooterLock("right"), shot(false), reach()), 1); // no ball: the higher arm, as before
  assert.equal(play(new ShooterLock("right"), shot("still"), reach()), 1); // an orange sign that stays put
});

test("takes over from a rebounder who was locked first, without waiting", () => {
  const lock = new ShooterLock("right");
  assert.equal(play(lock, idle, reach()), 1);
  assert.equal(play(lock, shot(true), idle, 1), 0);
});

test("keeps a ball holder when another appears soon after, and a tap always wins", () => {
  const lock = new ShooterLock("right");
  assert.equal(play(lock, shot(true), idle), 0);
  assert.equal(play(lock, idle, shot(true), 1), 0);
  const tapped = new ShooterLock("right");
  tapped.tap(0.8, 0.55);
  assert.equal(play(tapped, shot(true), reach()), 1);
});
