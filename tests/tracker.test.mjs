import test from "node:test";
import assert from "node:assert/strict";
import { feedReps, ShooterLock } from "../static/live/tracker.mjs";

// A stick person with hips at (x, y); lift: right wrist above the nose, in torso lengths.
function pose(x, { y = 0.6, torso = 0.1, lift = -1, visibility = 1 } = {}) {
  const landmarks = Array.from({ length: 33 }, () => ({ x, y, visibility }));
  const put = (j, px, py) => { landmarks[j] = { x: px, y: py, visibility }; };
  put(0, x, y - 1.5 * torso);
  put(11, x - 0.02, y - torso);
  put(12, x + 0.02, y - torso);
  put(16, x, y - 1.5 * torso - lift * torso);
  put(27, x, y + 1.6 * torso);
  return { landmarks, worldLandmarks: landmarks };
}

const seated = () => pose(0.8, { y: 0.85, torso: 0.15 });
const shooter = (lift) => pose(0.3, { lift });

test("locks on to whoever raises the ball, not the biggest bystander", () => {
  const lock = new ShooterLock("right");
  assert.equal(lock.select([seated(), shooter(-1)], 0), 0); // nobody has shot yet: the biggest
  assert.equal(lock.locked, false);
  const before = lock.trackId;
  lock.select([seated(), shooter(-0.2)], 0.1);
  assert.equal(lock.select([seated(), shooter(0.6)], 0.2), 1);
  assert.equal(lock.locked, true);
  assert.notEqual(lock.trackId, before);
  assert.equal(lock.select([shooter(-1), seated()], 0.3), 0); // follows them when the order changes
});

test("an arm that is only held up does not count", () => {
  const lock = new ShooterLock("right");
  for (let t = 0; t < 1; t += 0.1) lock.select([pose(0.8, { lift: 1.5 }), shooter(-1)], t);
  assert.equal(lock.locked, false);
});

test("tap overrides, and survives someone else shooting", () => {
  const lock = new ShooterLock("right");
  lock.tap(0.8, 0.8);
  assert.equal(lock.select([shooter(-1), seated()], 0), 1);
  assert.equal(lock.locked, true);
  for (let t = 0.1; t < 12; t += 0.1) {
    assert.equal(lock.select([shooter(t > 10 ? t - 10 : -1), seated()], t), 1);
  }
});

test("hidden shooter gives -1, is forgotten after a while, and reset clears", () => {
  const lock = new ShooterLock("right");
  lock.select([shooter(-0.2)], 0);
  lock.select([shooter(0.6)], 0.1);
  assert.equal(lock.select([seated()], 0.5), -1);
  assert.equal(lock.select([seated()], 3), 0);
  assert.equal(lock.locked, false);
  assert.equal(lock.select([], 3.1), -1);
  lock.reset();
  assert.equal(lock.trackId, -1);
});

test("the same body reported twice is one person", () => {
  const lock = new ShooterLock("right");
  lock.select([pose(0.3, { visibility: 0.7 }), pose(0.301)], 0);
  assert.equal(lock.tracks.length, 1);
});

test("each person gets their own rep detector, and only the shooter's shot counts", () => {
  const lock = new ShooterLock("right"), detectors = new Map(), made = [];
  const newDetector = () => {
    const detector = { frames: 0, push() { this.frames += 1; return this.frames === 3 ? { from: this } : null; } };
    made.push(detector);
    return detector;
  };
  const shots = [-1, -0.2, 0.6].map((lift, i) => feedReps(detectors, lock, [seated(), shooter(lift)], i / 10, newDetector));
  assert.equal(made.length, 2);
  assert.deepEqual(made.map((d) => d.frames), [3, 3]); // both were followed from the start
  const chosen = lock.found.find(({ track }) => track.id === lock.trackId);
  assert.equal(chosen.index, 1);
  assert.equal(shots[2].from, detectors.get(lock.trackId));
});
