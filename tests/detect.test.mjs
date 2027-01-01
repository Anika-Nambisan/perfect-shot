// Detections, which boxes are posed, and who has the ball (static/live/detect.mjs and tracker.mjs).
import assert from "node:assert/strict";
import test from "node:test";
import { Boxes, fromBounds, giveBalls, grow, toDetections } from "../static/live/detect.mjs";
import { ShooterLock } from "../static/live/tracker.mjs";

const ASPECT = 16 / 9;
const person = (x, score = 0.8, w = 0.1, h = 0.5) => ({ box: [x - w / 2, 0.6 - h / 2, x + w / 2, 0.6 + h / 2], score });
const middle = (box) => (box[0] + box[2]) / 2;

test("detector output is filtered by class and score", () => {
  const found = (categoryName, score, originX, originY, width, height) => (
    { categories: [{ categoryName, score }], boundingBox: { originX, originY, width, height } });
  const { people, balls } = toDetections({ detections: [found("person", 0.9, -5, 10, 55, 80), found("person", 0.1, 0, 0, 9, 9),
    found("sports ball", 0.5, 90, 40, 20, 20), found("chair", 0.9, 0, 0, 9, 9)] }, 200, 100);
  assert.deepEqual(people, [{ box: [0, 0.1, 0.25, 0.9], score: 0.9 }]);
  assert.deepEqual(balls, [[0.5, 0.5]]);
});

test("a locked shooter is the only box shown, coasts over a miss, and an empty court is not posed", () => {
  const boxes = new Boxes();
  assert.deepEqual(boxes.choose(0, ASPECT), []);
  boxes.see({ people: [person(0.75, 0.9, 0.14, 0.7), person(0.25)], balls: [] });
  assert.equal(boxes.choose(0.1, ASPECT).length, 2);
  const target = person(0.25).box;
  assert.deepEqual(boxes.choose(0.2, ASPECT, { target }), [grow(target)]);
  boxes.see({ people: [person(0.75)], balls: [] }); // the shooter is missed, the bystander is not
  assert.deepEqual(boxes.choose(0.5, ASPECT, { target }), [grow(target)]);
  assert.deepEqual(boxes.choose(3, ASPECT, { target }), []); // gone too long: nothing, never the bystander
  boxes.see({ people: [], balls: [] });
  boxes.reset();
  assert.deepEqual(boxes.choose(5, ASPECT, { target }), []);
});

test("the ball holder and a tapped person are among the three posed", () => {
  const boxes = new Boxes();
  boxes.see({ people: [0.1, 0.3, 0.5, 0.7].map((x) => person(x, 0.9, 0.12, 0.6)).concat(person(0.9, 0.3, 0.05, 0.2)),
    balls: [[0.9, 0.52]] });
  const chosen = boxes.choose(0, ASPECT);
  assert.equal(chosen.length, 3);
  assert.ok(chosen.some((box) => Math.abs(middle(box) - 0.9) < 1e-6));
  assert.ok(boxes.choose(0.1, ASPECT, { tap: { x: 0.7, y: 0.6 } }).some((box) => Math.abs(middle(box) - 0.7) < 1e-6));
});

test("poses are mapped out of the cut, and bodies outside every box are dropped", () => {
  const points = (x) => Array.from({ length: 33 }, () => ({ x, y: 0.5, visibility: 1 }));
  const result = { landmarks: [points(0.5), points(0.99)], worldLandmarks: ["a", "b"] };
  const poses = fromBounds(result, [0.2, 0, 0.6, 1], [[0.2, 0, 0.5, 1]]);
  assert.equal(poses.length, 1);
  assert.ok(Math.abs(poses[0].landmarks[23].x - 0.4) < 1e-9);
  assert.equal(poses[0].worldLandmarks, "a");
});

test("a ball goes to whoever has it at their wrists or chest", () => {
  const at = (x) => {
    const landmarks = Array.from({ length: 33 }, () => ({ x, y: 0.65, visibility: 1 }));
    for (const j of [11, 12]) landmarks[j] = { x, y: 0.35, visibility: 1 };
    for (const j of [23, 24]) landmarks[j] = { x, y: 0.57, visibility: 1 };
    for (const j of [15, 16]) landmarks[j] = { x: x + 0.03, y: 0.45, visibility: 1 };
    return { landmarks };
  };
  const poses = [at(0.3), at(0.34)];
  giveBalls(poses, [[0.375, 0.45]], ASPECT);
  assert.deepEqual(poses.map((p) => Boolean(p.ball)), [false, true]);
  giveBalls(poses, [[0.3, 0.9]], ASPECT);
  assert.deepEqual(poses.map((p) => p.ball), [null, null]);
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
