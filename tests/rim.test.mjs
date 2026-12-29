import assert from "node:assert/strict";
import test from "node:test";
import { findBall, MakeJudge, WINDOW_S } from "../static/live/rim.mjs";

const rim = { x: 100, y: 100, width: 40 };
function judge(path) {
  const make = new MakeJudge(rim, 0);
  let outcome = null;
  for (const [t, x, y] of path) outcome = make.sample(t, x === null ? null : { x, y });
  return outcome ?? make.sample(WINDOW_S + 0.1, null);
}

test("straight through is a make", () => assert.equal(judge([[0.8, 90, 60], [0.9, 98, 85], [1.0, 102, 120]]), "make"));
test("passing beside the rim is a miss", () => assert.equal(judge([[0.8, 130, 60], [0.9, 145, 120]]), "miss"));
test("never seen is unknown", () => assert.equal(judge([[1.0, null, null]]), "unknown"));
test("far short of the rim is unknown", () => assert.equal(judge([[0.8, 300, 60], [0.9, 310, 130]]), "unknown"));
test("the ball leaving the hand is ignored", () => assert.equal(judge([[0.05, 100, 60], [0.1, 100, 130]]), "unknown"));
test("rim bounce that drops outside is a miss", () =>
  assert.equal(judge([[0.8, 110, 75], [0.9, 120, 95], [1.0, 140, 60], [1.2, 160, 130]]), "miss"));

test("only moving orange pixels count as the ball", () => {
  const picture = (ballAt) => {
    const data = new Uint8ClampedArray(20 * 20 * 4);
    const paint = (x, y) => data.set([220, 110, 30, 255], (y * 20 + x) * 4);
    for (let x = 2; x < 18; x++) paint(x, 15); // the rim, which never moves
    if (ballAt) for (let dx = 0; dx < 3; dx++) for (let dy = 0; dy < 3; dy++) paint(ballAt + dx, 5 + dy);
    return data;
  };
  assert.deepEqual(findBall(picture(8), picture(null), 20, 4), { x: 9, y: 6 });
  assert.equal(findBall(picture(null), picture(null), 20, 4), null);
});
