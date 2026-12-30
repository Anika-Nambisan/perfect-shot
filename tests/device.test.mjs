// The pure parts of analysing a video on the device (static/device.mjs).
import { readFileSync } from "node:fs";
import test from "node:test";
import assert from "node:assert/strict";
import { buildResult, findShots, parseTime, poseAt, sampleAt, sampleTimes, shotPayload } from "../static/device.mjs";

// A shot sequence from tests/synth.py on stdin, as the browser's landmarker would report it.
const { frames } = JSON.parse(readFileSync(process.env.SHOTS, "utf8"));
const body = (frame, dx = 0, scale = 1) => ({
  landmarks: frame.image.map(([x, y], j) => ({ x: x * scale + dx, y, visibility: frame.vis[j] })),
  worldLandmarks: frame.world.map(([x, y, z], j) => ({ x, y, z, visibility: frame.vis[j] })),
});
const samples = (offset = 0, others = () => []) => frames.map((f) => ({ t: f.t + offset, poses: [...others(f), body(f)] }));
const options = { hand: "right", aspect: 0.5625 };

test("times are read as the server reads them", () => {
  assert.equal(parseTime(""), null);
  assert.equal(parseTime(" 1:02.5 "), 62.5);
  assert.equal(parseTime("1:00:01"), 3601);
  assert.throws(() => parseTime("1:2:3:4"), /Bad timestamp/);
  assert.throws(() => parseTime("-3"), /Bad timestamp/);
});

test("the chosen range is sampled at 15 frames a second", () => {
  assert.equal(sampleTimes(2, null, null).length, 30);
  const times = sampleTimes(10, 1, 2);
  assert.equal(times.length, 15);
  assert.equal(times[0], 1);
  assert.ok(times.at(-1) < 2);
  assert.equal(sampleTimes(1.5, 1, 99).length, 8); // an end past the video stops at its end
  assert.throws(() => sampleTimes(10, 3, 3), /after start/);
  assert.throws(() => sampleTimes(700, null, null), /longer than 10 minutes/);
  assert.throws(() => sampleTimes(5, 6, null), /No frames/);
});

test("finds the shots, with times in real seconds from the start of the range", () => {
  const plain = findShots(samples(), options);
  assert.deepEqual(plain.events.map((e) => e.status), ["rep", "rep"]);
  assert.equal(plain.path.length, frames.length);
  assert.ok(plain.found);
  // The same motion in a 2x slow-motion file that is analysed from 10 s on.
  const slow = frames.map((f) => ({ t: 10 + 2 * f.t, poses: [body(f)] }));
  const shifted = findShots(slow, { ...options, start: 10, slowmo: 2 });
  shifted.events.forEach((e, i) => assert.ok(Math.abs(e.tRelease - plain.events[i].tRelease) < 1e-6));
});

test("a shot just before the video ends is not lost", () => {
  const release = findShots(samples(), options).events[0].tRelease;
  const cut = samples().filter((s) => s.t <= release + 0.2);
  assert.equal(findShots(cut, options).events.length, 1);
  assert.equal(findShots(cut, { ...options, lock: { x: 0.5, y: 0.5, t: 0 } }).events.length, 1);
});

test("a tap follows that player, forwards and backwards", () => {
  const bystander = () => [body(frames[0], 0.6, 0.6)];
  const all = samples(0, bystander);
  const me = all[0].poses[1].landmarks, hip = me[24];
  const followed = findShots(all, { ...options, lock: { x: hip.x, y: hip.y, t: frames.at(-1).t - 0.5 } });
  assert.equal(followed.events.length, 2);
  assert.ok(followed.path.every((p, i) => p.points === all[i].poses[1].landmarks));
  assert.throws(() => findShots(all, { ...options, lock: { x: 0.99, y: 0.01, t: 0 } }), /where you tapped/);
});

test("an empty video has no shots and no person", () => {
  const nobody = findShots([{ t: 0, poses: [] }, { t: 0.07, poses: [] }], options);
  assert.deepEqual([nobody.events, nobody.found], [[], false]);
  const result = buildResult([], [], { angle: "45", model: {}, found: false });
  assert.match(result.message, /No person/);
  assert.equal(result.summary.make_probability, null);
  assert.match(buildResult([], [], { angle: "45", model: {} }).message, /No shot detected/);
});

test("the result has the server's shape, in video time", () => {
  const events = [{ status: "rejected", reason: "Keep your feet in the frame", tRelease: 1.234 },
    { status: "rep", tDip: 2, tRelease: 2.5 }, { status: "rep", tDip: 6, tRelease: 6.5 }];
  const scored = (make, recurring) => ({ rep_id: 0, recurring, make_probability: make, similarity: 80, joints: {}, fix: {} });
  const result = buildResult([{ event: events[1], scored: scored(40, null) },
    { event: events[2], scored: scored(61, { text: "Legs first" }) }], events,
  { angle: "90", model: { synthetic_reps: 1 }, start: 3, slowmo: 2 });
  assert.deepEqual(result.reps.map((r) => [r.number, r.dip_time, r.video_time]), [[1, 7, 8], [2, 15, 16]]);
  assert.deepEqual(result.rejected, [{ time: 1.23, reason: "Keep your feet in the frame" }]);
  assert.deepEqual(result.summary, { count: 2, make_probability: 51, similarity: 80, recurring: { text: "Legs first" } });
  assert.equal(result.message, null);
  assert.ok(!("recurring" in result.reps[0]));
});

test("a long slow-motion shot is thinned to what the server accepts", () => {
  const event = { frames: Array.from({ length: 700 }, (_, i) => i), dip: 101, set_point: 202, release: 503 };
  const sent = shotPayload(event);
  assert.ok(sent.frames.length <= 300);
  assert.deepEqual([sent.frames[sent.dip], sent.frames[sent.set_point], sent.frames[sent.release]], [101, 202, 503]);
  assert.equal(shotPayload({ ...event, frames: [1, 2, 3] }).frames.length, 3);
});

test("the skeleton is interpolated between samples and hidden across gaps", () => {
  const point = (x) => [{ x, y: 0, visibility: 1 }];
  const path = [{ t: 0, points: point(0) }, { t: 0.1, points: point(1) }, { t: 0.2, points: null }, { t: 1, points: point(5) }];
  assert.ok(Math.abs(poseAt(path, 0.05)[0].x - 0.5) < 1e-9);
  assert.equal(poseAt(path, 0.12)[0].x, 1);
  assert.equal(poseAt(path, 0.5), null);
  assert.equal(poseAt(path, 1.0)[0].x, 5);
  assert.equal(poseAt(path, 3), null);
});

test("every sample carries the angles, phase and shot count the replay shows", () => {
  const { path, events } = findShots(samples(), options);
  const at = (t) => sampleAt(path, t);
  events.forEach((e, k) => {
    assert.equal(at(e.tDip).phase, "DIP");
    assert.equal(at(e.tSet + 0.02).rep, k);
    assert.equal(at(e.tRelease).phase, "RELEASE");
    assert.equal(at(e.tRelease).count, k + 1);
  });
  assert.deepEqual([at(0).phase, at(0).count, at(0).rep], ["", 0, null]);
  assert.ok(at(events[0].tDip).knee < 130 && at(events[0].tRelease).elbow > 150);
  assert.ok(path.some((s) => s.phase === "SET") && path.some((s) => s.phase === "FOLLOW-THROUGH"));
  assert.equal(at(-1), path[0]);
});
