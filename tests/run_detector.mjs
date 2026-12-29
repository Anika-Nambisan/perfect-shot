// Feeds frames from stdin to the live detector one at a time and prints its events.
import { readFileSync } from "node:fs";
import { RepDetector } from "../static/live/detector.mjs";

const { hand, frames } = JSON.parse(readFileSync(0, "utf8"));
const detector = new RepDetector(hand);
const events = [];
for (const frame of frames) {
  const event = detector.push(frame);
  if (event) events.push({ ...event, frames: event.frames?.length, delay: frame.t - event.tRelease });
}
console.log(JSON.stringify(events));
