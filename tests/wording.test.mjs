import assert from "node:assert/strict";
import test from "node:test";
import { missNote, modelLine, trainedOn } from "../static/wording.mjs";

test("miss tendency is hidden unless the model gives one", () => {
  for (const rep of [{}, { miss_mode: null, miss_modes: null }, null]) assert.equal(missNote(rep), "");
  assert.equal(missNote({}, [{}, {}]), "");
  const note = missNote({ miss_mode: "off_line", miss_modes: { short: 0.2, flat: 0.2, off_line: 0.6 } });
  assert.match(note, /likely tendency: Off-line .*Off-line 60%.*not a measured result/);
  assert.match(missNote({}, [{ miss_mode: "short" }, { miss_mode: "Short" }, { miss_mode: "flat" }]), /Short \(2 of 3/);
});

test("no real shots are claimed when there are none", () => {
  const none = trainedOn({ synthetic_reps: 11200, real_makes: 0, real_misses: 0 });
  assert.match(none, /No real makes or misses learned yet/);
  assert.doesNotMatch(none, /learned from/);
  assert.match(trainedOn({ real_makes: 26, real_misses: 0 }), /learned from 26 real shots/);
  assert.equal(modelLine({ real_shots: 0 }), "Model: no real makes or misses learned yet");
  assert.match(modelLine({ real_shots: 3, training_samples: 12000 }), /12,000 training shots · 3 real shots learned/);
});
