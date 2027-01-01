// "Tap your shooter": numbered boxes over everyone the detector finds on the paused preview frame.
import { createDetector } from "./live/pose.mjs";
import { toDetections } from "./live/detect.mjs";
import { pictureRect } from "./tap.mjs";

const LOOK_EVERY_S = 0.5, LOOK_UP_TO_S = 6; // where to look for the first clear frame
const MIN_HEIGHT = 0.07;                    // smaller people are too far off to track

let detector = null; // a promise, loaded with the first preview

export function createPicker({ video, layer, onPick, onPeople }) {
  const canvas = document.createElement("canvas");
  let people = [], searching = false;

  function paint() {
    const size = [video.clientWidth, video.clientHeight, video.videoWidth, video.videoHeight];
    const rect = pictureRect(...size);
    layer.replaceChildren(...(rect ? people : []).map((box, k) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "person-box";
      button.setAttribute("aria-label", `Lock onto player ${k + 1}`);
      Object.assign(button.style, {
        left: `${rect.left + box[0] * rect.width}px`, top: `${rect.top + box[1] * rect.height}px`,
        width: `${(box[2] - box[0]) * rect.width}px`, height: `${(box[3] - box[1]) * rect.height}px`,
      });
      const number = document.createElement("span");
      number.textContent = k + 1;
      button.append(number);
      button.addEventListener("click", () => onPick({
        x: (box[0] + box[2]) / 2, y: (box[1] + box[3]) / 2, t: video.currentTime, box,
      }));
      return button;
    }));
  }

  async function detect() {
    const source = video.currentSrc;
    if (!video.videoWidth || video.readyState < 2) return;
    detector ??= createDetector().catch((error) => { detector = null; throw error; });
    const found = await detector;
    if (video.currentSrc !== source) return;
    const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    // numbered left to right, and biggest boxes underneath so that a small one on top can still be tapped
    people = toDetections(found.detect(canvas), canvas.width, canvas.height).people
      .map((p) => p.box).filter((b) => b[3] - b[1] >= MIN_HEIGHT).sort((a, b) => a[0] - b[0]);
    paint();
    onPeople(people.length);
  }

  const seek = (t) => new Promise((resolve) => {
    video.addEventListener("seeked", resolve, { once: true });
    setTimeout(resolve, 3000);
    video.currentTime = t;
  });

  // Move to the first moment that shows someone.
  async function firstClearFrame(slider) {
    const source = video.currentSrc;
    searching = true;
    try {
      for (let t = 0.001; t < Math.min(video.duration || 0, LOOK_UP_TO_S) && searching; t += LOOK_EVERY_S) {
        await seek(t);
        if (video.currentSrc !== source) return;
        slider.value = t;
        await detect();
        if (people.length) return;
      }
    } finally {
      searching = false;
    }
  }

  function clear() {
    searching = false;
    people = [];
    layer.replaceChildren();
  }

  const report = (work) => work.catch(() => onPeople(null)); // no detector here: a plain tap still works

  video.addEventListener("seeked", () => { if (!searching) report(detect()); });
  video.addEventListener("seeking", () => { layer.replaceChildren(); });
  new ResizeObserver(paint).observe(video);

  return {
    clear,
    stopSearching: () => { searching = false; },
    start: (slider) => report(firstClearFrame(slider)),
  };
}
