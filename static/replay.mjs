// The skeleton drawn over the local video, on a canvas laid exactly on top of it.
import { poseAt, repAt } from "./device.mjs";
import { drawBones } from "./live/skeleton.mjs";
import { pictureRect } from "./tap.mjs";

export function createReplay(video, canvas) {
  let clip = null; // {path, reps, hand, slowmo, end}
  let frame = null;

  function paint(t = video.currentTime) {
    if (!clip) return;
    const width = video.clientWidth, height = video.clientHeight, scale = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
      [canvas.width, canvas.height] = [Math.round(width * scale), Math.round(height * scale)];
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const rect = pictureRect(width, height, video.videoWidth, video.videoHeight);
    const points = rect && poseAt(clip.path, t);
    if (points) drawBones(ctx, points, rect, Math.max(rect.width / 130, 3), clip.hand, repAt(clip.reps, t, clip.slowmo)?.joints);
  }

  // While playing, follow the frames actually on screen.
  function follow() {
    cancel();
    if (!clip || video.paused) return;
    const step = (_, metadata) => {
      paint(metadata?.mediaTime);
      if (video.currentTime >= clip.end) video.pause(); // the chosen range ends here
      else follow();
    };
    frame = video.requestVideoFrameCallback ? video.requestVideoFrameCallback(step) : requestAnimationFrame(() => step());
  }
  function cancel() {
    if (frame === null) return;
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frame);
    else cancelAnimationFrame(frame);
    frame = null;
  }

  video.addEventListener("play", () => {
    if (clip && video.currentTime >= clip.end) video.currentTime = clip.start;
    follow();
  });
  for (const name of ["pause", "seeking", "seeked", "timeupdate", "loadeddata", "ended"]) {
    video.addEventListener(name, () => paint());
  }
  new ResizeObserver(() => paint()).observe(video);

  let url = null;
  return {
    get clip() { return clip; },
    show(file, next) {
      this.clear();
      clip = next;
      url = URL.createObjectURL(file);
      video.setAttribute("controlslist", "nofullscreen"); // full screen would leave the skeleton behind
      video.src = `${url}#t=${clip.start + 0.001}`;
      canvas.classList.remove("hidden");
      paint();
    },
    clear() {
      cancel();
      clip = null;
      canvas.classList.add("hidden");
      video.removeAttribute("controlslist");
      video.removeAttribute("src");
      video.load();
      if (url) URL.revokeObjectURL(url);
      url = null;
    },
  };
}
