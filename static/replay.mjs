// The skeleton drawn over the local video, on a canvas laid exactly on top of it.
import { poseAt, sampleAt } from "./device.mjs";
import { ARM_JOINTS, COLOURS, drawAngle, drawBones, drawHud, LEG } from "./live/skeleton.mjs";
import { pictureRect } from "./tap.mjs";

// The skeleton, angle arcs and readout pill for video time t, on a picture that covers `rect`.
export function paintFrame(ctx, { path, reps, hand }, t, rect) {
  const sample = sampleAt(path, t);
  if (!sample) return;
  const points = poseAt(path, t);
  const side = sample.hand ?? hand; // the arm of the shot this frame belongs to
  const joints = reps[sample.rep]?.joints; // a scored shot colours its own frames
  const elbowColour = joints ? COLOURS[joints.elbow] : "#FF4D00", kneeColour = joints ? COLOURS[joints.knee] : "#DADEDE";
  let elbow = null, knee = null;
  if (points) {
    drawBones(ctx, points, rect, Math.max(rect.width / 130, 3), side, joints);
    const shown = (ids) => ids.every((j) => (points[j].visibility ?? 1) > 0.5);
    if (shown(ARM_JOINTS[side])) {
      elbow = sample.elbow;
      drawAngle(ctx, points, rect, ARM_JOINTS[side], elbow, elbowColour);
    }
    if (shown(LEG[side])) {
      knee = sample.knee;
      drawAngle(ctx, points, rect, LEG[side], knee, kneeColour);
    }
  }
  drawHud(ctx, rect, { count: sample.count, phase: sample.phase, elbow, knee }, joints ? [elbowColour, kneeColour] : undefined);
}

export function createReplay(video, canvas) {
  let clip = null; // {path, reps, hand, start, end}; path from device.findShots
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
    if (rect) paintFrame(ctx, clip, t, rect);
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
