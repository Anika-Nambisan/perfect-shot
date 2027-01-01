// Loads MediaPipe's pose landmarker and object detector in the browser, with the same models the server uses.
import { BALL_SCORE, PERSON_SCORE } from "./detect.mjs";

const VISION = "/vendor/tasks-vision";

export async function createDetector() {
  const vision = await import(`${VISION}/vision_bundle.mjs`);
  const files = await vision.FilesetResolver.forVisionTasks(`${VISION}/wasm`);
  const finder = (delegate) => vision.ObjectDetector.createFromOptions(files, {
    baseOptions: { modelAssetPath: "/models/detector.tflite", delegate }, runningMode: "IMAGE",
    scoreThreshold: Math.min(PERSON_SCORE, BALL_SCORE), maxResults: 100, // no allowlist: see app/detect.py
  });
  try { return await finder("GPU"); }
  catch { return finder("CPU"); }
}

export async function createLandmarkers() {
  const vision = await import(`${VISION}/vision_bundle.mjs`);
  const files = await vision.FilesetResolver.forVisionTasks(`${VISION}/wasm`);
  const create = async (numPoses) => {
    const options = (delegate) => ({
      baseOptions: { modelAssetPath: "/models/pose.task", delegate }, runningMode: "VIDEO", numPoses,
    });
    try { return await vision.PoseLandmarker.createFromOptions(files, options("GPU")); }
    catch { return vision.PoseLandmarker.createFromOptions(files, options("CPU")); }
  };
  const detector = await createDetector();
  return { solo: await create(1), crowd: await create(3), detector };
}
