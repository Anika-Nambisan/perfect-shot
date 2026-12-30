// Loads MediaPipe's pose landmarker in the browser, with the same model the server uses.
const VISION = "/vendor/tasks-vision";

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
  return { solo: await create(1), crowd: await create(3) };
}
