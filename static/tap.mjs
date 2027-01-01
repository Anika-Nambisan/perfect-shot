// Turn a tap on a video or canvas into picture coordinates, allowing for letterboxing. Pure functions.

// Where the picture sits inside its element. fit: the element's CSS object-fit, "contain" or "cover".
export function pictureRect(boxWidth, boxHeight, pictureWidth, pictureHeight, fit = "contain") {
  if (!(boxWidth > 0 && boxHeight > 0 && pictureWidth > 0 && pictureHeight > 0)) return null;
  const scale = (fit === "cover" ? Math.max : Math.min)(boxWidth / pictureWidth, boxHeight / pictureHeight);
  const width = pictureWidth * scale, height = pictureHeight * scale;
  return { left: (boxWidth - width) / 2, top: (boxHeight - height) / 2, width, height };
}

// px, py: relative to the element's top-left. Returns {x, y} in 0..1 of the real picture, or null when the
// tap is on a letterbox bar. mirrored: the picture is drawn flipped left to right (selfie view).
export function toNormalised(px, py, boxWidth, boxHeight, pictureWidth, pictureHeight, { fit, mirrored } = {}) {
  const rect = pictureRect(boxWidth, boxHeight, pictureWidth, pictureHeight, fit);
  if (!rect) return null;
  const x = (px - rect.left) / rect.width, y = (py - rect.top) / rect.height;
  if (x < 0 || x > 1 || y < 0 || y > 1) return null;
  return { x: mirrored ? 1 - x : x, y };
}

// The reverse: where to put a marker (element pixels) for a picture point.
export function toBox(x, y, boxWidth, boxHeight, pictureWidth, pictureHeight, { fit, mirrored } = {}) {
  const rect = pictureRect(boxWidth, boxHeight, pictureWidth, pictureHeight, fit);
  if (!rect) return null;
  return { left: rect.left + (mirrored ? 1 - x : x) * rect.width, top: rect.top + y * rect.height };
}

// The "lock" form field sent to /api/analyze.
export const lockValue = ({ x, y, t, box = [] }) => [x, y, t, ...box].map((v) => Number(v.toFixed(4))).join(",");
