// The skeleton's bones and colours, shared by the live screen and the on-device replay.
export const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28]];
export const COLOURS = { good: "#30D158", drift: "#FFD60A", miss: "#FF453A" };
const ARM = { right: [[12, 14], [14, 16]], left: [[11, 13], [13, 15]] };

// Infrared-orange shooting arm, neutral elsewhere; with `joints` (from a scored shot), coloured by how each part did.
export function boneColour(a, b, hand, joints = null) {
  const shooting = ARM[hand].some(([x, y]) => x === a && y === b);
  if (joints) {
    if (shooting) return COLOURS[joints.elbow === "good" ? joints.arm : joints.elbow];
    if (a >= 23) return COLOURS[joints.knee];
    if ((a === 11 && (b === 12 || b === 23)) || (a === 12 && b === 24)) return COLOURS[joints.trunk];
  }
  return shooting ? "#FF4D00" : "#FFFFFF";
}

// points: 33 landmarks in 0..1 of the picture, which covers `rect` on the canvas.
export function drawBones(ctx, points, rect, lineWidth, hand, joints) {
  ctx.lineCap = "round";
  ctx.lineWidth = lineWidth;
  for (const [a, b] of BONES) {
    if (Math.min(points[a].visibility ?? 1, points[b].visibility ?? 1) < 0.5) continue;
    ctx.strokeStyle = boneColour(a, b, hand, joints);
    ctx.beginPath();
    ctx.moveTo(rect.left + points[a].x * rect.width, rect.top + points[a].y * rect.height);
    ctx.lineTo(rect.left + points[b].x * rect.width, rect.top + points[b].y * rect.height);
    ctx.stroke();
  }
}
