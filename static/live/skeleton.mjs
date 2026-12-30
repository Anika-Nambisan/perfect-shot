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

// Readouts, as app/overlay.py draws them: an arc at the elbow and knee, and a pill with the shot and its phase.
export const LEG = { right: [24, 26, 28], left: [23, 25, 27] };
export const ARM_JOINTS = { right: [12, 14, 16], left: [11, 13, 15] };
const NEUTRAL = "#DADEDE", MUTED = "#98989F", PILL = "rgba(28, 28, 30, 0.8)";
const FONT = "-apple-system, system-ui, sans-serif";

// Sizes in CSS pixels grow with the picture, but never below what can be read on a phone.
export const unitFor = (rect) => Math.min(Math.max(Math.min(rect.width, rect.height) / 360, 0.7), 1.6);

function pill(ctx, x, y, width, height) {
  const r = height / 2;
  ctx.fillStyle = PILL;
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.fill();
}

// Arc between the two limb segments at a joint, labelled with the measured (3D) angle.
export function drawAngle(ctx, points, rect, joints, degrees, colour) {
  if (joints.some((j) => (points[j].visibility ?? 1) <= 0.5)) return false;
  const [a, b, c] = joints.map((j) => [rect.left + points[j].x * rect.width, rect.top + points[j].y * rect.height]);
  const first = [a[0] - b[0], a[1] - b[1]], second = [c[0] - b[0], c[1] - b[1]];
  const shortest = Math.min(Math.hypot(...first), Math.hypot(...second));
  if (shortest < 8) return false;
  const unit = unitFor(rect), radius = Math.min(Math.max(shortest * 0.45, 8), 34 * unit);
  const start = Math.atan2(first[1], first[0]);
  let sweep = Math.atan2(second[1], second[0]) - start;
  sweep -= 2 * Math.PI * Math.round(sweep / (2 * Math.PI)); // the short way round
  ctx.beginPath();
  ctx.moveTo(...b);
  ctx.arc(b[0], b[1], radius, start, start + sweep, sweep < 0);
  ctx.closePath();
  ctx.fillStyle = colour;
  ctx.globalAlpha = 0.3;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.beginPath();
  ctx.arc(b[0], b[1], radius, start, start + sweep, sweep < 0);
  ctx.strokeStyle = colour;
  ctx.lineWidth = Math.max(2 * unit, 1.5);
  ctx.stroke();

  const text = `${Math.round(degrees)}\u00b0`, size = Math.round(14 * unit), towards = start + sweep / 2;
  ctx.font = `600 ${size}px ${FONT}`;
  const width = ctx.measureText(text).width + 12, height = size + 8;
  const x = Math.min(Math.max(b[0] + (radius + 16 * unit) * Math.cos(towards) - width / 2, rect.left + 2),
    rect.left + rect.width - width - 2);
  const y = Math.min(Math.max(b[1] + (radius + 16 * unit) * Math.sin(towards) - height / 2, rect.top + 2),
    rect.top + rect.height - height - 2);
  pill(ctx, x, y, width, height);
  ctx.fillStyle = colour;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + width / 2, y + height / 2);
  return true;
}

export function drawHud(ctx, rect, { count, phase, elbow, knee }, colours = [NEUTRAL, NEUTRAL]) {
  const unit = unitFor(rect), width = Math.min(rect.width - 12, 400 * unit), height = 48 * unit;
  const x = rect.left + (rect.width - width) / 2, y = rect.top + 8 * unit;
  pill(ctx, x, y, width, height);
  const show = (value) => (value === null ? "--" : `${Math.round(value)}\u00b0`);
  const cells = [["REP", String(count), "#FFFFFF", 0, 0.14], ["PHASE", phase || "READY", phase ? "#FF4D00" : MUTED, 0.14, 0.64],
    ["ELBOW", show(elbow), colours[0], 0.64, 0.83], ["KNEE", show(knee), colours[1], 0.83, 1]];
  const innerX = x + 16 * unit, inner = width - 32 * unit;
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  for (const [label, value, colour, left, right] of cells) {
    const cellX = innerX + left * inner;
    ctx.fillStyle = MUTED;
    ctx.font = `600 ${Math.round(10 * unit)}px ${FONT}`;
    ctx.fillText(label, cellX, y + 19 * unit);
    ctx.fillStyle = colour;
    ctx.font = `700 ${Math.round(17 * unit)}px ${FONT}`;
    ctx.fillText(value, cellX, y + 38 * unit, (right - left) * inner - 4 * unit);
  }
}
