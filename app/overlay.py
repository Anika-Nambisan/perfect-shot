"""Render the replay: the real footage with skeleton, joint angles and a phase HUD (H.264 MP4)."""
import cv2
import imageio_ffmpeg
import numpy as np

from .events import signals
from .pose import PoseSequence, read_frames

LIMBS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]
ARM = {"right": (12, 14, 16), "left": (11, 13, 15)}
LEG = {"right": (24, 26, 28), "left": (23, 25, 27)}
# BGR
GREEN, ORANGE, WHITE, CYAN, PILL, MUTED = (120, 255, 90), (0, 150, 255), (255, 255, 255), (255, 220, 60), (31, 29, 29), (139, 134, 134)
RELEASE_BEFORE_S, RELEASE_AFTER_S, FOLLOW_S, SET_BEFORE_S, DIP_HOLD_S = 0.04, 0.2, 1.0, 0.08, 0.1


def phases(seq: PoseSequence, reps, hand: str) -> list[str]:
    """One label per frame: DIP, SET, RELEASE, FOLLOW-THROUGH or ''.

    DIP requires the knees to be bent right now, so it can never appear on straight legs.
    """
    labels = [""] * len(seq.t)
    if not reps:
        return labels
    sig = signals(seq, hand)
    t, knee = seq.t, sig["knee"]
    previous = -np.inf
    for rep in reps:
        around = (t >= rep.t_dip - 1.0) & (t <= rep.t_release)
        straight, lowest = np.percentile(knee[around], 95), knee[rep.dip]
        bent_below = min(lowest + 0.4 * (straight - lowest), straight - 10)
        # A one-motion shooter reaches the set position at the dip itself: let the dip show first.
        set_start = max(rep.t_set - SET_BEFORE_S, rep.t_dip + DIP_HOLD_S)
        # DIP is the unbroken stretch of bent knees that contains the dip frame.
        first = last = rep.dip
        while first > 0 and t[first - 1] > previous and knee[first - 1] <= bent_below:
            first -= 1
        while last + 1 < len(t) and knee[last + 1] <= bent_below:
            last += 1
        for i in np.flatnonzero((t > previous) & (t >= rep.t_dip - 1.0) & (t <= rep.t_release + FOLLOW_S)):
            after = t[i] - rep.t_release
            if after > RELEASE_AFTER_S:
                if sig["over_shoulder"][i] > 0:
                    labels[i] = "FOLLOW-THROUGH"
            elif after >= -RELEASE_BEFORE_S:
                labels[i] = "RELEASE"
            elif t[i] >= set_start:
                labels[i] = "SET"
            elif first <= i <= last:
                labels[i] = "DIP"
        previous = rep.t_release + RELEASE_AFTER_S
    return labels


def output_fps(seq: PoseSequence, slowmo: float) -> float:
    """Average playback frame rate, so phones with variable frame rates keep their duration."""
    duration = seq.t[-1] * slowmo
    return float(np.clip((len(seq.t) - 1) / duration, 1, 240)) if duration > 0 else 30.0


def grade(frame: np.ndarray) -> np.ndarray:
    """Slightly dimmed with a little more contrast, so the skeleton stands out."""
    table = np.clip(((np.arange(256) - 128) * 1.15 + 128) * 0.72, 0, 255).astype(np.uint8)
    return cv2.LUT(frame, table)


def _px(point) -> tuple[int, int]:
    return int(round(float(point[0]))), int(round(float(point[1])))


def draw_skeleton(frame, points, vis, hand: str, unit: float) -> None:
    arm = set(zip(ARM[hand][:-1], ARM[hand][1:]))
    bones = [(points[a], points[b], ORANGE if (a, b) in arm else GREEN)
             for a, b in LIMBS if min(vis[a], vis[b]) > 0.5]
    joints = {j: points[j] for pair in LIMBS for j in pair if vis[j] > 0.5}
    if min(vis[0], vis[11], vis[12]) > 0.5:  # neck and head
        neck = (points[11] + points[12]) / 2
        bones.append((neck, points[0], WHITE))
        joints.update({"neck": neck, 0: points[0]})
    thick = max(int(round(2.5 * unit)), 1)
    dot = max(int(round(3.5 * unit)), 2)

    glow = np.zeros_like(frame)
    for a, b, colour in bones:
        cv2.line(glow, _px(a), _px(b), colour, thick * 2, cv2.LINE_AA)
    for point in joints.values():
        cv2.circle(glow, _px(point), dot * 2, CYAN, -1, cv2.LINE_AA)
    cv2.add(frame, cv2.GaussianBlur(glow, (0, 0), max(3 * unit, 1)) // 2, dst=frame)

    for a, b, colour in bones:
        cv2.line(frame, _px(a), _px(b), colour, thick, cv2.LINE_AA)
    for point in joints.values():
        cv2.circle(frame, _px(point), dot + thick, CYAN, max(thick // 2, 1), cv2.LINE_AA)  # ring
        cv2.circle(frame, _px(point), max(dot - 1, 2), WHITE, -1, cv2.LINE_AA)


def draw_angle(frame, points, vis, joints, degrees: float, unit: float, colour) -> None:
    """Arc between the two limb segments at a joint, labelled with the measured (3D) angle."""
    a, b, c = joints
    if min(vis[a], vis[b], vis[c]) <= 0.5:
        return
    first, second = points[a] - points[b], points[c] - points[b]
    shortest = min(np.linalg.norm(first), np.linalg.norm(second))
    if shortest < 8:
        return
    radius = float(np.clip(shortest * 0.45, 8, 34 * unit))
    start = np.degrees(np.arctan2(first[1], first[0]))
    sweep = (np.degrees(np.arctan2(second[1], second[0])) - start + 180) % 360 - 180
    centre = _px(points[b])
    shade = frame.copy()
    cv2.ellipse(shade, centre, (int(radius), int(radius)), 0, start, start + sweep, colour, -1, cv2.LINE_AA)
    cv2.addWeighted(shade, 0.3, frame, 0.7, 0, dst=frame)
    cv2.ellipse(frame, centre, (int(radius), int(radius)), 0, start, start + sweep, colour,
                max(int(round(2 * unit)), 1), cv2.LINE_AA)
    towards = np.radians(start + sweep / 2)
    anchor = points[b] + (radius + 16 * unit) * np.array([np.cos(towards), np.sin(towards)])
    text = f"{degrees:.0f}\u00b0"
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * unit, 1)
    x = int(np.clip(anchor[0] - width / 2, 4, frame.shape[1] - width - 4))
    y = int(np.clip(anchor[1] + height / 2, height + 4, frame.shape[0] - 6))
    pill(frame, x - 6, y - height - 5, width + 12, height + 10)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * unit, colour, 1, cv2.LINE_AA)


def pill(frame, x: int, y: int, width: int, height: int, opacity: float = 0.8) -> None:
    """Semi-transparent dark rounded rectangle."""
    shade = frame.copy()
    r = height // 2
    cv2.rectangle(shade, (x + r, y), (x + width - r, y + height), PILL, -1)
    for cx in (x + r, x + width - r):
        cv2.circle(shade, (cx, y + r), r, PILL, -1, cv2.LINE_AA)
    cv2.addWeighted(shade, opacity, frame, 1 - opacity, 0, dst=frame)


def draw_hud(frame, count: int, phase: str, elbow: float | None, knee: float | None, unit: float) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = int(min(frame.shape[1] - 16, 400 * unit))
    x, y, height = (frame.shape[1] - width) // 2, int(10 * unit), int(64 * unit)
    pill(frame, x, y, width, height)
    show = lambda value: "--" if value is None else f"{value:.0f}\u00b0"
    cells = (("REP", str(count), WHITE, 0.0, 0.16), ("PHASE", phase or "READY", ORANGE if phase else MUTED, 0.16, 0.62),
             ("ELBOW", show(elbow), CYAN, 0.62, 0.81), ("KNEE", show(knee), GREEN, 0.81, 1.0))
    inner_x, inner = x + int(14 * unit), width - int(28 * unit)
    for label, value, colour, left, right in cells:
        cell_x, room = inner_x + int(left * inner), int((right - left) * inner) - int(4 * unit)
        cv2.putText(frame, label, (cell_x, y + int(24 * unit)), font, 0.36 * unit, MUTED, 1, cv2.LINE_AA)
        scale = 0.68 * unit
        text_width = cv2.getTextSize(value, font, scale, 2)[0][0]
        if text_width > room:
            scale *= room / text_width
        cv2.putText(frame, value, (cell_x, y + int(50 * unit)), font, scale, colour, max(int(round(1.6 * unit)), 1),
                    cv2.LINE_AA)


def annotate(frame: np.ndarray, seq: PoseSequence, i: int, hand: str, sig: dict, phase: str, count: int) -> np.ndarray:
    """One output frame: the original picture, graded, with skeleton, arcs and HUD."""
    height, width = frame.shape[:2]
    unit = max(min(width, height) / 480, 0.6)
    out = grade(frame)
    elbow = knee = None
    if seq.valid[i]:
        points, vis = seq.image[i] * [width, height], seq.vis[i]
        torso = np.linalg.norm((points[11] + points[12]) / 2 - (points[23] + points[24]) / 2)
        draw_skeleton(out, points, vis, hand, unit * float(np.clip(torso / (110 * unit), 0.3, 1.2)))
        if min(vis[j] for j in ARM[hand]) > 0.5:
            elbow = float(sig["elbow"][i])
            draw_angle(out, points, vis, ARM[hand], elbow, unit, CYAN)
        if min(vis[j] for j in LEG[hand]) > 0.5:
            knee = float(sig["knee"][i])
            draw_angle(out, points, vis, LEG[hand], knee, unit, GREEN)
    draw_hud(out, count, phase, elbow, knee, unit)
    return out


def render(video, start, end, seq: PoseSequence, reps, hand: str, path, slowmo: float = 1.0) -> float:
    """Returns the output frame rate; frame i of the output plays at i / fps seconds."""
    fps = output_fps(seq, slowmo)
    sig = signals(seq, hand)
    labels = phases(seq, reps, hand)
    writer = None
    try:
        for i, (_, frame) in enumerate(read_frames(video, start, end)):
            if i >= len(seq.t):
                break
            height, width = frame.shape[0] // 2 * 2, frame.shape[1] // 2 * 2
            frame = np.ascontiguousarray(frame[:height, :width])
            if writer is None:
                writer = imageio_ffmpeg.write_frames(
                    str(path), (width, height), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                    macro_block_size=2, output_params=["-movflags", "+faststart"])
                writer.send(None)
            count = sum(rep.release <= i for rep in reps)
            writer.send(annotate(frame, seq, i, hand, sig, labels[i], count))
    finally:
        if writer is not None:
            writer.close()
    return fps
