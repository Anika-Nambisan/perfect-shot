"""Which camera view a pose sequence was filmed from, judged from the shoulder and hip lines.

Each line's horizontal span splits into a part across the picture (|dx|) and a part in depth (|dz|):
facing the camera it is nearly all across, side on it is mostly depth. There is no rear view among the
answers, and on real footage one shot from behind often reads as "45" or "90", because MediaPipe's depth
is weakest there. static/live/angle.mjs is the same rules for the browser.
"""
import numpy as np

from . import geometry as g
from .pose import PoseSequence

# Degrees of atan2(|dz|, |dx|). Not the 22.5 and 67.5 of an ideal turn: single-camera depth reads short,
# and shooters stand part open. Set on a handful of real clips, so treat them as estimates.
FRONT_BELOW = 30.0
SIDE_FROM = 50.0
MIN_VISIBILITY = 0.5
MIN_FRAMES = 3
DEFAULT = "45"
LINES = ((g.SHOULDER["left"], g.SHOULDER["right"]), (g.HIP["left"], g.HIP["right"]))


def detect_angle(seq: PoseSequence) -> str:
    """"90", "45" or "front". Frames with a hand above its shoulder count if there are enough of them:
    the body is squared to the basket then, not turning to catch or walk. "45" if nobody is seen."""
    joints = [j for line in LINES for j in line]
    seen = seq.valid & (seq.vis[:, joints].min(1) >= MIN_VISIBILITY)
    if not seen.any():
        seen = seq.valid
    if not seen.any():
        return DEFAULT
    w = seq.world[seen]
    up = g.up_axis(w)
    raised = np.zeros(len(w), bool)
    for side in ("left", "right"):
        raised |= ((w[:, g.WRIST[side]] - w[:, g.SHOULDER[side]]) * up).sum(1) > 0
    if raised.sum() >= MIN_FRAMES:
        w = w[raised]
    span = sum(np.abs(w[:, a] - w[:, b]) for a, b in LINES)
    turn = float(np.median(np.degrees(np.arctan2(span[:, 2], span[:, 0]))))
    return "front" if turn < FRONT_BELOW else "90" if turn >= SIDE_FROM else "45"
