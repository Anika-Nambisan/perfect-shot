"""The dip-to-release motion as a fixed-size array for the 1D-CNN."""
import numpy as np

from . import geometry as g
from .events import Rep, signals
from .pose import PoseSequence

SEQ_LEN = 24
CHANNELS = ("elbow", "knee", "hip", "shoulder", "wrist_height", "visibility")


def rep_sequence(seq: PoseSequence, rep: Rep, hand: str) -> np.ndarray:
    """(len(CHANNELS), SEQ_LEN): each channel resampled evenly in time from dip to release.

    Resampling keeps the shape of the motion; its duration is the dip_to_release metric.
    """
    w = seq.world
    sig = signals(seq, hand)
    torso = g.torso_length(w, seq.valid)
    shoulder, elbow, hip = w[:, g.SHOULDER[hand]], w[:, g.ELBOW[hand]], w[:, g.HIP[hand]]
    channels = (
        sig["elbow"],
        sig["knee"],
        g.joint_angle(shoulder, hip, w[:, g.KNEE[hand]]),
        g.joint_angle(hip, shoulder, elbow),
        g.height_along(g.up_axis(w), w[:, g.WRIST[hand]], g.midpoint(w, g.HIP)) / torso,
        seq.vis[:, [g.SHOULDER[hand], g.ELBOW[hand], g.WRIST[hand]]].mean(1),
    )
    span = slice(rep.dip, rep.release + 1)
    times = seq.t[span]
    grid = np.linspace(times[0], times[-1], SEQ_LEN)
    use = seq.valid[span] if seq.valid[span].any() else np.ones(len(times), bool)
    return np.stack([np.interp(grid, times[use], channel[span][use]) for channel in channels]).astype(np.float32)
