"""Five body-normalised measurements per rep. Angles and ratios only, never pixels."""
import numpy as np

from . import geometry as g
from .events import Rep, signals
from .pose import PoseSequence

METRIC_KEYS = ("elbow_release", "knee_dip", "alignment", "release_height", "dip_to_release")


def twist_angle(world: np.ndarray, frame: int) -> float:
    """Angle between the shoulder line and hip line, seen from along the torso."""
    w = world[frame:frame + 1]
    up = g.up_axis(w)[0]
    lines = []
    for pair in (g.SHOULDER, g.HIP):
        line = w[0, pair["left"]] - w[0, pair["right"]]
        lines.append(g.unit(line - np.dot(line, up) * up))
    return float(np.degrees(np.arccos(np.clip(np.dot(*lines), -1, 1))))


def rep_metrics(seq: PoseSequence, rep: Rep, hand: str) -> dict[str, float]:
    sig = signals(seq, hand)
    w = seq.world[rep.release:rep.release + 1]
    torso = g.torso_length(seq.world, seq.valid)
    height = g.height_along(g.up_axis(w), w[:, g.WRIST[hand]], g.midpoint(w, g.HIP))[0]
    return {
        "elbow_release": round(float(sig["elbow"][rep.release]), 1),
        "knee_dip": round(float(sig["knee"][rep.dip]), 1),
        "alignment": round(twist_angle(seq.world, rep.release), 1),
        "release_height": round(float(height / torso), 3),
        "dip_to_release": round(rep.t_release - rep.t_dip, 3),
    }
