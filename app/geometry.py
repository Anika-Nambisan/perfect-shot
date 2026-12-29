"""Landmark indices and 3D vector math on MediaPipe world landmarks."""
import numpy as np

NOSE = 0
SHOULDER = {"left": 11, "right": 12}
ELBOW = {"left": 13, "right": 14}
WRIST = {"left": 15, "right": 16}
HIP = {"left": 23, "right": 24}
KNEE = {"left": 25, "right": 26}
ANKLE = {"left": 27, "right": 28}


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle in degrees at joint b, between segments b->a and b->c."""
    cos = np.sum(unit(a - b) * unit(c - b), axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def midpoint(world: np.ndarray, pair: dict) -> np.ndarray:
    return (world[:, pair["left"]] + world[:, pair["right"]]) / 2


def up_axis(world: np.ndarray) -> np.ndarray:
    """Per-frame 'up', taken from the torso so a tilted phone does not skew heights."""
    return unit(midpoint(world, SHOULDER) - midpoint(world, HIP))


def height_along(up: np.ndarray, point: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return np.sum((point - origin) * up, axis=-1)


def torso_length(world: np.ndarray, valid: np.ndarray) -> float:
    """Median over the clip: a stable body-size unit that cancels out height and distance."""
    lengths = np.linalg.norm(midpoint(world, SHOULDER) - midpoint(world, HIP), axis=-1)
    return float(np.median(lengths[valid])) if valid.any() else 1.0
