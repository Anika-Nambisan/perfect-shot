"""Synthetic labelled reps.

The make probability below is an assumption we wrote down, not measured data:
shots inside the optimal windows go in about 65% of the time, and the odds
fall as measurements drift outside them.
"""
import numpy as np

from .metrics import METRIC_KEYS

WEIGHTS = {"elbow_release": 1.0, "knee_dip": 0.6, "alignment": 0.8, "release_height": 1.0, "dip_to_release": 0.6}
BEST_P, WORST_P = 0.65, 0.08
LIMITS = {"elbow_release": (60, 180), "knee_dip": (50, 178), "alignment": (0, 70),
          "release_height": (0.5, 2.8), "dip_to_release": (0.15, 1.6)}


def true_make_probability(x: np.ndarray, front: np.ndarray, baseline: dict) -> np.ndarray:
    penalty = np.zeros(len(x))
    for i, key in enumerate(METRIC_KEYS):
        lows, highs = zip(baseline["windows"]["45"][key], baseline["windows"]["front"][key])
        low = np.where(front, lows[1], lows[0])
        high = np.where(front, highs[1], highs[0])
        outside = np.maximum(low - x[:, i], 0) + np.maximum(x[:, i] - high, 0)
        penalty += WEIGHTS[key] * (outside / baseline["metrics"][key]["tolerance"]) ** 2
    return WORST_P + (BEST_P - WORST_P) * np.exp(-0.5 * penalty)


def generate(baseline: dict, n: int = 20000, seed: int = 7):
    """Returns (metrics (n,5), front flag (n,), made 0/1 (n,))."""
    rng = np.random.default_rng(seed)
    front = rng.random(n) < 0.5
    x = np.empty((n, len(METRIC_KEYS)))
    for i, key in enumerate(METRIC_KEYS):
        low, high = baseline["windows"]["45"][key]
        tolerance = baseline["metrics"][key]["tolerance"]
        # Mostly near-good form, with a broad share of clearly flawed reps.
        near = rng.uniform(low - 0.5 * tolerance, high + 0.5 * tolerance, n)
        wide = rng.uniform(low - 4 * tolerance, high + 4 * tolerance, n)
        x[:, i] = np.clip(np.where(rng.random(n) < 0.7, near, wide), *LIMITS[key])
    made = (rng.random(n) < true_make_probability(x, front, baseline)).astype(np.float32)
    return x, front, made
