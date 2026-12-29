"""Optimal windows, per-rep deltas, similarity score and benchmark updates."""
import json
from pathlib import Path

import numpy as np

from .metrics import METRIC_KEYS

BASELINE_PATH = Path(__file__).resolve().parent.parent / "config" / "baseline_standards.json"
ANGLES = ("front", "45", "90")
PRIOR_STRENGTH = 10  # benchmark reps needed to move a window halfway from the research value


def load(path: Path = BASELINE_PATH) -> dict:
    return json.loads(path.read_text())


def save(baseline: dict, path: Path = BASELINE_PATH) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(baseline, indent=2) + "\n")
    temp.replace(path)


def compare(metrics: dict, angle: str, baseline: dict) -> dict:
    """Signed delta to the nearest window edge (0 inside) and a 0-100 score per metric."""
    rows = {}
    for key in METRIC_KEYS:
        info = baseline["metrics"][key]
        low, high = baseline["windows"][angle][key]
        value = metrics[key]
        delta = value - low if value < low else value - high if value > high else 0.0
        rows[key] = {
            "label": info["label"], "unit": info["unit"], "source": info["source"],
            "value": value, "window": [low, high], "delta": round(delta, 3),
            "score": round(100 * float(np.exp(-0.5 * (delta / info["tolerance"]) ** 2)), 1),
        }
    return rows


def compare_mechanics(features: dict, angle: str, baseline: dict) -> dict:
    """Same idea for the shot mechanics that this camera angle can see. Not part of similarity."""
    rows = {}
    for key, info in baseline["mechanics"].items():
        if angle not in info.get("angles", ANGLES):
            continue
        low, high = info["window"]
        value = features[key]
        delta = value - low if value < low else value - high if value > high else 0.0
        rows[key] = {"label": info["label"], "unit": info["unit"], "source": info["source"],
                     "value": value, "window": [low, high], "delta": round(delta, 3)}
    return rows


def similarity(comparison: dict) -> float:
    return round(float(np.mean([row["score"] for row in comparison.values()])), 1)


def add_benchmark(baseline: dict, angle: str, source_key: str, reps: list[dict]) -> dict:
    """Store benchmark reps (replacing the same source) and recompute that angle's windows."""
    baseline["benchmarks"][angle][source_key] = reps
    samples = [m for group in baseline["benchmarks"][angle].values() for m in group]
    for key in METRIC_KEYS:
        base = np.array(baseline["base_windows"][angle][key], float)
        window = base
        if samples:
            observed = np.percentile([m[key] for m in samples], [10, 90])
            half = max((observed[1] - observed[0]) / 2, baseline["metrics"][key]["tolerance"] / 2)
            observed = observed.mean() + np.array([-half, half])
            weight = len(samples) / (len(samples) + PRIOR_STRENGTH)
            window = (1 - weight) * base + weight * observed
        high_limit = 180 if key == "elbow_release" else np.inf
        baseline["windows"][angle][key] = [round(float(max(window[0], 0)), 3),
                                           round(float(min(window[1], high_limit)), 3)]
    return baseline
