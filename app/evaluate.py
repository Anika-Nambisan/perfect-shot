"""Classification and calibration metrics, without extra dependencies."""
import numpy as np


def roc_auc(made: np.ndarray, probability: np.ndarray) -> float | None:
    """Chance a random make is scored above a random miss (ties count half)."""
    positives = int(made.sum())
    negatives = len(made) - positives
    if not positives or not negatives:
        return None
    _, inverse, counts = np.unique(probability, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[made == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def calibration_error(made: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the gap between predicted and observed make rates, over equal-width bins."""
    which = np.minimum((probability * bins).astype(int), bins - 1)
    gaps = [abs(float(probability[which == b].mean() - made[which == b].mean())) * (which == b).sum()
            for b in np.unique(which)]
    return float(sum(gaps) / len(made))


def report(made: np.ndarray, probability: np.ndarray, threshold: float = 0.5) -> dict:
    predicted = probability >= threshold
    actual = made == 1
    auc = roc_auc(made, probability)
    return {
        "shots": len(made),
        "accuracy": round(float((predicted == actual).mean()), 4),
        "roc_auc": None if auc is None else round(auc, 4),
        "brier": round(float(np.mean((probability - made) ** 2)), 4),
        "calibration_error": round(calibration_error(made, probability), 4),
        "mean_probability": round(float(np.mean(probability)), 4),
        "confusion_matrix": {
            "true_make": int((predicted & actual).sum()), "false_make": int((predicted & ~actual).sum()),
            "false_miss": int((~predicted & actual).sum()), "true_miss": int((~predicted & ~actual).sum()),
        },
    }
