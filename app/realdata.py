"""Real shots on disk, one file per source clip.

Make and miss shots fine-tune the model. Benchmark shots (elite form, no outcome) have made = -1.
"""
import hashlib
from pathlib import Path

import numpy as np

from .baseline import ANGLES
from .metrics import FEATURE_KEYS

REAL_DIR = Path(__file__).resolve().parent.parent / "data" / "real_shots"
RESULTS = ("make", "miss", "benchmark")
LEAGUES = ("NBA", "WNBA", "user")


def _path(source_key: str, folder: Path) -> Path:
    return folder / f"{hashlib.sha1(source_key.encode()).hexdigest()[:16]}.npz"


# `folder=None` means REAL_DIR as it is at call time, so it can be redirected (tests).


def remove(source_key: str, folder: Path | None = None) -> None:
    folder = folder or REAL_DIR
    _path(source_key, folder).unlink(missing_ok=True)


def save(source_key: str, labels: list[str], angle: str, shots: list[tuple[dict, np.ndarray]],
         folder: Path | None = None, player: str = "user", league: str = "user") -> Path:
    """shots: (features, sequence) per rep. Saving the same source again replaces it."""
    if len(labels) != len(shots) or not shots or set(labels) - set(RESULTS):
        raise ValueError("Each shot needs a 'make', 'miss' or 'benchmark' label")
    if league not in LEAGUES:
        raise ValueError(f"League must be one of {LEAGUES}")
    folder = folder or REAL_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = _path(source_key, folder)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        features=np.array([[f[k] for k in FEATURE_KEYS] for f, _ in shots], np.float32),
        sequences=np.stack([s for _, s in shots]).astype(np.float32),
        angles=np.full(len(shots), ANGLES.index(angle)),
        made=np.array([{"make": 1, "miss": 0, "benchmark": -1}[label] for label in labels], np.float32),
        players=np.full(len(shots), player),
        leagues=np.full(len(shots), league),
        outcomes=np.array(labels),
    )
    temp.replace(path)
    return path


def load(folder: Path | None = None) -> dict | None:
    """All real shots, with `source` marking which clip each came from."""
    folder = folder or REAL_DIR
    files = sorted(p for p in folder.glob("*.npz") if not p.name.endswith(".tmp.npz")) if folder.exists() else []
    parts = []
    for number, path in enumerate(files):
        try:
            with np.load(path) as saved:
                part = dict(saved)
        except FileNotFoundError:  # a label was taken back while we were reading
            continue
        if "leagues" not in part:  # saved before shots were tagged
            count = len(part["made"])
            part.update(players=np.full(count, "user"), leagues=np.full(count, "user"),
                        outcomes=np.where(part["made"] == 1, "make", "miss"))
        part["source"] = np.full(len(part["made"]), number)
        parts.append(part)
    if not parts:
        return None
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
