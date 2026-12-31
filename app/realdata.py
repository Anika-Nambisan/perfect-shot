"""Real shots on disk, one file per source clip.

Make and miss shots fine-tune the model. Benchmark shots (elite form, no outcome) have made = -1.
Counterfactual misses are derived from professional makes in memory for fine-tuning, and never saved.
"""
import hashlib
from pathlib import Path

import numpy as np

from .baseline import ANGLES
from .metrics import FEATURE_KEYS
from .sequence import CHANNELS

REAL_DIR = Path(__file__).resolve().parent.parent / "data" / "real_shots"
RESULTS = ("make", "miss", "benchmark")
LEAGUES = ("NBA", "WNBA", "user")
PRO_LEAGUES = ("NBA", "WNBA")
FLAWS = ("dropped_elbow", "shallow_dip", "rushed_release")
STRAIGHT_KNEE = 172.0  # a dip shallower than this is no dip at all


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
        missing = len(FEATURE_KEYS) - part["features"].shape[1]
        if missing > 0:  # saved before these measurements existed: unknown, not zero
            part["features"] = np.pad(part["features"], ((0, 0), (0, missing)), constant_values=np.nan)
        part["source"] = np.full(len(part["made"]), number)
        parts.append(part)
    if not parts:
        return None
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def _add_flaw(features: np.ndarray, sequence: np.ndarray, flaw: str, rng) -> bool:
    """Perturb one shot in place, keeping summary numbers and motion consistent. False if it cannot."""
    at = FEATURE_KEYS.index
    channel = dict(zip(CHANNELS, sequence))  # views into sequence
    progress = np.linspace(0, 1, sequence.shape[1])  # 0 = dip, 1 = release

    def scale(key, factor):
        features[at(key)] *= factor

    if flaw == "dropped_elbow":  # the arm never extends: a lower, shorter finish
        drop, sink = rng.uniform(20, 35), rng.uniform(0.1, 0.25)
        late = np.clip((progress - 0.35) / 0.65, 0, 1)
        late = late * late * (3 - 2 * late)
        rise = np.ptp(channel["elbow"])
        channel["elbow"][:] -= drop * late
        channel["shoulder"][:] -= 0.4 * drop * late
        channel["wrist_height"][:] -= sink * late
        features[at("elbow_release")] -= drop
        features[at("shoulder_release")] -= 0.4 * drop
        features[at("release_height")] -= sink
        features[at("follow_through_hold")] *= 0.25  # stays unknown if it was
        if rise > 1e-3:
            scale("elbow_speed", max(1 - drop / rise, 0.4))
    elif flaw == "shallow_dip":  # the legs barely bend, so give less drive
        old = float(features[at("knee_dip")])
        new = min(old + rng.uniform(25, 45), STRAIGHT_KNEE)
        if new - old < 10:
            return False
        keep = (180 - new) / (180 - old)
        for name in ("knee", "hip"):
            channel[name][:] = 180 - (180 - channel[name]) * keep
        features[at("knee_dip")] = new
        scale("knee_speed", keep)
    else:  # rushed_release: everything faster, and the legs no longer lead the arm
        faster = rng.uniform(0.5, 0.65)
        scale("dip_to_release", faster)
        scale("knee_lag", 0.5 * faster)
        scale("elbow_speed", 1 / faster)
        scale("knee_speed", 1 / faster)
        channel["knee"][:] = np.interp(progress ** 1.8, progress, channel["knee"].copy())
    return True


def counterfactual_misses(shots: dict | None, seed: int = 0) -> dict | None:
    """One assumed miss per NBA/WNBA make in `shots`: the same rep with one common slump flaw added.

    `pair` is the row of the source make and `source` its clip, so the two can be kept together.
    Returns None if there is nothing to derive from. These are guesses, not outcomes: use them for
    fitting only, never for scoring, counting or saving.
    """
    if not shots or "leagues" not in shots:
        return None
    rng = np.random.default_rng(seed)
    features, sequences, pairs, flaws = [], [], [], []
    for row in np.flatnonzero((shots["made"] == 1) & np.isin(shots["leagues"], PRO_LEAGUES)):
        first = len(pairs) % len(FLAWS)  # take turns, so no flaw dominates
        for flaw in FLAWS[first:] + FLAWS[:first]:
            summary, motion = shots["features"][row].copy(), shots["sequences"][row].copy()
            if _add_flaw(summary, motion, flaw, rng):
                features.append(summary)
                sequences.append(motion)
                pairs.append(row)
                flaws.append(flaw)
                break
    if not pairs:
        return None
    pairs = np.array(pairs)
    copied = {key: shots[key][pairs] for key in ("angles", "players", "leagues", "source") if key in shots}
    return {**copied, "features": np.stack(features), "sequences": np.stack(sequences),
            "made": np.zeros(len(pairs), np.float32), "pair": pairs, "flaws": np.array(flaws)}
