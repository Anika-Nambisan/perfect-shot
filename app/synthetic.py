"""Simulated shots: whole 3D joint trajectories with chosen flaws and tracking noise.

Every simulated shot goes through the same detector and feature code as real video.
Labels come from a rule we wrote (see true_make_probability), not from real outcomes.
"""
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .events import detect_reps
from .metrics import FEATURE_KEYS, rep_metrics
from .pose import PoseSequence
from .realdata import FLAWS, _add_flaw
from .sequence import CHANNELS, rep_sequence

ANGLES = ("front", "45", "90")
CAMERA_DEG = {"front": 0.0, "45": 45.0, "90": 90.0}
FPS = 30.0
NOISE_M = 0.011          # landmark jitter; gives roughly 7 degrees of joint-angle error
NOISE_CORRELATION = 0.7  # frame-to-frame correlation of real tracking jitter
DEPTH_FACTOR = 1.8       # depth is the weakest axis of single-camera pose
BEST_P, WORST_P = 0.65, 0.08
# How much each flaw lowers the simulated make odds. Assumptions, not findings.
WEIGHTS = {"elbow_release": 1.0, "knee_dip": 0.6, "alignment": 0.8, "release_height": 1.0, "dip_to_release": 0.6,
           "trajectory_angle": 0.8, "knee_lag": 0.6, "sway": 0.8, "shoulder_release": 0.6, "hitch": 0.8}

MISS_MODES = ("short", "flat", "off_line")
# How a simulated miss goes wrong. Assumptions we wrote, never measured: no real shot here has a miss type.
# mode -> {measurement: (side, weight)}; side -1 = below its window, +1 = above, 0 = either. Each adds
# weight * (distance outside the window / tolerance, at most 3) ** 2 to that mode, on top of MODE_BASE.
MISS_RULE = {
    "short": {"knee_dip": (1, 1.0), "knee_lag": (0, 1.0), "hitch": (1, 1.0), "dip_to_release": (1, 0.8),
              "elbow_release": (-1, 0.5)},   # little leg drive, or power lost on the way up
    "flat": {"trajectory_angle": (-1, 1.0), "shoulder_release": (-1, 1.0), "release_height": (-1, 1.0),
             "elbow_release": (-1, 0.5)},    # a low finish or a forward push
    "off_line": {"alignment": (1, 1.0), "sway": (1, 1.0), "dip_to_release": (-1, 0.5)},  # twist, drift, rush
}
MODE_BASE = 0.25  # clean form: all three equally likely
# Read once, at import: a process running older code must not take a newer file's name for its own cache.
_SOURCE = b"".join((Path(__file__).parent / name).read_bytes()
                   for name in ("synthetic.py", "metrics.py", "events.py", "sequence.py", "geometry.py"))


@dataclass
class Shot:
    rise: float = 0.65           # dip-to-release, seconds
    knee_dip: float = 108.0
    knee_lag: float = 0.2        # peak leg drive to release, seconds
    elbow_release: float = 170.0
    set_elevation: float = 100.0  # upper arm, 0 = down, 180 = straight up
    release_elevation: float = 140.0
    twist: float = 5.0           # shoulders relative to hips, degrees
    sway: float = 0.03           # sideways drift, torso lengths
    hitch: float = 0.0           # 0..1, stall in the middle of the arm stroke
    hold: float = 1.0            # seconds the follow-through stays up after release


def _step(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def _track(t, keys):
    out = np.full(len(t), keys[0][1], float)
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        inside = (t >= t0) & (t <= t1)
        out[inside] = v0 + (v1 - v0) * _step((t[inside] - t0) / (t1 - t0))
    out[t > keys[-1][0]] = keys[-1][1]
    return out


def _direction(elevation_deg):
    """Unit vector in the sagittal plane; 0 = straight down, 180 = straight up."""
    a = np.radians(elevation_deg)
    return np.stack([np.zeros_like(a), np.cos(a), -np.sin(a)], axis=1)


def _stroke_progress(u, hitch):
    """0 -> 1 progress of the arm stroke. A hitch removes speed from the middle of it."""
    grid = np.linspace(0, 1, 201)
    speed = grid * (1 - grid) * (1 - 0.95 * hitch * np.exp(-(((grid - 0.55) / 0.17) ** 2)))
    position = np.cumsum(speed)
    return np.interp(u, grid, position / position[-1])


def trajectory(shot: Shot, hand: str = "right", angle: str = "45", dip: float = 0.8) -> PoseSequence:
    """Noise-free stick-figure shooter. The dip happens at `dip` seconds."""
    release = dip + shot.rise
    set_time = dip + 0.35 * shot.rise
    t = np.arange(0, release + 0.6, 1 / FPS)
    n = len(t)
    legs_end = dip + max(2 * (shot.rise - shot.knee_lag), 0.15)
    knee = _track(t, [(0, 175), (max(dip - 0.45, 0.05), 175), (dip, shot.knee_dip), (legs_end, 175)])
    elbow = _track(t, [(0, 90), (dip - 0.5, 90), (dip, 75), (set_time, 65)])
    arm = _track(t, [(0, 20), (dip - 0.5, 20), (dip, 30), (set_time, shot.set_elevation)])

    stroke = t > set_time
    progress = _stroke_progress((t[stroke] - set_time) / (release - set_time), shot.hitch)
    elbow[stroke] = 65 + (shot.elbow_release - 65) * progress
    arm[stroke] = shot.set_elevation + (shot.release_elevation - shot.set_elevation) * progress

    lowered = _step((t - release - shot.hold) / 0.25)
    elbow += (90 - elbow) * lowered
    arm += (25 - arm) * lowered

    w = np.zeros((n, 33, 3))
    up = np.array([0.0, -1.0, 0.0])
    w[:, 0] = 0.75 * up
    bend = (180 - knee) / 2
    turn = np.radians(shot.twist)
    half_shoulders = 0.18 * np.array([np.cos(turn), 0.0, np.sin(turn)])
    for side, sign, ids in (("left", 1, (11, 13, 15, 23, 25, 27)), ("right", -1, (12, 14, 16, 24, 26, 28))):
        sh, el, wr, hip, kn, an = ids
        shooting = side == hand
        a = arm if shooting else np.full(n, 25.0)
        e = elbow if shooting else np.full(n, 150.0)
        w[:, sh] = 0.5 * up + sign * half_shoulders
        w[:, hip] = [sign * 0.11, 0, 0]
        w[:, kn] = w[:, hip] + 0.45 * _direction(bend)
        w[:, an] = w[:, kn] + 0.43 * _direction(-bend)
        w[:, el] = w[:, sh] + 0.30 * _direction(a)
        w[:, wr] = w[:, el] + 0.27 * _direction(a + 180 - e)

    # What the camera sees: a flat projection, plus the sideways drift that
    # hip-centred 3D landmarks cannot contain.
    yaw = np.radians(CAMERA_DEG[angle])
    drift = shot.sway * 0.5 * _step((t - dip) / shot.rise)
    across = w[..., 0] * np.cos(yaw) + w[..., 2] * np.sin(yaw) + (drift * np.cos(yaw))[:, None]
    # Vertically the feet stay on the floor until a small jump into the release, as the detector expects.
    feet = w[:, 28, 1]
    jump = 0.12 * _step((t - (release - 0.2)) / 0.2)
    down = w[..., 1] + (feet.max() - feet - jump)[:, None]
    image = np.stack([0.5 + 0.3 * across, 0.55 + 0.3 * down], axis=-1)
    return PoseSequence(t, w, image, np.ones((n, 33)), np.ones(n, bool))


def _correlated(rng, shape, scale):
    noise = rng.normal(0, scale, shape)
    for i in range(1, shape[0]):
        noise[i] = NOISE_CORRELATION * noise[i - 1] + np.sqrt(1 - NOISE_CORRELATION ** 2) * noise[i]
    return noise


def add_tracking_noise(seq: PoseSequence, angle: str, rng, level: float = 1.0) -> PoseSequence:
    """Jitter like pose estimation: correlated in time, worst in depth, worse when visibility is low."""
    yaw = np.radians(CAMERA_DEG[angle])
    depth_axis = np.array([-np.sin(yaw), 0.0, np.cos(yaw)])
    noise = _correlated(rng, seq.world.shape, NOISE_M * level)
    noise += (DEPTH_FACTOR - 1) * (noise @ depth_axis)[..., None] * depth_axis
    visibility = np.clip(1.05 - 0.2 * level + rng.normal(0, 0.03, seq.vis.shape), 0.05, 1.0)
    image = seq.image + _correlated(rng, seq.image.shape, 0.0015 * level)
    return replace(seq, world=seq.world + noise, image=image, vis=visibility)


def _smooth_uniform(seq: PoseSequence, sigma: float = 0.04) -> PoseSequence:
    """pose.smooth for evenly spaced frames with no gaps, without the per-frame loop."""
    weight = np.exp(-0.5 * ((seq.t[:, None] - seq.t[None, :]) / sigma) ** 2)
    weight /= weight.sum(1, keepdims=True)
    smoothed = lambda a: np.tensordot(weight, a, axes=1)
    return replace(seq, world=smoothed(seq.world), image=smoothed(seq.image))


def measure(seq: PoseSequence, hand: str = "right"):
    """(features, sequence) for the shot in a simulated clip, or None if it is not detected."""
    seq = _smooth_uniform(seq)
    reps, _ = detect_reps(seq, hand)
    if not reps:
        return None
    return rep_metrics(seq, reps[0], hand), rep_sequence(seq, reps[0], hand)


def random_shot(rng) -> Shot:
    """A decent shot, then usually one or two of the failure modes layered on top."""
    shot = Shot(
        rise=rng.uniform(0.5, 0.75), knee_dip=rng.uniform(98, 118), knee_lag=rng.uniform(0.12, 0.25),
        elbow_release=rng.uniform(163, 178), set_elevation=rng.uniform(90, 110),
        release_elevation=rng.uniform(134, 152), twist=rng.uniform(0, 14), sway=rng.uniform(0, 0.09),
        hitch=rng.uniform(0, 0.15),
    )
    flaws = {
        "kinetic_hitch": lambda: (setattr(shot, "hitch", rng.uniform(0.5, 1.0)),
                                  setattr(shot, "knee_lag", rng.uniform(0.3, 0.5)),
                                  setattr(shot, "rise", rng.uniform(0.7, 0.95))),
        "lateral_sway": lambda: setattr(shot, "sway", rng.uniform(0.2, 0.55)),
        "flat_release": lambda: (setattr(shot, "release_elevation", rng.uniform(116, 128)),
                                 setattr(shot, "set_elevation", rng.uniform(108, 122))),
        "rushed": lambda: (setattr(shot, "rise", rng.uniform(0.28, 0.42)),
                           setattr(shot, "knee_lag", rng.uniform(0.02, 0.1))),
        "slow": lambda: setattr(shot, "rise", rng.uniform(0.9, 1.2)),
        "low_elbow": lambda: setattr(shot, "elbow_release", rng.uniform(138, 152)),
        "stiff_legs": lambda: setattr(shot, "knee_dip", rng.uniform(132, 160)),
        "deep_dip": lambda: setattr(shot, "knee_dip", rng.uniform(70, 88)),
        "twisted": lambda: setattr(shot, "twist", rng.uniform(28, 55)),
    }
    for name in rng.choice(list(flaws), size=rng.choice(3, p=[0.35, 0.45, 0.2]), replace=False):
        flaws[name]()
    return shot


def _windows(baseline: dict) -> dict:
    """{measurement: ((low, high), tolerance)} that the simulator's rules are written against."""
    windows = {key: (baseline["windows"]["45"][key], info["tolerance"]) for key, info in baseline["metrics"].items()}
    windows.update({key: (info["window"], info["tolerance"]) for key, info in baseline["mechanics"].items()})
    return windows


def miss_mode_probabilities(features: dict, baseline: dict) -> np.ndarray:
    """P(short, flat, off line | the shot missed) under MISS_RULE. Depends on the shot only."""
    windows, scores = _windows(baseline), []
    for mode in MISS_MODES:
        score = MODE_BASE
        for key, (side, weight) in MISS_RULE[mode].items():
            (low, high), tolerance = windows[key]
            below, above = low - features[key], features[key] - high
            outside = max(below, 0) if side < 0 else max(above, 0) if side > 0 else max(below, above, 0)
            score += weight * min(outside / tolerance, 3.0) ** 2
        scores.append(score)
    return np.array(scores) / sum(scores)


def true_make_probability(features: dict, baseline: dict) -> float:
    """The written-down assumption: about 65% for clean form, falling toward 8% with flaws.

    It depends on the shot, never on where the camera stood.
    """
    penalty = sum(WEIGHTS[key] * (max(low - features[key], features[key] - high, 0) / tolerance) ** 2
                  for key, ((low, high), tolerance) in _windows(baseline).items())
    return WORST_P + (BEST_P - WORST_P) * float(np.exp(-0.5 * penalty))


def _draw_modes(rng, made: np.ndarray, chances: np.ndarray) -> np.ndarray:
    """A miss type (index into MISS_MODES) for each miss, -1 for each make."""
    drawn = (rng.random(len(made))[:, None] > np.cumsum(chances, axis=1)[:, :-1]).sum(1)
    return np.where(made == 1, -1, drawn)


def generate(baseline: dict, n: int = 12000, seed: int = 7, per_angle: tuple | None = None) -> dict:
    """Simulate n detected shots. Features are noisy; labels come from the noise-free shot.

    Camera angles take turns, so they are balanced; `per_angle` (counts summing to n) sets them instead.
    """
    rng = np.random.default_rng(seed)
    holds = np.random.default_rng([seed, 1])  # its own stream, so it leaves the other choices as they were
    wanted = list(per_angle) if per_angle else [(n + 2 - i) // 3 for i in range(3)]
    features, sequences, angles, probability, chances = [], [], [], [], []
    attempts = 0
    while len(features) < n:
        attempts += 1
        if attempts > 3 * n + 50:
            raise RuntimeError("Simulator shots are not being detected")
        open_angles = [i for i in range(3) if wanted[i] > 0]
        shot, angle = random_shot(rng), ANGLES[open_angles[attempts % len(open_angles)]]
        # Varied so the network sees short and long holds. The make rule below ignores it: no assumption added.
        shot.hold = holds.uniform(0.08, 0.35) if holds.random() < 0.3 else holds.uniform(0.35, 1.0)
        clean = trajectory(shot, angle=angle)
        truth = measure(clean)
        noisy = measure(add_tracking_noise(clean, angle, rng, level=rng.uniform(0.5, 1.6)))
        if truth is None or noisy is None:
            continue
        wanted[ANGLES.index(angle)] -= 1
        probability.append(true_make_probability(truth[0], baseline))
        chances.append(miss_mode_probabilities(truth[0], baseline))
        features.append([noisy[0][k] for k in FEATURE_KEYS])
        sequences.append(noisy[1])
        angles.append(ANGLES.index(angle))
    probability, chances = np.array(probability), np.array(chances)
    made = (rng.random(n) < probability).astype(np.float32)
    return {
        "features": np.array(features, np.float32), "sequences": np.stack(sequences),
        "angles": np.array(angles), "probability": probability, "made": made,
        "modes": _draw_modes(rng, made, chances), "mode_probability": chances, "attempts": attempts,
    }


# Which sequence channel shows each measurement, and whether it is read at the dip (else at release).
ANCHOR_CHANNELS = {"elbow_release": ("elbow", False), "knee_dip": ("knee", True),
                   "shoulder_release": ("shoulder", False), "release_height": ("wrist_height", False)}
CORRECTED_SHARE = 0.75  # of variants start from the real shot brought into the windows


def _correct(summary: np.ndarray, motion: np.ndarray, windows: dict, rng) -> None:
    """Bring every measurement of one shot inside its window, in place, motion included."""
    ramp = np.linspace(0, 1, motion.shape[1])  # 0 = dip, 1 = release
    for key, ((low, high), _) in windows.items():
        at = FEATURE_KEYS.index(key)
        inset = 0.2 * (high - low)
        if not low <= summary[at] <= high:
            moved = float(rng.uniform(low + inset, high - inset) if key != "sway" else high / 2) - summary[at]
            if key in ANCHOR_CHANNELS:
                channel, at_dip = ANCHOR_CHANNELS[key]
                motion[CHANNELS.index(channel)] += moved * (1 - ramp if at_dip else ramp)
            summary[at] += moved


def anchored_shots(baseline: dict, real: dict, n: int, seed: int = 0) -> dict:
    """n counterfactual variants of real shots (their motion and measurements), labelled by the rules.

    Each real shot is used in turn. Most variants start from it brought into every window (the reverse
    of a slump), the rest from it as measured; half of either then get one slump flaw, and all a little
    measurement noise. Labels are drawn from true_make_probability and MISS_RULE applied to the variant,
    so nothing is labelled from a real outcome, and copies of makes are not all called misses.
    """
    rng = np.random.default_rng([seed, 2])
    windows, at = _windows(baseline), FEATURE_KEYS.index
    features, sequences, angles, probability, chances = [], [], [], [], []
    for i in range(n):
        row = i % len(real["features"])
        summary, motion = real["features"][row].copy(), real["sequences"][row].copy()
        angle = int(real["angles"][row])
        if rng.random() < CORRECTED_SHARE:
            _correct(summary, motion, windows, rng)
        if rng.random() < 0.5:
            _add_flaw(summary, motion, FLAWS[rng.integers(len(FLAWS))], rng)
        for key, (_, tolerance) in windows.items():
            summary[at(key)] += rng.normal(0, 0.2 * tolerance)
        summary[at("sway")] = max(summary[at("sway")], 0) if ANGLES[angle] == "front" else 0.0
        summary[at("hitch")] = np.clip(summary[at("hitch")], 0, 1)
        motion[:4] += rng.normal(0, 2.0, (4, 1))
        named = {key: float(np.nan_to_num(summary[at(key)])) for key in windows}
        features.append(summary)
        sequences.append(motion)
        angles.append(angle)
        probability.append(true_make_probability(named, baseline))
        chances.append(miss_mode_probabilities(named, baseline))
    probability, chances = np.array(probability), np.array(chances)
    made = (rng.random(n) < probability).astype(np.float32)
    return {"features": np.array(features, np.float32), "sequences": np.stack(sequences).astype(np.float32),
            "angles": np.array(angles), "probability": probability, "made": made,
            "modes": _draw_modes(rng, made, chances), "mode_probability": chances}


def load_or_generate(baseline: dict, n: int, seed: int, cache_dir: Path | None = None,
                     per_angle: tuple | None = None) -> dict:
    """generate(), cached on disk until the windows, size, seed or this code change."""
    if cache_dir is None:
        return generate(baseline, n, seed, per_angle)
    key = json.dumps([baseline["windows"], baseline["mechanics"], baseline["metrics"], n, seed, per_angle,
                      FEATURE_KEYS, CHANNELS], sort_keys=True)
    path = cache_dir / f"synthetic_{hashlib.sha1(_SOURCE + key.encode()).hexdigest()[:12]}.npz"
    if path.exists():
        try:
            with np.load(path) as saved:
                data = dict(saved)
            if data["features"].shape == (n, len(FEATURE_KEYS)) and len(data["modes"]) == n:
                data["attempts"] = int(data["attempts"])
                return data
        except Exception:  # damaged or from another layout: simulate again
            pass
    data = generate(baseline, n, seed, per_angle)
    cache_dir.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)
    return data
