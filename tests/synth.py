"""A kinematic stick-figure shooter with known dip and release times."""
import numpy as np

from app.pose import PoseSequence

DIP_TO_RELEASE = 0.65


def _track(t, keys):
    """Smoothstep interpolation through (time, value) keyframes."""
    out = np.full(len(t), keys[0][1], float)
    for (t0, v0), (t1, v1) in zip(keys, keys[1:]):
        m = (t >= t0) & (t <= t1)
        s = (t[m] - t0) / (t1 - t0)
        out[m] = v0 + (v1 - v0) * s * s * (3 - 2 * s)
    out[t > keys[-1][0]] = keys[-1][1]
    return out


def _dir(elevation_deg):
    """Unit vector in the sagittal plane; 0 = straight down, 180 = straight up."""
    a = np.radians(elevation_deg)
    return np.stack([np.zeros_like(a), np.cos(a), -np.sin(a)], axis=1)


def make_shots(dips=(1.0,), fps=30.0, hand="right", release_elbow=170.0, dip_knee=105.0,
               noise=0.0, seed=0, hop=None) -> PoseSequence:
    t = np.arange(0, dips[-1] + 2.5, 1 / fps)
    knee_k, elbow_k, arm_k = [(0.0, 175)], [(0.0, 90)], [(0.0, 20)]
    for d in dips:
        knee_k += [(d - 0.5, 175), (d, dip_knee), (d + 0.6, 175)]
        elbow_k += [(d - 0.5, 90), (d, 75), (d + 0.4, 65), (d + DIP_TO_RELEASE, release_elbow),
                    (d + 1.2, release_elbow), (d + 1.7, 90)]
        arm_k += [(d - 0.5, 20), (d, 30), (d + 0.4, 100), (d + DIP_TO_RELEASE, 140), (d + 1.2, 140), (d + 1.7, 20)]
    knee, elbow, arm = _track(t, knee_k), _track(t, elbow_k), _track(t, arm_k)

    n = len(t)
    w = np.zeros((n, 33, 3))
    jump = np.zeros(n) if hop is None else _track(t, hop)
    up = np.array([0.0, -1.0, 0.0])
    w[:, 0] = 0.75 * up
    bend = (180 - knee) / 2
    for side, x in (("left", 0.18), ("right", -0.18)):
        ids = dict(left=(11, 13, 15, 23, 25, 27), right=(12, 14, 16, 24, 26, 28))[side]
        sh, el, wr, hip, kn, an = ids
        w[:, sh] = 0.5 * up + [x, 0, 0]
        w[:, hip] = [x * 0.6, 0, 0]
        w[:, kn] = w[:, hip] + 0.45 * _dir(bend)
        w[:, an] = w[:, kn] + 0.43 * _dir(-bend)
        shooting = side == hand
        a = arm if shooting else np.full(n, 25.0)
        e = elbow if shooting else np.full(n, 150.0)
        w[:, el] = w[:, sh] + 0.30 * _dir(a)
        w[:, wr] = w[:, el] + 0.27 * _dir(a + 180 - e)
    feet = w[:, 28, 1].copy()  # in the picture the feet stay on the floor, so bent knees lower the hips
    if noise:
        w += np.random.default_rng(seed).normal(0, noise, w.shape)
    height = w[..., 1] + (feet.max() - feet - jump)[:, None]
    image = np.stack([0.5 + w[..., 0] * 0.3, 0.55 + height * 0.3], axis=-1)
    return PoseSequence(t, w, image, np.ones((n, 33)), np.ones(n, bool))
