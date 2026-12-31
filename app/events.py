"""Find each shot in a pose sequence: dip, set point and release."""
from dataclasses import dataclass

import numpy as np

from . import geometry as g
from .pose import PoseSequence, smooth

COOLDOWN_S = 2.5
DIP_LOOKBACK_S = 1.5
MIN_DRIVE_S = 0.15          # the dip is at least this long before release
RELEASE_SEARCH_S = 1.5
MIN_EXTENSION_SPEED = 90.0  # deg/s; slower arm raises are not shots
MIN_RELEASE_ELBOW = 130.0   # deg; the arm must actually extend
MIN_VISIBILITY = 0.5
# A shot is driven by the legs: the hips rise or the knees straighten. Catching a pass, or showing
# the arm motion while standing, does neither. Either is enough: hip rise depends on a still camera.
MIN_HIP_RISE = 0.15         # torso heights the hips climb in the picture from the dip
MIN_KNEE_EXTENSION = 30.0   # deg
FOLLOW_S = 0.3              # the legs may still be driving this long after release
NO_DRIVE = "No leg drive: looks like a catch or a practice motion"


@dataclass
class Rep:
    number: int
    dip: int
    set_point: int
    release: int
    t_dip: float
    t_set: float
    t_release: float


@dataclass
class Rejected:
    time: float
    reason: str


def signals(seq: PoseSequence, hand: str) -> dict:
    w = seq.world
    up = g.up_axis(w)
    torso = g.torso_length(w, seq.valid)
    knees = np.stack([g.joint_angle(w[:, g.HIP[s]], w[:, g.KNEE[s]], w[:, g.ANKLE[s]]) for s in ("left", "right")])
    weights = np.stack([np.minimum(seq.vis[:, g.KNEE[s]], seq.vis[:, g.ANKLE[s]]) for s in ("left", "right")]) + 1e-6
    wrist = w[:, g.WRIST[hand]]

    def filled(angle):
        """Interpolate across frames with no person, so they cannot fake a fast elbow."""
        return np.interp(seq.t, seq.t[seq.valid], angle[seq.valid]) if seq.valid.any() else angle

    return {
        "knee": filled((knees * weights).sum(0) / weights.sum(0)),
        "elbow": filled(g.joint_angle(w[:, g.SHOULDER[hand]], w[:, g.ELBOW[hand]], wrist)),
        "over_head": g.height_along(up, wrist, w[:, g.NOSE]) / torso,
        "over_shoulder": g.height_along(up, wrist, w[:, g.SHOULDER[hand]]) / torso,
        # where the body is in the picture (0 = top); the 3D pose is hip-centred, so cannot say
        "hip_y": filled(seq.image[:, [g.HIP["left"], g.HIP["right"]], 1].mean(1)),
        "shoulder_y": filled(seq.image[:, [g.SHOULDER["left"], g.SHOULDER["right"]], 1].mean(1)),
    }


def _segments(t: np.ndarray, mask: np.ndarray, max_gap: float = 0.2):
    """Runs of True, merging runs separated by less than max_gap seconds."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(t[idx]) > max_gap)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts, ends))


def _visibility_problem(seq: PoseSequence, hand: str, dip: int, release: int) -> str | None:
    arm = [seq.vis[release, j[hand]] for j in (g.SHOULDER, g.ELBOW, g.WRIST)]
    if min(arm) < MIN_VISIBILITY:
        return "Shooting arm was hidden at release"
    legs = [max(seq.vis[dip, j["left"]], seq.vis[dip, j["right"]]) for j in (g.HIP, g.KNEE, g.ANKLE)]
    if min(legs) < MIN_VISIBILITY:
        return "Legs or feet were out of frame at the dip"
    return None


def leg_drive(seq: PoseSequence, sig: dict, dip: int, release: int) -> bool:
    after = (seq.t >= seq.t[dip]) & (seq.t <= seq.t[release] + FOLLOW_S) & seq.valid
    torso = max(float(np.median(np.abs(sig["hip_y"][after] - sig["shoulder_y"][after]))), 1e-6)
    rise = (sig["hip_y"][dip] - sig["hip_y"][after].min()) / torso
    return bool(rise >= MIN_HIP_RISE or sig["knee"][after].max() - sig["knee"][dip] >= MIN_KNEE_EXTENSION)


def detect_reps(seq: PoseSequence, hand: str = "right") -> tuple[list[Rep], list[Rejected]]:
    """Expects a smoothed sequence (see detect)."""
    t = seq.t
    if len(t) < 5 or not seq.valid.any():
        return [], []
    sig = signals(seq, hand)
    knee, elbow = sig["knee"], sig["elbow"]
    speed = np.gradient(elbow, t)
    above = seq.valid & (sig["over_head"] > 0)

    reps: list[Rep] = []
    rejected: list[Rejected] = []
    last_release = -np.inf
    for first, last in _segments(t, above):
        if t[first] - last_release < COOLDOWN_S:
            continue
        span = np.arange(first, last + 1)
        span = span[above[span] & (t[span] - t[first] <= RELEASE_SEARCH_S)]
        fastest = span[np.argmax(speed[span])]
        if speed[fastest] < MIN_EXTENSION_SPEED:
            continue
        follow = np.arange(fastest, len(t))
        follow = follow[(t[follow] - t[fastest] <= 0.3) & above[follow]]
        release = int(follow[np.argmax(elbow[follow] >= elbow[follow].max() - 5.0)])
        if elbow[release] < MIN_RELEASE_ELBOW:
            continue

        # Stop short of the release: knees can bend again in the air, which is not a dip.
        window = np.flatnonzero((t >= max(t[release] - DIP_LOOKBACK_S, last_release))
                                & (t <= t[release] - MIN_DRIVE_S) & seq.valid)
        # Last frame near the minimum = the moment the legs start driving up.
        dip = int(window[np.flatnonzero(knee[window] <= knee[window].min() + 2.0)[-1]]) if len(window) else 0
        problem = _visibility_problem(seq, hand, dip, release) if dip else None
        if dip and not problem and not leg_drive(seq, sig, dip, release):
            # no cooldown: a shot often follows a catch straight away
            rejected.append(Rejected(float(t[release]), NO_DRIVE))
            continue
        last_release = t[release]
        if dip == 0:
            rejected.append(Rejected(float(t[release]), "Clip starts mid-shot; begin a second earlier"))
            continue
        if problem:
            rejected.append(Rejected(float(t[release]), problem))
            continue

        rising = np.arange(dip, release + 1)
        loaded = rising[sig["over_shoulder"][rising] >= 0]
        pool = loaded if len(loaded) else rising
        set_point = int(pool[np.argmin(elbow[pool])])
        reps.append(Rep(len(reps) + 1, dip, set_point, release,
                        float(t[dip]), float(t[set_point]), float(t[release])))
    return reps, rejected


def detect(seq: PoseSequence, hand: str = "right"):
    """Smooth, then detect. Returns (smoothed_sequence, reps, rejected)."""
    clean = smooth(seq)
    reps, rejected = detect_reps(clean, hand)
    return clean, reps, rejected
