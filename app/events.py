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
# Between the dip and the release the ball is gathered: a bent elbow with the hand at chest height or above.
# A defender who jumps with arms straight up to contest never does this.
MAX_SET_ELBOW = 115.0       # deg
CHEST = -0.5                # torso lengths from the shoulder down to where the gather may be
NO_SET = "No set point: the arm went up without gathering the ball, like a contest or a reach"
HANDS = ("right", "left")
# Telling the shooting hand from the guide hand (see pick_hand).
HAND_AROUND_S = 0.35        # the window around release that wrist height and elbow speed peak in
HAND_FOLLOW_S = 0.45        # the follow-through, whose mean wrist height counts
HAND_LOADED_S = (0.27, 0.06)  # seconds before release: how bent each elbow is just before it extends
CLEAR_ARM = 0.7             # with the other arm hidden, an arm seen this well is taken to be the shooting one
UNSURE_HAND = "Couldn't tell the shooting hand: one arm was hidden. Film from your shooting side"


@dataclass
class Rep:
    number: int
    dip: int
    set_point: int
    release: int
    t_dip: float
    t_set: float
    t_release: float
    hand: str | None = None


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


def pick_hand(seq: PoseSequence, t0: float) -> str | None:
    """Which arm shot the ball released at t0: "right", "left", or None if it cannot be told.

    The shooting wrist ends higher above the head (in torso heights, in the picture) through release and
    follow-through, and its elbow is more bent just before it extends. Peak elbow speed only breaks a near
    tie: the guide hand's is often as high. 3D wrist height is not used, as depth puts a far arm too high.

    A hidden arm's position is a guess, so then nothing is compared: a clearly seen arm is taken, and with
    neither clear the answer is None rather than the guide hand.
    """
    t, image, valid = seq.t, seq.image, seq.valid
    around = valid & (np.abs(t - t0) <= HAND_AROUND_S)
    follow = valid & (t >= t0) & (t <= t0 + HAND_FOLLOW_S)
    loaded = valid & (t >= t0 - HAND_LOADED_S[0]) & (t <= t0 - HAND_LOADED_S[1])
    if not around.any() or not follow.any():
        return "right"
    hips = image[:, [g.HIP["left"], g.HIP["right"]], 1].mean(1)
    shoulders = image[:, [g.SHOULDER["left"], g.SHOULDER["right"]], 1].mean(1)
    torso = max(float(np.median(np.abs(hips - shoulders)[valid])), 1e-6)
    seen, height, bend, speed = {}, {}, {}, {}
    for side in HANDS:
        arm = [g.SHOULDER[side], g.ELBOW[side], g.WRIST[side]]
        seen[side] = float(seq.vis[around][:, arm].min(1).mean())
        above = (image[:, g.NOSE, 1] - image[:, g.WRIST[side], 1]) / torso
        height[side] = float(above[around].max() + above[follow].mean())
        elbow = signals(seq, side)["elbow"]
        bend[side] = float(elbow[loaded].mean()) if loaded.any() else 0.0
        speed[side] = float(np.gradient(elbow, t)[around].max())
    if min(seen.values()) < MIN_VISIBILITY:
        clearest = max(HANDS, key=seen.get)
        return clearest if seen[clearest] >= CLEAR_ARM else None
    score = (height["right"] - height["left"] + (bend["left"] - bend["right"]) / 200
             + (speed["right"] - speed["left"]) * 1e-4)
    return "right" if score >= 0 else "left"


def _release(t: np.ndarray, sig: dict, above: np.ndarray, first: int, last: int) -> tuple[int, int] | None:
    """(fastest, release) frames of the arm's extension while its wrist is over the head, or None."""
    elbow = sig["elbow"]
    speed = np.gradient(elbow, t)
    span = np.arange(first, last + 1)
    span = span[above[span] & (t[span] - t[first] <= RELEASE_SEARCH_S)]
    if not len(span):
        return None
    fastest = span[np.argmax(speed[span])]
    if speed[fastest] < MIN_EXTENSION_SPEED:
        return None
    follow = np.arange(fastest, len(t))
    follow = follow[(t[follow] - t[fastest] <= 0.3) & above[follow]]
    release = int(follow[np.argmax(elbow[follow] >= elbow[follow].max() - 5.0)])
    return (int(fastest), release) if elbow[release] >= MIN_RELEASE_ELBOW else None


def gathered(seq: PoseSequence, sig: dict, dip: int, release: int) -> bool:
    """True if the hand came to a set point on the way up: at chest height or above, elbow still bent."""
    up_to = np.arange(len(seq.t))
    near = (up_to >= dip - 4) & (up_to <= release) & seq.valid  # one-motion shooters set as they dip
    return bool(np.any(near & (sig["over_shoulder"] >= CHEST) & (sig["elbow"] <= MAX_SET_ELBOW)))


def detect_reps(seq: PoseSequence, hand: str = "right") -> tuple[list[Rep], list[Rejected]]:
    """Expects a smoothed sequence (see detect).

    hand "auto" tells the shooting hand for each shot. Both arms share one pass, so a two-hand
    follow-through is one shot with one cooldown.
    """
    t = seq.t
    if len(t) < 5 or not seq.valid.any():
        return [], []
    sigs = {side: signals(seq, side) for side in (HANDS if hand == "auto" else (hand,))}
    over = {side: seq.valid & (sig["over_head"] > 0) for side, sig in sigs.items()}
    above = np.logical_or.reduce(list(over.values()))

    reps: list[Rep] = []
    rejected: list[Rejected] = []
    last_release = -np.inf
    for first, last in _segments(t, above):
        if t[first] - last_release < COOLDOWN_S:
            continue
        found = {side: _release(t, sig, over[side], first, last) for side, sig in sigs.items()}
        found = {side: frames for side, frames in found.items() if frames}
        if not found:
            continue
        side = pick_hand(seq, min(t[r] for _, r in found.values())) if hand == "auto" else hand
        unsure = side is None
        if unsure:  # still a shot: the checks below run on either arm that extended
            side = next(iter(found))
        if side not in found:  # the shooting arm never extended; the other one's motion is not a shot
            continue
        release = found[side][1]
        sig = sigs[side]
        knee, elbow = sig["knee"], sig["elbow"]

        # Stop short of the release: knees can bend again in the air, which is not a dip.
        window = np.flatnonzero((t >= max(t[release] - DIP_LOOKBACK_S, last_release))
                                & (t <= t[release] - MIN_DRIVE_S) & seq.valid)
        # Last frame near the minimum = the moment the legs start driving up.
        dip = int(window[np.flatnonzero(knee[window] <= knee[window].min() + 2.0)[-1]]) if len(window) else 0
        problem = (UNSURE_HAND if unsure else _visibility_problem(seq, side, dip, release)) if dip else None
        if dip and not problem and not leg_drive(seq, sig, dip, release):
            # no cooldown: a shot often follows a catch straight away
            rejected.append(Rejected(float(t[release]), NO_DRIVE))
            continue
        if dip and not problem and not gathered(seq, sig, dip, release):
            rejected.append(Rejected(float(t[release]), NO_SET))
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
                        float(t[dip]), float(t[set_point]), float(t[release]), side))
    return reps, rejected


def detect(seq: PoseSequence, hand: str = "right"):
    """Smooth, then detect. Returns (smoothed_sequence, reps, rejected)."""
    clean = smooth(seq)
    reps, rejected = detect_reps(clean, hand)
    return clean, reps, rejected
