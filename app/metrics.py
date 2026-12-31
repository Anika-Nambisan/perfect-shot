"""Body-normalised measurements per rep: five form metrics plus shot mechanics."""
import numpy as np

from . import geometry as g
from .events import MIN_RELEASE_ELBOW, MIN_VISIBILITY, Rep, signals
from .pose import PoseSequence

METRIC_KEYS = ("elbow_release", "knee_dip", "alignment", "release_height", "dip_to_release")
DYNAMIC_KEYS = ("trajectory_angle", "elbow_speed", "knee_speed", "knee_lag", "sway",
                "shoulder_release", "hitch", "visibility",
                "follow_through_hold", "drive_ratio")  # new keys go last: older files and models lack them
FEATURE_KEYS = METRIC_KEYS + DYNAMIC_KEYS
WRIST_WINDOW_S = 0.2  # the wrist's direction is taken over this long before release
# Follow-through hold. The cap is what every source can supply: detector.mjs waits and sends this much.
HOLD_CAP_S = 0.5
HOLD_GAP_S = 0.15           # a shorter lapse is tracking jitter, not the arm coming down
HOLD_LOST_S = 0.3           # with the arm unseen for longer than this, when it came down is unknown
RELEASE_VELOCITY_S = 0.1    # the drive ratio uses the wrist's velocity over this long up to release
MIN_WRIST_SPEED = 0.2       # m/s; slower than this has no direction
MAX_DRIVE_RATIO = 5.0


def twist_angle(world: np.ndarray, frame: int) -> float:
    """Angle between the shoulder line and hip line, seen from along the torso."""
    w = world[frame:frame + 1]
    up = g.up_axis(w)[0]
    lines = []
    for pair in (g.SHOULDER, g.HIP):
        line = w[0, pair["left"]] - w[0, pair["right"]]
        lines.append(g.unit(line - np.dot(line, up) * up))
    return float(np.degrees(np.arccos(np.clip(np.dot(*lines), -1, 1))))


def speed_dip(speed: np.ndarray) -> float:
    """0 for one smooth push; towards 1 when the arm stalls and restarts (a hitch)."""
    if len(speed) < 3 or speed.max() <= 0:
        return 0.0
    before = np.maximum.accumulate(speed)
    after = np.maximum.accumulate(speed[::-1])[::-1]
    return float(np.clip((np.minimum(before, after) - speed).max() / speed.max(), 0, 1))


def wrist_path_angle(seq: PoseSequence, release: int, hand: str) -> float:
    """Direction of the wrist's push into the release, in degrees above 'horizontal'.

    Uses the straight line from where the wrist was 0.2 s earlier, which is far less
    noisy than a frame-to-frame velocity.
    """
    t = seq.t
    near = np.flatnonzero((t >= t[release] - WRIST_WINDOW_S - 1e-6) & (t <= t[release]) & seq.valid)
    if len(near) < 2:
        return 0.0
    wrist = seq.world[:, g.WRIST[hand]] - g.midpoint(seq.world, g.HIP)
    moved = wrist[near[-1]] - wrist[near[0]]
    up = g.up_axis(seq.world[release:release + 1])[0]
    rise = float(np.dot(moved, up))
    return float(np.degrees(np.arctan2(rise, np.linalg.norm(moved - rise * up))))


def follow_through_hold(seq: PoseSequence, sig: dict, release: int, hand: str) -> float:
    """Seconds after release with the wrist above the head and the elbow extended, at most HOLD_CAP_S.

    NaN (unknown) if the video ends, or the arm is lost, while it is still up.
    """
    t = seq.t
    arm = [g.SHOULDER[hand], g.ELBOW[hand], g.WRIST[hand]]
    seen = seq.valid & (seq.vis[:, arm].min(1) >= MIN_VISIBILITY)
    held = (sig["over_head"] > 0) & (sig["elbow"] >= MIN_RELEASE_ELBOW)
    last_held = previous = t[release]
    for i in range(release + 1, len(t)):
        if not seen[i]:
            continue
        if t[i] - previous > HOLD_LOST_S:
            break
        previous = t[i]
        if held[i]:
            last_held = t[i]
            if last_held - t[release] >= HOLD_CAP_S - 1e-6:
                return HOLD_CAP_S
        elif t[i] - last_held > HOLD_GAP_S:
            return float(last_held - t[release])
    return float("nan")


def drive_ratio(seq: PoseSequence, dip: int, release: int, hand: str) -> float:
    """Upward over forward wrist velocity at release: low is a flat push, high a high arc.

    Forward is where the body faces, from the left-to-right line of the shoulders and hips, so it does
    not depend on the shooting hand or the camera. Held within +/-MAX_DRIVE_RATIO (straight up, or
    moving backwards, counts as the limit). NaN if the wrist is all but still.
    """
    t = seq.t
    near = np.flatnonzero((t >= t[release] - RELEASE_VELOCITY_S - 1e-6) & (t <= t[release]) & seq.valid)
    if len(near) < 2:
        return float("nan")
    wrist = seq.world[:, g.WRIST[hand]] - g.midpoint(seq.world, g.HIP)
    velocity = (wrist[near[-1]] - wrist[near[0]]) / (t[near[-1]] - t[near[0]])
    up = g.up_axis(seq.world[release:release + 1])[0]
    body = seq.world[dip:release + 1][seq.valid[dip:release + 1]]
    if not len(body):
        return float("nan")
    across = sum(body[:, pair["left"]] - body[:, pair["right"]] for pair in (g.SHOULDER, g.HIP)).mean(0)
    facing = np.cross(across - np.dot(across, up) * up, up)
    if np.linalg.norm(facing) < 1e-6:
        return float("nan")
    rise, forward = float(np.dot(velocity, up)), float(np.dot(velocity, g.unit(facing)))
    if np.hypot(rise, forward) < MIN_WRIST_SPEED:
        return float("nan")
    ratio = rise / max(forward, abs(rise) / MAX_DRIVE_RATIO, 1e-9)
    return float(np.clip(ratio, -MAX_DRIVE_RATIO, MAX_DRIVE_RATIO))


def leg_drive_midpoint(knee: np.ndarray, dip: int, release: int) -> int:
    """Frame where the knees are halfway straight: where a smooth leg drive is fastest.

    Picking the single fastest frame instead is about three times noisier.
    """
    drive = knee[dip:release + 1]
    halfway = (drive[0] + np.percentile(drive, 95)) / 2
    return dip + int(np.argmax(drive >= halfway))


def body_sway(seq: PoseSequence, dip: int, release: int) -> float:
    """Sideways drift of the trunk in the picture, in torso lengths.

    World landmarks are centred on the hips, so drift can only be seen in image coordinates.
    It is meaningful from the front with a still camera; from the side it is mostly depth.
    """
    points = seq.image * [seq.aspect, 1.0]
    shoulders, hips = g.midpoint(points, g.SHOULDER), g.midpoint(points, g.HIP)
    torso = float(np.median(np.linalg.norm(shoulders - hips, axis=1)[dip:release + 1]))
    centre = ((shoulders + hips) / 2)[dip:release + 1, 0]
    return float(np.abs(centre - centre[0]).max() / torso) if torso > 1e-6 else 0.0


def rep_metrics(seq: PoseSequence, rep: Rep, hand: str) -> dict[str, float]:
    sig = signals(seq, hand)
    w = seq.world[rep.release:rep.release + 1]
    torso = g.torso_length(seq.world, seq.valid)
    height = g.height_along(g.up_axis(w), w[:, g.WRIST[hand]], g.midpoint(w, g.HIP))[0]
    shoulder = g.joint_angle(w[:, g.HIP[hand]], w[:, g.SHOULDER[hand]], w[:, g.ELBOW[hand]])[0]

    elbow_speed = np.gradient(sig["elbow"], seq.t)
    knee_speed = np.gradient(sig["knee"], seq.t)
    legs = slice(rep.dip, rep.release + 1)
    knee_mid = leg_drive_midpoint(sig["knee"], rep.dip, rep.release)
    joints = [g.SHOULDER[hand], g.ELBOW[hand], g.WRIST[hand], *g.HIP.values(), *g.KNEE.values(), *g.ANKLE.values()]

    values = {
        "elbow_release": (sig["elbow"][rep.release], 1),
        "knee_dip": (sig["knee"][rep.dip], 1),
        "alignment": (twist_angle(seq.world, rep.release), 1),
        "release_height": (height / torso, 3),
        "dip_to_release": (rep.t_release - rep.t_dip, 3),
        "trajectory_angle": (wrist_path_angle(seq, rep.release, hand), 1),
        "elbow_speed": (elbow_speed[rep.set_point:rep.release + 1].max(), 0),
        "knee_speed": (knee_speed[legs].max(), 0),
        "knee_lag": (rep.t_release - seq.t[knee_mid], 3),
        "sway": (body_sway(seq, rep.dip, rep.release), 3),
        "shoulder_release": (shoulder, 1),
        "hitch": (speed_dip(elbow_speed[rep.set_point:rep.release + 1]), 3),
        "visibility": (seq.vis[legs][:, joints].mean(), 3),
        "follow_through_hold": (follow_through_hold(seq, sig, rep.release, hand), 3),
        "drive_ratio": (drive_ratio(seq, rep.dip, rep.release, hand), 3),
    }
    return {key: round(float(value), digits) for key, (value, digits) in values.items()}
