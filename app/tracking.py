"""Pick the shooter out of several people, and say where to look for them in every frame.

Pure geometry: no video and no MediaPipe. static/live/tracker.mjs applies the same rules live.
Positions are normalised 0..1 frame coordinates; distances are in frame heights.
"""
from dataclasses import dataclass

import numpy as np

NOSE, SHOULDERS, HIPS = 0, (11, 12), (23, 24)
WRIST = {"left": 15, "right": 16}
RAISE_LIFT = 0.2       # the wrist this far above the nose (in torso lengths) is a raised arm
LINK_REACH = 1.0       # torso lengths a hip may move between samples...
LINK_SPEED = 3.0       # ...plus this many per second in between
LINK_GAP_S = 1.5       # a track unseen for longer than this is finished
BALL_BEFORE_S = 1.2    # a ball seen this long before an arm goes up belongs to that shot's dip
BALL_MOVED = 0.3       # torso lengths a held ball travels on the way up; an orange sign stays put
CROWD_SHARE = 0.05     # share of samples with two or more people that makes a crowd
HOLD_S = 0.75          # how far past its first and last sighting a track is trusted
BRIDGE_S = 2.0         # longest gap inside a track that is filled in


@dataclass
class Person:
    hip: tuple          # (x, y)
    torso: float        # shoulder-to-hip length, frame heights
    box: tuple          # (x0, y0, x1, y1)
    lift: float | None  # shooting wrist above the nose, torso lengths; None if hidden
    score: float = 1.0  # mean landmark visibility
    ball: tuple | None = None  # (x, y) of a ball in their hands, see ball.held_ball


def person(points, visibility, hand: str, aspect: float) -> Person:
    """points: (33, 2) normalised to the full frame."""
    points, visibility = np.asarray(points, float), np.asarray(visibility, float)
    hip = points[list(HIPS)].mean(0)
    spine = (points[list(SHOULDERS)].mean(0) - hip) * [aspect, 1]
    torso = max(float(np.linalg.norm(spine)), 1e-3)
    seen = points[visibility > 0.5]
    seen = seen if len(seen) else points
    wrist = WRIST[hand]
    lift = float((points[NOSE, 1] - points[wrist, 1]) / torso) if visibility[wrist] > 0.5 else None
    return Person((float(hip[0]), float(hip[1])), torso, (*map(float, seen.min(0)), *map(float, seen.max(0))),
                  lift, float(visibility.mean()))


def distance(a, b, aspect: float) -> float:
    return float(np.hypot((a[0] - b[0]) * aspect, a[1] - b[1]))


def dedupe(people: list, aspect: float) -> list:
    """One entry per body: the detector sometimes reports the same person twice."""
    kept = []
    for candidate in sorted(people, key=lambda p: -p.score):
        if all(distance(candidate.hip, other.hip, aspect) > 0.5 * max(candidate.torso, other.torso) for other in kept):
            kept.append(candidate)
    return kept


def link(samples: list, aspect: float) -> list[list]:
    """samples: [(t, [Person])] in time order. Returns tracks, each [(t, Person)]."""
    tracks: list[list] = []
    for t, people in samples:
        pairs = []
        for k, track in enumerate(tracks):
            then, last = track[-1]
            if t - then > LINK_GAP_S:
                continue
            reach = last.torso * (LINK_REACH + LINK_SPEED * (t - then))
            for j, now in enumerate(people):
                moved = distance(last.hip, now.hip, aspect)
                if moved <= reach and 0.6 <= now.torso / last.torso <= 1.7:
                    pairs.append((moved / reach, k, j))
        used_tracks, used_people = set(), set()
        for _, k, j in sorted(pairs):
            if k not in used_tracks and j not in used_people:
                tracks[k].append((t, people[j]))
                used_tracks.add(k)
                used_people.add(j)
        tracks += [[(t, p)] for j, p in enumerate(people) if j not in used_people]
    return tracks


def _rises(track: list) -> list[list]:
    """[start time, end time, peak lift] of each separate time the wrist went above the head on its way up."""
    rises, previous, rising = [], None, False
    for t, p in track:
        if p.lift is None or p.lift <= RAISE_LIFT:
            rising = False
        elif rising:
            rises[-1][1:] = t, max(rises[-1][2], p.lift)
        elif previous and t - previous[0] <= 1.0 and p.lift > previous[1]:  # moving up, not just held up
            rises.append([t, t, p.lift])
            rising = True
        previous = None if p.lift is None else (t, p.lift)
    return rises


def raises(track: list) -> list[float]:
    """Peak lift of each separate time the wrist went above the head on its way up."""
    return [peak for _, _, peak in _rises(track)]


def ball_raises(track: list, aspect: float) -> int:
    """How many raises took a ball up: held below the head just before, and moving with them.

    Someone reaching for a rebound has no ball until their arms are already up.
    """
    count = 0
    for start, end, _ in _rises(track):
        seen = [p for t, p in track if start - BALL_BEFORE_S <= t <= end and p.ball]
        low = [p for p in seen if p.lift is None or p.lift <= RAISE_LIFT]
        count += any(distance(a.ball, b.ball, aspect) > BALL_MOVED * a.torso for a in low for b in seen)
    return count


def ball_holder(tracks: list, aspect: float) -> list | None:
    """The track that plainly takes the ball up, or None when nobody or more than one person does."""
    scores = [ball_raises(track, aspect) for track in tracks]
    if not any(scores):
        return None
    best = max(range(len(tracks)), key=scores.__getitem__)
    first, last = tracks[best][0][0], tracks[best][-1][0]
    rival = any(2 * score > scores[best] for k, (track, score) in enumerate(zip(tracks, scores))
                if k != best and track[0][0] <= last and track[-1][0] >= first)  # in view at the same time
    return None if rival else tracks[best]


def shooting_score(track: list) -> float:
    peaks = raises(track)
    return max(peaks) + 0.25 * min(len(peaks) - 1, 4) if peaks else 0.0


def under_tap(people: list, x: float, y: float, aspect: float) -> int:
    """Index of the person under the user's finger (or right next to it), else -1."""
    best = None
    for k, p in enumerate(people):
        x0, y0, x1, y1 = p.box
        inside = x0 - 0.02 <= x <= x1 + 0.02 and y0 - 0.02 <= y <= y1 + 0.02
        away = distance(((x0 + x1) / 2, (y0 + y1) / 2), (x, y), aspect)
        if (inside or away <= 0.15) and (best is None or (not inside, away) < best[0]):
            best = ((not inside, away), k)
    return best[1] if best else -1


def stitch(primary: list, tracks: list, aspect: float) -> list:
    """Join later or earlier pieces of the same person, lost for a while (never two at once)."""
    chosen = list(primary)
    rest = [t for t in tracks if t is not primary]
    while True:
        best = None
        for track in rest:
            first, last = track[0][0], track[-1][0]
            if any(first <= t <= last for t, _ in chosen):
                continue
            end = min(((t, p) for t, p in chosen), key=lambda s: min(abs(s[0] - first), abs(s[0] - last)))
            other = track[0] if abs(end[0] - first) < abs(end[0] - last) else track[-1]
            gap = abs(other[0] - end[0])
            moved = distance(end[1].hip, other[1].hip, aspect)
            if 0.7 <= other[1].torso / end[1].torso <= 1.4 and moved <= end[1].torso * (2.0 + 2.0 * gap):
                if best is None or gap < best[0]:
                    best = (gap, track)
        if best is None:
            return sorted(chosen, key=lambda s: s[0])
        chosen += best[1]
        rest = [t for t in rest if t is not best[1]]


def is_crowd(samples: list) -> bool:
    return bool(samples) and sum(len(p) > 1 for _, p in samples) >= max(2, CROWD_SHARE * len(samples))


def choose(samples: list, aspect: float) -> list:
    """The shooter's track [(t, Person)]: the one with the ball, else the one that raises an arm, else the biggest."""
    tracks = link(samples, aspect)
    if not tracks:
        return []
    shooter = lambda tr: (shooting_score(tr), sum(p.torso for _, p in tr))
    primary = ball_holder(tracks, aspect) or max(tracks, key=shooter)
    return stitch(primary, tracks, aspect)


def expected(track: list, times) -> list:
    """Where the shooter should be at each time: a Person-like box and hip, or None."""
    if not track:
        return [None] * len(times)
    at = np.array([t for t, _ in track])
    values = np.array([[*p.box, *p.hip, p.torso] for _, p in track])
    out = []
    for t in times:
        k = int(np.searchsorted(at, t))
        if (k == 0 and at[0] - t > HOLD_S) or (k == len(at) and t - at[-1] > HOLD_S):
            out.append(None)
            continue
        if 0 < k < len(at) and at[k] - at[k - 1] > BRIDGE_S and min(t - at[k - 1], at[k] - t) > HOLD_S:
            out.append(None)
            continue
        row = [float(np.interp(t, at, values[:, c])) for c in range(values.shape[1])]
        out.append((tuple(row[:4]), tuple(row[4:6]), row[6]))
    return out


def pad(box, aspect: float, side: float, top: float, bottom: float) -> tuple:
    """A box grown by shares of its height, kept inside the frame."""
    x0, y0, x1, y1 = box
    h = max(y1 - y0, 0.05)
    return (max(x0 - side * h / aspect, 0.0), max(y0 - top * h, 0.0),
            min(x1 + side * h / aspect, 1.0), min(y1 + bottom * h, 1.0))


def follow_window(box, aspect: float, current=None, ahead=(), room: float = 1.0) -> tuple:
    """A crop (x0, y0, x1, y1) that holds the shooter with room for raised arms.

    The crop stays put until the shooter nears its edge, so MediaPipe's frame-to-frame tracking holds.
    ahead: boxes coming up soon, to fit into a new crop. room scales the space around the shooter.
    """
    around = lambda b: pad(b, aspect, 0.6 * room, 0.7 * room, 0.3 * room)
    must, want = pad(box, aspect, 0.2, 0.3, 0.1), around(box)
    if current and current[0] <= must[0] and current[1] <= must[1] and current[2] >= must[2] \
            and current[3] >= must[3] and current[3] - current[1] <= 1.8 * (want[3] - want[1]):
        return current
    boxes = [want] + [around(b) for b in ahead]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def windows(where: list, times, aspect: float) -> list:
    """follow_window for every frame with an expected position (see expected), else None."""
    out, current = [], None
    for i, found in enumerate(where):
        if found is None:
            out.append(None)
            continue
        ahead = (w[0] for w, t in zip(where[i:], times[i:]) if w and t - times[i] <= 0.6)
        current = follow_window(found[0], aspect, current, ahead)
        out.append(current)
    return out


def confident(track: list, samples: list, aspect: float) -> bool:
    """Seen raising an arm, and in enough of the clip to be trusted over plain tracking.

    Someone seen taking the ball up is trusted on less.
    """
    share = 0.35 if ball_raises(track, aspect) else 0.6
    return shooting_score(track) > 0 and len(track) >= share * len(samples)
