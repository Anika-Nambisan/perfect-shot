"""Pick the shooter out of several people, and say which person box to pose in every frame.

Pure geometry: no video and no MediaPipe. static/live/tracker.mjs applies the same rules live.
Positions are normalised 0..1 frame coordinates; distances are in frame heights.
"""
from dataclasses import dataclass

import numpy as np

NOSE, SHOULDERS, HIPS = 0, (11, 12), (23, 24)
WRIST = {"left": 15, "right": 16}
RAISE_LIFT = 0.2       # the wrist this far above the nose (in torso lengths) is a raised arm
BALL_BEFORE_S = 1.2    # a ball seen this long before an arm goes up belongs to that shot's dip
BALL_MOVED = 0.3       # torso lengths a held ball travels on the way up; an orange sign stays put
WRIST_REACH = 0.8      # a ball this many torso lengths from a wrist is in that hand
TORSO_ZONE = 0.8       # half-width of the zone above and around the chest that counts as holding it
BOX_PAD = 0.15         # a person box is grown by this share of its width and height before posing
COAST_S = 1.0          # a person the detector misses is assumed to stay put this long
JOIN = 3               # frames either side whose boxes are joined: the detector sometimes boxes only a torso
CLAIM_FRAMES = 2       # frames a ball must be at a box before it counts as theirs
MIN_TRACK_S = 0.5      # a box seen for less than this is probably not a person to follow


@dataclass
class Person:
    hip: tuple          # (x, y)
    torso: float        # shoulder-to-hip length, frame heights
    box: tuple          # (x0, y0, x1, y1)
    lift: float | None  # shooting wrist above the nose, torso lengths; None if hidden
    score: float = 1.0  # mean landmark visibility
    ball: tuple | None = None  # (x, y) of a ball at their wrists or chest, see give_balls


def person(points, visibility, hand: str, aspect: float) -> Person:
    """points: (33, 2) normalised to the full frame."""
    points, visibility = np.asarray(points, float), np.asarray(visibility, float)
    hip = points[list(HIPS)].mean(0)
    spine = (points[list(SHOULDERS)].mean(0) - hip) * [aspect, 1]
    torso = max(float(np.linalg.norm(spine)), 1e-3)
    seen = points[visibility > 0.5]
    seen = seen if len(seen) else points
    wrists = [WRIST[hand]] if hand in WRIST else list(WRIST.values())  # an unknown hand: either
    lifts = [float((points[NOSE, 1] - points[w, 1]) / torso) for w in wrists if visibility[w] > 0.5]
    lift = max(lifts) if lifts else None
    return Person((float(hip[0]), float(hip[1])), torso, (*map(float, seen.min(0)), *map(float, seen.max(0))),
                  lift, float(visibility.mean()))


def distance(a, b, aspect: float) -> float:
    return float(np.hypot((a[0] - b[0]) * aspect, a[1] - b[1]))


def give_balls(poses: list, balls: list, aspect: float) -> list:
    """For each (points, visibility), the ball they hold or None. Each ball goes to the nearest person only."""
    held: list = [None] * len(poses)
    taken: dict = {}
    for ball in balls:
        best = None
        for k, (points, visibility) in enumerate(poses):
            points = np.asarray(points, float)
            chest = points[list(SHOULDERS)].mean(0)
            hip = points[list(HIPS)].mean(0)
            torso = max(distance(chest, hip, aspect), 1e-3)
            hands = [distance(points[w], ball, aspect) / torso for w in WRIST.values() if visibility[w] > 0.5]
            near = min(hands, default=np.inf)
            zone = (abs(ball[0] - chest[0]) * aspect <= TORSO_ZONE * torso
                    and chest[1] - TORSO_ZONE * torso <= ball[1] <= (chest[1] + hip[1]) / 2)
            if near <= WRIST_REACH or zone:
                rank = min(near, distance(chest, ball, aspect) / torso)
                if best is None or rank < best[0]:
                    best = (rank, k)
        if best and (best[1] not in taken or best[0] < taken[best[1]]):
            taken[best[1]], held[best[1]] = best[0], (float(ball[0]), float(ball[1]))
    return held


def iou(a, b) -> float:
    wide = min(a[2], b[2]) - max(a[0], b[0])
    high = min(a[3], b[3]) - max(a[1], b[1])
    if wide <= 0 or high <= 0:
        return 0.0
    both = wide * high
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def grow(box, share: float = BOX_PAD) -> tuple:
    """A box grown on every side by a share of its size, kept inside the frame."""
    w, h = box[2] - box[0], box[3] - box[1]
    return (max(box[0] - share * w, 0.0), max(box[1] - share * h, 0.0),
            min(box[2] + share * w, 1.0), min(box[3] + share * h, 1.0))


def match_box(last, boxes: list, aspect: float) -> int:
    """Index of the box that continues `last`, by overlap and centre distance, else -1."""
    best, found = 0.0, -1
    high = max(last[3] - last[1], 1e-3)
    centre = ((last[0] + last[2]) / 2, (last[1] + last[3]) / 2)
    for k, box in enumerate(boxes):
        away = distance(centre, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), aspect) / high
        overlap = iou(last, box)
        if (overlap > 0.1 or away < 0.35) and 0.5 <= (box[3] - box[1]) / high <= 2.0:
            score = overlap + max(0.0, 1.0 - away)
            if score > best:
                best, found = score, k
    return found


def ball_box(boxes: list, balls: list, aspect: float) -> int:
    """Index of the person box with a ball in its upper part (the one nearest its chest), else -1."""
    best = None
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        w, h = x1 - x0, y1 - y0
        for x, y in balls:
            if x0 - 0.15 * w <= x <= x1 + 0.15 * w and y0 - 0.15 * h <= y <= y0 + 0.6 * h:
                away = distance(((x0 + x1) / 2, y0 + 0.3 * h), (x, y), aspect) / max(h, 1e-3)
                if best is None or away < best[0]:
                    best = (away, k)
    return best[1] if best else -1


def box_tracks(frames: list, aspect: float) -> list[dict]:
    """Link detector boxes over time by overlap and centre distance. Returns [{frame index: (box, score)}].

    A track unseen for longer than COAST_S is finished.
    """
    tracks, alive = [], []  # alive: (track, last box, last time)
    for i, (t, people, _) in enumerate(frames):
        alive = [a for a in alive if t - a[2] <= COAST_S]
        boxes = [box for box, _ in people]
        pairs = []
        for k, (_, last, _) in enumerate(alive):
            j = match_box(last, boxes, aspect)
            if j >= 0:
                pairs.append((-iou(last, boxes[j]), k, j))
        used_tracks, used_boxes = set(), set()
        for _, k, j in sorted(pairs):
            if k not in used_tracks and j not in used_boxes:
                alive[k][0][i] = people[j]
                alive[k] = (alive[k][0], boxes[j], t)
                used_tracks.add(k)
                used_boxes.add(j)
        for j, found in enumerate(people):
            if j not in used_boxes:
                tracks.append({i: found})
                alive.append((tracks[-1], found[0], t))
    return tracks


def _rank(track: dict, seen: list, looks: int, frames: list, aspect: float) -> tuple:
    """How much a box track looks like the shooter's. seen: [(t, Person)] posed inside it.

    Taking the ball up decides. Otherwise size, raised up to five times by arms going above the head and
    three times by having a ball; a box that the sparse look (looks times) rarely found a body in, or that
    barely lasts, counts for little.
    """
    area = float(np.median([(b[2] - b[0]) * (b[3] - b[1]) * score for b, score in track.values()]))
    holds = sum(ball_box([box], frames[i][2], aspect) == 0 for i, (box, _) in track.items())
    weight = area * (1 + 2 * min(len(raises(seen)), 2)) * (3 if holds >= CLAIM_FRAMES else 1)
    weight *= max(len(seen) / max(looks, 1), 0.05)
    if frames[max(track)][0] - frames[min(track)][0] < MIN_TRACK_S:
        weight *= 0.1
    return ball_raises(seen, aspect), weight


def follow_boxes(frames: list, samples: list, aspect: float) -> list:
    """The shooter's person box in every frame, or None where nobody is to be posed.

    frames: [(t, people [(box, score)], balls [(x, y)])]. samples: [(frame index, t, [Person])], the
    sparse look. Boxes are linked into tracks, each ranked over its whole life; every frame takes the
    best track in view, coasting over its short misses. So a shooter is chosen before their first shot,
    and rebounders and bystanders are ignored while the shooter is in view.
    """
    tracks = box_tracks(frames, aspect)
    seen: list[list] = [[] for _ in tracks]
    for i, t, people in samples:
        for person_ in people:
            inside = [(iou(person_.box, track[i][0]), k) for k, track in enumerate(tracks)
                      if i in track and track[i][0][0] <= person_.hip[0] <= track[i][0][2]
                      and track[i][0][1] <= person_.hip[1] <= track[i][0][3]]
            if inside:
                seen[max(inside)[1]].append((t, person_))
    ranks = [_rank(track, seen[k], sum(min(track) <= i <= max(track) for i, _, _ in samples), frames, aspect)
             for k, track in enumerate(tracks)]
    out: list = [None] * len(frames)
    best: list = [None] * len(frames)
    for track, rank in zip(tracks, ranks):
        box = None
        for i in range(min(track), len(frames)):
            if i in track:
                box, seen_at = track[i][0], frames[i][0]
            elif frames[i][0] - seen_at > COAST_S:
                break
            if best[i] is None or rank > best[i]:
                out[i], best[i] = box, rank
    return out


def around(boxes: list) -> list:
    """Each box joined with its neighbours in time, then grown: a raised arm is not cut off by one tight frame."""
    out = []
    for i, box in enumerate(boxes):
        if box is None:
            out.append(None)
            continue
        near = [b for b in boxes[max(i - JOIN, 0):i + JOIN + 1] if b is not None and iou(b, box) > 0.2]
        out.append(grow((min(b[0] for b in near), min(b[1] for b in near),
                         max(b[2] for b in near), max(b[3] for b in near))))
    return out


def dedupe(people: list, aspect: float) -> list:
    """One entry per body: two overlapping boxes can find the same person twice."""
    kept = []
    for candidate in sorted(people, key=lambda p: -p.score):
        if all(distance(candidate.hip, other.hip, aspect) > 0.5 * max(candidate.torso, other.torso) for other in kept):
            kept.append(candidate)
    return kept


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
