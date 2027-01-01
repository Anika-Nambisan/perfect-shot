"""Follow one chosen person through keyframe detections, and never hand the lock to someone else.

Everyone in view is tracked at once (constant-velocity Kalman prediction, one-to-one assignment), so a
defender who crosses the shooter is claimed by their own track. Clothing colour settles what position
cannot: who is who when two boxes overlap, and who the shooter is after being lost.
Pure numpy. static/live/trajectory.mjs applies the same rules in the browser.
Positions are normalised 0..1; distances are in frame heights.
"""
import numpy as np

from .tracking import box_tracks, iou, rank

BINS = 4                 # per colour channel
SHORTS = 0.7             # shorts tell players apart more than shirts: practice shirts are often all dark
LOOK_MATCH = 0.50        # clothing this different (0 same, 1 nothing alike) is someone else
LOOK_REFIND = 0.36       # stricter, to pick the shooter up again away from where they were expected
LOOK_WEIGHT = 2.0
LOOK_LEARN = 0.2         # share of a clear sighting blended into the remembered clothing
COAST_S = 1.0            # a person unseen longer than this is lost
GLIDE_S = 0.5            # their velocity carries the prediction this long (a brief occlusion), then it waits
# A box is filled in across a gap between sightings, and kept just after or before one, for this long:
ALONE = (2.0, 1.0, 1.0)  # with nobody else in view, a miss is only the detector's
CROWDED = (1.0, 0.5, 0.25)  # with others there it may be a crossing: brief, and less still before a return
HEADROOM = 0.15          # box heights added on top: arms go up faster than keyframes come
REACH = 0.6              # box heights a sighting may be from the prediction, growing while unseen
SIZE_RANGE = (0.6, 1.6)  # sighting height over predicted height
MARGIN = 0.06            # a re-found shooter must look this much more like themselves than anyone else
CANDIDATES = 12          # stretches of boxes tried as the shooter when nobody tapped
CLEAR = 0.15             # overlap with anyone else below this is a clear sighting


def look(frame: np.ndarray, box) -> np.ndarray:
    """Colour histograms of the shirt and the shorts inside a person box."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = box
    parts = []
    for top, bottom in ((0.18, 0.48), (0.48, 0.72)):
        part = frame[int((y0 + top * (y1 - y0)) * height):int((y0 + bottom * (y1 - y0)) * height) + 1,
                     int((x0 + 0.25 * (x1 - x0)) * width):int((x0 + 0.75 * (x1 - x0)) * width) + 1]
        index = (part.reshape(-1, 3) // (256 // BINS)) @ [BINS * BINS, BINS, 1]
        counts = np.bincount(index, minlength=BINS ** 3).astype(float)
        parts.append(counts / max(counts.sum(), 1.0))
    return np.concatenate(parts)


def unlike(a: np.ndarray, b: np.ndarray) -> float:
    """0 for the same clothing, 1 for nothing in common."""
    shirt, shorts = (1.0 - np.sqrt(a[part] * b[part]).sum() for part in (slice(BINS ** 3), slice(BINS ** 3, None)))
    return float((1 - SHORTS) * shirt + SHORTS * shorts)


def assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """Hungarian algorithm: the row/column pairs of least total cost."""
    if not cost.size:
        return []
    flipped = cost.shape[0] > cost.shape[1]
    a = cost.T if flipped else cost
    n, m = a.shape
    u, v, owner, way = np.zeros(n + 1), np.zeros(m + 1), np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        owner[0], j0 = i, 0
        low, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while owner[j0]:
            used[j0] = True
            i0, delta, j1 = owner[j0], np.inf, 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                reduced = a[i0 - 1, j - 1] - u[i0] - v[j]
                if reduced < low[j]:
                    low[j], way[j] = reduced, j0
                if low[j] < delta:
                    delta, j1 = low[j], j
            u[owner[used]] += delta
            v[used] -= delta
            low[~used] -= delta
            j0 = j1
        while j0:
            owner[j0] = owner[way[j0]]
            j0 = way[j0]
    pairs = [(owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j]]
    return [(int(c), int(r)) if flipped else (int(r), int(c)) for r, c in pairs]


def _state(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]])


def _box(state) -> tuple:
    x, y, w, h = state[:4]
    return (max(x - w / 2, 0.0), max(y - h / 2, 0.0), min(x + w / 2, 1.0), min(y + h / 2, 1.0))


class Track:
    """A constant-velocity Kalman filter on a person box, each of x, y, width and height on its own."""

    def __init__(self, t: float, box, colours):
        self.x = _state(box)
        self.v = np.zeros(4)
        self.p = np.tile([[0.002, 0.0], [0.0, 0.05]], (4, 1, 1))
        self.t = self.seen = t
        self.colours = self.first = colours

    def predict(self, t: float) -> tuple:
        dt = t - self.t
        self.t = t
        # no further than the glide: players turn back, and a straight line runs away from them
        glide = max(min(t, self.seen + GLIDE_S) - (t - dt), 0.0)
        self.x = self.x + self.v * glide
        self.x[2:] = np.maximum(self.x[2:], 0.02)
        step = np.array([[1.0, dt], [0.0, 1.0]])
        noise = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * 0.05
        self.p = step @ self.p @ step.T + noise
        return _box(self.x)

    def update(self, box, colours, clear: bool) -> None:
        residual = _state(box) - self.x
        gain = self.p[:, :, 0] / (self.p[:, 0, 0] + 0.001)[:, None]
        self.x = self.x + gain[:, 0] * residual
        self.v = self.v + gain[:, 1] * residual
        self.p = self.p - gain[:, :, None] * self.p[:, 0, None, :]
        self.seen = self.t
        if clear:  # never learn the clothes of someone passing in front
            self.colours = (1 - LOOK_LEARN) * self.colours + LOOK_LEARN * colours


def _cost(track: Track, predicted, box, colours, aspect: float) -> float | None:
    """How badly a sighting fits a track, or None when it cannot be that person."""
    high = max(predicted[3] - predicted[1], 1e-3)
    (px, py), (bx, by) = _state(predicted)[:2], _state(box)[:2]
    away = float(np.hypot((px - bx) * aspect, py - by)) / high
    size = (box[3] - box[1]) / high
    different = unlike(track.colours, colours)
    unseen = track.t - track.seen
    if different > LOOK_MATCH or not SIZE_RANGE[0] <= size <= SIZE_RANGE[1]:
        return None
    if iou(predicted, box) < 0.1 and away > REACH * (1 + 2 * min(unseen, COAST_S)):
        return None
    return (1 - iou(predicted, box)) + away + LOOK_WEIGHT * different


def _walk(keys: list, order: range, start: int, chosen: int, aspect: float) -> dict:
    t, boxes, looks = keys[start]
    shooter = Track(t, boxes[chosen], looks[chosen])
    others = [Track(t, box, colours) for k, (box, colours) in enumerate(zip(boxes, looks)) if k != chosen]
    found = {start: boxes[chosen]}
    for i in order:
        t, boxes, looks = keys[i]
        tracks = [shooter] + [o for o in others if abs(t - o.seen) <= COAST_S]
        # walking backwards, time is mirrored so that the filter always moves forward
        clock = t if order.step > 0 else 2 * keys[start][0] - t
        predicted = [track.predict(clock) for track in tracks]
        taken = None
        if clock - shooter.seen > COAST_S:
            # lost where expected (or the camera cut away): only their own clothes bring them back, and
            # they are looked for first so that a newcomer's track cannot claim them
            like = sorted((min(unlike(shooter.colours, seen), unlike(shooter.first, seen)), c)
                          for c, seen in enumerate(looks))
            if like and like[0][0] <= LOOK_REFIND and (len(like) == 1 or like[1][0] - like[0][0] >= MARGIN):
                taken = like[0][1]
                shooter.x, shooter.v[:] = _state(boxes[taken]), 0.0
                predicted[0] = boxes[taken]
        costs = [[None if c == taken else _cost(track, where, box, colours, aspect)
                  for c, (box, colours) in enumerate(zip(boxes, looks))]
                 for track, where in zip(tracks, predicted)]
        if clock - shooter.seen > COAST_S:
            costs[0] = [None] * len(boxes)  # no guessing by position once lost
        matrix = np.array([[1e6 if c is None else c for c in row] for row in costs]).reshape(len(tracks), len(boxes))
        pairs = [(r, c) for r, c in assign(matrix) if costs[r][c] is not None]
        if taken is not None:
            pairs.append((0, taken))
        for r, c in pairs:
            clear = all(iou(boxes[c], other) < CLEAR for k, other in enumerate(boxes) if k != c)
            tracks[r].update(boxes[c], looks[c], clear)
            if r == 0:
                found[i] = boxes[c]
        used = {c for _, c in pairs}
        others += [Track(clock, boxes[c], looks[c]) for c in range(len(boxes)) if c not in used]
    return found


def follow(keys: list, start: int, chosen: int, aspect: float) -> dict:
    """keys: [(t, [box], [look])] per keyframe. The person is keys[start] box number `chosen`.

    Returns {keyframe index: their box}; keyframes where they were not found are left out.
    """
    forward = _walk(keys, range(start + 1, len(keys), 1), start, chosen, aspect)
    backward = _walk(keys, range(start - 1, -1, -1), start, chosen, aspect)
    return {**backward, **forward}


def choose(frames: list, keys: list, samples: list, aspect: float) -> dict:
    """The shooter when nobody tapped, as follow() gives them: {keyframe index: box}.

    frames: [(t, people [(box, score)], balls)] and keys: [(t, boxes, looks)] for the same keyframes;
    samples: [(keyframe index, t, [Person])]. Each long enough stretch of boxes is followed through the
    whole clip, and the people found that way are compared, not the stretches.
    """
    tracks = box_tracks(frames, aspect)
    size = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    tracks.sort(key=lambda track: -sum(size(box) for box, _ in track.values()))
    best, chosen = None, {}
    for track in tracks[:CANDIDATES]:
        alone = [k for k in track if all(iou(track[k][0], box) < CLEAR or box == track[k][0] for box in keys[k][1])]
        start = max(alone or track, key=lambda k: size(track[k][0]))
        got = follow(keys, start, keys[start][1].index(track[start][0]), aspect)
        sightings = {k: (box, frames[k][1][keys[k][1].index(box)][1]) for k, box in got.items()}
        seen = [(t, person) for k, t, people in samples if k in got for person in people
                if got[k][0] <= person.hip[0] <= got[k][2] and got[k][1] <= person.hip[1] <= got[k][3]
                and iou(person.box, got[k]) > 0.3]
        score = rank(sightings, seen, sum(k in got for k, _, _ in samples), frames, aspect)
        if best is None or score > best:
            best, chosen = score, got
    return chosen


def between(found: dict, indices: list, times: list, others=()) -> list:
    """The box in every frame: interpolated between sightings, held briefly past them, else None.

    found: {keyframe: box}; indices: the frame number of each keyframe; others: the times of keyframes
    that show someone who was not taken for the shooter.
    """
    out: list = [None] * len(times)
    seen = sorted((indices[k], box) for k, box in found.items())

    def limits(start: float, end: float) -> tuple:
        return CROWDED if any(start <= t <= end for t in others) else ALONE

    for (a, first), (b, second) in zip(seen, seen[1:]):
        if times[b] - times[a] <= limits(times[a], times[b])[0]:
            for i in range(a, b + 1):
                share = (i - a) / max(b - a, 1)
                x0, y0, x1, y1 = ((1 - share) * p + share * q for p, q in zip(first, second))
                out[i] = (x0, min(first[1], second[1]), x1, max(first[3], second[3]))  # arms may be up
    for i, t in enumerate(times):
        if out[i] is None and seen:
            j, box = min(seen, key=lambda s: abs(times[s[0]] - t))
            after = t >= times[j]
            if abs(times[j] - t) <= limits(min(t, times[j]), max(t, times[j]))[1 if after else 2]:
                out[i] = box
    return [box and (box[0], max(box[1] - HEADROOM * (box[3] - box[1]), 0.0), box[2], box[3]) for box in out]


def under_tap(boxes: list, tap) -> int:
    """The box a tap means: tap is (x, y, t) or (x, y, t, x0, y0, x1, y1) with the box that was tapped."""
    if len(tap) == 7:
        overlaps = [(iou(box, tap[3:]), k) for k, box in enumerate(boxes)]
        if overlaps and max(overlaps)[0] >= 0.3:
            return max(overlaps)[1]
    x, y = tap[0], tap[1]
    inside = [((box[2] - box[0]) * (box[3] - box[1]), k) for k, box in enumerate(boxes)
              if box[0] <= x <= box[2] and box[1] <= y <= box[3]]
    return min(inside)[1] if inside else -1
