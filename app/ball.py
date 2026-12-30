"""Is someone holding a basketball? An orange, ball-sized, roughly round blob next to a wrist.

A heuristic, not a detector: jerseys, seats, signs and floors are orange too, but they are too big,
too long or too thin. static/live/ball.mjs applies the same rules in the browser. Sizes are in torso
lengths (shoulder to hip), so they hold at any distance.
"""
import cv2
import numpy as np

SIZE = 24                  # pixels a torso is scaled to before looking
MIN_TORSO_PX = 12          # a smaller player's ball is a few pixels: no evidence
REACH = 1.1                # half-width of the look around a wrist
NEAR = 0.65                # the ball's centre is at most this far from the wrist
SMALLEST, LARGEST = 0.45, 0.85  # width and height of the ball; hands come out smaller
MAX_STRETCH = 1.7
MIN_FILL = 0.45            # share of its box that a blob covers (a disc covers 0.79)
HEAD = 0.3                 # skin around the nose is left out


def orange_mask(bgr: np.ndarray) -> np.ndarray:
    b, g, r = (bgr[..., k].astype(np.int32) for k in range(3))
    spread = r - np.minimum(g, b)
    # hue 5..40 degrees, with red the strongest and at least half saturated (skin mostly is not)
    hue = (12 * (g - b) >= spread) & (3 * (g - b) <= 2 * spread)
    return (r >= 70) & (r >= g) & (g >= b) & (2 * spread >= r) & hue


def _near_wrist(frame, wrist, nose, torso: float):
    """(x, y) pixels of a ball next to this wrist, or None."""
    half = int(round(REACH * SIZE))
    step = torso / SIZE  # frame pixels per pixel looked at
    matrix = np.float32([[step, 0, wrist[0] - half * step], [0, step, wrist[1] - half * step]])
    patch = cv2.warpAffine(frame, matrix, (2 * half + 1, 2 * half + 1),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    mask = orange_mask(patch).astype(np.uint8)
    if nose is not None:
        head = (nose - wrist) / step + half
        cv2.circle(mask, (int(round(head[0])), int(round(head[1]))), int(round(HEAD * SIZE)), 0, -1)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))  # seams and fingers split a ball
    count, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for k in range(1, count):
        x, y, w, h, area = stats[k]
        if x == 0 or y == 0 or x + w > 2 * half or y + h > 2 * half:
            continue  # runs out of view: something bigger than a ball
        if not (SMALLEST * SIZE <= min(w, h) and max(w, h) <= LARGEST * SIZE):
            continue
        if max(w, h) > MAX_STRETCH * min(w, h) or area < MIN_FILL * w * h:
            continue
        if np.hypot(*(centres[k] - half)) <= NEAR * SIZE:
            return wrist + (centres[k] - half) * step
    return None


def held_ball(frame: np.ndarray, points: np.ndarray, visibility: np.ndarray) -> tuple | None:
    """Normalised (x, y) of a ball in this person's hands, or None.

    points: (33, 2) normalised to the frame.
    """
    height, width = frame.shape[:2]
    pixels = np.asarray(points, float) * [width, height]
    torso = float(np.linalg.norm(pixels[[11, 12]].mean(0) - pixels[[23, 24]].mean(0)))
    if torso < MIN_TORSO_PX:
        return None
    nose = pixels[0] if visibility[0] > 0.5 else None
    for wrist in (16, 15):
        if visibility[wrist] > 0.5:
            found = _near_wrist(frame, pixels[wrist], nose, torso)
            if found is not None:
                return float(found[0] / width), float(found[1] / height)
    return None
