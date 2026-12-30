"""Who has the ball, on drawn frames."""
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import pose, tracking
from app.ball import held_ball

ASPECT = 16 / 9
ORANGE, SKIN, GREY = (30, 110, 220), (125, 172, 224), (90, 90, 90)  # BGR
TORSO = 80  # pixels in a 640 x 360 frame


def player(wrist=(330, 180), nose=(300, 90)):
    """(points, visibility) of someone at x=300 whose wrists are at `wrist`."""
    points = np.zeros((33, 2))
    points[:] = (300, 250)
    points[0], points[11], points[12], points[23], points[24] = nose, (290, 130), (310, 130), (290, 210), (310, 210)
    points[15] = points[16] = wrist
    return points / [640, 360], np.ones(33)


def frame(*shapes):
    out = np.full((360, 640, 3), GREY, np.uint8)
    for kind, *args in shapes:
        getattr(cv2, kind)(out, *args, -1)
    return out


def test_a_ball_at_the_wrist_is_found():
    found = held_ball(frame(("circle", (348, 172), 19, ORANGE)), *player())
    assert found == pytest.approx((348 / 640, 172 / 360), abs=0.01)
    seam = frame(("circle", (348, 172), 19, ORANGE), ("rectangle", (347, 150), (348, 195), (0, 0, 0)))
    assert held_ball(seam, *player()) is not None


@pytest.mark.parametrize("shapes", [
    [],
    [("rectangle", (260, 120), (420, 260), ORANGE)],   # an orange jersey, seats or a floor
    [("rectangle", (250, 168), (420, 182), ORANGE)],   # a rim or a sign's stripe
    [("circle", (336, 176), 9, ORANGE)],               # a hand
    [("circle", (348, 172), 19, SKIN)],                # pale skin
    [("circle", (420, 172), 19, ORANGE)],              # a ball, but not in these hands
])
def test_other_orange_things_are_not_a_ball(shapes):
    assert held_ball(frame(*shapes), *player()) is None


def test_no_ball_for_hidden_wrists_or_tiny_players():
    picture = frame(("circle", (348, 172), 19, ORANGE))
    points, vis = player()
    vis[[15, 16]] = 0.1
    assert held_ball(picture, points, vis) is None
    points, vis = player()
    assert held_ball(picture, points * 0.1, vis) is None


def body(x, lift, ball=None, torso=0.2):
    return tracking.Person((x, 0.6), torso, (x - 0.04, 0.2, x + 0.04, 0.95), lift, 1.0, ball)


def scene(ball_for=("shooter",), still=False):
    """A shooter dips and raises; a rebounder reaches higher, and more often."""
    out = []
    for i in range(12):
        t, phase = i / 3, i % 6
        shooter_lift = [-1.2, -0.4, 0.4, 0.7, -0.5, -1.0][phase]
        rebounder_lift = [-1.0, 0.3, 1.5, -1.0, 0.4, 1.6][phase]
        held = lambda x, lift: (x, 0.55 if still else 0.55 - 0.1 * lift)
        in_hands = "shooter" in ball_for and phase in (0, 1, 2)
        out.append((t, [
            body(0.25, shooter_lift, held(0.27, shooter_lift) if in_hands else None),
            # the rebounder only has the ball once their arms are up
            body(0.75, rebounder_lift,
                 held(0.77, rebounder_lift) if "rebounder" in ball_for and phase in (2, 5) else None),
        ]))
    return out


def test_the_ball_holder_beats_a_higher_reaching_rebounder():
    samples = scene(ball_for=("shooter", "rebounder"))
    track = tracking.choose(samples, ASPECT)
    assert all(p.hip[0] < 0.5 for _, p in track)
    assert tracking.confident(track, samples, ASPECT)


@pytest.mark.parametrize("samples", [scene(ball_for=()), scene(ball_for=("rebounder",)), scene(still=True)])
def test_weak_ball_evidence_changes_nothing(samples):
    assert all(p.hip[0] > 0.5 for _, p in tracking.choose(samples, ASPECT))  # the highest raise, as before


def test_two_people_taking_a_ball_up_is_ambiguous():
    tracks = tracking.link(scene(), ASPECT)
    holder = next(tr for tr in tracks if tr[0][1].hip[0] < 0.5)
    twin = [(t, body(0.75, p.lift, p.ball and (p.ball[0] + 0.5, p.ball[1]))) for t, p in holder]
    assert tracking.ball_holder([holder, twin], ASPECT) is None
    assert tracking.ball_holder([holder], ASPECT) is holder


def test_a_tap_still_wins_over_the_ball(monkeypatch):
    seen = {}
    monkeypatch.setattr(pose, "_follow_tap", lambda *a: seen.update(tap=a[3]) or ([(0.0, None)], 1.0))
    monkeypatch.setattr(pose, "_scout", lambda task: pytest.fail("looked for a shooter despite the tap"))
    monkeypatch.setattr(pose, "MODEL_PATH", Path(__file__))
    monkeypatch.setattr(pose.cv2, "VideoCapture", lambda path: type(
        "C", (), {"isOpened": lambda s: True, "get": lambda s, k: 30.0, "release": lambda s: None})())
    pose.extract_pose("x.mp4", lock=(0.7, 0.5, 0.0))
    assert seen["tap"] == (0.7, 0.5, 0.0)


def test_browser_ball_rules():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "--test", str(Path(__file__).parent / "ball.test.mjs")],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-3000:]
