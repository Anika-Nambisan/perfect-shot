"""Who has the ball and which person box is posed. No models and no network: detections are made up."""
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import detect, pose, tracking

ASPECT = 16 / 9


def player(x=0.3, wrist=(0.33, 0.45)):
    """(points, visibility) of someone standing at x with both wrists at `wrist`."""
    points = np.full((33, 2), (x, 0.65))
    points[0] = (x, 0.25)
    points[[11, 12]], points[[23, 24]] = (x, 0.35), (x, 0.57)
    points[[15, 16]] = wrist
    return points, np.ones(33)


@pytest.mark.parametrize("ball, held", [
    ((0.35, 0.44), True),    # at the wrist
    ((0.30, 0.36), True),    # against the chest, away from the hands
    ((0.33, 0.72), False),   # on the floor
    ((0.60, 0.40), False),   # in the air, out of reach
])
def test_a_ball_at_the_wrists_or_chest_is_held(ball, held):
    found = tracking.give_balls([player(wrist=(0.33, 0.45))], [ball], ASPECT)
    assert found == [ball if held else None]


def test_each_ball_goes_to_the_nearest_person_only():
    assert tracking.give_balls([player(0.30), player(0.34, (0.37, 0.45))], [(0.375, 0.45)], ASPECT) == [
        None, (0.375, 0.45)]


def box(x, y=0.6, w=0.1, h=0.5):
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def court(frames, balls=lambda i: [], gone=(), posed=True):
    """(frames, samples): a shooter drifting right and a bigger bystander, undetected in the `gone` frames."""
    rows, samples = [], []
    for i in range(frames):
        people = [(box(0.75, h=0.7, w=0.14), 0.9)]
        if i not in gone:
            people.append((box(0.25 + 0.002 * i), 0.8))
        rows.append((i / 15, people, balls(i)))
        if posed and i % 3 == 0:
            samples.append((i, i / 15, [tracking.Person((middle(b), 0.6), 0.15, b, -1.0) for b, _ in people]))
    return rows, samples


def middle(b):
    return (b[0] + b[2]) / 2


def posed_boxes(frames, samples):
    """The box posed in each frame when nobody tapped; everyone keeps their own colours by where they are."""
    colour = lambda b: np.eye(128)[[int(middle(b) > 0.5), 64 + int(middle(b) > 0.5)]].sum(0)
    rows = [(i, t, people, balls, [colour(b) for b, _ in people]) for i, (t, people, balls) in enumerate(frames)]
    return pose._plan(rows, samples, [t for t, _, _ in frames], ASPECT)["boxes"]


def test_the_ball_outweighs_size_and_a_miss_is_bridged():
    held = lambda i: [(0.25 + 0.002 * i, 0.5)] if i < 4 else []
    got = posed_boxes(*court(30, held, gone=range(10, 16)))
    assert all(middle(b) < 0.4 for b in got)  # never the bigger bystander, also while undetected


def test_no_ball_and_no_raise_takes_the_biggest_and_a_long_loss_gives_up():
    assert middle(posed_boxes(*court(15))[0]) > 0.6
    frames, samples = court(60)
    got = posed_boxes([(t, p if t < 1 else [], b) for t, p, b in frames], samples)
    assert got[10] is not None and got[-1] is None


def test_posed_box_is_grown_by_15_percent_and_joined_with_neighbours():
    assert tracking.grow((0.4, 0.4, 0.6, 0.8)) == pytest.approx((0.37, 0.34, 0.63, 0.86))
    taller = (0.4, 0.3, 0.6, 0.8)  # the next frame has the arm up
    assert tracking.around([(0.4, 0.4, 0.6, 0.8), taller, None])[0] == pytest.approx(tracking.grow(taller))


def test_everything_outside_the_box_is_blank():
    frame = np.full((100, 200, 3), 200, np.uint8)
    part, covered = pose._blank_outside(frame, (0.25, 0.2, 0.5, 0.8), (0.0, 0.0, 0.75, 1.0))
    assert part.shape == (100, 150, 3) and covered == (0.0, 0.0, 0.75, 1.0)
    assert part[20:80, 50:100].min() == 200 and part.sum() == 200 * 60 * 50 * 3


def test_no_person_box_means_no_pose(monkeypatch):
    class Never:
        def __init__(self, *args):
            pass

        def __call__(self, *args):
            pytest.fail("posed bare background")

        def close(self):
            pass

    class Frames(list):
        def close(self):
            pass

    monkeypatch.setattr(pose, "_Tracker", Never)
    monkeypatch.setattr(pose, "read_frames",
                        lambda *a: Frames((i / 15, np.zeros((90, 160, 3), np.uint8)) for i in range(3)))
    monkeypatch.setattr(pose, "_model", lambda *a: __import__("contextlib").nullcontext())
    plan = {"boxes": [None] * 3, "windows": [None] * 3}
    task = {"first": 0, "last": None, "plan": plan, "path": "x", "start": None, "end": None}
    assert [found for _, found in pose._follow(task)] == [None] * 3


def test_detector_output_is_filtered_by_class_and_score():
    def found(name, score, x, y, w, h):
        return SimpleNamespace(categories=[SimpleNamespace(category_name=name, score=score)],
                               bounding_box=SimpleNamespace(origin_x=x, origin_y=y, width=w, height=h))

    rows = [found("person", 0.9, -5, 10, 55, 80), found("person", 0.1, 0, 0, 9, 9),
            found("sports ball", 0.5, 90, 40, 20, 20), found("chair", 0.9, 0, 0, 9, 9)]
    people, balls = detect.detect(SimpleNamespace(detect=lambda image: SimpleNamespace(detections=rows)),
                                  np.zeros((100, 200, 3), np.uint8))
    assert people == [((0.0, 0.1, 0.25, 0.9), 0.9)] and balls == [pytest.approx((0.5, 0.5))]


def body(x, lift, ball=None, torso=0.2):  # a Person
    return tracking.Person((x, 0.6), torso, (x - 0.04, 0.2, x + 0.04, 0.95), lift, 1.0, ball)


def rebound(ball_for=("shooter",), still=False):
    """(frames, samples): a shooter dips and raises; a nearer, bigger rebounder reaches higher and more often."""
    frames, samples = [], []
    for i in range(12):
        t, phase = i / 3, i % 6
        shooter_lift = [-1.2, -0.4, 0.4, 0.7, -0.5, -1.0][phase]
        rebounder_lift = [-1.0, 0.3, 1.5, -1.0, 0.4, 1.6][phase]
        held = lambda x, lift: (x, 0.55 if still else 0.55 - 0.1 * lift)
        in_hands = "shooter" in ball_for and phase in (0, 1, 2)
        people = [
            body(0.25, shooter_lift, held(0.27, shooter_lift) if in_hands else None),
            # the rebounder only has the ball once their arms are up
            body(0.75, rebounder_lift,
                 held(0.77, rebounder_lift) if "rebounder" in ball_for and phase in (2, 5) else None, torso=0.22),
        ]
        frames.append((t, [(p.box, 0.9) for p in people], []))
        samples.append((i, t, people))
    return frames, samples


def test_the_ball_holder_beats_a_higher_reaching_rebounder():
    got = posed_boxes(*rebound(ball_for=("shooter", "rebounder")))
    assert all(middle(b) < 0.5 for b in got)


@pytest.mark.parametrize("options", [{"ball_for": ()}, {"ball_for": ("rebounder",)}, {"still": True}])
def test_weak_ball_evidence_leaves_size_and_arms_to_decide(options):
    assert all(middle(b) > 0.5 for b in posed_boxes(*rebound(**options)))


def test_a_tap_still_wins_over_the_ball():
    frames, samples = rebound(ball_for=("shooter",))
    colour = lambda b: np.eye(128)[[int(middle(b) > 0.5), 64 + int(middle(b) > 0.5)]].sum(0)
    rows = [(i, t, people, balls, [colour(b) for b, _ in people]) for i, (t, people, balls) in enumerate(frames)]
    got = pose._plan(rows, samples, [t for t, _, _ in frames], ASPECT, (0.75, 0.5, 0.0))["boxes"]
    assert all(middle(b) > 0.5 for b in got)
    assert pose._plan(rows, samples, [t for t, _, _ in frames], ASPECT, (0.5, 0.05, 0.0)) is None  # nobody there



def test_browser_detection_rules():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "--test", str(Path(__file__).parent / "detect.test.mjs")],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-3000:]
