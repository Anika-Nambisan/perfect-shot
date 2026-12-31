import copy

import pytest

from app import baseline
from app.events import detect
from app.metrics import METRIC_KEYS, rep_metrics
from tests.synth import make_shots


def measure(seq, hand="right"):
    clean, reps, _ = detect(seq, hand)
    return rep_metrics(clean, reps[0], hand)


def test_known_angles():
    m = measure(make_shots(dips=(1.5,), release_elbow=170, dip_knee=105))
    assert m["elbow_release"] == pytest.approx(167, abs=6)
    assert m["knee_dip"] == pytest.approx(105, abs=4)
    assert m["alignment"] == pytest.approx(0, abs=1)
    assert m["dip_to_release"] == pytest.approx(0.65, abs=0.12)
    assert 1.6 < m["release_height"] < 2.4


def test_body_size_does_not_change_metrics():
    small, big = make_shots(dips=(1.5,)), make_shots(dips=(1.5,))
    big.world *= 1.3
    a, b = measure(small), measure(big)
    assert all(a[k] == pytest.approx(b[k], abs=0.01) for k in METRIC_KEYS)


def test_rotating_the_scene_does_not_change_metrics():
    """A tilted or turned phone rotates world coordinates; measurements must not move."""
    import numpy as np
    seq, turned = make_shots(dips=(1.5,)), make_shots(dips=(1.5,))
    c, s = np.cos(0.5), np.sin(0.5)
    turned.world = turned.world @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    turned.world = turned.world @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    a, b = measure(seq), measure(turned)
    assert all(a[k] == pytest.approx(b[k], abs=0.01) for k in METRIC_KEYS)


INSIDE = {"elbow_release": 170, "knee_dip": 108, "alignment": 5, "release_height": 2.0, "dip_to_release": 0.6}


def test_score_and_deltas():
    std = baseline.load()
    perfect = baseline.compare(INSIDE, "45", std)
    assert baseline.similarity(perfect) == 100 and all(r["delta"] == 0 for r in perfect.values())
    bad = baseline.compare({**INSIDE, "elbow_release": 130}, "45", std)
    assert bad["elbow_release"]["delta"] == -25 and baseline.similarity(bad) < 90


def test_benchmarks_shift_windows_gradually_and_replace():
    std = copy.deepcopy(baseline.load())
    std["benchmarks"] = {"45": {}, "front": {}}
    fast = {**INSIDE, "dip_to_release": 0.3}
    baseline.add_benchmark(std, "45", "clip", [fast])
    low_one = std["windows"]["45"]["dip_to_release"][0]
    baseline.add_benchmark(std, "45", "clip", [fast] * 30)
    low_many = std["windows"]["45"]["dip_to_release"][0]
    assert 0.2 < low_many < low_one < 0.4
    assert len(std["benchmarks"]["45"]["clip"]) == 30
    assert std["windows"]["front"] == std["base_windows"]["front"]
    assert std["windows"]["45"]["elbow_release"][1] <= 180


def simulated(**changes):
    from app.synthetic import Shot, _smooth_uniform, trajectory
    hand, angle = changes.pop("hand", "right"), changes.pop("angle", "45")
    return _smooth_uniform(trajectory(Shot(**changes), hand=hand, angle=angle))


@pytest.mark.parametrize("hold,expected", [(1.0, 0.5), (0.2, 0.3)])
def test_follow_through_hold_lasts_until_the_arm_comes_down_up_to_the_cap(hold, expected):
    # the arm takes a moment to come down, so it stays "up" slightly longer than `hold`
    assert measure(simulated(hold=hold))["follow_through_hold"] == pytest.approx(expected, abs=0.1)


def test_follow_through_hold_is_unknown_when_the_video_ends_first():
    import numpy as np

    from app.pose import PoseSequence
    seq = simulated()
    _, reps, _ = detect(seq)
    keep = seq.t <= reps[0].t_release + 0.25
    cut = PoseSequence(seq.t[keep], seq.world[keep], seq.image[keep], seq.vis[keep], seq.valid[keep])
    assert np.isnan(measure(cut)["follow_through_hold"])


def test_drive_ratio_is_the_same_for_either_hand_and_any_camera():
    ratios = [measure(simulated(hand=hand, angle=angle), hand)["drive_ratio"]
              for hand in ("right", "left") for angle in ("front", "45", "90")]
    assert ratios == pytest.approx([ratios[0]] * 6, abs=0.01)


def test_drive_ratio_separates_flat_pushes_from_high_arcs():
    flat = measure(simulated(set_elevation=100, release_elevation=112))["drive_ratio"]
    high = measure(simulated(set_elevation=120, release_elevation=160))["drive_ratio"]
    assert flat < high


def test_a_still_wrist_has_no_drive_ratio():
    import numpy as np

    from app.metrics import drive_ratio
    seq = simulated()
    seq.world[:] = seq.world[0]
    assert np.isnan(drive_ratio(seq, 10, 30, "right"))
