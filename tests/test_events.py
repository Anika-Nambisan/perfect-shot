import pytest

from app.events import detect
from tests.synth import DIP_TO_RELEASE, make_shots


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("fps", [30, 60])
def test_dip_and_release_timing(hand, fps):
    _, reps, rejected = detect(make_shots(dips=(1.5,), hand=hand, fps=fps), hand)
    assert len(reps) == 1 and not rejected
    rep = reps[0]
    assert rep.t_dip == pytest.approx(1.5, abs=0.1)
    assert rep.t_release == pytest.approx(1.5 + DIP_TO_RELEASE, abs=0.1)
    assert rep.t_dip < rep.t_set < rep.t_release


def test_noise_tolerance():
    for seed in range(5):
        _, reps, _ = detect(make_shots(dips=(1.5,), noise=0.012, seed=seed))
        assert len(reps) == 1
        assert reps[0].t_release == pytest.approx(1.5 + DIP_TO_RELEASE, abs=0.12)


def test_counts_multiple_reps():
    _, reps, _ = detect(make_shots(dips=(1.5, 5.0, 8.5, 12.0)))
    assert [r.number for r in reps] == [1, 2, 3, 4]


def test_cooldown_ignores_a_second_raise():
    _, reps, _ = detect(make_shots(dips=(1.5, 3.5)))
    assert len(reps) == 1


def test_arm_that_never_extends_is_not_a_shot():
    _, reps, _ = detect(make_shots(release_elbow=110, dips=(1.5,)))
    assert not reps


def test_wrong_hand_finds_nothing():
    _, reps, _ = detect(make_shots(dips=(1.5,), hand="right"), "left")
    assert not reps


def test_hidden_feet_are_rejected_with_reason():
    seq = make_shots(dips=(1.5,))
    seq.vis[:, [27, 28]] = 0.1
    _, reps, rejected = detect(seq)
    assert not reps and "feet" in rejected[0].reason


def test_short_tracking_gap_is_bridged():
    seq = make_shots(dips=(1.5,))
    gap = (seq.t > 2.0) & (seq.t < 2.12)
    seq.valid[gap], seq.world[gap], seq.vis[gap] = False, 0, 0
    _, reps, _ = detect(seq)
    assert len(reps) == 1


def test_no_person():
    seq = make_shots()
    seq.valid[:] = False
    assert detect(seq)[1] == []


@pytest.mark.parametrize("knee", [175, 165])
def test_arm_motion_without_leg_drive_is_not_a_shot(knee):
    """A catch, a pump fake from standing, or showing the motion."""
    _, reps, rejected = detect(make_shots(dips=(1.5,), dip_knee=knee))
    assert not reps and "leg drive" in rejected[0].reason


def test_shallow_dip_still_counts():
    _, reps, _ = detect(make_shots(dips=(1.5,), dip_knee=140))
    assert len(reps) == 1


def test_a_jump_counts_even_with_straight_knees():
    _, reps, _ = detect(make_shots(dips=(1.5,), dip_knee=165, hop=[(1.9, 0.0), (2.15, 0.2), (2.5, 0.0)]))
    assert len(reps) == 1


def test_a_shot_right_after_a_catch_counts():
    catch = make_shots(dips=(1.5,), dip_knee=175)
    seq = make_shots(dips=(1.5, 3.5))
    first = seq.t < 2.9
    for name in ("world", "image"):
        getattr(seq, name)[first] = getattr(catch, name)[: first.sum()]
    # the shot releases within the cooldown of the catch
    _, reps, rejected = detect(seq)
    assert len(reps) == 1 and reps[0].t_release > 3.5 and len(rejected) == 1
