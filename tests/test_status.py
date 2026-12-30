import pytest

from app import baseline as baselines
from app.coach import CUES
from app.status import JOINTS, METRIC_JOINT, joint_status


def assessment(fix=None, **deltas):
    return {"metrics": {k: {"delta": v} for k, v in deltas.items()}, "mechanics": {}, "fix": {"metric": fix}}


def test_everything_in_range():
    assert joint_status(assessment(elbow_release=0.0, knee_dip=0.0)) == dict.fromkeys(JOINTS, "good")


def test_fix_is_a_miss_and_others_drift():
    states = joint_status(assessment("elbow_release", elbow_release=-9.0, knee_dip=4.0, alignment=0.0))
    assert states == {"elbow": "miss", "knee": "drift", "trunk": "good", "arm": "good"}


def test_miss_wins_over_drift_on_the_same_joint():
    assert joint_status(assessment("knee_lag", knee_lag=0.1, knee_dip=4.0))["knee"] == "miss"


@pytest.mark.parametrize("key", CUES)
def test_every_coached_measurement_has_a_joint(key):
    assert METRIC_JOINT[key] in JOINTS


def test_every_baseline_measurement_has_a_joint():
    standards = baselines.load()
    assert set(standards["metrics"]) | set(standards["mechanics"]) <= set(METRIC_JOINT)
