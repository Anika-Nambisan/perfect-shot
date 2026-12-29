import numpy as np
import pytest

from app.events import detect, signals
from app.overlay import annotate, phases
from tests.synth import make_shots


@pytest.mark.parametrize("fps,noise", [(30, 0.0), (60, 0.0), (25, 0.01)])
def test_phase_labels_follow_the_body(fps, noise):
    seq, reps, _ = detect(make_shots(dips=(1.5, 5.0), fps=fps, noise=noise, seed=1))
    labels = phases(seq, reps, "right")
    knee = signals(seq, "right")["knee"]
    dip_knees = [knee[i] for i, label in enumerate(labels) if label == "DIP"]
    assert dip_knees and max(dip_knees) < 150  # never on straight legs
    for rep in reps:
        assert labels[rep.release] == "RELEASE"
        assert labels[rep.set_point] in ("SET", "RELEASE")
        assert all(labels[i] != "DIP" for i in range(rep.set_point, len(labels)) if seq.t[i] <= rep.t_release + 1)
    order = [label for i, label in enumerate(labels) if label and (i == 0 or labels[i - 1] != label)]
    assert order == ["DIP", "SET", "RELEASE", "FOLLOW-THROUGH"] * 2


def test_no_shot_means_no_phase():
    seq = make_shots()
    assert set(phases(seq, [], "right")) == {""}


def test_draws_on_the_original_picture():
    seq, reps, _ = detect(make_shots(dips=(1.5,)))
    frame = np.full((640, 360, 3), (40, 90, 200), np.uint8)
    out = annotate(frame, seq, reps[0].release, "right", signals(seq, "right"), "RELEASE", 1)
    assert out.shape == frame.shape
    corner = out[-20:, :20].reshape(-1, 3).mean(0)
    assert corner[2] > corner[1] > corner[0] and corner[2] < 200  # same picture, dimmed
