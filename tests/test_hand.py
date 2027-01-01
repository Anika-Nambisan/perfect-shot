"""Telling the shooting hand for each shot (pick_hand in app/events.py and static/live/detector.mjs)."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from app import labels, overlay, realdata
from app.events import UNSURE_HAND, detect, signals
from app.pose import PoseSequence
from tests.synth import make_shots
from tests.test_live import CLIP, RUNNER, client, frames, live, payload, server  # noqa: F401

ARM = {"right": [14, 16], "left": [13, 15]}  # elbow, wrist


def two_handed(hand, **kwargs):
    """The guide arm goes up with the shooting arm, ending lower and less straight."""
    shot = make_shots(dips=(1.5,), hand=hand, **kwargs)
    other = "left" if hand == "right" else "right"
    guide = make_shots(dips=(1.5,), hand=other, release_elbow=150, **kwargs)
    for joint, drop in zip(ARM[other], (0.03, 0.08)):
        shot.world[:, joint] = guide.world[:, joint] + [0, drop, 0]
        shot.image[:, joint] = guide.image[:, joint] + [0, drop * 0.3]
    return shot


def joined(*parts):
    offsets = np.cumsum([0] + [p.t[-1] + 1 / 30 for p in parts[:-1]])
    return PoseSequence(np.concatenate([p.t + o for p, o in zip(parts, offsets)]),
                        *[np.concatenate([getattr(p, k) for p in parts]) for k in ("world", "image", "vis", "valid")])


def found(seq):
    return [e["hand"] for e in live(seq, "auto") if e["status"] == "rep"]


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("build", [lambda hand: make_shots(dips=(1.5,), hand=hand), two_handed])
def test_one_shot_with_the_right_hand_named(hand, build):
    seq = build(hand=hand)
    _, reps, _ = detect(seq, "auto")
    assert [r.hand for r in reps] == [hand] == found(seq)


def test_hands_are_told_shot_by_shot_and_drawn_so():
    seq = joined(two_handed("right"), two_handed("left"))
    clean, reps, _ = detect(seq, "auto")
    assert [r.hand for r in reps] == ["right", "left"] == found(seq)
    owner = overlay.rep_spans(clean, reps, overlay.phases(clean, reps, "auto"))
    hands = overlay.frame_hands(reps, owner, "auto")
    assert hands[reps[0].release] == "right" and hands[reps[1].release] == "left"

    node = shutil.which("node")
    script = ("import { readFileSync } from 'node:fs';"
              f"import {{ smooth }} from '{(RUNNER.parent.parent / 'static/live/detector.mjs').as_uri()}';"
              f"import {{ readouts }} from '{(RUNNER.parent.parent / 'static/device.mjs').as_uri()}';"
              "const { frames, reps } = JSON.parse(readFileSync(0, 'utf8'));"
              "console.log(JSON.stringify(readouts(smooth(frames), reps, 'auto')));")
    marks = [{"tDip": r.t_dip, "tSet": r.t_set, "tRelease": r.t_release, "hand": r.hand} for r in reps]
    out = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True,
                         input=json.dumps({"reps": marks, "frames": frames(seq)}))
    shown = json.loads(out.stdout)
    assert [s["hand"] for s in shown] == hands
    assert [s["phase"] for s in shown] == overlay.phases(clean, reps, "auto")
    for rep in reps:
        assert shown[rep.release]["elbow"] == pytest.approx(signals(clean, rep.hand)["elbow"][rep.release], abs=0.5)


def test_the_cooldown_and_leg_drive_rules_still_apply():
    assert len(detect(make_shots(dips=(1.5, 3.5)), "auto")[1]) == 1 == len(found(make_shots(dips=(1.5, 3.5))))
    still = make_shots(dips=(1.5,), dip_knee=175)
    _, reps, rejected = detect(still, "auto")
    assert not reps and "leg drive" in rejected[0].reason and not found(still)


@pytest.mark.parametrize("seen,expected", [(0.9, ["right"]), (0.6, [])])
def test_a_hidden_arm_is_not_guessed_at(seen, expected):
    seq = two_handed("right")
    seq.vis[:, [12, 14, 16]] = seen
    seq.vis[:, [11, 13, 15]] = 0.3
    _, reps, rejected = detect(seq, "auto")
    assert [r.hand for r in reps] == expected == found(seq)
    if not expected:
        assert [r.reason for r in rejected] == [UNSURE_HAND] == [e["reason"] for e in live(seq, "auto")]


def test_the_server_tells_the_hand_of_a_browser_shot(server):  # noqa: F811
    body = payload(hand="auto", angle="45", session="abababab", clip=CLIP)
    scored = client.post("/api/score-rep", json=body).json()
    assert scored["hand"] == "right" and scored["hand_detected"] is True
    assert client.post("/api/score-rep", json={**body, "detected": "left"}).json()["hand"] == "left"
    assert client.post("/api/score-rep", json={**body, "detected": "both"}).status_code == 422
    fixed = client.post("/api/score-rep", json=payload(session="cdcdcdcd")).json()
    assert fixed["hand"] == "right" and fixed["hand_detected"] is False


def test_relabelling_does_not_keep_the_manual_hand_copy(server, monkeypatch):  # noqa: F811
    monkeypatch.setattr(realdata, "_path", lambda key, folder: server / f"{key}.npz")
    key = lambda hand: labels.upload_key(CLIP["digest"], CLIP["start"], CLIP["end"], hand)
    for hand, session in (("right", "12" * 16), ("auto", "34" * 16)):
        client.post("/api/score-rep", json=payload(hand=hand, angle="45", session=session, clip=CLIP))
        assert client.post("/api/label", json={"job_id": session, "rep": 0, "outcome": "make"}).status_code == 200
    assert [p.name for p in server.glob("*.npz")] == [f"{key('auto')}.npz"]
