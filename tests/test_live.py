import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy
import pytest

from app import overlay
from app.events import Rep, detect, signals
from app.metrics import rep_metrics
from app.pose import PoseSequence, smooth
from app.synthetic import Shot, trajectory
from tests.synth import make_shots

RUNNER = Path(__file__).parent / "run_detector.mjs"


def frames(seq):
    return [{"t": float(t), "valid": bool(ok), "world": w.tolist(), "image": i.tolist(), "vis": v.tolist()}
            for t, ok, w, i, v in zip(seq.t, seq.valid, seq.world, seq.image, seq.vis)]


def live(seq, hand="right"):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    out = subprocess.run([node, str(RUNNER)], input=json.dumps({"hand": hand, "frames": frames(seq)}),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.parametrize("kwargs,hand", [
    (dict(dips=(1.5, 5.0, 8.5)), "right"),
    (dict(dips=(1.5,), hand="left", fps=60), "left"),
    (dict(dips=(1.5, 3.5)), "right"),                  # cooldown
    (dict(dips=(1.5,), release_elbow=110), "right"),   # arm never extends
    (dict(dips=(1.5, 5.0), noise=0.012, seed=3), "right"),
    (dict(dips=(1.5, 5.0), noise=0.012, seed=8, fps=20), "right"),
])
def test_matches_python_detector(kwargs, hand):
    seq = make_shots(**kwargs)
    _, reps, _ = detect(seq, hand)
    events = [e for e in live(seq, hand) if e["status"] == "rep"]
    assert len(events) == len(reps)
    for event, rep in zip(events, reps):
        for name in ("Dip", "Set", "Release"):
            assert event[f"t{name}"] == pytest.approx(getattr(rep, f"t_{name.lower()}"), abs=0.051)
        assert event["delay"] < 0.7  # the flash follows the shot quickly


@pytest.mark.parametrize("hold", [0.15, 1.0])
def test_the_frames_sent_measure_the_same_follow_through(hold):
    seq = trajectory(Shot(hold=hold))
    clean, reps, _ = detect(seq)
    [event] = live(seq)
    assert event["delay"] < 0.6
    start = int(abs(seq.t - event["tRelease"]).argmin()) - event["release"]
    kept = slice(start, start + event["frames"])
    sent = smooth(PoseSequence(*[a[kept] for a in (seq.t, seq.world, seq.image, seq.vis, seq.valid)]))
    marks = event["dip"], event["set_point"], event["release"]  # as app/live.py takes them
    rep = Rep(1, *marks, *[float(sent.t[i]) for i in marks])
    measured = rep_metrics(sent, rep, "right")["follow_through_hold"]
    assert measured == pytest.approx(rep_metrics(clean, reps[0], "right")["follow_through_hold"], abs=0.04)


def test_rejects_hidden_feet_once():
    seq = make_shots(dips=(1.5,))
    seq.vis[:, [27, 28]] = 0.1
    events = live(seq)
    assert [e["status"] for e in events] == ["rejected"] and "feet" in events[0]["reason"]


# ---- server side -------------------------------------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402

from app import labels, main, realdata, retrain  # noqa: E402

client = TestClient(main.app)


@pytest.fixture
def server(monkeypatch, ensemble, tmp_path):
    monkeypatch.setattr(main, "current_model", lambda: ensemble)
    monkeypatch.setattr(retrain.model, "gated_train", lambda **k: (True, {}))  # never retrain the real model
    monkeypatch.setattr(realdata, "_path", lambda key, folder: tmp_path / f"{key[5:]}.npz")
    return tmp_path


def payload(angle="90", session="abcdef0123", **changes):
    seq = make_shots(dips=(1.5,), release_elbow=140)
    event = live(seq)[0]
    start = next(i for i, t in enumerate(seq.t) if t >= event["tDip"] - 0.6 - 1e-9)
    body = {"session_id": session, "hand": "right", "angle": angle, "aspect": 0.5625,
            "frames": frames(seq)[start:start + event["frames"]],
            **{k: event[k] for k in ("dip", "set_point", "release")}}
    return {**body, **changes}


def test_browser_shot_is_scored(server):
    first = client.post("/api/score-rep", json=payload()).json()
    assert first["rep_id"] == 0 and first["fix"]["metric"] == "elbow_release"
    assert 0 <= first["similarity"] <= 100 and first["recurring"]["count"] == 1
    assert client.post("/api/score-rep", json=payload()).json()["rep_id"] == 1
    assert client.get("/api/warmup").json()["synthetic_reps"] > 0


def test_make_and_miss_are_saved_for_training_and_can_be_corrected(server):
    for _ in range(2):
        client.post("/api/score-rep", json=payload(session="11111111"))
    result = lambda rep, value: client.post("/api/rep-result",
                                            json={"session_id": "11111111", "rep_id": rep, "result": value})
    assert result(0, "make").json() == {"saved": 1}
    assert result(1, "miss").json() == {"saved": 2}
    assert result(1, "make").json() == {"saved": 2}
    with numpy.load(server / "11111111.npz") as saved:
        assert list(saved["made"]) == [1, 1] and saved["sequences"].shape == (2, 6, 24)
    result(0, "unknown")
    assert result(1, "unknown").json() == {"saved": 0} and not (server / "11111111.npz").exists()
    assert result(9, "make").status_code == 404


def test_makes_only_from_the_side(server):
    client.post("/api/score-rep", json=payload(angle="45", session="22222222"))
    body = {"session_id": "22222222", "rep_id": 0, "result": "make"}
    assert client.post("/api/rep-result", json=body).status_code == 409


@pytest.mark.parametrize("changes", [{"release": 999}, {"session_id": "../etc"}, {"angle": "30"}, {"frames": []}])
def test_bad_shots_are_refused(server, changes):
    assert client.post("/api/score-rep", json=payload(**changes)).status_code == 422


def test_make_tracker_logic():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "--test", str(RUNNER.parent / "rim.test.mjs")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-2000:]


@pytest.mark.parametrize("fps", [20, 30, 60])
def test_arm_motion_with_no_leg_drive_is_turned_down_once(server, fps):
    seq = make_shots(dips=(1.5,), dip_knee=175, fps=fps)
    events = live(seq)
    assert [e["status"] for e in events] == ["rejected"] and "leg drive" in events[0]["reason"]
    _, reps, rejected = detect(seq)
    assert not reps and len(rejected) == 1
    # a shot with no knee bend that reaches the server anyway is still scored
    body = {"session_id": "33333333", "hand": "right", "angle": "45", "aspect": 0.5625,
            "frames": frames(seq)[int(fps):int(2.5 * fps)],
            "dip": int(0.5 * fps), "set_point": int(0.8 * fps), "release": int(1.15 * fps)}
    assert client.post("/api/score-rep", json=body).status_code == 200


def test_public_server_keeps_no_training_data(server, monkeypatch):
    monkeypatch.setenv("PERFECT_SHOT_TRAINING", "0")
    client.post("/api/score-rep", json=payload(session="44444444"))
    body = {"session_id": "44444444", "rep_id": 0, "result": "make"}
    assert client.post("/api/rep-result", json=body).json() == {"saved": 0}
    assert not (server / "44444444.npz").exists()
    assert client.post("/api/label", json={"job_id": "x", "rep": 0, "outcome": "make"}).status_code == 403


def test_on_device_analysis_logic(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    shots = tmp_path / "shots.json"
    shots.write_text(json.dumps({"frames": frames(make_shots(dips=(1.5, 5.0)))}))
    result = subprocess.run([node, "--test", str(RUNNER.parent / "device.test.mjs")], capture_output=True, text=True,
                            env={**os.environ, "SHOTS": str(shots)})
    assert result.returncode == 0, result.stdout[-3000:]


@pytest.mark.parametrize("kwargs,hand", [
    (dict(dips=(1.5, 5.0), fps=15), "right"),
    (dict(dips=(1.5,), fps=15, hand="left", noise=0.008, seed=2), "left"),
])
def test_replay_readouts_match_the_server_overlay(kwargs, hand):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    seq, reps, _ = detect(make_shots(**kwargs), hand)
    script = ("import { readFileSync } from 'node:fs';"
              f"import {{ smooth }} from '{(RUNNER.parent.parent / 'static/live/detector.mjs').as_uri()}';"
              f"import {{ readouts }} from '{(RUNNER.parent.parent / 'static/device.mjs').as_uri()}';"
              "const { frames, reps, hand } = JSON.parse(readFileSync(0, 'utf8'));"
              "console.log(JSON.stringify(readouts(smooth(frames), reps, hand)));")
    marks = [{"tDip": r.t_dip, "tSet": r.t_set, "tRelease": r.t_release} for r in reps]
    out = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True,
                         input=json.dumps({"hand": hand, "reps": marks,
                                           "frames": frames(make_shots(**kwargs))}))
    shown = json.loads(out.stdout)
    assert reps and [s["phase"] for s in shown] == overlay.phases(seq, reps, hand)
    assert [s["rep"] for s in shown] == overlay.rep_spans(seq, reps, overlay.phases(seq, reps, hand))
    assert [s["count"] for s in shown] == [sum(r.release <= i for r in reps) for i in range(len(seq.t))]
    sig = signals(seq, hand)
    for joint in ("elbow", "knee"):
        assert [s[joint] for s in shown] == pytest.approx(sig[joint].tolist(), abs=0.5)


# ---- videos analysed on the device -------------------------------------------------------------

CLIP = {"digest": "ab" * 20, "start": "0:01", "end": "0:30"}


def test_shots_of_a_video_on_the_device_are_labelled(server):
    session = "55" * 16
    for _ in range(2):
        assert client.post("/api/score-rep", json=payload(angle="45", session=session, clip=CLIP)).status_code == 200
    label = lambda rep, outcome: client.post("/api/label", json={"job_id": session, "rep": rep, "outcome": outcome})
    assert label(1, "miss").json() == {"saved": 1}
    assert label(0, "make").json() == {"saved": 2}
    # The same key an upload of this file would get, so analysing it either way replaces its labels.
    key = labels.upload_key(CLIP["digest"], "0:01", "0:30", "right")
    saved = server / f"{key[5:]}.npz"
    with numpy.load(saved) as data:
        assert list(data["made"]) == [1, 0]
    assert label(2, "make").status_code == 422
    assert label(0, "skip").json() == {"saved": 1} and label(1, "skip").json() == {"saved": 0}
    assert not saved.exists()


def test_only_video_sessions_take_labels(server, monkeypatch):
    live_session, video = "66" * 16, "77" * 16
    client.post("/api/score-rep", json=payload(session=live_session))
    client.post("/api/score-rep", json=payload(session=video, clip=CLIP))
    label = lambda job: client.post("/api/label", json={"job_id": job, "rep": 0, "outcome": "make"})
    assert label(live_session).status_code == 404
    # Neither kind of session can be turned into, or mixed with, the other.
    assert client.post("/api/rep-result",
                       json={"session_id": video, "rep_id": 0, "result": "make"}).status_code == 409
    assert client.post("/api/score-rep", json=payload(session=live_session, clip=CLIP)).status_code == 409
    assert client.post("/api/score-rep", json=payload(session=video)).status_code == 409
    other = {**CLIP, "digest": "cd" * 20}
    assert client.post("/api/score-rep", json=payload(session=video, clip=other)).status_code == 409
    monkeypatch.setenv("PERFECT_SHOT_TRAINING", "0")
    assert label(video).status_code == 403
    assert not list(server.glob("*.npz"))


@pytest.mark.parametrize("clip", [{"digest": "../etc"}, {"digest": "ab" * 20, "start": "soon"}, {}])
def test_bad_clips_are_refused(server, clip):
    assert client.post("/api/score-rep", json=payload(clip=clip)).status_code == 422


def test_a_shot_with_the_angle_left_to_the_server(server):
    session = "88" * 16
    first = client.post("/api/score-rep", json=payload(angle="auto", session=session, clip=CLIP))
    assert first.status_code == 200, first.text
    first = first.json()
    assert first["angle"] in ("front", "45", "90") and first["angle_detected"] is True
    again = client.post("/api/score-rep", json=payload(angle="auto", session=session, clip=CLIP)).json()
    assert again["angle"] == first["angle"]  # one video, one view
    assert client.post("/api/score-rep", json=payload(angle="45", session="99" * 16)).json()["angle_detected"] is False
