import subprocess
import time

import imageio_ffmpeg
import pytest
from fastapi.testclient import TestClient

from app import ingest, main, pipeline, realdata, retrain
from tests.synth import make_shots
from app.events import detect

client = TestClient(main.app)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("v") / "clip.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=gray:s=360x640:r=30:d=7.5", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def wait(job_id):
    for _ in range(600):
        state = client.get(f"/api/jobs/{job_id}").json()
        if state["status"] == "error" or (state["status"] == "done" and state.get("video") != "rendering"):
            return state
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def upload(clip, **data):
    with open(clip, "rb") as handle:
        return client.post("/api/analyze", files={"file": ("c.mov", handle)}, data=data)


@pytest.fixture(autouse=True)
def test_model(monkeypatch, ensemble):
    monkeypatch.setattr(main, "current_model", lambda: ensemble)


def test_static_page():
    assert "The Perfect Shot" in client.get("/").text
    assert client.get("/app.css").status_code == client.get("/app.mjs").status_code == 200
    for path in ("/settings.mjs", "/live/live.mjs", "/live/detector.mjs", "/live/rim.mjs"):
        assert "javascript" in client.get(path).headers["content-type"], path


def test_video_without_a_person(clip):
    state = wait(upload(clip).json()["job_id"])
    assert state["status"] == "done", state
    assert "No person" in state["result"]["message"] and state["result"]["reps"] == []
    video = client.get(state["result"]["video_url"], headers={"Range": "bytes=0-99"})
    assert video.status_code == 206 and len(video.content) == 100


def test_full_result_from_detected_reps(clip, tmp_path, monkeypatch, ensemble):
    """Swap only the pose estimator for the synthetic shooter; everything else is real."""
    seq = make_shots(dips=(1.5, 5.0), release_elbow=140)
    clean, reps, rejected = detect(seq)
    monkeypatch.setattr(ingest, "analyze_source",
                        lambda *a, **k: (clip, None, None, clean, reps, rejected))
    result = pipeline.analyze("x", tmp_path, ensemble)
    assert result["summary"]["count"] == 2
    assert result["summary"]["recurring"]["metric"] == "elbow_release"
    assert "knee_lag" in result["reps"][0]["mechanics"] and result["reps"][0]["uncertainty"] >= 0
    assert result["reps"][0]["video_time"] == pytest.approx(2.15, abs=0.2)
    assert (tmp_path / "overlay.mp4").stat().st_size > 1000


def test_analyse_label_and_retrain_through_the_app(clip, tmp_path, monkeypatch, ensemble):
    """Results arrive with the video, labels are stored, and each change asks for a retrain."""
    clean, reps, rejected = detect(make_shots(dips=(1.5, 5.0), release_elbow=140))
    monkeypatch.setattr(ingest, "analyze_source", lambda *a, **k: (clip, None, None, clean, reps, rejected))
    monkeypatch.setattr(main, "current_model", lambda: ensemble)
    monkeypatch.setattr(realdata, "REAL_DIR", tmp_path)
    runs = []
    monkeypatch.setattr(retrain.model, "gated_train", lambda **k: runs.append(k) or (True, {}))
    job = upload(clip).json()["job_id"]
    state = wait(job)
    assert state["video"] == "ready" and "shots" not in state and "source_key" not in state
    assert state["result"]["reps"][0]["joints"]["elbow"] == "miss"
    label = lambda rep, outcome: client.post("/api/label", json={"job_id": job, "rep": rep, "outcome": outcome})
    assert label(0, "make").json() == {"saved": 1} and label(1, "miss").json() == {"saved": 2}
    assert list(realdata.load(tmp_path)["outcomes"]) == ["make", "miss"] and len(runs) == 2
    assert label(0, "skip").json() == {"saved": 1} and label(9, "make").status_code == 422


@pytest.mark.parametrize("lock", ["1,2", "2,0,0", "a,b,c"])
def test_bad_tap_is_refused(lock):
    assert client.post("/api/analyze", data={"youtube_url": "https://youtu.be/x", "lock": lock}).status_code == 422


@pytest.mark.parametrize("data,status", [
    ({}, 422),
    ({"youtube_url": "http://127.0.0.1/admin"}, 422),
    ({"youtube_url": "https://youtu.be/x", "hand": "both"}, 422),
    ({"youtube_url": "https://youtu.be/x", "start": "abc"}, 422),
    ({"youtube_url": "https://youtu.be/x", "slowmo": "0"}, 422),
])
def test_bad_requests(data, status):
    assert client.post("/api/analyze", data=data).status_code == status


def test_youtube_can_be_disabled(monkeypatch):
    monkeypatch.setattr(main, "YOUTUBE_ENABLED", False)
    assert client.post("/api/analyze", data={"youtube_url": "https://youtu.be/x"}).status_code == 403


def test_unknown_job():
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.get("/api/jobs/nope/video").status_code == 404
