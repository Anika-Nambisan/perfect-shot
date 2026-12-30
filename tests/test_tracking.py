import shutil
import subprocess
import threading
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

from app import ingest, overlay, pipeline, pose, tracking
from app.events import detect
from tests.synth import make_shots

ASPECT = 9 / 16


def body(x, y=0.6, torso=0.1, lift=-1.0, score=1.0):
    return tracking.Person((x, y), torso, (x - 0.04, y - 2 * torso, x + 0.04, y + 1.8 * torso), lift, score)


def scene(seconds=4.0, fps=3.0):
    """A seated spectator (big), a standing coach, and a smaller shooter who raises the ball twice."""
    out = []
    for t in np.arange(0, seconds, 1 / fps):
        lift = 1.2 if 1.0 <= t < 1.7 or 3.0 <= t < 3.7 else -0.8
        out.append((float(t), [body(0.8, 0.85, 0.16), body(0.55, 0.6, 0.11), body(0.25 + 0.02 * t, lift=lift)]))
    return out


def test_chooses_the_shooter_over_bystanders():
    track = tracking.choose(scene(), ASPECT)
    assert len(track) == 12 and all(p.hip[0] < 0.4 for _, p in track)
    assert tracking.confident(track, scene(), ASPECT) and tracking.is_crowd(scene())


def test_held_up_arm_is_not_a_shot():
    still = [(t / 3, body(0.5, lift=1.5)) for t in range(9)]
    assert tracking.shooting_score(still) == 0


def test_duplicates_tap_and_stitching():
    assert len(tracking.dedupe([body(0.3, score=0.6), body(0.302)], ASPECT)) == 1
    people = [body(0.8, 0.85, 0.16), body(0.25)]
    assert tracking.under_tap(people, 0.25, 0.55, ASPECT) == 1
    assert tracking.under_tap(people, 0.55, 0.1, ASPECT) == -1
    lost = [(t / 3, [body(0.3, lift=1.0 if t == 1 else -1)]) for t in range(4)]
    back = [(4 + t / 3, [body(0.4)]) for t in range(4)]  # seen again after a gap: same player
    assert len(tracking.choose(lost + back, ASPECT)) == 8


def test_expected_position_and_crop():
    track = tracking.choose(scene(), ASPECT)
    where = tracking.expected(track, [0.0, 0.5, 30.0])
    assert where[2] is None and where[0][1][0] == pytest.approx(0.25)
    windows = tracking.windows(where, [0.0, 0.5, 30.0], ASPECT)
    assert windows[2] is None and windows[0] == windows[1]  # the crop holds still
    box = where[0][0]
    assert windows[0][0] < box[0] and windows[0][1] < box[1] and windows[0][2] > box[2] and windows[0][3] > box[3]


def test_crop_coordinates_map_back_to_the_frame():
    class Point:
        def __init__(self, x, y):
            self.x, self.y, self.z, self.visibility = x, y, 0.0, 1.0

    crop, window = pose._cut(np.zeros((200, 100, 3), np.uint8), (0.2, 0.5, 0.7, 1.0))
    assert crop.shape[:2] == (100, 50)
    result = type("R", (), {"pose_world_landmarks": [[Point(0, 0)]], "pose_landmarks": [[Point(0.5, 0.5)]]})
    assert pose._poses(result, window)[0][1][0] == pytest.approx((0.45, 0.75))


def make_video(path, seconds, size="720x1280", rate=30):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", f"color=c=gray:s={size}:r={rate}:d={seconds}", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_frames_are_shrunk_and_capped_at_15_fps(tmp_path):
    video = make_video(tmp_path / "fast.mp4", 2, rate=60)
    frames = list(pose.read_frames(video))
    assert len(frames) == 30 and frames[0][1].shape[:2] == (540, 304)
    assert np.diff([t for t, _ in frames]) == pytest.approx(1 / 15, abs=0.002)
    picked = list(pose.read_frames(video, wanted=lambda i: i % 10 == 0))
    assert [t for t, _ in picked] == [t for t, _ in frames]
    assert sum(f is not None for _, f in picked) == 3


def test_split_across_processes_from_a_thread(tmp_path, monkeypatch):
    monkeypatch.setenv("PERFECT_SHOT_WORKERS", "2")
    monkeypatch.setattr(pose, "STEADY_SHARE", 0.0)  # nobody is in the picture: split anyway
    monkeypatch.setattr(pose, "_pool", None)
    video = make_video(tmp_path / "a.mp4", 8, "320x240")
    out, counts = [], []
    thread = threading.Thread(target=lambda: out.append(pose.extract_pose(video, progress=counts.append)))
    thread.start()
    thread.join(120)
    pose._pool.shutdown()
    seq = out[0]
    assert len(seq.t) == 120 and not seq.valid.any() and np.diff(seq.t) == pytest.approx(1 / 15, abs=0.002)
    assert counts and counts[-1] == 120


def test_tap_on_empty_court_says_so(tmp_path):
    with pytest.raises(ValueError, match="tapped"):
        pose.extract_pose(make_video(tmp_path / "a.mp4", 1, "320x240"), lock=(0.5, 0.5, 0.2))


def test_result_arrives_before_the_overlay(tmp_path, monkeypatch, ensemble):
    clip = make_video(tmp_path / "a.mp4", 1, "320x240")
    seq, reps, rejected = detect(make_shots(dips=(1.5, 5.0), release_elbow=140))
    seen = {}
    monkeypatch.setattr(ingest, "analyze_source",
                        lambda *a, **k: seen.update(lock=k["lock"]) or (clip, None, None, seq, reps, rejected))
    events = []
    real = overlay.render
    monkeypatch.setattr(overlay, "render",
                        lambda *a, **k: events.append(("render", len(k["statuses"]))) or real(*a, **k))
    result = pipeline.analyze("x", tmp_path, ensemble, lock=(0.5, 0.5, 1.0),
                              on_result=lambda r, shots: events.append(("result", r, shots)))
    assert seen["lock"] == (0.5, 0.5, 1.0)
    assert [e[0] for e in events] == ["result", "render"] and events[1][1] == 2
    _, early, shots = events[0]
    assert early is result and len(shots) == 2 and shots[0][1].shape == (6, 24)
    assert shots[0][0]["elbow_release"] == pytest.approx(result["reps"][0]["metrics"]["elbow_release"]["value"], abs=1)
    assert set(result["reps"][0]["joints"]) == {"elbow", "knee", "trunk", "arm"}


def test_live_shooter_lock():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "--test", str(Path(__file__).parent / "tracker.test.mjs")],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-2000:]
