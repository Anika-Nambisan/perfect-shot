"""The camera view from the shoulder and hip lines, in Python and in the browser's JavaScript."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app import pose
from app.angle import detect_angle
from app.synthetic import Shot, add_tracking_noise, trajectory

LIVE = Path(__file__).resolve().parent.parent / "static" / "live"


def turned(degrees, **noise):
    """A synthetic shot with its 3D joints turned away from the camera, as MediaPipe would report them."""
    seq = trajectory(Shot())
    a = np.radians(degrees)
    spin = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    seq.world = seq.world @ spin.T
    return add_tracking_noise(seq, "45", np.random.default_rng(1), **noise) if noise else seq


CASES = [(0, "front"), (20, "front"), (40, "45"), (65, "90"), (90, "90"), (-90, "90"),
         (180, "front")]  # a back view cannot be told from a front one


def browser(module, script, data):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    code = (f"import {{ readFileSync }} from 'node:fs'; import * as m from '{(LIVE / module).as_uri()}';"
            f"const data = JSON.parse(readFileSync(0, 'utf8')); console.log(JSON.stringify({script}));")
    out = subprocess.run([node, "--input-type=module", "-e", code], input=json.dumps(data),
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def frames(seq):
    return [{"t": float(t), "valid": bool(ok), "world": w.tolist(), "vis": v.tolist(), "image": i.tolist()}
            for t, ok, w, v, i in zip(seq.t, seq.valid, seq.world, seq.vis, seq.image)]


@pytest.mark.parametrize("degrees,view", CASES)
def test_the_view_is_found_in_both_languages(degrees, view):
    seq = turned(degrees, level=1.0)
    assert detect_angle(seq) == view
    assert browser("angle.mjs", "m.detectAngle(data)", frames(seq)) == view


def test_nobody_in_view():
    seq = turned(90)
    seq.valid[:] = False
    assert detect_angle(seq) == "45" and browser("angle.mjs", "m.detectAngle([])", None) == "45"


def test_one_euro_filter_matches_and_keeps_the_release():
    clean = turned(65)
    noisy = turned(65, level=1.5)
    noisy.valid[20:30] = False  # a gap long enough to start the filter afresh
    filtered = pose.one_euro(noisy)
    shown = browser("tracker.mjs", "((f) => data.map((frame) => f.push(frame).world))(new m.OneEuro())",
                    frames(noisy))
    assert np.allclose(np.array(shown), filtered.world, atol=1e-9)

    ok = filtered.valid
    jitter = lambda s: np.abs(np.diff(s.world[ok][:15], 2, axis=0)).mean()  # standing still
    assert jitter(filtered) < 0.95 * jitter(noisy)
    wrist = 16  # the fast joint at release must not trail behind
    fast = pose.one_euro(clean).world[:, wrist] - clean.world[:, wrist]
    assert np.linalg.norm(fast, axis=1).max() < 0.04


def test_auto_angle_in_the_analysis(monkeypatch, tmp_path, ensemble):
    from app import pipeline
    from app.events import detect

    clean, reps, rejected = detect(turned(90))
    monkeypatch.setattr(pipeline.ingest, "analyze_source",
                        lambda *args, **kwargs: (tmp_path, None, None, clean, reps, rejected))
    monkeypatch.setattr(pipeline.overlay, "render", lambda *args, **kwargs: None)
    result = pipeline.analyze("x.mp4", tmp_path, ensemble, angle="auto")
    assert result["angle"] == "90" and result["angle_detected"] is True and result["reps"]
    assert pipeline.analyze("x.mp4", tmp_path, ensemble, angle="45")["angle_detected"] is False
