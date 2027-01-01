"""The tapped-shooter tracker: never onto someone else, and the same in the browser."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app import trajectory

ASPECT = 16 / 9
ROOT = Path(__file__).resolve().parent.parent


def outfit(k):
    return np.eye(128)[[k, 64 + k]].sum(0)


def box(x, h=0.5, w=0.08):
    return (x - w / 2, 0.7 - h, x + w / 2, 0.7)


def crossing(hidden=range(9, 11), gone_from=None):
    """[(t, boxes, looks)]: the shooter walks right while a defender walks left through them."""
    keys = []
    for i in range(20):
        shooter, defender = box(0.2 + 0.03 * i), box(0.8 - 0.03 * i)
        people = [(defender, outfit(1))]
        if i not in hidden and (gone_from is None or i < gone_from):
            people.append((shooter, outfit(0)))
        keys.append((i / 3, [b for b, _ in people], [c for _, c in people]))
    return keys


def test_a_crossing_defender_never_takes_the_lock():
    got = trajectory.follow(crossing(), 0, 1, ASPECT)
    assert set(got) == set(range(20)) - {9, 10}
    for i, found in got.items():
        assert found == box(0.2 + 0.03 * i)


def test_a_shooter_who_leaves_is_not_replaced():
    assert max(trajectory.follow(crossing(hidden=(), gone_from=8), 0, 1, ASPECT)) == 7


def test_boxes_are_filled_across_a_brief_gap_only():
    times = [i / 3 for i in range(10)]
    found = {0: box(0.2), 2: box(0.3), 9: box(0.4)}
    got = trajectory.between(found, list(range(10)), times, others=times)
    assert got[1] is not None and got[5] is None


def test_assignment_is_the_cheapest_one():
    assert sorted(trajectory.assign(np.array([[1.0, 2.0], [1.5, 9.0]]))) == [(0, 1), (1, 0)]


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_the_browser_follows_the_same_boxes():
    keys = crossing()
    times = [t for t, _, _ in keys]
    rows = [{"i": i, "t": t, "boxes": boxes, "looks": [c.tolist() for c in looks]}
            for i, (t, boxes, looks) in enumerate(keys)]
    tap = {"x": 0.2, "y": 0.5, "t": 0.0, "box": box(0.2)}
    script = ('import {plan} from "./static/live/trajectory.mjs";'
              f"const args = {json.dumps([rows, times, ASPECT, tap])};"
              "console.log(JSON.stringify(plan(...args)))")
    out = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    got = trajectory.follow(keys, 0, 1, ASPECT)
    others = [t for t, _, _ in keys]
    want = trajectory.between(got, list(range(20)), times, others)
    for browser, server in zip(json.loads(out), want):
        assert (browser is None) == (server is None)
        if server is not None:
            assert browser == pytest.approx(server)
