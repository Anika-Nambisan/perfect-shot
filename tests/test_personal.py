"""My Baseline: windows from the player's own made shots, and the private server's copy of them."""
import copy
import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import baseline as baselines
from app import coach, personal
from app.synthetic import Shot, measure, trajectory

PRO = baselines.load()
MINE = {"elbow_release": 150.0, "knee_dip": 130.0, "alignment": 4.0, "release_height": 1.6, "dip_to_release": 0.9}


def test_too_few_or_malformed_shots_leave_the_pro_baseline():
    few = [MINE] * (personal.MIN_SHOTS - 1)
    junk = [{"elbow_release": "x"}, {**MINE, "knee_dip": float("nan")}, None, 3]
    for shots in (None, [], "no", {"45": few + junk}, {"45": "no"}, {"side": [MINE] * 20}):
        assert personal.standards(shots, PRO) is PRO
    assert personal.parse("{bad") is None and personal.parse("") is None


def test_windows_come_from_made_shots_at_that_angle_only():
    before = copy.deepcopy(PRO)
    mine = personal.standards({"45": [MINE] * personal.MIN_SHOTS}, PRO)
    assert PRO == before and mine["pro_windows"] == PRO["windows"]
    assert mine["windows"]["90"] == PRO["windows"]["90"]
    # Identical shots still get a window as wide as the measurement noise.
    assert mine["windows"]["45"]["knee_dip"] == [120, 140]
    assert mine["windows"]["45"]["alignment"] == [0, 12]
    rows = baselines.compare(MINE, "45", mine)
    assert all(row["delta"] == 0 and row["source"] == personal.SOURCE for row in rows.values())
    assert baselines.compare(MINE, "90", mine)["knee_dip"]["source"] == "study"


def test_wild_history_is_capped_and_only_the_latest_shots_count():
    wild = [{**MINE, "knee_dip": 40 + 20 * (i % 8)} for i in range(16)]
    low, high = personal.standards({"90": wild}, PRO)["windows"]["90"]["knee_dip"]
    assert high - low <= 4 * PRO["metrics"]["knee_dip"]["tolerance"]
    changed = [MINE] * personal.MAX_SHOTS + [{**MINE, "knee_dip": 100}] * personal.MAX_SHOTS
    assert personal.standards({"90": changed}, PRO)["windows"]["90"]["knee_dip"] == [90, 110]


def test_personal_windows_change_the_form_score_not_the_make_estimate(ensemble):
    shot = measure(trajectory(Shot(), angle="45"))
    features, sequence = shot
    own = personal.standards({"45": [{k: features[k] + 40 for k in MINE}] * 10}, PRO)
    pro, mine = (coach.assess(features, sequence, "45", ensemble, standards) for standards in (PRO, own))
    assert (pro["targets"], mine["targets"]) == ("pro", "mine")
    assert mine["similarity"] < pro["similarity"]
    assert mine["make_probability"] == pro["make_probability"]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(personal, "PATH", tmp_path / "user_baseline.json")
    monkeypatch.delenv("PERFECT_SHOT_TRAINING", raising=False)
    app = FastAPI()
    app.include_router(personal.build_router())
    return TestClient(app)


def state(at, values=MINE, key="a"):
    return {"shots": {key: {"angle": "45", "values": values, "at": at}}}


def test_private_server_keeps_the_latest_change(client):
    assert client.post("/api/personal", json={"shots": {}}).json() == {"shots": {}}
    assert not personal.PATH.exists()
    client.post("/api/personal", json=state(1))
    client.post("/api/personal", json=state(1, key="b"))
    taken_back = client.post("/api/personal", json=state(2, None)).json()["shots"]
    assert taken_back["a"]["values"] is None and taken_back["b"]["values"] == MINE
    assert client.post("/api/personal", json=state(1)).json()["shots"]["a"]["values"] is None  # stale
    assert client.post("/api/personal", json=state(3, {"knee_dip": 1})).json()["shots"]["a"]["at"] == 2


def test_an_unreadable_file_is_left_alone(client):
    personal.PATH.write_text("{half")
    assert client.post("/api/personal", json=state(1)).status_code == 500
    assert personal.PATH.read_text() == "{half"


def test_public_server_neither_reads_nor_writes(client, monkeypatch):
    monkeypatch.setenv("PERFECT_SHOT_TRAINING", "0")
    monkeypatch.setattr(baselines, "load", lambda *a: pytest.fail("read"))
    monkeypatch.setattr(baselines, "save", lambda *a: pytest.fail("wrote"))
    assert client.post("/api/personal", json=state(1)).status_code == 403


def test_browser_and_server_agree_on_the_minimum():
    script = (Path(__file__).parent.parent / "static" / "personal.mjs").read_text()
    found = re.search(r"MIN_SHOTS = (\d+), MAX_SHOTS = (\d+)", script)
    assert tuple(map(int, found.groups())) == (personal.MIN_SHOTS, personal.MAX_SHOTS)
