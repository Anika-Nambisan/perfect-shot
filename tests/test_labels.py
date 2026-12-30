import subprocess
import sys
import threading
from pathlib import Path

import pytest
from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient

from app import labels, model, realdata, retrain, synthetic

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def sandbox(monkeypatch, tmp_path):
    """Nothing here may touch the real data/ or models/, and no real training runs."""
    monkeypatch.setattr(realdata, "REAL_DIR", tmp_path / "real")
    monkeypatch.setattr(model, "MODEL_PATH", tmp_path / "models" / "shot_model.pt")
    monkeypatch.setattr(model, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv("PERFECT_SHOT_TRAINING", raising=False)
    monkeypatch.setattr(retrain, "_state", {"running": False, "again": False, "last": None})
    monkeypatch.setattr(retrain, "_installed", {"key": None, "shots": 0})


@pytest.fixture
def runs(monkeypatch):
    calls = []

    def fake(**options):
        calls.append(options)
        return True, {}

    monkeypatch.setattr(model, "gated_train", fake)
    return calls


@pytest.fixture
def job():
    shot = synthetic.measure(synthetic.trajectory(synthetic.Shot(), angle="45"))
    return {"shots": [shot] * 3, "angle": "45", "source_key": "clip", "labels": {}}


@pytest.fixture
def client(job):
    app = FastAPI()
    app.include_router(labels.build_router({"j": job}.get))
    return TestClient(app)


def post(client, rep, outcome, job_id="j"):
    return client.post("/api/label", json={"job_id": job_id, "rep": rep, "outcome": outcome})


def test_labels_are_saved_changed_and_removed(client, job, runs):
    assert post(client, 2, "miss").json() == {"saved": 1}
    assert post(client, 0, "make").json() == {"saved": 2}
    data = realdata.load()
    assert list(data["made"]) == [1, 0] and set(data["leagues"]) == {"user"}
    assert post(client, 2, "make").json() == {"saved": 2}
    assert list(realdata.load()["made"]) == [1, 1]
    assert post(client, 0, "skip").json() == {"saved": 1}
    assert post(client, 2, "skip").json() == {"saved": 0}
    assert realdata.load() is None and job["labels"] == {}
    assert len(runs) == 5
    assert runs[0]["path"] == model.MODEL_PATH and runs[0]["cache_dir"] == model.CACHE_DIR


def test_no_change_means_no_write_and_no_training(client, runs):
    realdata.save("clip", ["make"], "45", [synthetic.measure(synthetic.trajectory(synthetic.Shot(), angle="45"))])
    assert post(client, 0, "skip").json() == {"saved": 0}
    assert len(realdata.load()["made"]) == 1 and not runs
    post(client, 1, "make")
    post(client, 1, "make")
    assert len(runs) == 1


@pytest.mark.parametrize("body,code", [
    ({"job_id": "nope", "rep": 0, "outcome": "make"}, 404),
    ({"job_id": "j", "rep": 3, "outcome": "make"}, 422),
    ({"job_id": "j", "rep": -1, "outcome": "make"}, 422),
    ({"job_id": "j", "rep": "0", "outcome": "make"}, 422),
    ({"job_id": "j", "rep": 0, "outcome": "swish"}, 422),
    ({"job_id": "j", "rep": 0}, 422),
])
def test_bad_labels_are_refused(client, runs, body, code):
    assert client.post("/api/label", json=body).status_code == code
    assert realdata.load() is None and not runs


def test_training_can_be_turned_off(client, runs, monkeypatch):
    monkeypatch.setenv("PERFECT_SHOT_TRAINING", "0")
    assert post(client, 0, "make").status_code == 403
    tasks = BackgroundTasks()
    retrain.schedule(tasks)
    assert not tasks.tasks and not runs and realdata.load() is None
    assert client.get("/api/model-status").json() == {
        "real_shots": 0, "training": False, "last": None, "enabled": False}


def test_requests_during_a_run_cause_exactly_one_more(monkeypatch):
    started, release, calls = threading.Event(), threading.Event(), []

    def slow(**options):
        calls.append(1)
        started.set()
        assert release.wait(5)
        return False, {"gate": {"problems": ["worse"]}}

    monkeypatch.setattr(model, "gated_train", slow)
    first = threading.Thread(target=retrain._run)
    first.start()
    assert started.wait(5) and retrain.status()["training"]
    for _ in range(3):
        retrain._run()  # returns at once
    release.set()
    first.join(5)
    assert len(calls) == 2
    assert retrain.status() == {"real_shots": 0, "training": False, "last": "kept", "enabled": True}


def test_a_failed_run_does_not_wedge(monkeypatch, caplog):
    def broken(**options):
        raise RuntimeError("boom")

    monkeypatch.setattr(model, "gated_train", broken)
    retrain._run()
    assert "Retraining failed" in caplog.text
    assert not retrain.status()["training"] and retrain.status()["last"] is None
    monkeypatch.setattr(model, "gated_train", lambda **options: (True, {}))
    retrain._run()
    assert retrain.status()["last"] == "installed"


def test_status_counts_what_the_installed_model_learned(ensemble, monkeypatch):
    monkeypatch.setattr(ensemble, "info", {"synthetic_reps": 1, "real_makes": 3, "real_misses": 4})
    monkeypatch.setattr(ensemble, "report", {}, raising=False)
    model.save(ensemble)
    assert retrain.status()["real_shots"] == 7
    assert sorted(p.name for p in model.MODEL_PATH.parent.iterdir()) == ["eval_report.json", "shot_model.pt"]


def test_smoke_test_writes_only_where_told(tmp_path):
    out = tmp_path / "smoke"
    command = [sys.executable, str(ROOT / "scripts" / "train.py"), "--smoke-test", "--out"]
    done = subprocess.run([*command, str(out)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (out / "shot_model.pt").exists() and (out / "eval_report.json").exists()
    assert model.load(out / "shot_model.pt").info["real_makes"] == 4
    refused = subprocess.run([*command, str(ROOT / "models" / "x")], capture_output=True, text=True)
    assert refused.returncode == 2 and not (ROOT / "models" / "x").exists()
