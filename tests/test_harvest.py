import json

import numpy as np
import pytest

from app import baseline, model, realdata
from scripts import harvest_training_data as harvest
from tests.test_model import shot


def test_roster_is_balanced_and_queries_alternate():
    roster = harvest.load_roster()
    leagues = [p["league"] for p in roster["players"]]
    assert leagues.count("NBA") == leagues.count("WNBA") == 8
    pairs = harvest.queries(roster)
    assert len(pairs) == 16 * 3 and [p["league"] for p, _ in pairs[:4]] == ["NBA", "WNBA", "NBA", "WNBA"]
    assert pairs[0][1] == '"Stephen Curry" solo shooting workout'
    assert harvest.find_player(roster, "kelsey plum")["hand"] == "left"


def test_dry_run_stays_offline(monkeypatch, capsys):
    monkeypatch.setattr("socket.socket.connect", lambda *a: pytest.fail("went online"))
    assert harvest.main(["--dry-run", "--league", "WNBA"]) == 0
    out = capsys.readouterr().out
    assert "24 searches" in out and "[NBA " not in out


def test_game_footage_titles_are_rejected():
    roster = harvest.load_roster()
    assert harvest.unwanted("Sue Bird highlights vs Liberty", roster)
    assert harvest.unwanted("Sue Bird pregame shooting routine", roster) is None


def test_one_league_cannot_run_far_ahead():
    assert harvest.balance_problem("NBA", 4, {"NBA": 3, "WNBA": 0}) is not None
    assert harvest.balance_problem("WNBA", 4, {"NBA": 3, "WNBA": 0}) is None
    assert harvest.balance_problem("NBA", 8, {"NBA": 0, "WNBA": 0}) is None  # a first clip is allowed


def test_recording_tags_shots_and_keeps_benchmarks_out_of_training(tmp_path):
    path = tmp_path / "standards.json"
    path.write_text(json.dumps(baseline.load()))
    folder = tmp_path / "shots"
    sue = {"name": "Sue Bird", "league": "WNBA"}
    harvest.record(sue, "benchmark", "45", "clip", [shot()] * 2, folder, path)
    saved = realdata.load(folder)
    assert list(saved["outcomes"]) == ["benchmark"] * 2 and list(saved["leagues"]) == ["WNBA"] * 2
    assert "clip" in json.loads(path.read_text())["benchmarks"]["45"]
    trained = model.train(real=saved, samples=800, epochs=2, path=None, compare=False, cache_dir=tmp_path / "sim")
    groups = trained.report["groups"]
    assert trained.info["real_makes"] == trained.info["real_misses"] == 0
    assert groups["WNBA"]["benchmark"] == 2 and groups["NBA"]["shots"] == 0 and groups["WNBA"]["brier"] is None
    assert 0 <= groups["WNBA"]["ratios"]["knee_dip"]["in_window"] <= 1
    harvest.record(sue, "make", "45", "clip", [shot()], folder, path)  # relabelled
    assert "clip" not in json.loads(path.read_text())["benchmarks"]["45"]


def test_leagues_weigh_the_same_however_many_reps():
    weights = baseline.league_weights(["NBA"] * 9 + ["WNBA"] + ["user"])
    assert weights[:9].sum() == pytest.approx(weights[9]) and weights[10] == 1
    standards = baseline.load()
    reps = lambda league, knee, n: [{**standards_rep(), "knee_dip": knee, "league": league}] * n
    baseline.add_benchmark(standards, "45", "a", reps("NBA", 100.0, 30))
    low, high = baseline.add_benchmark(standards, "45", "b", reps("WNBA", 130.0, 10))["windows"]["45"]["knee_dip"]
    assert high > 120  # a quarter of the reps, but half of the say


def standards_rep():
    return {key: value for key, value in shot()[0].items() if key in baseline.METRIC_KEYS}


def test_untagged_files_still_load(tmp_path):
    features, sequence = shot()
    np.savez_compressed(tmp_path / "old.npz", features=np.zeros((1, len(features)), np.float32),
                        sequences=sequence[None], angles=np.array([1]), made=np.array([1.0]))
    old = realdata.load(tmp_path)
    assert list(old["leagues"]) == ["user"] and list(old["outcomes"]) == ["make"]
