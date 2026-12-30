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


def pictures(shifts, zoom=1.0):
    """A textured background seen by a camera that moves by `shifts` pixels per sample."""
    import cv2

    scene = cv2.resize(np.random.default_rng(0).integers(0, 255, (90, 120), np.uint8), (640, 480))
    frames, offset = [], 0
    for i, shift in enumerate([0, *shifts]):
        offset += shift
        matrix = cv2.getRotationMatrix2D((320, 240), 0, zoom ** i)
        matrix[0, 2] += offset
        frames.append(cv2.cvtColor(cv2.warpAffine(scene, matrix, (640, 480), borderMode=cv2.BORDER_REFLECT),
                                   cv2.COLOR_GRAY2BGR))
    return frames


@pytest.mark.parametrize("shifts,zoom,still", [([0, 0, 0], 1.0, True), ([20, 0, 0], 1.0, False),
                                               ([5] * 8, 1.0, False), ([0, 0, 0], 1.04, False)])
def test_camera_must_hold_still(shifts, zoom, still):
    frames = pictures(shifts, zoom)
    assert (harvest.camera_motion(frames, [(0.4, 0.3, 0.6, 0.8)] * len(frames)) is None) == still


def test_small_or_poorly_seen_shooters_are_rejected():
    from app.events import detect
    from tests.synth import make_shots

    seq, reps, _ = detect(make_shots(dips=(1.5,)))
    frames = dict(enumerate(pictures([0, 0])))
    seq.image[..., 1] = 0.5 + seq.world[..., 1] * 0.45  # large in frame
    assert harvest.quality_problem(seq, reps[0], 0.9, frames) is None
    assert "visible" in harvest.quality_problem(seq, reps[0], 0.7, frames)
    seq.image[..., 1] = 0.5 + seq.world[..., 1] * 0.1
    assert "frame height" in harvest.quality_problem(seq, reps[0], 0.9, frames)


def test_cropped_or_stretched_skeletons_are_rejected():
    from app.events import detect
    from tests.synth import make_shots

    seq, reps, _ = detect(make_shots(dips=(1.5,)))
    frames = dict(enumerate(pictures([0, 0])))
    seq.image[..., 1] = 0.5 + seq.world[..., 1] * 0.45
    problem = lambda: harvest.quality_problem(seq, reps[0], 0.9, frames)
    good_image, good_vis = seq.image.copy(), seq.vis.copy()
    assert problem() is None

    seq.vis[:, 27] = 0.69  # one ankle barely seen
    assert "ankle" in problem()
    seq.vis[:] = good_vis

    hips = good_image[:, [23, 24]].mean(1, keepdims=True)
    for legs in (3.0, 0.3):  # legs far too long, then far too short, for the torso
        seq.image[:, 25:29] = hips + (good_image[:, 25:29] - hips) * legs
        assert "proportions" in problem()
    seq.image[:] = good_image
    seq.image[:, [11, 12]] = hips + (good_image[:, [11, 12]] - hips) * 2.5  # stretched upper body
    assert "proportions" in problem()


def test_unsure_outcomes_are_discarded_without_downloading(monkeypatch, capsys):
    monkeypatch.setattr(harvest.ingest, "analyze_source", lambda *a, **k: pytest.fail("downloaded"))
    args = ["--add", "https://youtu.be/x", "--player", "Sue Bird", "--label", "unsure"]
    assert harvest.main(args) == 0 and "unsure" in capsys.readouterr().out


def test_retraining_keeps_the_old_model_when_brier_worsens(tmp_path, monkeypatch):
    path = tmp_path / "m.pt"
    options = dict(use_real=False, samples=800, epochs=2, compare=False, cache_dir=tmp_path / "sim")
    assert model.gated_train(path=path, **options)[0]  # nothing installed yet
    before = path.read_bytes()
    monkeypatch.setattr(model, "BRIER_TOLERANCE", -1.0)  # every candidate now counts as worse
    accepted, report = model.gated_train(path=path, **options)
    assert not accepted and "worse" in report["gate"]["problems"][0] and path.read_bytes() == before
    assert json.loads((tmp_path / "eval_report.json").read_text())["gate"]["accepted"] is False
    assert model.gated_train(path=path, force=True, **options)[0]
