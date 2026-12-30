import json

import numpy as np
import pytest

from app import baseline, coach, evaluate, model, realdata, synthetic
from app.metrics import FEATURE_KEYS
from app.sequence import CHANNELS, SEQ_LEN
from app.synthetic import Shot, measure, trajectory


def shot(angle="45", **flaws):
    return measure(trajectory(Shot(**flaws), angle=angle))


def test_features_and_sequence_shape():
    features, sequence = shot()
    assert set(features) == set(FEATURE_KEYS)
    assert sequence.shape == (len(CHANNELS), SEQ_LEN) and np.isfinite(sequence).all()
    assert sequence[0, -1] > sequence[0, 0] and sequence[1, -1] > sequence[1, 0]  # elbow and knee straighten


@pytest.mark.parametrize("flaw,key,direction", [
    ({"knee_lag": 0.42, "rise": 0.8}, "knee_lag", 1),
    ({"sway": 0.35}, "sway", 1),
    ({"release_elevation": 120, "set_elevation": 116}, "trajectory_angle", -1),
    ({"hitch": 1.0, "rise": 0.9}, "hitch", 1),
    ({"rise": 0.35, "knee_lag": 0.05}, "elbow_speed", 1),
])
def test_each_failure_mode_moves_its_measurement(flaw, key, direction):
    change = shot("front", **flaw)[0][key] - shot("front")[0][key]
    assert change * direction > {"hitch": 0.2, "trajectory_angle": 20, "knee_lag": 0.08,
                                 "sway": 0.2, "elbow_speed": 100}[key]


def test_body_sway_only_counts_from_the_front():
    features = np.array([[1.0] * len(FEATURE_KEYS)] * 3, np.float32)
    swayed = model.table(features, np.array([0, 1, 2]))[:, FEATURE_KEYS.index("sway")]
    assert list(swayed) == [1, 0, 0]
    std = baseline.load()
    assert "sway" in baseline.compare_mechanics(shot("front")[0], "front", std)
    assert "sway" not in baseline.compare_mechanics(shot("90")[0], "90", std)


def test_tracking_noise_is_about_seven_degrees():
    from app.geometry import joint_angle
    rng = np.random.default_rng(0)
    clean = trajectory(Shot())
    elbow = lambda seq: joint_angle(*[seq.world[:, j] for j in (12, 14, 16)])
    errors = [elbow(n) - elbow(clean)
              for n in (synthetic.add_tracking_noise(clean, "45", rng) for _ in range(40))]
    assert 4 < np.sqrt(np.mean(np.square(errors))) < 10


def test_network_size(ensemble):
    assert len(ensemble.members) == 3
    assert sum(p.numel() for p in model.ShotNet().parameters()) == 19505


def test_learned_something_and_reports_it(ensemble):
    results = ensemble.report["synthetic_test"]["ensemble"]
    assert results["roc_auc"] > 0.62 and results["brier"] < 0.24
    assert sum(results["confusion_matrix"].values()) == results["shots"] == 450
    assert "not enough" in ensemble.report["real"]["status"]


@pytest.mark.parametrize("flaws,angle,fixes", [
    ({"elbow_release": 140}, "45", {"elbow_release"}),
    ({"knee_dip": 150}, "45", {"knee_dip"}),
    ({"twist": 45}, "45", {"alignment", "shoulder_release"}),
    ({"sway": 0.4}, "front", {"sway"}),
    ({"knee_lag": 0.42, "rise": 0.8}, "90", {"knee_lag"}),
    ({"release_elevation": 120, "set_elevation": 116}, "45",
     {"trajectory_angle", "shoulder_release", "release_height"}),
])
def test_fix_names_the_flaw(ensemble, flaws, angle, fixes):
    std = baseline.load()
    good = coach.assess(*shot(angle), angle, ensemble, std)
    bad = coach.assess(*shot(angle, **flaws), angle, ensemble, std)
    assert good["fix"]["metric"] is None
    assert bad["fix"]["metric"] in fixes
    # Leg-drive timing moves the estimate only a few points, which is within training noise.
    slack = 3 if "knee_lag" in flaws else 0
    assert bad["make_probability"] < good["make_probability"] + slack
    assert 0 <= bad["uncertainty"] <= 50


def test_save_and_reload(tmp_path):
    path = tmp_path / "m.pt"
    trained = model.train(use_real=False, samples=800, epochs=2, path=path, compare=False, cache_dir=tmp_path)
    loaded = model.load_or_train(path)
    features, sequence = shot()
    assert loaded.predict(features, sequence, "45") == pytest.approx(trained.predict(features, sequence, "45"))
    assert json.loads((tmp_path / "eval_report.json").read_text())["training"]["members"] == 3


def test_real_shots_are_stored_per_source(tmp_path):
    one = shot()
    realdata.save("a", ["make"], "45", [one], tmp_path)
    realdata.save("b", ["miss", "miss"], "front", [one, one], tmp_path)
    realdata.save("a", ["miss"], "45", [one], tmp_path)
    data = realdata.load(tmp_path)
    assert len(data["made"]) == 3 and data["made"].sum() == 0 and len(set(data["source"])) == 2
    realdata.remove("b", tmp_path)
    assert len(realdata.load(tmp_path)["made"]) == 1
    with pytest.raises(ValueError):
        realdata.save("c", ["airball"], "45", [one], tmp_path)


def test_real_shots_fine_tune_the_ensemble(tmp_path):
    """Simulated 'real' shots that keep missing with good form should pull its odds down."""
    folder = tmp_path / "real"
    for i in range(4):
        realdata.save(f"clip{i}", ["miss"] * 14 + ["make"], "45", [shot()] * 15, folder)
    options = dict(samples=1500, epochs=4, path=None, compare=False, cache_dir=tmp_path / "sim")
    plain = model.train(use_real=False, **options)
    tuned = model.train(real=realdata.load(folder), **options)
    features, sequence = shot()
    assert tuned.predict(features, sequence, "45")[0] < plain.predict(features, sequence, "45")[0] - 0.1
    assert tuned.info["real_misses"] == 56 and tuned.info["real_makes"] == 4
    real = tuned.report["real"]
    assert real["shots"] == 60 and "grouped by clip" in real["status"] and "brier" in real


def test_auc_and_report():
    made = np.array([0, 0, 1, 1], np.float32)
    assert evaluate.roc_auc(made, np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
    assert evaluate.roc_auc(made, np.full(4, 0.5)) == 0.5
    assert evaluate.report(made, np.array([0.2, 0.9, 0.1, 0.8]))["confusion_matrix"] == {
        "true_make": 1, "false_make": 1, "false_miss": 1, "true_miss": 1}


def test_recurring_flaw():
    fix = lambda m: {"fix": {"metric": m, "cue": m, "text": m}}
    out = coach.recurring_flaw([fix("knee_dip"), fix("sway"), fix("knee_dip"), fix(None)])
    assert out["metric"] == "knee_dip" and out["count"] == 2 and out["total"] == 4
    assert coach.recurring_flaw([fix(None)]) is None


def learned(n):
    return {"real_makes": n, "real_misses": 0}


def test_high_form_never_shows_a_contradictory_make_estimate():
    assert model.form_prior(82) == pytest.approx(0.5474)
    for n in range(model.PRIOR_SHOTS):
        assert model.calibrate(0.13, 82, learned(n)) >= model.form_prior(82) - model.PRIOR_BAND - 1e-9
        assert model.calibrate(0.95, 30, learned(n)) <= model.form_prior(30) + model.PRIOR_BAND + 1e-9
    assert model.calibrate(0.45, 82, learned(0)) == pytest.approx(0.25 * 0.45 + 0.75 * 0.5474)
    assert model.calibrate(0.45, 82, learned(25)) == pytest.approx(0.625 * 0.45 + 0.375 * 0.5474)
    assert model.calibrate(0.13, 82, learned(50)) == 0.13
    assert model.calibrate(0.13, 82, {"synthetic_reps": 11200}) == model.calibrate(0.13, 82, learned(0))


def test_assessment_blends_the_network_with_the_form_score(ensemble, monkeypatch):
    monkeypatch.setattr(ensemble, "predict", lambda *a: (0.13, 0.02))
    for n, blended in ((0, True), (60, False)):
        monkeypatch.setattr(ensemble, "info", learned(n))
        out = coach.assess(*shot(), "45", ensemble, baseline.load())
        expected = model.calibrate(0.13, out["similarity"], learned(n))
        assert out["make_probability"] == round(100 * expected) and out["uncertainty"] == 2
        assert (out["make_probability"] > 13) is blended


def pro_shots(tmp_path):
    one = shot()
    realdata.save("w", ["make", "make", "miss"], "45", [one] * 3, tmp_path, league="WNBA")
    realdata.save("n", ["make", "benchmark"], "front", [one] * 2, tmp_path, league="NBA")
    realdata.save("u", ["make"], "45", [one], tmp_path)
    realdata.save("x", ["make"], "45", [shot(knee_dip=170)], tmp_path, league="NBA")
    return realdata.load(tmp_path)


def test_counterfactuals_pair_each_pro_make_with_a_worse_copy(tmp_path):
    real = pro_shots(tmp_path)
    before = {k: v.copy() for k, v in real.items()}
    files = sorted(tmp_path.iterdir())
    paired = realdata.counterfactual_misses(real)
    sources = np.flatnonzero((real["made"] == 1) & (real["leagues"] != "user"))
    assert list(paired["pair"]) == list(sources) and not paired["made"].any()
    assert list(paired["source"]) == list(real["source"][sources])
    assert set(paired["flaws"]) == set(realdata.FLAWS)
    at = FEATURE_KEYS.index
    for row, flaw, features, sequence in zip(paired["pair"], paired["flaws"], paired["features"], paired["sequences"]):
        was = real["features"][row]
        if flaw == "dropped_elbow":
            assert features[at("elbow_release")] <= was[at("elbow_release")] - 20
            assert sequence[0, -1] < real["sequences"][row, 0, -1] - 19
        elif flaw == "shallow_dip":
            assert features[at("knee_dip")] >= was[at("knee_dip")] + 10
            assert sequence[1].min() > real["sequences"][row, 1].min()
        else:
            assert features[at("dip_to_release")] < 0.7 * was[at("dip_to_release")]
    assert all(np.array_equal(real[k], before[k]) for k in real) and sorted(tmp_path.iterdir()) == files
    realdata.save("s", ["make"], "45", [shot()], tmp_path / "amateur")
    assert realdata.counterfactual_misses(realdata.load(tmp_path / "amateur")) is None
    assert realdata.counterfactual_misses(None) is None


def test_counterfactuals_stay_with_their_source_and_out_of_the_scores(tmp_path, monkeypatch):
    folder = tmp_path / "real"
    for i in range(5):
        realdata.save(f"clip{i}", ["make"] * 9 + ["miss"] * 2, "45", [shot()] * 11, folder, league="WNBA")
    derived, derive = [], realdata.counterfactual_misses

    def spy(shots, *args):
        derived.append(set(shots["source"]))
        return derive(shots, *args)

    monkeypatch.setattr(realdata, "counterfactual_misses", spy)
    trained = model.train(real=realdata.load(folder), samples=800, epochs=2, path=None, compare=False,
                          cache_dir=tmp_path / "sim")
    assert derived[:5] == [set(range(5)) - {fold} for fold in range(5)]  # never from a held-out clip
    assert trained.report["real"]["shots"] == trained.report["real_without_fine_tuning"]["shots"] == 55
    assert trained.info == {"synthetic_reps": 560, "real_makes": 45, "real_misses": 10}
    assert trained.report["training"]["counterfactual_misses"] == 45
    assert len(realdata.load(folder)["made"]) == 55
