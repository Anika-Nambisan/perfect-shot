import pytest
import torch

from app import baseline, coach, model, synthetic

GOOD = {"elbow_release": 170, "knee_dip": 108, "alignment": 6, "release_height": 2.0, "dip_to_release": 0.6}


@pytest.fixture(scope="module")
def trained():
    return model.train(rows=[], path=None, epochs=20)


def test_network_size():
    assert sum(p.numel() for p in model.build_network().parameters()) == 769


def test_learns_the_synthetic_rule(trained):
    std = baseline.load()
    x, front, _ = synthetic.generate(std, 2000, seed=99)
    truth = synthetic.true_make_probability(x, front, std)
    with torch.no_grad():
        inputs = torch.tensor([[*r, f] for r, f in zip(x.tolist(), front.tolist())], dtype=torch.float32)
        predicted = torch.sigmoid(trained.logit(inputs)).numpy()
    assert abs(predicted - truth).mean() < 0.05


@pytest.mark.parametrize("metric,value,cue", [
    ("elbow_release", 120, "Extend your elbow"),
    ("knee_dip", 155, "Bend your knees"),
    ("alignment", 50, "Square up"),
    ("release_height", 1.2, "Release higher"),
    ("dip_to_release", 1.3, "Quicker release"),
])
def test_fix_names_the_flaw(trained, metric, value, cue):
    std = baseline.load()
    good = coach.assess(GOOD, "45", trained, std)
    bad = coach.assess({**GOOD, metric: value}, "45", trained, std)
    assert good["fix"]["metric"] is None
    assert bad["fix"]["metric"] == metric and bad["fix"]["cue"] == cue
    assert bad["make_probability"] < good["make_probability"]
    assert bad["similarity"] < good["similarity"]


def test_real_reps_move_the_model(tmp_path):
    rows = [{"label": "miss", "angle": "45", "metrics": GOOD}] * 100
    plain = model.train(rows=[], path=None, epochs=5, samples=4000)
    taught = model.train(rows=rows, path=tmp_path / "m.pt", epochs=5, samples=4000)
    assert taught.predict(GOOD, "45") < plain.predict(GOOD, "45") - 0.1
    reloaded = model.load_or_train(tmp_path / "m.pt")
    assert reloaded.info["real_misses"] == 100
    assert reloaded.predict(GOOD, "45") == pytest.approx(taught.predict(GOOD, "45"))


def test_recurring_flaw():
    fix = lambda m: {"fix": {"metric": m, "cue": m, "text": m}}
    out = coach.recurring_flaw([fix("knee_dip"), fix("alignment"), fix("knee_dip"), fix(None)])
    assert out["metric"] == "knee_dip" and out["count"] == 2 and out["total"] == 4
    assert coach.recurring_flaw([fix(None)]) is None
