"""Checkpoint rebuilding, the real-outcome gate, the 12,000-shot corpus and the miss-type head."""
import threading

import numpy as np
import pytest
import torch

from app import baseline, coach, model, realdata, synthetic
from app.metrics import FEATURE_KEYS
from app.synthetic import MISS_MODES, Shot, measure, trajectory


def shot(angle="45", **flaws):
    return measure(trajectory(Shot(**flaws), angle=angle))


def stale(path, ensemble, width=16, version=3):
    """A checkpoint from code with a different feature vector (16 columns gave 256x18 vs 16x32)."""
    torch.save({"version": version, "members": [model.ShotNet(tab_size=width, modes=False).state_dict()],
                "temperature": 1.0, "info": {}, "references": {},
                "stats": {"tab_center": torch.zeros(model.TAB_SIZE + 1), "tab_scale": torch.ones(model.TAB_SIZE + 1),
                          "seq_mean": torch.zeros(6, 1), "seq_std": torch.ones(6, 1), "robust": True}}, path)


@pytest.fixture
def rebuilds(monkeypatch, ensemble):
    """Stand in for scripts/train.py: record the calls and write a good model."""
    calls = []
    monkeypatch.setattr(ensemble, "report", ensemble.report)
    monkeypatch.setattr(model, "_run_training", lambda path: (calls.append(path), model.save(ensemble, path)))
    monkeypatch.setattr(model, "_rebuild_failures", {})
    return calls


@pytest.mark.parametrize("kind", ["mismatch", "garbage", "newer", "missing"])
def test_an_unusable_checkpoint_is_backed_up_and_rebuilt_once(tmp_path, ensemble, rebuilds, monkeypatch, kind):
    path = tmp_path / "m.pt"
    if kind == "garbage":
        path.write_bytes(b"not a checkpoint")
    elif kind != "missing":
        stale(path, ensemble, version=99 if kind == "newer" else 3)
    before = path.read_bytes() if path.exists() else None
    assert model.load(path) is None
    results = []
    threads = [threading.Thread(target=lambda: results.append(model.load_or_train(path))) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4 and rebuilds == [path]
    kept = [p.read_bytes() for p in tmp_path.glob("m.pt.*.bak")]
    assert kept == ([] if before is None else [before])


def test_a_failed_rebuild_says_so_and_is_not_repeated(tmp_path, monkeypatch):
    path, calls = tmp_path / "m.pt", []
    path.write_bytes(b"broken")

    def fail(target):
        calls.append(target)
        raise RuntimeError("no disk space")

    monkeypatch.setattr(model, "_run_training", fail)
    monkeypatch.setattr(model, "_rebuild_failures", {})
    for _ in range(3):
        with pytest.raises(model.ModelError, match="no disk space.*restart"):
            model.load_or_train(path)
    assert len(calls) == 1 and path.read_bytes() == b"broken"


def test_a_retrain_does_not_replace_a_newer_models_checkpoint(tmp_path, ensemble, monkeypatch):
    path = tmp_path / "m.pt"
    stale(path, ensemble, version=99)
    before = path.read_bytes()
    monkeypatch.setattr(model, "train", lambda **options: ensemble)
    monkeypatch.setattr(ensemble, "report", dict(ensemble.report))
    accepted, report = model.gated_train(path=path)
    assert not accepted and "newer" in report["gate"]["problems"][-1] and path.read_bytes() == before


def test_a_cache_with_another_feature_width_is_simulated_again(tmp_path):
    std = baseline.load()
    first = synthetic.load_or_generate(std, 30, 1, tmp_path)
    cached = next(tmp_path.glob("synthetic_*.npz"))
    np.savez_compressed(cached, **{**first, "features": first["features"][:, :13]})
    again = synthetic.load_or_generate(std, 30, 1, tmp_path)
    assert again["features"].shape == (30, len(FEATURE_KEYS))
    assert list(np.bincount(again["angles"])) == [10, 10, 10]


@pytest.mark.parametrize("misses,tuned", [(0, False), (4, False), (5, True)])
def test_real_outcomes_are_learned_only_with_enough_misses(tmp_path, monkeypatch, misses, tuned):
    realdata.save("a", ["make"] * 8 + ["miss"] * misses, "45", [shot()] * (8 + misses), tmp_path / "real")
    calls, fine_tune = [], model.fine_tune
    monkeypatch.setattr(model, "fine_tune", lambda *a, **k: (calls.append(1), fine_tune(*a, **k))[1])
    trained = model.train(real=realdata.load(tmp_path / "real"), samples=600, epochs=1, path=None, compare=False,
                          cache_dir=tmp_path)
    assert bool(calls) is tuned
    assert (trained.info["real_makes"], trained.info["real_misses"]) == ((8, misses) if tuned else (0, 0))
    info = trained.info
    assert info["synthetic_reps"] + info["anchored_reps"] + info["validation_reps"] == info["training_samples"] == 600
    assert info["anchored_reps"] == 90 and trained.report["training"]["anchor_shots"] == 8 + misses
    final = trained.predict_batch(synthetic.load_or_generate(baseline.load(), 100, 1007, tmp_path))[0]
    assert trained.report["synthetic_test"]["ensemble"]["mean_probability"] == round(float(final.mean()), 4)


def test_variants_of_makes_are_labelled_by_the_rule_both_ways(tmp_path):
    realdata.save("a", ["make"] * 3, "45", [shot(), shot(knee_dip=150), shot(elbow_release=140)], tmp_path)
    variants = synthetic.anchored_shots(baseline.load(), realdata.load(tmp_path), 600)
    assert 0.2 < variants["made"].mean() < 0.65  # neither all makes nor all misses
    assert abs(variants["made"].mean() - variants["probability"].mean()) < 0.06
    assert ((variants["modes"] >= 0) == (variants["made"] == 0)).all()


@pytest.mark.parametrize("flaws,mode", [
    ({"knee_dip": 160}, "short"),
    ({"release_elevation": 118, "set_elevation": 112}, "flat"),
    ({"twist": 50}, "off_line"),
])
def test_the_miss_rule_points_the_physical_way(flaws, mode):
    chances = synthetic.miss_mode_probabilities(shot(**flaws)[0], baseline.load())
    assert chances.sum() == pytest.approx(1) and MISS_MODES[int(chances.argmax())] == mode


def rows(**deltas):
    return {key: {"delta": delta} for key, delta in deltas.items()}


def test_a_miss_type_is_shown_only_when_the_deltas_support_it():
    std, short = baseline.load(), {"short": 0.7, "flat": 0.2, "off_line": 0.1}
    assert coach.miss_mode_to_show(short, rows(knee_dip=20, elbow_release=0), std) == "short"
    assert coach.miss_mode_to_show(short, rows(knee_dip=0, elbow_release=0), std) is None   # clean form
    assert coach.miss_mode_to_show(short, rows(knee_dip=-20), std) is None                  # the opposite fault
    assert coach.miss_mode_to_show(short, rows(knee_dip=1, alignment=30), std) is None      # trivial support
    assert coach.miss_mode_to_show({"short": 0.4, "flat": 0.3, "off_line": 0.3}, rows(knee_dip=20), std) is None
    assert coach.miss_mode_to_show(None, rows(knee_dip=20), std) is None


def test_the_miss_type_chooses_the_cue_and_hold_and_drive_add_to_it():
    std = baseline.load()
    measured = rows(knee_dip=20.0, alignment=15.0)
    by_feature, by_channel = {"alignment": -1.0}, dict.fromkeys(("elbow", "knee", "shoulder", "wrist_height"), 0.0)
    assert coach.top_fix(measured, by_feature, by_channel, std)["metric"] == "alignment"
    fix = coach.top_fix(measured, by_feature, by_channel, std, "short")
    assert fix["metric"] == "knee_dip" and fix["cue"] == "Bend your knees" and "short" in fix["text"]
    flat = coach.top_fix(rows(trajectory_angle=-30.0), {}, by_channel, std, "flat", {"drive_ratio": 0.1})
    assert "more forward than up" in flat["text"]
    clean = coach.top_fix(rows(knee_dip=0.0), {}, by_channel, std, None, {"follow_through_hold": 0.1})
    assert clean["metric"] is None and clean["cue"] == "Hold it"


def test_assessments_carry_miss_modes(ensemble):
    std = baseline.load()
    good = coach.assess(*shot(), "45", ensemble, std)
    assert set(good["miss_modes"]) == set(MISS_MODES) and sum(good["miss_modes"].values()) == pytest.approx(1, abs=0.01)
    assert good["miss_mode"] is None
    stiff = coach.assess(*shot(knee_dip=162), "45", ensemble, std)
    assert stiff["miss_mode"] == "short" and stiff["fix"]["metric"] == "knee_dip"
    assert ensemble.report["miss_modes"]["accuracy"] > ensemble.report["miss_modes"]["always_most_common_accuracy"]


def test_a_version_3_model_loads_without_miss_modes(tmp_path, ensemble):
    path = tmp_path / "v3.pt"
    old = [model.ShotNet(modes=False) for _ in range(3)]
    for network, new in zip(old, ensemble.members):
        network.load_state_dict({k: v for k, v in new.state_dict().items() if not k.startswith("mode_head")})
    torch.save({"version": 3, "members": [m.state_dict() for m in old], "stats": ensemble.stats, "temperature": 1.0,
                "info": {}, "references": {a: (f, torch.from_numpy(s)) for a, (f, s) in ensemble.references.items()}},
               path)
    out = coach.assess(*shot(knee_dip=162), "45", model.load(path), baseline.load())
    assert out["miss_modes"] is None and out["miss_mode"] is None and out["fix"]["metric"]
