"""Ensemble of 1D-CNN + residual MLP networks that predicts make probability."""
import copy
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import baseline as baselines
from . import evaluate, realdata, synthetic
from .baseline import ANGLES
from .metrics import FEATURE_KEYS, METRIC_KEYS
from .sequence import CHANNELS

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "shot_model.pt"
CACHE_DIR = ROOT / "data"
REPORT_NAME = "eval_report.json"
VERSION = 3
OLD_VERSION = 2             # 13 features, mean/std scaling: still loads until it is retrained
MEMBERS = 3
TAB_SIZE = len(FEATURE_KEYS) + len(ANGLES)
SWAY = FEATURE_KEYS.index("sway")
REAL_WEIGHT = 3.0       # on top of the small learning rate, during fine-tuning
FOCAL_GAMMA = 1.0       # fine-tuning only: how strongly shots already predicted well are played down
MAX_CLASS_WEIGHT = 3.0  # makes and misses are balanced by at most this factor
SCALED_LIMIT = 8.0      # a scaled input is held within this, so a landmark spike cannot run away
MIN_REAL_EVAL = 50      # fewer real shots than this cannot support a score
MIN_GROUP_EVAL = 20     # and fewer than this cannot support a per-league score
MAX_LEAGUE_BOOST = 3.0  # so a handful of shots from one league cannot dominate
BRIER_TOLERANCE = 0.005 # training noise allowed before a new model counts as worse
# The make estimate while real shots are scarce (see calibrate). A prior, not a measured make rate.
PRIOR_SHOTS = 50        # real makes and misses before the network is used on its own
NETWORK_START = 0.25    # its share with none learned: enough to separate shots with the same form score
PRIOR_BAND = 0.15       # until then the estimate stays this close to the form-score prior
COUNTERFACTUAL_WEIGHT = 1.0  # an assumed miss counts like a simulated shot, a third of a real one
RATIO_KEYS = ("elbow_release", "knee_dip", "release_height", "dip_to_release")  # independent of body size
_DEFAULT = object()     # "use MODEL_PATH / CACHE_DIR as they are now"; None already means "do not write"


def form_prior(similarity: float) -> float:
    """Form Score (0-100) on the simulator's make range: 0 -> 8%, 82 -> 55%, 100 -> 65%."""
    return synthetic.WORST_P + (synthetic.BEST_P - synthetic.WORST_P) * float(np.clip(similarity, 0, 100)) / 100


def calibrate(probability: float, similarity: float, info: dict) -> float:
    """The make estimate to show, given what the installed model has learned from (its `info`).

    With n real makes and misses below PRIOR_SHOTS, w = NETWORK_START + (1 - NETWORK_START) * n / PRIOR_SHOTS
    and the estimate is w * network + (1 - w) * form_prior(similarity), held within PRIOR_BAND of the prior.
    From PRIOR_SHOTS on it is the network's own output. Only real labelled shots are counted in `info`.
    """
    n = info.get("real_makes", 0) + info.get("real_misses", 0)
    if n >= PRIOR_SHOTS:
        return probability
    prior = form_prior(similarity)
    weight = NETWORK_START + (1 - NETWORK_START) * n / PRIOR_SHOTS
    blended = weight * probability + (1 - weight) * prior
    return float(np.clip(blended, prior - PRIOR_BAND, prior + PRIOR_BAND))


class ShotNet(nn.Module):
    def __init__(self, use_sequence: bool = True, tab_size: int = TAB_SIZE):
        super().__init__()
        self.use_sequence = use_sequence
        if use_sequence:
            self.conv = nn.Sequential(
                nn.Conv1d(len(CHANNELS), 16, 5, padding=2), nn.GELU(),
                nn.Conv1d(16, 32, 3, padding=1), nn.GELU(),
                nn.AdaptiveAvgPool1d(3),  # early, middle and late thirds of the shot
                nn.Flatten(),
            )
        self.tab = nn.Sequential(nn.Linear(tab_size, 32), nn.GELU())
        joined = 32 + (96 if use_sequence else 0)
        self.fuse = nn.Sequential(nn.Linear(joined, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.2))
        self.block = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 64))
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 1))

    def forward(self, tab, seq):
        parts = [self.tab(tab)] + ([self.conv(seq)] if self.use_sequence else [])
        hidden = self.fuse(torch.cat(parts, dim=1))
        return self.head(hidden + self.block(hidden)).squeeze(-1)


def small_mlp() -> nn.Module:
    """The previous model (five metrics + front flag), kept only for comparison."""
    class Small(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

        def forward(self, tab, seq):
            columns = list(range(len(METRIC_KEYS))) + [len(FEATURE_KEYS) + ANGLES.index("front")]
            return self.net(tab[:, columns]).squeeze(-1)

    return Small()


def table(features: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Summary features plus camera angle. Sway is blanked where the camera cannot see it."""
    features = np.array(features, np.float32)
    features[angles != ANGLES.index("front"), SWAY] = 0.0
    return np.column_stack([features, np.eye(len(ANGLES), dtype=np.float32)[angles]])


def robust_scale(tab: np.ndarray, angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and interquartile range of each column, ignoring missing values.

    Sway is taken from the front views, the only ones that have it. A column with no spread between its
    quartiles is scaled by its standard deviation, or by 1 if it never varies.
    """
    columns = np.array(tab, np.float64)
    columns[angles != ANGLES.index("front"), SWAY] = np.nan
    center, scale = np.zeros(columns.shape[1]), np.ones(columns.shape[1])
    for i, column in enumerate(columns.T):
        known = column[np.isfinite(column)]
        if not len(known):
            continue
        low, center[i], high = np.percentile(known, [25, 50, 75])
        spread = high - low if high - low > 1e-3 else known.std()
        scale[i] = spread if spread > 1e-3 else 1.0
    return center.astype(np.float32), scale.astype(np.float32)


def _width(stats: dict) -> int:
    """How many measurements the model with these statistics takes."""
    return len(stats["tab_center"]) - len(ANGLES)


def _tensors(data: dict, stats: dict):
    raw = table(data["features"][:, :_width(stats)], data["angles"])
    tab = (torch.from_numpy(raw) - stats["tab_center"]) / stats["tab_scale"]
    if stats["robust"]:
        tab[torch.from_numpy(np.asarray(data["angles"]) != ANGLES.index("front")), SWAY] = 0.0
        tab = torch.nan_to_num(tab, nan=0.0).clamp(-SCALED_LIMIT, SCALED_LIMIT)  # missing = typical
    seq = (torch.from_numpy(np.array(data["sequences"], np.float32)) - stats["seq_mean"]) / stats["seq_std"]
    return tab, seq


def focal_loss(logits: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    """Cross-entropy per shot, scaled down by (1 - probability of the right answer) ** gamma."""
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return loss * (-torch.expm1(-loss)).clamp_min(1e-6) ** gamma if gamma else loss


def class_weights(made: np.ndarray) -> np.ndarray:
    """A weight per shot that evens out makes and misses, within MAX_CLASS_WEIGHT. All 1 if either is absent."""
    weights = np.ones(len(made))
    makes = int((made == 1).sum())
    if 0 < makes < len(made):
        for outcome, count in ((1, makes), (0, len(made) - makes)):
            weights[made == outcome] = np.clip(len(made) / (2 * count), 1 / MAX_CLASS_WEIGHT, MAX_CLASS_WEIGHT)
    return weights


def _fit(network, tab, seq, y, weights, epochs, lr, validation=None, seed=0, gamma=0.0):
    torch.manual_seed(seed)
    optimiser = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    best, best_state = float("inf"), None
    for _ in range(epochs):
        network.train()
        for batch in torch.randperm(len(y)).split(256):
            optimiser.zero_grad()
            loss = focal_loss(network(tab[batch], seq[batch]), y[batch], gamma)
            ((loss * weights[batch]).sum() / weights[batch].sum()).backward()
            optimiser.step()
        schedule.step()
        if validation:
            network.eval()
            with torch.no_grad():
                score = float(loss_fn(network(validation[0], validation[1]), validation[2]).mean())
            if score < best:
                best, best_state = score, copy.deepcopy(network.state_dict())
    if best_state:
        network.load_state_dict(best_state)
    return network.eval()


class Ensemble:
    def __init__(self, members, stats, temperature, references, info):
        self.members = [m.eval() for m in members]
        self.stats, self.temperature, self.references, self.info = stats, temperature, references, info

    def _logits(self, tab, seq):
        return torch.stack([m(tab, seq) for m in self.members])

    def predict_batch(self, data: dict):
        """(probability, disagreement between members), each of shape (n,)."""
        with torch.no_grad():
            p = torch.sigmoid(self._logits(*_tensors(data, self.stats)) / self.temperature)
        return p.mean(0).numpy(), p.std(0, unbiased=False).numpy()

    @staticmethod
    def _one(features: dict, sequence: np.ndarray, angle: str) -> dict:
        return {"features": np.array([[features.get(k, np.nan) for k in FEATURE_KEYS]], np.float32),
                "sequences": sequence[None], "angles": np.array([ANGLES.index(angle)])}

    def predict(self, features: dict, sequence: np.ndarray, angle: str) -> tuple[float, float]:
        p, spread = self.predict_batch(self._one(features, sequence, angle))
        return float(p[0]), float(spread[0])

    def attribute(self, features: dict, sequence: np.ndarray, angle: str, steps: int = 32):
        """Integrated gradients from the ideal rep to this one. Negative = hurts the make odds.

        Returns ({feature: value}, {sequence channel: value}).
        """
        tab, seq = _tensors(self._one(features, sequence, angle), self.stats)
        base_tab, base_seq = _tensors(self._one(*self.references[angle], angle), self.stats)
        keys = FEATURE_KEYS[:_width(self.stats)]
        missing = [i for i, key in enumerate(keys) if not np.isfinite(features.get(key, np.nan))]
        tab[0, missing] = base_tab[0, missing]  # an unknown measurement is not blamed for anything
        alpha = (torch.arange(steps) + 0.5) / steps
        path_tab = (base_tab + alpha[:, None] * (tab - base_tab)).requires_grad_(True)
        path_seq = (base_seq + alpha[:, None, None] * (seq - base_seq)).requires_grad_(True)
        output = (self._logits(path_tab, path_seq) / self.temperature).mean(0).sum()
        grad_tab, grad_seq = torch.autograd.grad(output, (path_tab, path_seq))
        by_feature = ((tab - base_tab) * grad_tab.mean(0))[0]
        by_channel = ((seq - base_seq) * grad_seq.mean(0))[0].sum(1)
        return ({key: float(by_feature[i]) for i, key in enumerate(keys)},
                {key: float(by_channel[i]) for i, key in enumerate(CHANNELS)})


def _references() -> dict:
    """An ideal simulated rep per camera angle: the starting point for attribution."""
    return {angle: synthetic.measure(synthetic.trajectory(synthetic.Shot(), angle=angle)) for angle in ANGLES}


def _take(data: dict, index) -> dict:
    return {key: value[index] for key, value in data.items() if isinstance(value, np.ndarray)}


def _join(a: dict, b: dict) -> dict:
    return {key: np.concatenate([a[key], b[key]]) for key in ("features", "sequences", "angles", "made")}


def fine_tune(members, stats, real: dict, replay: dict, epochs: int = 20, seed: int = 0,
              counterfactuals: bool = True):
    """Nudge copies of the members towards real outcomes, mixed with synthetic reps so they keep the basics.

    Counterfactual misses are derived here, from the shots passed in and nothing else, so a shot held out
    of `real` takes its counterfactual with it.

    The loss is focal, and once there are both real makes and real misses, the shots derived from real
    ones are also weighted to even out the two. Simulated shots keep weight 1.
    """
    rng = np.random.default_rng(seed)
    count = min(len(replay["made"]), max(4 * len(real["made"]), 512))
    real_inputs = {k: real[k] for k in replay if k in real}  # drop the tags the simulator has no use for
    data = _join(real_inputs, _take(replay, rng.choice(len(replay["made"]), count, replace=False)))
    visibility = real["features"][:, FEATURE_KEYS.index("visibility")]
    if "leagues" in real:
        balance = baselines.league_weights(list(real["leagues"]))
        visibility = visibility * np.clip(balance, 1 / MAX_LEAGUE_BOOST, MAX_LEAGUE_BOOST)
    weights = np.concatenate([REAL_WEIGHT * visibility, np.ones(count)])
    paired = realdata.counterfactual_misses(real) if counterfactuals else None
    if paired is not None:
        data = _join(data, paired)
        weights = np.concatenate([weights, COUNTERFACTUAL_WEIGHT * visibility[paired["pair"]]])
    if 0 < real["made"].sum() < len(real["made"]):  # assumed misses alone do not call for reweighting
        derived = np.r_[0:len(real["made"]), len(real["made"]) + count:len(weights)]
        weights[derived] *= class_weights(data["made"][derived])
    weights = torch.from_numpy(weights.astype(np.float32))
    tab, seq = _tensors(data, stats)
    y = torch.from_numpy(data["made"])
    return [_fit(copy.deepcopy(m), tab, seq, y, weights, epochs, 3e-4, seed=seed + i, gamma=FOCAL_GAMMA)
            for i, m in enumerate(members)]


def _evaluate_real(members, stats, temperature, real: dict | None, replay: dict, counterfactuals: bool = True):
    """Cross-validation that never tests on a clip it trained on.

    Returns (report, held-out predictions or None).
    """
    n = 0 if real is None else len(real["made"])
    sources = 0 if real is None else len(np.unique(real["source"]))
    if n < MIN_REAL_EVAL or sources < 2 or len(np.unique(real["made"])) < 2:
        return {"status": f"not enough real data: need {MIN_REAL_EVAL}+ shots from 2+ clips with makes and misses",
                "shots": n, "clips": sources}, None
    folds = min(5, sources)
    fold_of = real["source"] % folds
    predicted = np.zeros(n)
    for fold in range(folds):
        tuned = fine_tune(members, stats, _take(real, fold_of != fold), replay, seed=fold,
                          counterfactuals=counterfactuals)
        model = Ensemble(tuned, stats, temperature, {}, {})
        predicted[fold_of == fold] = model.predict_batch(_take(real, fold_of == fold))[0]
    report = {"status": f"{folds}-fold, grouped by clip", "clips": sources, **evaluate.report(real["made"], predicted)}
    return report, predicted


def group_report(shots: dict | None, predicted: np.ndarray | None, standards: dict,
                 unseen: np.ndarray | None = None) -> dict:
    """Per league (NBA, WNBA, user): shot counts, scores, and how the body-normalised ratios compare.

    `predicted` (held-out folds) and `unseen` (the model before fine-tuning) are for the labelled shots.
    """
    groups = {}
    for league in realdata.LEAGUES:
        mine = np.zeros(0, int) if shots is None else np.flatnonzero(shots["leagues"] == league)
        entry = {"shots": len(mine)}
        for outcome in realdata.RESULTS:
            entry[outcome] = int((shots["outcomes"][mine] == outcome).sum()) if len(mine) else 0
        entry["players"] = sorted(set(shots["players"][mine].tolist())) if len(mine) else []
        labelled = np.zeros(0, int) if shots is None else np.flatnonzero(shots["made"] >= 0)
        where = np.flatnonzero(shots["leagues"][labelled] == league) if len(labelled) else labelled
        scores = dict.fromkeys(("accuracy", "roc_auc", "brier"))
        if predicted is not None and len(where) >= MIN_GROUP_EVAL:
            made = shots["made"][labelled[where]]
            result = evaluate.report(made, predicted[where])
            scores = {key: result[key] for key in scores}
            entry["validation"] = "held-out clips"
        elif len(where) < MIN_GROUP_EVAL:
            entry["validation"] = f"not enough labelled shots ({len(where)}; need {MIN_GROUP_EVAL}+)"
        else:
            entry["validation"] = "no held-out score yet: cross-validation needs more real data (see real.status)"
        entry.update(scores)
        entry["without_fine_tuning"] = None
        if unseen is not None and len(where) >= MIN_GROUP_EVAL:
            entry["without_fine_tuning"] = evaluate.report(shots["made"][labelled[where]], unseen[where])
        entry["ratios"] = {}
        for key in RATIO_KEYS if len(mine) else ():
            values = shots["features"][mine, FEATURE_KEYS.index(key)]
            windows = [standards["windows"][ANGLES[a]][key] for a in shots["angles"][mine]]
            inside = [low <= v <= high for v, (low, high) in zip(values, windows)]
            entry["ratios"][key] = {"mean": round(float(values.mean()), 3), "std": round(float(values.std()), 3),
                                    "in_window": round(float(np.mean(inside)), 3)}
        groups[league] = entry
    return groups


def _temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """The single divisor that makes validation probabilities best calibrated."""
    candidates = np.linspace(0.5, 3.0, 101)
    losses = [float(nn.functional.binary_cross_entropy(torch.sigmoid(logits / t).mean(0), y)) for t in candidates]
    return float(candidates[int(np.argmin(losses))])


def train(baseline=None, real: dict | None = None, use_real: bool = True, samples: int = 16000, epochs: int = 25,
          seed: int = 7, path: Path | None = _DEFAULT, compare: bool = True,
          cache_dir: Path | None = _DEFAULT, installed: "Ensemble | None" = None,
          counterfactuals: bool = True) -> Ensemble:
    """Pre-train on simulated shots, evaluate, then fine-tune on any real ones."""
    path = MODEL_PATH if path is _DEFAULT else path
    cache_dir = CACHE_DIR if cache_dir is _DEFAULT else cache_dir
    baseline = baseline or baselines.load()
    if real is None and use_real:
        real = realdata.load()
    shots = real  # everything, including benchmark shots that have no outcome
    if shots is not None:
        labelled = shots["made"] >= 0
        real = _take(shots, labelled) if labelled.any() else None
    data = synthetic.load_or_generate(baseline, samples, seed, cache_dir)
    cut_train, cut_val = int(0.7 * samples), int(0.85 * samples)
    train_set = _take(data, slice(0, cut_train))
    val_set = _take(data, slice(cut_train, cut_val))
    test_set = _take(data, slice(cut_val, None))

    center, scale = robust_scale(table(train_set["features"], train_set["angles"]), train_set["angles"])
    sequences = torch.from_numpy(train_set["sequences"])
    stats = {
        "tab_center": torch.from_numpy(center), "tab_scale": torch.from_numpy(scale), "robust": True,
        "seq_mean": sequences.mean((0, 2), keepdim=True)[0],
        "seq_std": sequences.std((0, 2), keepdim=True)[0].clamp_min(1e-3),
    }
    fit_tab, fit_seq = _tensors(train_set, stats)
    val_tab, val_seq = _tensors(val_set, stats)
    y = torch.from_numpy(train_set["made"])
    val = (val_tab, val_seq, torch.from_numpy(val_set["made"]))

    def build(factory, offset):
        torch.manual_seed(seed + offset)
        return _fit(factory(), fit_tab, fit_seq, y, torch.ones(len(y)), epochs, 3e-3, val, seed + offset)

    members = [build(ShotNet, i) for i in range(MEMBERS)]
    with torch.no_grad():
        temperature = _temperature(torch.stack([m(val_tab, val_seq) for m in members]), val[2])
    references = _references()
    ensemble = Ensemble(members, stats, temperature, references, {})

    report = {"note": "Synthetic scores measure how well the simulator's rule was learned, not real accuracy.",
              "synthetic_test": {"ensemble": evaluate.report(test_set["made"], ensemble.predict_batch(test_set)[0])}}
    if installed is not None:  # the model in use, scored on the very same held-out shots
        report["installed_synthetic"] = evaluate.report(test_set["made"], installed.predict_batch(test_set)[0])
    unseen = None
    if real is not None:  # before fine-tuning, so these real shots are unseen
        unseen = ensemble.predict_batch(real)[0]
        report["real_without_fine_tuning"] = evaluate.report(real["made"], unseen)
    if compare:
        results = report["synthetic_test"]
        for name, factory in (("previous_small_mlp", small_mlp), ("without_sequence", lambda: ShotNet(False))):
            other = Ensemble([build(factory, 0)], stats, 1.0, references, {})
            results[name] = evaluate.report(test_set["made"], other.predict_batch(test_set)[0])
        results["simulator_ceiling"] = evaluate.report(test_set["made"], test_set["probability"])
        results["always_miss_accuracy"] = round(float(1 - test_set["made"].mean()), 4)

    report["real"], predicted = _evaluate_real(members, stats, temperature, real, train_set, counterfactuals)
    report["groups"] = group_report(shots, predicted, baseline, unseen)
    paired = None
    if real is not None:
        tuned = fine_tune(members, stats, real, train_set, counterfactuals=counterfactuals)
        ensemble = Ensemble(tuned, stats, temperature, references, {})
        paired = realdata.counterfactual_misses(real) if counterfactuals else None
        report["synthetic_test_after_fine_tuning"] = evaluate.report(test_set["made"],
                                                                     ensemble.predict_batch(test_set)[0])
    makes = 0 if real is None else int(real["made"].sum())
    ensemble.info = {"synthetic_reps": cut_train, "real_makes": makes,
                     "real_misses": 0 if real is None else len(real["made"]) - makes}
    report["training"] = {**ensemble.info, "counterfactual_misses": 0 if paired is None else len(paired["made"]),
                          "members": MEMBERS, "temperature": round(temperature, 3),
                          "parameters_per_member": sum(p.numel() for p in members[0].parameters())}

    ensemble.report = report
    if path:
        save(ensemble, path)
    return ensemble


def _write_atomic(path: Path, write) -> None:
    """Readers see the old file or the new one, never half of one, even with two writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(handle)
    temp = Path(name)
    try:
        write(temp)
        temp.chmod(0o644)  # mkstemp makes files private
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _write_report(path: Path, report: dict) -> None:
    _write_atomic(path, lambda temp: temp.write_text(json.dumps(report, indent=2) + "\n"))


def save(ensemble: Ensemble, path: Path | None = None) -> None:
    path = path or MODEL_PATH
    data = {"version": VERSION, "members": [m.state_dict() for m in ensemble.members], "stats": ensemble.stats,
            "temperature": ensemble.temperature, "info": ensemble.info,
            "references": {a: (f, torch.from_numpy(s)) for a, (f, s) in ensemble.references.items()}}
    _write_atomic(path, lambda temp: torch.save(data, temp))
    _write_report(path.parent / REPORT_NAME, ensemble.report)


def load(path: Path | None = None) -> Ensemble | None:
    """The installed model, or None if there is none from this version of the code."""
    path = path or MODEL_PATH
    if not path.exists():
        return None
    saved = torch.load(path, weights_only=True)
    version, stats = saved.get("version"), saved.get("stats")
    if version == OLD_VERSION:
        stats = {"tab_center": stats["tab_mean"], "tab_scale": stats["tab_std"], "robust": False,
                 "seq_mean": stats["seq_mean"], "seq_std": stats["seq_std"]}
    elif version != VERSION:
        return None
    members = []
    for state in saved["members"]:
        network = ShotNet(tab_size=len(stats["tab_center"]))
        network.load_state_dict(state)
        members.append(network)
    references = {a: (f, s.numpy()) for a, (f, s) in saved["references"].items()}
    return Ensemble(members, stats, saved["temperature"], references, saved["info"])


def brier_problems(report: dict) -> list[str]:
    """Why a freshly trained model should not replace the installed one (empty if it may)."""
    problems = []
    old, new = report.get("installed_synthetic"), report["synthetic_test"]["ensemble"]
    if old and new["brier"] > old["brier"] + BRIER_TOLERANCE:
        problems.append(f"simulated-shot Brier got worse: {old['brier']} -> {new['brier']}")
    real, base = report.get("real", {}), report.get("real_without_fine_tuning")
    if base and "brier" in real and real["brier"] > base["brier"] + BRIER_TOLERANCE:
        problems.append(f"fine-tuning hurts on held-out real shots: {base['brier']} -> {real['brier']}")
    return problems


def gated_train(path: Path | None = None, force: bool = False, **options) -> tuple[bool, dict]:
    """Retrain, but keep the installed model if Brier score degrades. Returns (accepted, report)."""
    path = path or MODEL_PATH
    installed = load(path)
    candidate = train(path=None, installed=installed, **options)
    report = candidate.report
    problems = brier_problems(report)
    accepted = force or installed is None or not problems
    report["gate"] = {"accepted": accepted, "problems": problems, "forced": force and bool(problems),
                      "real_shot_check": "applied" if "brier" in report.get("real", {}) else
                      "not possible yet: too few real shots, only the simulated-shot check ran"}
    if accepted:
        save(candidate, path)
    else:  # the installed model stays; record the refusal and the current shot counts beside its scores
        report_path = path.parent / REPORT_NAME
        current = json.loads(report_path.read_text()) if report_path.exists() else {}
        current.update(gate={**report["gate"], "rejected_scores": report["synthetic_test"]["ensemble"]},
                       groups=report.get("groups"))
        _write_report(report_path, current)
    return accepted, report


def load_or_train(path: Path | None = None) -> Ensemble:
    path = path or MODEL_PATH
    return load(path) or train(path=path)
