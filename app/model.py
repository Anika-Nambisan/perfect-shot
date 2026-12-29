"""Small PyTorch MLP that predicts make probability from the five metrics and camera angle."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import baseline as baselines
from . import ingest, synthetic
from .metrics import METRIC_KEYS

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "make_model.pt"
REAL_WEIGHT = 20.0  # one real rep counts as much as 20 synthetic ones


def build_network() -> nn.Sequential:
    return nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))


def features(metrics: list[dict], angles: list[str]) -> np.ndarray:
    return np.array([[m[k] for k in METRIC_KEYS] + [float(a == "front")] for m, a in zip(metrics, angles)],
                    dtype=np.float32)


class MakeModel:
    def __init__(self, network, mean, std, info):
        self.network, self.mean, self.std, self.info = network.eval(), mean, std, info

    def logit(self, x: torch.Tensor) -> torch.Tensor:
        return self.network((x - self.mean) / self.std).squeeze(-1)

    def predict(self, metrics: dict, angle: str) -> float:
        with torch.no_grad():
            x = torch.from_numpy(features([metrics], [angle]))
            return float(torch.sigmoid(self.logit(x))[0])

    def attribute(self, metrics: dict, reference: dict, angle: str, steps: int = 64) -> dict[str, float]:
        """Integrated gradients from the ideal rep to this one. Negative = hurts the make odds."""
        x = torch.from_numpy(features([metrics], [angle]))[0]
        base = torch.from_numpy(features([reference], [angle]))[0]
        alphas = ((torch.arange(steps) + 0.5) / steps)[:, None]
        path = (base + alphas * (x - base)).requires_grad_(True)
        self.logit(path).sum().backward()
        attribution = (x - base) * path.grad.mean(0)
        return {key: float(attribution[i]) for i, key in enumerate(METRIC_KEYS)}


def train(baseline=None, rows=None, samples=20000, epochs=40, seed=7, path: Path | None = MODEL_PATH) -> MakeModel:
    baseline = baseline or baselines.load()
    rows = ingest.load_dataset() if rows is None else rows
    real = [r for r in rows if r["label"] in ("make", "miss")]
    torch.manual_seed(seed)

    x_syn, front, y_syn = synthetic.generate(baseline, samples, seed)
    x = np.column_stack([x_syn, front]).astype(np.float32)
    holdout = len(x) // 10
    x_val, y_val = torch.from_numpy(x[:holdout]), torch.from_numpy(y_syn[:holdout])
    x, y = x[holdout:], y_syn[holdout:]
    weights = np.ones(len(x), np.float32)
    if real:
        x = np.concatenate([x, features([r["metrics"] for r in real], [r["angle"] for r in real])])
        y = np.concatenate([y, np.array([r["label"] == "make" for r in real], np.float32)])
        weights = np.concatenate([weights, np.full(len(real), REAL_WEIGHT, np.float32)])

    x, y, weights = map(torch.from_numpy, (x, y, weights))
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    network = build_network()
    model = MakeModel(network, mean, std, {})
    optimiser = torch.optim.Adam(network.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    network.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(256):
            optimiser.zero_grad()
            loss = (loss_fn(model.logit(x[batch]), y[batch]) * weights[batch]).sum() / weights[batch].sum()
            loss.backward()
            optimiser.step()
    network.eval()
    with torch.no_grad():
        val_loss = float(nn.functional.binary_cross_entropy_with_logits(model.logit(x_val), y_val))
    model.info = {"synthetic_reps": len(x_syn), "real_makes": sum(r["label"] == "make" for r in real),
                  "real_misses": sum(r["label"] == "miss" for r in real), "holdout_loss": round(val_loss, 4)}
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        torch.save({"state": network.state_dict(), "mean": mean, "std": std, "info": model.info}, temp)
        temp.replace(path)
    return model


def load_or_train(path: Path = MODEL_PATH) -> MakeModel:
    if not path.exists():
        return train(path=path)
    saved = torch.load(path, weights_only=True)
    network = build_network()
    network.load_state_dict(saved["state"])
    return MakeModel(network, saved["mean"], saved["std"], saved["info"])
