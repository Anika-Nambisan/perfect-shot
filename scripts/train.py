#!/usr/bin/env python3
"""Train on simulated shots, fine-tune on data/real_shots/, and write models/eval_report.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import model  # noqa: E402

trained = model.train()
print(json.dumps(trained.report, indent=2))
print(f"Saved {model.MODEL_PATH}")
