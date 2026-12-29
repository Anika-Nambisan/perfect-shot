#!/usr/bin/env python3
"""Train the make-probability model on synthetic reps plus any real make/miss clips."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import model  # noqa: E402

trained = model.train()
print(f"Saved {model.MODEL_PATH}: {trained.info}")
