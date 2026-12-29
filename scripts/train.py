#!/usr/bin/env python3
"""Train on simulated shots, fine-tune on data/real_shots/, and write models/eval_report.json.

The installed model is kept if the new one has a worse Brier score. --force installs it anyway.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true")
    accepted, report = model.gated_train(force=parser.parse_args().force)
    print(json.dumps(report, indent=2))
    print(f"Saved {model.MODEL_PATH}" if accepted else "NOT saved: " + "; ".join(report["gate"]["problems"]))
    return 0 if accepted else 3


if __name__ == "__main__":
    raise SystemExit(main())
