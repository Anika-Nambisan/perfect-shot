#!/usr/bin/env python3
"""Simulate shots and cache them in data/ (training does this automatically if needed)."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import baseline, synthetic  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--n", type=int, default=12000)
parser.add_argument("--seed", type=int, default=7)
args = parser.parse_args()

data = synthetic.load_or_generate(baseline.load(), args.n, args.seed, ROOT / "data")
print(f"{len(data['made'])} simulated shots ({data['made'].mean():.0%} makes, "
      f"{data['attempts']} attempted) cached in {ROOT / 'data'}")
