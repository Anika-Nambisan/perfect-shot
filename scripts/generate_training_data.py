#!/usr/bin/env python3
"""Write the synthetic reps to CSV so they can be inspected."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import baseline, synthetic  # noqa: E402
from app.metrics import METRIC_KEYS  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--n", type=int, default=20000)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic.csv")
args = parser.parse_args()

x, front, made = synthetic.generate(baseline.load(), args.n, args.seed)
args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow([*METRIC_KEYS, "front", "made"])
    for row, f, m in zip(x, front, made):
        writer.writerow([*(round(float(v), 3) for v in row), int(f), int(m)])
print(f"Wrote {args.n} reps to {args.out} ({made.mean():.0%} makes)")
