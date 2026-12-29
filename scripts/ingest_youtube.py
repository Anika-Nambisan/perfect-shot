#!/usr/bin/env python3
"""Ingest a YouTube URL (or local video) as benchmark / make / miss examples.

    python scripts/ingest_youtube.py URL --label benchmark --start 0:12 --end 0:40 --angle front
"""
import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import baseline, ingest, realdata  # noqa: E402
from app.metrics import METRIC_KEYS, rep_metrics  # noqa: E402
from app.sequence import rep_sequence  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="YouTube URL or path to a video file")
    parser.add_argument("--label", required=True, choices=ingest.LABELS)
    parser.add_argument("--start", help="seconds or M:SS")
    parser.add_argument("--end", help="seconds or M:SS")
    parser.add_argument("--hand", default="right", choices=("right", "left"))
    parser.add_argument("--angle", default="45", choices=baseline.ANGLES)
    parser.add_argument("--slowmo", type=float, default=1.0, help="4 if the footage is 4x slow motion")
    args = parser.parse_args(argv)
    if args.slowmo <= 0:
        parser.error("--slowmo must be positive")

    with tempfile.TemporaryDirectory() as tmp:
        try:
            *_, sequence, reps, rejected = ingest.analyze_source(
                args.source, Path(tmp), args.hand, args.start, args.end, args.slowmo)
        except Exception as error:  # yt-dlp and OpenCV raise many types; show the message
            print(f"Ingest failed: {error}", file=sys.stderr)
            return 1
        print(f"Detected {len(reps)} rep(s), rejected {len(rejected)}.")
        for rep in reps:
            print(f"  rep {rep.number}: dip {rep.t_dip:.2f}s, set {rep.t_set:.2f}s, release {rep.t_release:.2f}s")
        for item in rejected:
            print(f"  rejected at {item.time:.2f}s: {item.reason}")
        if not reps:
            return 1
        record(args, sequence, reps)
    return 0


def record(args, sequence, reps) -> None:
    key = f"{args.source}|{args.start}|{args.end}|{args.hand}"
    shots = [(rep_metrics(sequence, rep, args.hand), rep_sequence(sequence, rep, args.hand)) for rep in reps]
    if args.label == "benchmark":
        realdata.remove(key)
        standards = baseline.load()
        measured = [{k: features[k] for k in METRIC_KEYS} for features, _ in shots]
        baseline.save(baseline.add_benchmark(standards, args.angle, key, measured))
        print(f"Updated {args.angle} windows in {baseline.BASELINE_PATH}")
    else:
        path = realdata.save(key, [args.label] * len(shots), args.angle, shots)
        print(f"Saved {len(shots)} real {args.label} shot(s) to {path}")
    from app import model  # imported late: PyTorch is slow to load

    accepted, report = model.gated_train()
    print("Retrained model installed" if accepted else f"Model unchanged: {report['gate']['problems']}")


if __name__ == "__main__":
    raise SystemExit(main())
