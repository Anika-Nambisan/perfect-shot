#!/usr/bin/env python3
"""Train on simulated shots, fine-tune on data/real_shots/, and write models/eval_report.json.

Each NBA/WNBA make is paired with a counterfactual miss (the same rep with a dropped elbow, shallow dip
or rushed release) for fine-tuning only; --no-counterfactuals leaves them out. They are never saved,
counted as real shots or used to score the model.

Real outcomes fine-tune the model only once there are 5 or more real misses beside the makes.
The installed model is kept if the new one has a worse Brier score. --force installs it anyway.
--rebuild PATH (used by the app) writes a new model there if the file is missing or does not fit this code.

--smoke-test is a quick end-to-end check for CI on a tiny simulated set. It writes to a temporary
directory (or --out) and never touches models/ or data/. The model it makes is not worth using.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import model, realdata, synthetic  # noqa: E402


def smoke_test(out: Path) -> list[str]:
    """Train, export and reload in `out`. Returns what went wrong (empty if nothing)."""
    path, report_path = out / "shot_model.pt", out / model.REPORT_NAME
    out.mkdir(parents=True, exist_ok=True)
    for stale in (path, report_path):  # so a leftover cannot pass for this run's output
        stale.unlink(missing_ok=True)
    shot = synthetic.measure(synthetic.trajectory(synthetic.Shot(), angle="45"))
    for clip, label, league in (("smoke-a", "make", "WNBA"), ("smoke-b", "miss", "user")):
        realdata.save(clip, [label] * 6, "45", [shot] * 6, out / "real_shots", league=league)

    model.gated_train(path=path, real=realdata.load(out / "real_shots"), samples=800, epochs=2,
                      compare=False, cache_dir=out)

    problems = [f"{p.name} was not written" for p in (path, report_path) if not p.is_file()]
    if problems:
        return problems
    loaded = model.load(path)
    if loaded is None:
        return [f"{path.name} could not be loaded back"]
    probability, _ = loaded.predict(*shot, "45")
    if not 0 <= probability <= 1:
        problems.append(f"the reloaded model predicts {probability}")
    saved = json.loads(report_path.read_text())
    if "synthetic_test" not in saved:
        problems.append(f"{report_path.name} has no test scores")
    if loaded.predict_modes(*shot, "45") is None or "miss_modes" not in saved:
        problems.append("the miss-type head is missing")
    if saved.get("training", {}).get("counterfactual_misses") != 6:  # one per WNBA make
        problems.append("counterfactual misses were not paired with the WNBA makes")
    return problems


def run_smoke_test(out: Path | None) -> int:
    if out is None:
        with tempfile.TemporaryDirectory(prefix="smoke-") as folder:
            problems = smoke_test(Path(folder))
    else:
        problems = smoke_test(out)
    print("Smoke test FAILED: " + "; ".join(problems) if problems else "Smoke test passed")
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-counterfactuals", action="store_true", help="fine-tune on real shots only")
    parser.add_argument("--out", type=Path, help="where --smoke-test writes (default: a temporary directory)")
    parser.add_argument("--rebuild", type=Path, help="write a new model here if this one does not fit")
    args = parser.parse_args()
    if args.out and not args.smoke_test:
        parser.error("--out only applies to --smoke-test")
    if args.smoke_test:
        if args.out and any(args.out.resolve().is_relative_to(ROOT / name) for name in ("models", "data")):
            parser.error("--out must be outside models/ and data/")
        return run_smoke_test(args.out)

    if args.rebuild:
        if not model.is_current(args.rebuild):
            model.backup(args.rebuild)
            model.train(path=args.rebuild, compare=False)
        return 0

    accepted, report = model.gated_train(force=args.force, counterfactuals=not args.no_counterfactuals)
    print(json.dumps(report, indent=2))
    print(f"Saved {model.MODEL_PATH}" if accepted else "NOT saved: " + "; ".join(report["gate"]["problems"]))
    return 0 if accepted else 3


if __name__ == "__main__":
    raise SystemExit(main())
