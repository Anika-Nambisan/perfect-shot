"""One video in, one JSON-ready result and an overlay video out."""
from pathlib import Path

from . import baseline as baselines
from . import coach, ingest, overlay
from .metrics import rep_metrics
from .sequence import rep_sequence


def analyze(source: str, workdir: Path, model, hand="right", angle="45", start=None, end=None,
            slowmo=1.0, progress=None) -> dict:
    notify = progress or (lambda stage, frames=None: None)
    notify("Finding your pose")
    video, clip_start, clip_end, seq, reps, rejected = ingest.analyze_source(
        source, workdir, hand, start, end, slowmo, lambda frames: notify("Finding your pose", frames))
    standards = baselines.load()
    assessments = [coach.assess(rep_metrics(seq, rep, hand), rep_sequence(seq, rep, hand), angle, model, standards)
                   for rep in reps]
    notify("Drawing skeleton overlay")
    fps = overlay.render(video, clip_start, clip_end, seq, reps, hand, workdir / "overlay.mp4", slowmo)

    message = None
    if not seq.valid.any():
        message = "No person was found. Keep your whole body in frame and try again."
    elif not reps:
        message = "No shot detected. Start recording before your dip and keep feet and hands in frame."
    mean = lambda key: round(sum(a[key] for a in assessments) / len(assessments)) if assessments else None
    return {
        "message": message,
        "reps": [{"number": rep.number, "video_time": rep.release / fps,
                  "dip_time": rep.dip / fps, **a} for rep, a in zip(reps, assessments)],
        "rejected": [{"time": round(r.time, 2), "reason": r.reason} for r in rejected],
        "summary": {"count": len(reps), "make_probability": mean("make_probability"),
                    "similarity": mean("similarity"), "recurring": coach.recurring_flaw(assessments)},
        "model": model.info,
        "angle": angle,
    }
