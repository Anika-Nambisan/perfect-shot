"""One video in, one JSON-ready result and an overlay video out."""
from pathlib import Path

import numpy as np

from . import baseline as baselines
from . import coach, ingest, overlay, personal as my
from .angle import detect_angle
from .metrics import rep_metrics
from .sequence import rep_sequence
from .status import joint_status


def analyze(source: str, workdir: Path, model, hand="right", angle="45", start=None, end=None,
            slowmo=1.0, progress=None, lock=None, on_result=None, personal=None) -> dict:
    """angle "auto" is detected from the shots; the result says which view was used.

    on_result(result, shots) is called once the shots are scored, before the overlay video exists.

    shots holds one (features, sequence) pair per rep, in order.
    """
    notify = progress or (lambda stage, frames=None: None)
    video, clip_start, clip_end, seq, reps, rejected = ingest.analyze_source(
        source, workdir, hand, start, end, slowmo, lambda frames: notify("Tracking 3D pose", frames), lock=lock,
        on_stage=notify)
    notify("Scoring form")
    standards = my.standards(personal, baselines.load())
    detected = angle == "auto"
    if detected:
        angle = video_angle(seq, reps)
    shots = [(rep_metrics(seq, rep, rep.hand or hand), rep_sequence(seq, rep, rep.hand or hand)) for rep in reps]
    assessments = [coach.assess(features, sequence, angle, model, standards) for features, sequence in shots]
    statuses = [joint_status(a) for a in assessments]
    fps = overlay.output_fps(seq, slowmo)

    message = None
    if not seq.valid.any():
        message = "No person was found. Keep your whole body in frame and try again."
    elif not reps:
        message = "No shot detected. Start recording before your dip and keep feet and hands in frame."
    mean = lambda key: round(sum(a[key] for a in assessments) / len(assessments)) if assessments else None
    result = {
        "message": message,
        "reps": [{"number": rep.number, "video_time": rep.release / fps,
                  "dip_time": rep.dip / fps, **a, "joints": joints,
                  "hand": rep.hand or hand, "hand_detected": hand == "auto"}
                 for rep, a, joints in zip(reps, assessments, statuses)],
        "rejected": [{"time": round(r.time, 2), "reason": r.reason} for r in rejected],
        "summary": {"count": len(reps), "make_probability": mean("make_probability"),
                    "similarity": mean("similarity"), "recurring": coach.recurring_flaw(assessments)},
        "model": model.info,
        "angle": angle,
        "angle_detected": detected,
    }
    if on_result:
        on_result(result, shots)
    notify("Drawing skeleton overlay")
    overlay.render(video, clip_start, clip_end, seq, reps, hand, workdir / "overlay.mp4", slowmo, statuses=statuses)
    return result


def video_angle(seq, reps: list) -> str:
    """The camera view, from dip to release of every shot; from the whole clip if there are none."""
    return detect_angle(seq.take(np.concatenate([np.arange(r.dip, r.release + 1) for r in reps])) if reps else seq)
