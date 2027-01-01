"""Score shots detected in the browser, and keep the auto-judged ones for training.

A session is either a live camera session, or (with `clip`) one video file analysed on the device,
whose shots are labelled through /api/label like those of a server job.
"""
import re
import threading
from collections import OrderedDict

import numpy as np
from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from . import baseline as baselines
from . import coach, ingest, labels, personal, realdata, retrain, status
from .angle import detect_angle
from .baseline import ANGLES
from .events import HANDS, UNSURE_HAND, Rep, pick_hand
from .metrics import rep_metrics
from .pose import PoseSequence, smooth
from .sequence import rep_sequence

MAX_SESSIONS = 20
MAX_REPS = 500
MAX_FRAMES = 300


class Frame(BaseModel):
    t: float
    valid: bool
    world: list[list[float]] = Field(min_length=33, max_length=33)
    image: list[list[float]] = Field(min_length=33, max_length=33)
    vis: list[float] = Field(min_length=33, max_length=33)


class Clip(BaseModel):
    """A video file that stayed on the device: the SHA-1 of its bytes and the range analysed."""
    digest: str = Field(pattern=r"^[0-9a-f]{40}$")
    start: str = Field("", max_length=16)
    end: str = Field("", max_length=16)


class Shot(BaseModel):
    session_id: str
    hand: str  # "right", "left" or "auto"
    detected: str | None = None  # with "auto": the hand the browser's own detector told
    angle: str
    aspect: float = Field(gt=0.1, lt=10)
    frames: list[Frame] = Field(min_length=5, max_length=MAX_FRAMES)
    dip: int
    set_point: int
    release: int
    clip: Clip | None = None
    personal: dict | None = None  # made shots for My Baseline, see app/personal.py


class Outcome(BaseModel):
    session_id: str
    rep_id: int
    result: str


def _sequence(shot: Shot) -> PoseSequence:
    try:
        arrays = [np.array([getattr(f, name) for f in shot.frames], float) for name in ("t", "world", "image", "vis")]
    except ValueError:
        raise HTTPException(422, "Frames are malformed")
    t, world, image, vis = arrays
    shapes_ok = world.shape[1:] == (33, 3) and image.shape[1:] == (33, 2)
    if not shapes_ok or not all(np.isfinite(a).all() for a in arrays) or not (np.diff(t) > 0).all():
        raise HTTPException(422, "Frames are malformed")
    valid = np.array([f.valid for f in shot.frames])
    return PoseSequence(t, world, image, vis, valid, shot.aspect)


def build_router(get_model) -> APIRouter:
    router = APIRouter(prefix="/api")
    sessions: "OrderedDict[str, dict]" = OrderedDict()
    lock = threading.Lock()

    @router.get("/warmup")
    def warmup():
        """Load (or, the first time, train) the model before the countdown starts."""
        return get_model().info

    @router.post("/score-rep")
    def score_rep(shot: Shot):
        hand_ok = shot.hand in (*HANDS, "auto") and shot.detected in (None, *HANDS)
        if not hand_ok or shot.angle not in (*ANGLES, "auto"):
            raise HTTPException(422, "Unknown hand or camera angle")
        if not re.fullmatch(r"[0-9a-f]{8,64}", shot.session_id):
            raise HTTPException(422, "Bad session id")
        if not 0 <= shot.dip <= shot.set_point <= shot.release < len(shot.frames) or shot.dip == shot.release:
            raise HTTPException(422, "Shot events are out of order")
        key = None
        if shot.clip:
            try:
                ingest.parse_time(shot.clip.start), ingest.parse_time(shot.clip.end)
            except ValueError as error:
                raise HTTPException(422, str(error))
            key = labels.upload_key(shot.clip.digest, shot.clip.start, shot.clip.end, shot.hand)
        seq = smooth(_sequence(shot))
        hand = shot.hand
        if hand == "auto":
            hand = shot.detected or pick_hand(seq, float(seq.t[shot.release]))
            if not hand:
                raise HTTPException(422, UNSURE_HAND)
        rep = Rep(1, shot.dip, shot.set_point, shot.release,
                  float(seq.t[shot.dip]), float(seq.t[shot.set_point]), float(seq.t[shot.release]), hand)
        features, motion = rep_metrics(seq, rep, hand), rep_sequence(seq, rep, hand)
        angle, detected = shot.angle, shot.angle == "auto"
        if detected:
            with lock:  # one camera: later shots of a session keep its first view
                earlier = sessions.get(shot.session_id)
            angle = earlier["angle"] if earlier else detect_angle(seq.take(slice(shot.dip, shot.release + 1)))
        assessment = coach.assess(features, motion, angle, get_model(),
                                  personal.standards(shot.personal, baselines.load()))
        with lock:
            session = sessions.setdefault(shot.session_id,
                                          {"angle": angle, "reps": [], "source_key": key, "labels": {}})
            if session["source_key"] != key or (key and session["angle"] != angle):
                raise HTTPException(409, "This session belongs to another video or setup")
            sessions.move_to_end(shot.session_id)
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)
            if len(session["reps"]) >= MAX_REPS:
                raise HTTPException(429, "Session is full; start a new one")
            session["reps"].append({"shot": (features, motion), "assessment": assessment, "result": None})
            rep_id = len(session["reps"]) - 1
            recurring = coach.recurring_flaw([r["assessment"] for r in session["reps"]])
        return {"rep_id": rep_id, "recurring": recurring, "joints": status.joint_status(assessment), **assessment,
                "angle": angle, "angle_detected": detected,
                "hand": hand, "hand_detected": shot.hand == "auto"}

    @router.post("/rep-result")
    def rep_result(outcome: Outcome, background_tasks: BackgroundTasks):
        """Record a make or miss (90 degree side view only). 'unknown' takes it back out."""
        if outcome.result not in ("make", "miss", "unknown"):
            raise HTTPException(422, "Result must be make, miss or unknown")
        with lock:
            session = sessions.get(outcome.session_id)
            if not session or not 0 <= outcome.rep_id < len(session["reps"]):
                raise HTTPException(404, "Unknown shot")
            if session["source_key"]:
                raise HTTPException(409, "Label the shots of a video with /api/label")
            if session["angle"] != "90":
                raise HTTPException(409, "Makes are only tracked from the 90 degree side view")
            if not retrain.enabled():  # public servers keep no training data
                return {"saved": 0}
            session["reps"][outcome.rep_id]["result"] = None if outcome.result == "unknown" else outcome.result
            judged = [r for r in session["reps"] if r["result"]]
            key = f"live:{outcome.session_id}"
            if judged:
                realdata.save(key, [r["result"] for r in judged], "90", [r["shot"] for r in judged])
            else:
                realdata.remove(key)
            retrain.schedule(background_tasks)
        return {"saved": len(judged)}

    def clip_job(session_id: str) -> dict | None:
        """What /api/label needs for a video analysed on the device (see labels.build_router)."""
        with lock:
            session = sessions.get(session_id)
            if not session or not session["source_key"]:
                return None
            sessions.move_to_end(session_id)
            return {"shots": [r["shot"] for r in session["reps"]], "angle": session["angle"],
                    "source_key": session["source_key"], "labels": session["labels"]}

    router.clip_job = clip_job
    return router
