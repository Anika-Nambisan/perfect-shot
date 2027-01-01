"""Make/miss labels for the shots of an analysed clip, kept as training data."""
import threading
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from . import realdata, retrain


class Label(BaseModel):
    job_id: str
    rep: int = Field(ge=0, strict=True)  # 0-based
    outcome: Literal["make", "miss", "skip"]


def upload_key(digest: str, start: str, end: str, hand: str) -> str:
    """The training-data key of an uploaded or on-device clip, from the SHA-1 of its file."""
    return "|".join(["upload", digest, start, end, hand])


def remove_manual_keys(key: str) -> None:
    """A clip labelled when the hand was chosen by hand holds the same shots: do not count them twice."""
    if key.startswith("upload|") and key.endswith("|auto"):
        for hand in ("right", "left"):
            realdata.remove(key.removesuffix("auto") + hand)


def build_router(get_job) -> APIRouter:
    """get_job(job_id) -> None, or {"shots": [(features, sequence)], "angle", "source_key", "labels": {}}."""
    router = APIRouter(prefix="/api")
    lock = threading.Lock()

    @router.post("/label")
    def label(body: Label, background_tasks: BackgroundTasks):
        if not retrain.enabled():
            raise HTTPException(403, "Training is turned off on this server")
        job = get_job(body.job_id)
        if job is None:
            raise HTTPException(404, "Unknown or expired job")
        if body.rep >= len(job["shots"]):
            raise HTTPException(422, "No such shot in this clip")
        with lock:
            before = job["labels"]
            after = {rep: outcome for rep, outcome in before.items() if rep != body.rep}
            if body.outcome != "skip":
                after[body.rep] = body.outcome
            # Unchanged labels leave the file alone, so skipping never erases an earlier analysis of the same clip.
            if after != before:
                if after:
                    reps = sorted(after)
                    realdata.save(job["source_key"], [after[r] for r in reps], job["angle"],
                                  [job["shots"][r] for r in reps])
                    remove_manual_keys(job["source_key"])
                else:
                    realdata.remove(job["source_key"])
                before.clear()
                before.update(after)
                retrain.schedule(background_tasks)
            return {"saved": len(after)}

    @router.get("/model-status")
    def model_status():
        return retrain.status()

    return router
