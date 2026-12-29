"""FastAPI server: upload or link a clip, poll the job, watch the result."""
import os
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import ingest, model as models, pipeline
from .baseline import ANGLES
from .live import build_router
from .pose import MODEL_PATH as POSE_MODEL

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
VISION = ROOT / "node_modules" / "@mediapipe" / "tasks-vision"  # browser pose library
MAX_UPLOAD = 500 * 1024 * 1024
MAX_JOBS_KEPT = 8
MAX_PENDING = 4
YOUTUBE_ENABLED = os.environ.get("PERFECT_SHOT_YOUTUBE", "1") != "0"

app = FastAPI(title="The Perfect Shot")
jobs: "OrderedDict[str, dict]" = OrderedDict()
jobs_lock = threading.Lock()
worker = ThreadPoolExecutor(max_workers=1)  # pose estimation is CPU-bound
_model = {"stamp": None, "value": None}
_model_lock = threading.Lock()


def current_model():
    """Reload if a training run has written a newer file."""
    path = models.MODEL_PATH
    with _model_lock:
        if _model["value"] is None or (path.exists() and path.stat().st_mtime != _model["stamp"]):
            _model["value"] = models.load_or_train()
            _model["stamp"] = path.stat().st_mtime if path.exists() else None
        return _model["value"]


def run_job(job_id: str, source: str, options: dict) -> None:
    job = jobs[job_id]

    def progress(stage, frames=None):
        job.update(status="running", stage=stage, frames=frames)

    try:
        progress("Loading model")
        result = pipeline.analyze(source, job["dir"], current_model(), progress=progress, **options)
        result["video_url"] = f"/api/jobs/{job_id}/video"
        job.update(status="done", result=result)
    except Exception as error:  # surfaced to the user; yt-dlp/OpenCV raise many types
        job.update(status="error", error=str(error)[:300])
    finally:
        for file in job["dir"].iterdir():
            if file.name != "overlay.mp4":
                file.unlink(missing_ok=True)


def new_job() -> tuple[str, dict]:
    with jobs_lock:
        if sum(j["status"] in ("queued", "running") for j in jobs.values()) >= MAX_PENDING:
            raise HTTPException(429, "Busy: wait for the current analysis to finish")
        finished = [k for k, j in jobs.items() if j["status"] in ("done", "error")]
        while len(jobs) >= MAX_JOBS_KEPT and finished:
            shutil.rmtree(jobs.pop(finished.pop(0))["dir"], ignore_errors=True)
        job_id = uuid.uuid4().hex
        jobs[job_id] = {"status": "queued", "stage": "Waiting", "dir": Path(tempfile.mkdtemp(prefix="shot-"))}
        return job_id, jobs[job_id]


def discard(job_id: str) -> None:
    shutil.rmtree(jobs.pop(job_id)["dir"], ignore_errors=True)


@app.get("/api/config")
def config():
    return {"youtube": YOUTUBE_ENABLED}


@app.post("/api/analyze")
def analyze(file: UploadFile | None = File(None), youtube_url: str = Form(""), start: str = Form(""),
            end: str = Form(""), hand: str = Form("right"), angle: str = Form("45"), slowmo: float = Form(1.0)):
    url = youtube_url.strip()
    if hand not in ("right", "left") or angle not in ANGLES:
        raise HTTPException(422, "Unknown hand or camera angle")
    if not 1 <= slowmo <= 16:
        raise HTTPException(422, "Slow-motion factor must be between 1 and 16")
    if bool(file and file.filename) == bool(url):
        raise HTTPException(422, "Send either a video file or a YouTube URL")
    if url and not YOUTUBE_ENABLED:
        raise HTTPException(403, "YouTube import is turned off on this server")
    if url and not ingest.is_youtube_url(url):
        raise HTTPException(422, "That is not a YouTube URL")
    try:
        ingest.parse_time(start), ingest.parse_time(end)
    except ValueError as error:
        raise HTTPException(422, str(error))

    job_id, job = new_job()
    source = url
    if not url:
        suffix = Path(file.filename).suffix.lower()
        source = str(job["dir"] / f"upload{suffix if suffix in ('.mp4', '.mov', '.m4v', '.webm') else '.mp4'}")
        size = 0
        with open(source, "wb") as handle:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    discard(job_id)
                    raise HTTPException(413, "Video is larger than 500 MB")
                handle.write(chunk)
    options = {"hand": hand, "angle": angle, "start": start, "end": end, "slowmo": slowmo}
    worker.submit(run_job, job_id, source, options)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Unknown or expired job")
    return {k: v for k, v in dict(jobs[job_id]).items() if k != "dir"}  # copy: the worker writes it


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str):
    path = jobs[job_id]["dir"] / "overlay.mp4" if job_id in jobs else None
    if not path or not path.exists():
        raise HTTPException(404, "No video")
    return FileResponse(path, media_type="video/mp4")


@app.get("/models/pose.task")
def pose_model():
    if not POSE_MODEL.exists():
        raise HTTPException(404, "Pose model missing; see README")
    return FileResponse(POSE_MODEL, media_type="application/octet-stream")


app.include_router(build_router(lambda: current_model()))
app.mount("/vendor/tasks-vision", StaticFiles(directory=VISION, check_dir=False), name="vision")
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
