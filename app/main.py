"""FastAPI server: upload or link a clip, poll the job, watch the result."""
import hashlib
import os
import re
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import ingest, labels, model as models, personal as my, pipeline, pose
from .baseline import ANGLES
from .detect import MODEL_PATH as DETECTOR_MODEL
from .live import build_router
from .pose import MODEL_PATH as POSE_MODEL

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
VISION = ROOT / "node_modules" / "@mediapipe" / "tasks-vision"  # browser pose library
MAX_UPLOAD = 500 * 1024 * 1024
MAX_JOBS_KEPT = 8
MAX_PENDING = 4
YOUTUBE_ENABLED = os.environ.get("PERFECT_SHOT_YOUTUBE", "1") != "0"



@asynccontextmanager
async def lifespan(app: FastAPI):
    pose.warm()  # start the tracking processes now, so the first video does not wait for them
    worker.submit(pose.load_models)  # for clips tracked in this process
    yield


app = FastAPI(title="The Perfect Shot", lifespan=lifespan)


@app.exception_handler(Exception)
async def unexpected(request, error: Exception):
    """The page always gets a message it can show."""
    return JSONResponse({"detail": f"Server error: {str(error)[:200] or type(error).__name__}"}, status_code=500)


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


def source_key(source: str, options: dict) -> str:
    """The same clip analysed again gets the same key, so relabelling replaces rather than duplicates."""
    if not source.startswith(("http://", "https://")):
        digest = hashlib.sha1()
        with open(source, "rb") as handle:
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
        source = digest.hexdigest()
    return labels.upload_key(source, options["start"], options["end"], options["hand"])


def parse_lock(text: str) -> tuple[float, float, float] | None:
    """The tapped person as "x,y,t", optionally with their box ",x0,y0,x1,y1"; shares of the picture, t in s."""
    if not text.strip():
        return None
    try:
        values = tuple(float(part) for part in text.split(","))
        x, y, t = values[:3]
    except ValueError:
        raise HTTPException(422, "Bad tap position")
    if len(values) not in (3, 7) or not all(0 <= v <= 1 for v in (x, y, *values[3:])) or not 0 <= t < 86400:
        raise HTTPException(422, "Bad tap position")
    return values


def run_job(job_id: str, source: str, options: dict) -> None:
    job = jobs[job_id]

    def progress(stage, frames=None):
        if job["status"] != "done":  # drawing the video must not hide results already shown
            job.update(status="running", stage=stage, frames=frames)
            if stage == "Loaded from cache":
                job["cached"] = True  # stays: the stage itself passes faster than the page polls

    def ready(result, shots):
        """Scores are in: show them now, while the replay video is still being drawn."""
        result["video_url"] = f"/api/jobs/{job_id}/video"
        job.update(shots=shots, angle=result["angle"], source_key=key, labels={}, result=result,
                   video="rendering")
        job["status"] = "done"  # last, so a poll never sees "done" without the rest

    try:
        progress("Loading model")
        key = source_key(source, options)
        pipeline.analyze(source, job["dir"], current_model(), progress=progress, on_result=ready, **options)
        job["video"] = "ready"
    except Exception as error:  # surfaced to the user; yt-dlp/OpenCV raise many types
        if job["status"] == "done":
            job["video"] = "failed"  # the scores stand; only the replay is missing
        else:
            message = re.sub(r"\x1b\[[0-9;]*m", "", str(error))  # yt-dlp colours its errors
            job.update(status="error", error=message[:300] or type(error).__name__)
    finally:
        for file in job["dir"].iterdir():
            if file.name != "overlay.mp4":
                file.unlink(missing_ok=True)


def new_job() -> tuple[str, dict]:
    with jobs_lock:
        if sum(j["status"] in ("queued", "running") for j in jobs.values()) >= MAX_PENDING:
            raise HTTPException(429, "Busy: wait for the current analysis to finish")
        finished = [k for k, j in jobs.items() if j["status"] in ("done", "error") and j.get("video") != "rendering"]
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
            end: str = Form(""), hand: str = Form("auto"), angle: str = Form("45"), slowmo: float = Form(1.0),
            lock: str = Form(""), personal: str = Form("")):
    url = youtube_url.strip()
    if hand not in ("right", "left", "auto") or angle not in (*ANGLES, "auto"):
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

    tapped = parse_lock(lock)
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
    options = {"hand": hand, "angle": angle, "start": start, "end": end, "slowmo": slowmo, "lock": tapped,
               "personal": my.parse(personal)}
    worker.submit(run_job, job_id, source, options)
    return {"job_id": job_id}


def run_preview(job_id: str, url: str, start: float | None, end: float | None) -> None:
    """Fetch the clip so that the page can show it for tapping; the analysis then finds it in the cache."""
    job = jobs[job_id]
    folder = job["dir"]
    try:
        stage = lambda text: job.update(status="running", stage=text)
        stage("Starting")
        video = ingest.download_youtube(url, folder, start, end, stage)
        ingest.normalize(video, folder, None, None).replace(folder / "preview.mp4")
        job.update(preview_url=f"/api/jobs/{job_id}/preview", status="done")
    except Exception as error:  # surfaced to the user, as in run_job
        message = re.sub(r"\x1b\[[0-9;]*m", "", str(error))
        job.update(status="error", error=message[:300] or type(error).__name__)
    finally:
        for file in folder.iterdir():
            if file.name != "preview.mp4":
                file.unlink(missing_ok=True)


@app.post("/api/preview")
def preview(youtube_url: str = Form(""), start: str = Form(""), end: str = Form("")):
    url = youtube_url.strip()
    if not YOUTUBE_ENABLED:
        raise HTTPException(403, "YouTube import is turned off on this server")
    if not ingest.is_youtube_url(url):
        raise HTTPException(422, "That is not a YouTube URL")
    try:
        window = ingest.parse_time(start), ingest.parse_time(end)
        ingest.section_of(*window)
    except ValueError as error:
        raise HTTPException(422, str(error))
    job_id, _ = new_job()
    worker.submit(run_preview, job_id, url, *window)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}/preview")
def job_preview(job_id: str):
    path = jobs[job_id]["dir"] / "preview.mp4" if job_id in jobs else None
    if not path or not path.exists():
        raise HTTPException(404, "No preview")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Unknown or expired job")
    private = ("dir", "shots", "labels", "source_key", "angle")
    return {k: v for k, v in dict(jobs[job_id]).items() if k not in private}  # copy: the worker writes it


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


@app.get("/models/detector.tflite")
def detector_model():
    if not DETECTOR_MODEL.exists():
        raise HTTPException(404, "Object detector model missing; see README")
    return FileResponse(DETECTOR_MODEL, media_type="application/octet-stream")


live_router = build_router(lambda: current_model())
app.include_router(live_router)
app.include_router(my.build_router())
# Labels are for server jobs, and for clips analysed on the device (their session id stands in for a job id).
app.include_router(labels.build_router(
    lambda job_id: jobs[job_id] if "shots" in jobs.get(job_id, {}) else live_router.clip_job(job_id)))
app.mount("/vendor/tasks-vision", StaticFiles(directory=VISION, check_dir=False), name="vision")
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
