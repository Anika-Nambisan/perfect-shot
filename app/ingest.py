"""Turn a YouTube URL or local file into detected reps."""
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import imageio_ffmpeg
import yt_dlp
from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor
from yt_dlp.utils import download_range_func

from .events import detect
from .pose import MAX_FPS, MAX_SIDE, extract_pose

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtube-nocookie.com"}
LABELS = ("benchmark", "make", "miss")
MAX_DOWNLOAD_S = 600
WHOLE_VIDEO_S = 180  # up to this long, fetching everything and cutting locally is over twice as fast
TRANSCODE_TIMEOUT_S = 180


def parse_time(value) -> float | None:
    """Accepts seconds, M:SS or H:MM:SS."""
    if value in (None, ""):
        return None
    text = str(value).strip()
    if not re.fullmatch(r"(\d+:){0,2}\d+(\.\d+)?", text):
        raise ValueError(f"Bad timestamp {text!r}; use seconds or M:SS")
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def is_youtube_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and parsed.hostname in YOUTUBE_HOSTS


def download_options(folder: Path, start: float | None, end: float | None) -> dict:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # yt-dlp's section downloader ignores the "ffmpeg_location" option when used as a library,
    # so the pip-installed ffmpeg also has to be registered in its context variable.
    FFmpegPostProcessor._ffmpeg_location.set(ffmpeg)
    options = {
        "format": "bv*[height<=720][vcodec^=avc1]/bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]/b",
        "outtmpl": str(folder / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "socket_timeout": 20,  # a stalled connection must fail, not wait for ever
        "ffmpeg_location": ffmpeg,
        "js_runtimes": {name: {} for name in ("deno", "node") if shutil.which(name)},
    }
    if start is not None or end is not None:
        section = (start or 0.0, end if end is not None else (start or 0.0) + MAX_DOWNLOAD_S)
        if not 0 < section[1] - section[0] <= MAX_DOWNLOAD_S:
            raise ValueError(f"end must be after start, at most {MAX_DOWNLOAD_S // 60} minutes later")
        options["download_ranges"] = download_range_func(None, [section])
        options["force_keyframes_at_cuts"] = True
    else:
        def too_long(info, *, incomplete=False):
            if (info.get("duration") or 0) > MAX_DOWNLOAD_S:
                return "Video is longer than 10 minutes; pass start and end"
        options["match_filter"] = too_long
    return options


def fetch(url: str, folder: Path, start: float | None, end: float | None) -> Path:
    with yt_dlp.YoutubeDL(download_options(folder, start, end)) as ydl:
        ydl.download([url])
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix != ".part"]
    if not files:
        raise ValueError("Nothing was downloaded (video too long, private or unavailable)")
    return max(files, key=lambda p: p.stat().st_size)


def download_youtube(url: str, folder: Path, start: float | None, end: float | None) -> tuple[Path, bool]:
    """Download video only (no audio). Returns (path, whether it is already cut to start/end)."""
    if not is_youtube_url(url):
        raise ValueError("Only YouTube URLs are accepted")
    cut = start is not None or end is not None
    if cut:
        download_options(folder, start, end)  # rejects a bad range before going online
        with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True, "socket_timeout": 20}) as ydl:
            duration = ydl.extract_info(url, download=False, process=False).get("duration")
        cut = not duration or duration > WHOLE_VIDEO_S
    return fetch(url, folder, *((start, end) if cut else (None, None))), cut


def normalize(video: Path, folder: Path, start: float | None = None, end: float | None = None) -> Path:
    """Any codec, size or frame rate -> small 15 FPS H.264 that decodes quickly, cut to start/end.

    Timestamps are kept (frames are chosen by time), so results still line up with the source.
    """
    out = folder / "normalized.mp4"
    side = f"min({MAX_SIDE},iw)", f"min({MAX_SIDE},ih)"
    scale = f"scale='if(gte(iw,ih),{side[0]},-2)':'if(gte(iw,ih),-2,{side[1]})'"
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-nostdin"]
    command += ["-ss", str(start)] if start else []
    command += ["-t", str(end - (start or 0.0))] if end is not None else []
    command += ["-i", str(video), "-an", "-vf", f"{scale},fps={MAX_FPS:g}", "-c:v", "libx264",
                "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", str(out)]
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=TRANSCODE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise ValueError("Converting this video took too long. Trim it and try again.")
    except subprocess.CalledProcessError:
        raise ValueError("This video could not be read. Try exporting it as a .mp4 or .mov.")
    return out


def analyze_source(source: str, workdir: Path, hand="right", start=None, end=None, slowmo=1.0, progress=None,
                   lock=None, on_stage=lambda stage: None):
    """Returns (video_path, offset_start, offset_end, smoothed_sequence, reps, rejected).

    lock: optional (x, y, t) tap on the shooter; t is in seconds of the source video.
    """
    start, end = parse_time(start), parse_time(end)
    if start is not None and end is not None and end <= start:
        raise ValueError("end must be after start")
    if source.startswith(("http://", "https://")):
        on_stage("Downloading video")
        video, cut = download_youtube(source, workdir, start, end)
    else:
        video, cut = Path(source), False
        if not video.is_file():
            raise ValueError(f"No such file: {source}")
    on_stage("Reading video")
    video = normalize(video, workdir, *((None, None) if cut else (start, end)))
    if lock is not None:
        lock = (lock[0], lock[1], lock[2] - (start or 0.0))  # the working copy starts at `start`
    start = end = None
    on_stage("Tracking 3D pose")
    sequence = extract_pose(video, start, end, slowmo, progress, hand=hand, lock=lock)
    clean, reps, rejected = detect(sequence, hand)
    return video, start, end, clean, reps, rejected
