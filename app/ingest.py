"""Turn a YouTube URL or local file into detected reps, and record labelled ones."""
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urlparse

import imageio_ffmpeg
import yt_dlp
from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor
from yt_dlp.utils import download_range_func

from .events import detect
from .pose import extract_pose

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "dataset.jsonl"
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtube-nocookie.com"}
LABELS = ("benchmark", "make", "miss")
MAX_DOWNLOAD_S = 600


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
        "format": "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]/b",
        "outtmpl": str(folder / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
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


def download_youtube(url: str, folder: Path, start: float | None, end: float | None) -> Path:
    """Download video only (no audio). With start/end, only that section is fetched."""
    if not is_youtube_url(url):
        raise ValueError("Only YouTube URLs are accepted")
    return fetch(url, folder, start, end)


def analyze_source(source: str, workdir: Path, hand="right", start=None, end=None, slowmo=1.0, progress=None):
    """Returns (video_path, offset_start, offset_end, smoothed_sequence, reps, rejected)."""
    start, end = parse_time(start), parse_time(end)
    if start is not None and end is not None and end <= start:
        raise ValueError("end must be after start")
    if source.startswith(("http://", "https://")):
        video = download_youtube(source, workdir, start, end)
        start = end = None  # the download is already cut to the section
    else:
        video = Path(source)
        if not video.is_file():
            raise ValueError(f"No such file: {source}")
    sequence = extract_pose(video, start, end, slowmo, progress)
    clean, reps, rejected = detect(sequence, hand)
    return video, start, end, clean, reps, rejected


def load_dataset(path: Path = DATASET) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save_rows(rows: list[dict], source_key: str, path: Path = DATASET) -> None:
    """Replace any earlier rows from the same source so re-ingesting never duplicates."""
    kept = [r for r in load_dataset(path) if r["source_key"] != source_key]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r) + "\n" for r in kept + rows))
    temp.replace(path)
