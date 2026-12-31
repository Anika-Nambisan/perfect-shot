"""Disk cache of downloaded YouTube clips, so the same window of a video is fetched only once.

An entry is <key>.<ext> plus <key>.json holding the clip's size and SHA-1. Both are written to temporary
files and renamed into place, the description last, and a clip is checked against it every time it is
read, so a partial or damaged entry is never served. Least recently used entries are dropped first.
"""
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "youtube"
MAX_CLIPS = 20
MAX_BYTES = 200 * 1024 * 1024
STALE_S = 3600  # leftovers of a write that was killed

_lock = threading.Lock()  # one writer or evictor at a time in this process
_key_locks: dict[str, threading.Lock] = {}


def video_id(url: str) -> str | None:
    parsed = urlparse(url)
    parts = parsed.path.strip("/").split("/")
    if parsed.hostname == "youtu.be":
        found = parts[0]
    elif len(parts) > 1 and parts[0] in ("shorts", "embed", "live", "v"):
        found = parts[1]
    else:
        found = parse_qs(parsed.query).get("v", [""])[0]
    return found if re.fullmatch(r"[A-Za-z0-9_-]{11}", found) else None


def key_for(video: str, start: float | None, end: float | None) -> str:
    """Hashed, because video ids differ only by case and some filesystems ignore case."""
    window = ",".join("" if t is None else f"{t:.3f}" for t in (start, end))
    return hashlib.sha1(f"{video},{window}".encode()).hexdigest()


def key_lock(key: str) -> threading.Lock:
    """Held while a clip is fetched, so two jobs wanting it download it once."""
    with _lock:
        return _key_locks.setdefault(key, threading.Lock())


def _copy(source: Path, target) -> tuple[int, str]:
    digest, size = hashlib.sha1(), 0
    with open(source, "rb") as handle:
        while chunk := handle.read(1 << 20):
            target.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def _drop(key: str) -> None:
    # The description goes first: without it the clip is no longer an entry.
    for path in (CACHE_DIR / f"{key}.json", *CACHE_DIR.glob(f"{key}.*")):
        path.unlink(missing_ok=True)


def get(key: str, folder: Path) -> Path | None:
    """A private copy of the cached clip in `folder` (safe from later eviction), or None."""
    meta_path = CACHE_DIR / f"{key}.json"
    out = None
    try:
        meta = json.loads(meta_path.read_text())
        out = folder / Path(meta["name"]).name
        with open(out, "wb") as handle:
            found = _copy(CACHE_DIR / out.name, handle)
        if found != (meta["size"], meta["sha1"]):
            raise ValueError("damaged entry")
        os.utime(meta_path)  # most recently used
        return out
    except (OSError, ValueError, KeyError, TypeError):
        if out is not None:
            out.unlink(missing_ok=True)
        if meta_path.exists():
            with _lock:
                _drop(key)
        return None


def _write(name: str, fill):
    """Fills a temporary file, then renames it to `name` in one step."""
    handle = tempfile.NamedTemporaryFile(dir=CACHE_DIR, suffix=".tmp", delete=False)
    try:
        with handle:
            value = fill(handle)
        os.replace(handle.name, CACHE_DIR / name)
        return value
    finally:
        Path(handle.name).unlink(missing_ok=True)


def put(key: str, video: Path) -> None:
    """Best effort: a full disk must not fail the analysis."""
    if video.stat().st_size > MAX_BYTES:
        return
    name = f"{key}{video.suffix}"
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with _lock:
            size, sha1 = _write(name, lambda handle: _copy(video, handle))
            meta = json.dumps({"name": name, "size": size, "sha1": sha1}).encode()
            _write(f"{key}.json", lambda handle: handle.write(meta))
            _evict()
    except OSError:
        pass


def _evict() -> None:
    for leftover in CACHE_DIR.glob("*.tmp"):
        if time.time() - leftover.stat().st_mtime > STALE_S:
            leftover.unlink(missing_ok=True)
    entries = []
    for meta_path in CACHE_DIR.glob("*.json"):
        try:
            entries.append((meta_path.stat().st_mtime_ns, json.loads(meta_path.read_text())["size"], meta_path.stem))
        except (OSError, ValueError, KeyError, TypeError):
            _drop(meta_path.stem)
    clips, total = 0, 0
    for _, size, key in sorted(entries, reverse=True):  # newest first
        clips, total = clips + 1, total + size
        if clips > MAX_CLIPS or total > MAX_BYTES:
            _drop(key)
