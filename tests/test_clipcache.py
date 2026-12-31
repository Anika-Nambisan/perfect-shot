"""The YouTube clip cache and download progress. No network, and never the real cache folder."""
import os
import threading
import time
from pathlib import Path

import pytest

from app import clipcache, ingest, main, youtube

URL = "https://youtu.be/abcDEF12345"


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(clipcache, "CACHE_DIR", tmp_path / "cache")
    return tmp_path / "cache"


def folder(tmp_path, name):
    (tmp_path / name).mkdir()
    return tmp_path / name


def clip(tmp_path, data=b"x" * 100, name="abcDEF12345.mp4"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


@pytest.mark.parametrize("url", [URL, "https://www.youtube.com/watch?t=3&v=abcDEF12345",
                                 "https://youtube.com/shorts/abcDEF12345", "https://www.youtube.com/live/abcDEF12345"])
def test_every_link_form_names_the_same_video(url):
    assert clipcache.video_id(url) == "abcDEF12345"


def test_keys_separate_videos_by_case_and_windows():
    keys = {clipcache.key_for(*args) for args in (("abcdefghijk", 0, 5), ("ABCDEFGHIJK", 0, 5),
                                                  ("abcdefghijk", 0, 6), ("abcdefghijk", None, None))}
    assert len(keys) == 4
    assert clipcache.video_id("https://youtu.be/../../etc") is None


def test_a_stored_clip_comes_back_as_a_private_copy(tmp_path, cache):
    clipcache.put("k", clip(tmp_path))
    out = clipcache.get("k", folder(tmp_path, "job"))
    assert out.read_bytes() == b"x" * 100 and out.parent != cache
    assert sorted(p.name for p in cache.iterdir()) == ["k.json", "k.mp4"]


@pytest.mark.parametrize("damage", [
    lambda cache: (cache / "k.mp4").write_bytes(b"x" * 50),   # cut short
    lambda cache: (cache / "k.mp4").write_bytes(b"y" * 100),  # same size, other bytes
    lambda cache: (cache / "k.mp4").unlink(),
    lambda cache: (cache / "k.json").write_text("{"),
    lambda cache: (cache / "k.json").unlink(),                # killed before the description was written
])
def test_a_damaged_or_partial_entry_is_never_served(tmp_path, cache, damage):
    clipcache.put("k", clip(tmp_path))
    damage(cache)
    job = folder(tmp_path, "job")
    assert clipcache.get("k", job) is None and not list(job.iterdir())


def test_the_least_recently_used_clips_are_dropped(tmp_path, cache, monkeypatch):
    monkeypatch.setattr(clipcache, "MAX_CLIPS", 2)
    source = clip(tmp_path)
    job = folder(tmp_path, "job")
    for age, key in ((300, "a"), (200, "b")):
        clipcache.put(key, source)
        os.utime(cache / f"{key}.json", (time.time() - age,) * 2)
    assert clipcache.get("a", job)  # now newer than b
    clipcache.put("c", source)
    assert sorted(p.stem for p in cache.glob("*.json")) == ["a", "c"]
    monkeypatch.setattr(clipcache, "MAX_BYTES", 150)
    clipcache.put("d", source)
    assert sorted(p.name for p in cache.iterdir()) == ["d.json", "d.mp4"]
    clipcache.put("big", clip(tmp_path, b"z" * 151, "big.mp4"))
    assert not (cache / "big.json").exists()


@pytest.fixture
def downloads(monkeypatch):
    """Stands in for yt-dlp: counts the downloads and writes a small file."""
    calls = []

    def fetch(url, where, start, end, on_percent, found):
        calls.append(url)
        time.sleep(0.05)
        on_percent(64)
        return clip(where)

    monkeypatch.setattr(ingest, "fetch", fetch)
    monkeypatch.setattr(ingest, "is_complete", lambda video, seconds: True)
    return calls


def test_the_second_analysis_of_a_window_is_not_downloaded(tmp_path, downloads):
    stages = []
    ingest.download_youtube(URL, folder(tmp_path, "one"), 1.0, 5.0, stages.append)
    assert stages == ["Downloading clip...", "Downloading clip... 64%"]
    stages.clear()
    began = time.perf_counter()
    path = ingest.download_youtube("https://www.youtube.com/watch?v=abcDEF12345", folder(tmp_path, "two"),
                                   1.0, 5.0, stages.append)
    assert time.perf_counter() - began < 0.2
    assert stages == ["Loaded from cache"] and len(downloads) == 1 and path.read_bytes() == b"x" * 100
    ingest.download_youtube(URL, folder(tmp_path, "three"), 1.0, 6.0)
    assert len(downloads) == 2


def test_jobs_wanting_the_same_clip_download_it_once(tmp_path, downloads):
    threads = [threading.Thread(target=ingest.download_youtube, args=(URL, folder(tmp_path, str(i)), None, None))
               for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(downloads) == 1
    assert all(len(list((tmp_path / str(i)).glob("*.mp4"))) == 1 for i in range(4))


def test_a_short_or_failed_download_is_not_cached(tmp_path, cache, downloads, monkeypatch):
    monkeypatch.setattr(ingest, "is_complete", lambda video, seconds: False)
    ingest.download_youtube(URL, folder(tmp_path, "one"), 1.0, 5.0)
    assert not list(cache.glob("*"))

    def broken(*args):
        raise OSError("connection lost")

    monkeypatch.setattr(ingest, "fetch", broken)
    with pytest.raises(OSError):
        ingest.download_youtube(URL, folder(tmp_path, "two"), 1.0, 5.0)
    assert not list(cache.glob("*"))


def test_completeness_is_judged_by_the_decoded_length(tmp_path):
    from tests.test_ingest import make_video

    video = make_video(tmp_path / "a.mp4", seconds=3)
    assert ingest.is_complete(video, 3.0) and ingest.is_complete(video, None)
    assert not ingest.is_complete(video, 6.0)
    assert not ingest.is_complete(clip(tmp_path, b"not a video", "b.mp4"), None)


class FakeDL:
    """Reports like yt-dlp: ffmpeg writes to its -progress file, or the hooks count bytes."""

    def __init__(self, options):
        self.options = options

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def download(self, urls):
        self.options["match_filter"]({"duration": 60}, incomplete=False)
        hook = self.options["progress_hooks"][0]
        if "download_ranges" in self.options:
            log = Path(self.options["external_downloader_args"]["ffmpeg_o"][1])
            for done in (2, 5):
                with open(log, "a") as handle:
                    handle.write(f"out_time_us=N/A\nout_time_us={done * 1_000_000}\nprogress=continue\n")
                time.sleep(0.5)
        else:
            for done in (25, 64):
                hook({"status": "downloading", "downloaded_bytes": done, "total_bytes": 100})
            hook({"status": "downloading", "downloaded_bytes": 90, "total_bytes_estimate": 100})
        Path(self.options["outtmpl"]).parent.joinpath("v.mp4").write_bytes(b"data")
        hook({"status": "finished"})


@pytest.mark.parametrize("start,end,percents", [(10.0, 20.0, [20, 50, 100]), (None, None, [25, 64, 100])])
def test_progress_is_measured(tmp_path, monkeypatch, start, end, percents):
    monkeypatch.setattr(youtube.yt_dlp, "YoutubeDL", FakeDL)
    seen = []
    ingest.fetch(URL, folder(tmp_path, "job"), start, end, seen.append)
    assert seen == percents


def test_every_download_uses_the_network_options(tmp_path):
    options = ingest.download_options(tmp_path, 1.0, 2.0)
    assert options["extractor_args"]["youtube"]["player_client"] == ["ios", "android", "web", "default"]
    assert options["concurrent_fragment_downloads"] == 4


def test_the_job_remembers_that_its_clip_came_from_the_cache(tmp_path, monkeypatch):
    def analyze(source, where, model, progress=None, on_result=None, **options):
        progress("Loaded from cache")
        progress("Tracking 3D pose", 3)

    monkeypatch.setattr(main.pipeline, "analyze", analyze)
    monkeypatch.setattr(main, "current_model", lambda: None)
    monkeypatch.setitem(main.jobs, "cached-job", {"status": "queued", "stage": "Waiting",
                                                  "dir": folder(tmp_path, "job")})
    main.run_job("cached-job", URL, {"start": "", "end": "", "hand": "right", "angle": "45"})
    state = main.job_status("cached-job")
    assert state["cached"] and state["stage"] == "Tracking 3D pose"
