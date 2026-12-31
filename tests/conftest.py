from urllib.parse import urlparse

import pytest
import yt_dlp
import yt_dlp.cookies

from app import model, youtube


@pytest.fixture(autouse=True)
def no_cookies_or_youtube(monkeypatch):
    """No test reads a real browser's cookies or goes to YouTube; subprocesses inherit the variable."""
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to read browser cookies or use the network")

    urlopen = yt_dlp.YoutubeDL.urlopen

    def local_only(ydl, request):
        if urlparse(getattr(request, "url", request)).hostname in ("127.0.0.1", "localhost"):
            return urlopen(ydl, request)
        return refuse()

    monkeypatch.setenv(youtube.BROWSER_VARIABLE, "none")
    monkeypatch.setattr(yt_dlp.cookies, "extract_cookies_from_browser", refuse)
    monkeypatch.setattr(yt_dlp.YoutubeDL, "urlopen", local_only)


@pytest.fixture(scope="session")
def ensemble(tmp_path_factory):
    """A small ensemble, trained once for the whole test run. Never touches real data."""
    return model.train(use_real=False, samples=3000, epochs=12, path=None, compare=False,
                       cache_dir=tmp_path_factory.mktemp("sim"))
