"""Cookie sources and friendly errors. No real cookies and no network: yt-dlp is stood in for."""
import logging

import pytest

from app import ingest, youtube

BOT = "ERROR: [youtube] abc: Sign in to confirm you're not a bot. Use --cookies-from-browser"


@pytest.fixture
def mac(monkeypatch):
    """A Mac that is not a container, CI or public server."""
    for name in ("CI", "PERFECT_SHOT_TRAINING", youtube.BROWSER_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(youtube.sys, "platform", "darwin")
    monkeypatch.setattr(youtube.Path, "exists", lambda path: False)
    monkeypatch.setattr(youtube, "_unanswered", set())


def fake(monkeypatch, unreadable=(), fails=None):
    """Stands in for yt_dlp.YoutubeDL; returns the browser of every attempt that ran."""
    ran = []

    class Fake:
        def __init__(self, options):
            self.browser = options.get("cookiesfrombrowser", (None,))[0]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        @property
        def cookiejar(self):
            if self.browser in unreadable:
                raise PermissionError("/Users/someone/Library/Cookies secret-value")
            return object()

        def go(self):
            ran.append(self.browser)
            if fails and self.browser in fails:
                raise RuntimeError(fails[self.browser])
            return "done"

    monkeypatch.setattr(youtube.yt_dlp, "YoutubeDL", Fake)
    return ran


def test_browsers_by_machine_and_setting(mac, monkeypatch):
    assert youtube.cookie_browsers() == ["chrome", "safari", "firefox", None]
    monkeypatch.setenv(youtube.BROWSER_VARIABLE, "Firefox")
    assert youtube.cookie_browsers() == ["firefox", None]
    monkeypatch.setenv(youtube.BROWSER_VARIABLE, "none")
    assert youtube.cookie_browsers() == [None]
    monkeypatch.delenv(youtube.BROWSER_VARIABLE)
    monkeypatch.setattr(youtube.sys, "platform", "linux")
    assert youtube.cookie_browsers() == [None]


@pytest.mark.parametrize("name,value", [("CI", "true"), ("PERFECT_SHOT_TRAINING", "0")])
def test_never_cookies_in_ci_or_on_a_public_server(mac, monkeypatch, name, value):
    monkeypatch.setenv(youtube.BROWSER_VARIABLE, "chrome")
    monkeypatch.setenv(name, value)
    assert youtube.cookie_browsers() == [None]


def test_never_cookies_in_docker(mac, monkeypatch):
    monkeypatch.setattr(youtube.Path, "exists", lambda path: str(path) == "/.dockerenv")
    assert youtube.cookie_browsers() == [None]


def test_unreadable_cookies_fall_through_and_are_not_logged(mac, monkeypatch, caplog):
    ran = fake(monkeypatch, unreadable=("chrome", "safari"))
    with caplog.at_level(logging.DEBUG):
        assert youtube.run({}, lambda ydl: ydl.go()) == "done"
    assert ran == ["firefox"] and "secret" not in caplog.text
    ran = fake(monkeypatch, unreadable=youtube.BROWSERS)
    assert youtube.run({}, lambda ydl: ydl.go()) == "done" and ran == [None]


def test_an_unanswered_keychain_prompt_is_passed_over(mac, monkeypatch):
    import threading

    released = threading.Event()
    ran = fake(monkeypatch)
    monkeypatch.setattr(youtube, "COOKIE_LOAD_S", 0.05)
    monkeypatch.setattr(youtube.yt_dlp.YoutubeDL, "cookiejar",
                        property(lambda ydl: released.wait(5) if ydl.browser == "chrome" else object()))
    assert youtube.run({}, lambda ydl: ydl.go()) == "done" and ran == ["safari"]
    assert youtube._unanswered == {"chrome"}
    assert youtube.run({}, lambda ydl: ydl.go()) == "done" and ran == ["safari", "safari"]  # no second prompt
    released.set()


def test_a_bot_check_tries_the_next_source_then_says_so_plainly(mac, monkeypatch):
    ran = fake(monkeypatch, fails={name: BOT for name in (*youtube.BROWSERS, None)})
    with pytest.raises(youtube.YouTubeError) as error:
        youtube.run({}, lambda ydl: ydl.go())
    assert ran == ["chrome", "safari", "firefox", None] and str(error.value) == youtube.BOT_CHECK


def test_other_failures_are_not_retried(mac, monkeypatch):
    ran = fake(monkeypatch, fails={"chrome": "ERROR: [youtube] abc: Video unavailable"})
    with pytest.raises(youtube.YouTubeError, match="unavailable on YouTube"):
        youtube.run({}, lambda ydl: ydl.go())
    assert ran == ["chrome"]


@pytest.mark.parametrize("raw,shown", [
    (BOT, youtube.BOT_CHECK),
    ("ERROR: Private video. Sign in if you've been granted access", youtube.RESTRICTED),
    ("ERROR: Sign in to confirm your age", youtube.RESTRICTED),
    ("ERROR: This video has been removed by the uploader", youtube.UNAVAILABLE),
    ("Traceback: /tmp/x KeyError", youtube.FAILED),
])
def test_the_page_never_sees_yt_dlp_output(raw, shown):
    assert youtube.friendly(RuntimeError(raw)) == shown


def test_downloads_raise_the_friendly_message(tmp_path, monkeypatch):
    class Refused:
        def __init__(self, options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def download(self, urls):
            raise RuntimeError("\x1b[0;31mERROR:\x1b[0m " + BOT)

    monkeypatch.setattr(youtube.yt_dlp, "YoutubeDL", Refused)
    with pytest.raises(youtube.YouTubeError) as error:
        ingest.fetch("https://youtu.be/abcDEF12345", tmp_path, 1.0, 2.0)
    assert str(error.value) == youtube.BOT_CHECK
