"""Run yt-dlp with the browser's YouTube cookies, and put its failures into words for the page.

YouTube asks some clients to "sign in to confirm you're not a bot"; a signed-in browser's cookies answer
that. They are only read into memory by yt-dlp for the one request: never logged, copied or saved.
"""
import logging
import os
import re
import sys
import threading
from pathlib import Path

import yt_dlp

log = logging.getLogger(__name__)

BROWSER_VARIABLE = "PERFECT_SHOT_COOKIES_BROWSER"  # a browser name, or "none" to turn cookies off
BROWSERS = ("chrome", "safari", "firefox")
OFF = ("none", "off", "0", "false", "no")
COOKIE_LOAD_S = 30  # an unanswered keychain prompt must not hold up the job for ever

BOT_CHECK = ("YouTube asked to check that this isn't a bot. Sign in to YouTube in Chrome, Safari or Firefox "
             "on the computer running the app, or upload the video file instead.")
RESTRICTED = "This video is restricted (private, age-limited or members only). Upload the video file instead."
UNAVAILABLE = "This video is unavailable on YouTube. Check the link, or upload the video file instead."
FAILED = "Couldn't download from YouTube. Try again, or upload the video file instead."

# What another browser's cookies, or none, might get past. Other failures are not tried again.
RETRY = re.compile(r"not a bot|sign in|cookie|page needs to be reloaded|requested format is not available", re.I)
CAUSES = (
    (re.compile(r"not a bot|HTTP Error 429", re.I), BOT_CHECK),
    (re.compile(r"private video|confirm your age|age[- ]restricted|members[- ]only|join this channel|sign in", re.I),
     RESTRICTED),
    (re.compile(r"video unavailable|not available|has been removed|does not exist", re.I), UNAVAILABLE),
)


class YouTubeError(ValueError):
    """Its message is safe and meant to be shown to the user."""


def _hosted() -> bool:
    """A container, CI or a public server: nobody's browser cookies belong there."""
    return (os.environ.get("CI", "").lower() not in ("", "0", "false")
            or os.environ.get("PERFECT_SHOT_TRAINING") == "0"  # the public-server setting
            or Path("/.dockerenv").exists() or Path("/run/.containerenv").exists())


def cookie_browsers() -> list:
    """What to try, in order; None means without cookies, which always comes last."""
    chosen = os.environ.get(BROWSER_VARIABLE, "").strip().lower()
    if chosen in OFF or _hosted():
        return [None]
    if chosen:
        return [chosen, None]
    return [*BROWSERS, None] if sys.platform == "darwin" else [None]


_unanswered: set = set()  # browsers whose keychain prompt is still waiting: not asked again meanwhile


def _cookies_load(ydl, browser: str) -> bool:
    """False if this browser's cookies cannot be read: not installed, no permission, locked or refused."""
    if browser in _unanswered:
        return False
    outcome = []

    def load():
        try:
            ydl.cookiejar
            outcome.append(True)
        except Exception:  # yt-dlp's own message may name files; nothing from it is kept
            outcome.append(False)
        finally:
            _unanswered.discard(browser)

    thread = threading.Thread(target=load, daemon=True)
    thread.start()
    thread.join(COOKIE_LOAD_S)
    if thread.is_alive():
        _unanswered.add(browser)
    return outcome == [True]


def friendly(error: Exception) -> str:
    text = str(error)
    return next((message for pattern, message in CAUSES if pattern.search(text)), FAILED)


def run(options: dict, action):
    """action(ydl) with each cookie source in turn. Raises YouTubeError."""
    for browser in cookie_browsers():
        attempt = options if browser is None else {**options, "cookiesfrombrowser": (browser,)}
        try:
            with yt_dlp.YoutubeDL(attempt) as ydl:
                if browser is not None and not _cookies_load(ydl, browser):
                    log.info("Could not read cookies from %s", browser)
                    continue
                return action(ydl)
        except Exception as error:  # yt-dlp raises many types
            detail = re.sub(r"\x1b\[[0-9;]*m", "", str(error))[:500]
            log.warning("yt-dlp failed (%s cookies): %s", browser or "no", detail)
            if browser is None or not RETRY.search(detail):
                raise YouTubeError(friendly(error)) from None
