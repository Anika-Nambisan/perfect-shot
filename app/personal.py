"""My Baseline: target windows calibrated from a player's own made shots, per camera angle.

The browser keeps the made shots (localStorage) and sends them with each shot to be scored. A private
server also mirrors them to config/user_baseline.json, so another browser on the network can pick them
up. A public server (training turned off) never reads or writes that file. Personal windows change the
coaching and the Form Score only: the make model is neither trained on them nor re-calibrated by them.
"""
import copy
import json
import math
import threading
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException

from . import baseline as baselines
from . import retrain
from .baseline import ANGLES
from .metrics import METRIC_KEYS

PATH = Path(__file__).resolve().parent.parent / "config" / "user_baseline.json"
MIN_SHOTS = 8   # made shots at one angle before its windows become personal (static/personal.mjs agrees)
MAX_SHOTS = 50  # the latest ones count, so the windows follow the player
MAX_ENTRIES = 2000
SOURCE = "your made shots"
# The narrowest half-width of a window: one camera's readings differ by several degrees between identical shots.
MIN_HALF = {"elbow_release": 10, "knee_dip": 10, "alignment": 8, "release_height": 0.2, "dip_to_release": 0.12}


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _measured(values) -> bool:
    return isinstance(values, dict) and all(_number(values.get(key)) for key in METRIC_KEYS)


def standards(shots, base: dict) -> dict:
    """The pro baseline with the windows of each well-enough covered angle replaced by the player's own.

    shots: {angle: [{metric: value}]} of made shots, oldest first. Anything malformed is ignored.
    Returns `base` itself if no angle has MIN_SHOTS. `sources` marks the personal angles and
    `pro_windows` keeps the originals, which the make estimate is still calibrated against.
    """
    if not isinstance(shots, dict):
        return base
    result = None
    for angle in ANGLES:
        rows = shots.get(angle)
        rows = [row for row in rows if _measured(row)][-MAX_SHOTS:] if isinstance(rows, list) else []
        if len(rows) < MIN_SHOTS:
            continue
        if result is None:
            result = {**copy.deepcopy(base), "pro_windows": base["windows"], "sources": {}}
        result["sources"][angle] = SOURCE
        for key in METRIC_KEYS:
            low, mid, high = np.percentile([row[key] for row in rows], [10, 50, 90])
            tolerance = base["metrics"][key]["tolerance"]
            half = float(np.clip((high - low) / 2, MIN_HALF[key], max(2 * tolerance, MIN_HALF[key])))
            window = [max(float(mid) - half, 0.0), float(mid) + half]
            if base["windows"][angle][key][0] == 0:  # less is never a fault (shoulder-hip twist)
                window[0] = 0.0
            if key == "elbow_release":  # a straight arm is 180; near it, straighter is not a fault
                window = [min(window[0], 170.0), 180.0 if window[1] >= 170 else window[1]]
            result["windows"][angle][key] = [round(window[0], 3), round(window[1], 3)]
    return result or base


def parse(text: str):
    """The shots sent as a form field; None if absent or unreadable."""
    try:
        return json.loads(text) if text else None
    except (ValueError, RecursionError):
        return None


# ---- the private server's copy -----------------------------------------------------------------

def merge(*states) -> dict:
    """Join {"shots": {id: {"angle", "values" (None once taken back), "at"}}}: the latest change wins."""
    merged = {}
    for state in states:
        entries = state.get("shots") if isinstance(state, dict) else None
        for key, entry in (entries if isinstance(entries, dict) else {}).items():
            if not (isinstance(entry, dict) and entry.get("angle") in ANGLES and _number(entry.get("at"))):
                continue
            values = entry.get("values")
            if values is not None and not _measured(values):
                continue
            if key not in merged or entry["at"] >= merged[key]["at"]:
                merged[key] = {"angle": entry["angle"], "at": entry["at"],
                               "values": None if values is None else {k: values[k] for k in METRIC_KEYS}}
    latest = sorted(merged.items(), key=lambda item: item[1]["at"])[-MAX_ENTRIES:]
    return {"shots": dict(latest)}


def build_router() -> APIRouter:
    router = APIRouter(prefix="/api")
    lock = threading.Lock()

    @router.post("/personal")
    def sync(state: dict):
        """Merge the browser's made shots with the file's, save, and return the result."""
        if not retrain.enabled():
            raise HTTPException(403, "This server keeps no personal data; your baseline stays in this browser")
        with lock:
            try:
                saved = baselines.load(PATH) if PATH.exists() else None
            except (OSError, ValueError):
                raise HTTPException(500, f"Could not read {PATH.name}; it was left as it is")
            merged = merge(saved, state)
            if merged["shots"]:
                baselines.save(merged, PATH)
        return merged

    return router
