"""Retrain in the background after new make/miss labels, one run at a time.

PERFECT_SHOT_TRAINING=0 turns this off, so visitors to a public server cannot change the model.
"""
import logging
import os
import threading

import torch

from . import model

log = logging.getLogger(__name__)
TRAINING_THREADS = max(1, min(2, (os.cpu_count() or 2) - 1))  # leave cores for requests

_lock = threading.Lock()
_state = {"running": False, "again": False, "last": None}
_installed = {"key": None, "shots": 0, "samples": None}


def enabled() -> bool:
    return os.environ.get("PERFECT_SHOT_TRAINING", "1") != "0"


def schedule(background_tasks) -> None:
    """Ask for a retrain once the response is sent (`background_tasks` is FastAPI's BackgroundTasks)."""
    if enabled():
        background_tasks.add_task(_run)


def _run() -> None:
    with _lock:
        if _state["running"]:
            _state["again"] = True  # however many ask during a run, one more run covers them all
            return
        _state["running"] = True
    try:
        while True:
            _train_once()
            with _lock:
                if not _state["again"]:
                    _state["running"] = False
                    return
                _state["again"] = False
    except BaseException:
        with _lock:
            _state.update(running=False, again=False)
        raise


def _train_once() -> None:
    threads = torch.get_num_threads()  # the setting is process-wide, so put it back afterwards
    result = None
    try:
        torch.set_num_threads(TRAINING_THREADS)
        accepted, report = model.gated_train(path=model.MODEL_PATH, cache_dir=model.CACHE_DIR, compare=False)
        result = "installed" if accepted else "kept"
        if not accepted:
            log.warning("Retrained model not installed: %s", "; ".join(report["gate"]["problems"]))
    except Exception:
        log.exception("Retraining failed; the installed model is unchanged")
    finally:
        torch.set_num_threads(threads)
        with _lock:
            _state["last"] = result


def _installed_real_shots() -> int:
    """Real makes and misses behind the model on disk, re-read only when the file changes."""
    path = model.MODEL_PATH
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key != _installed["key"]:
            saved = model.load(path)
            shots = 0 if saved is None else saved.info["real_makes"] + saved.info["real_misses"]
            _installed.update(key=key, shots=shots,
                              samples=None if saved is None else saved.info.get("training_samples"))
        return _installed["shots"]
    except FileNotFoundError:
        return 0
    except Exception:
        log.exception("Could not read the installed model")
        return 0


def status() -> dict:
    with _lock:
        training, last = _state["running"], _state["last"]
    shots = _installed_real_shots()
    samples = _installed.get("samples") if model.MODEL_PATH.exists() else None
    total = {"training_samples": samples} if samples else {}
    return {"real_shots": shots, **total, "training": training, "last": last, "enabled": enabled()}
