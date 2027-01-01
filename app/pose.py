"""Video -> time-stamped 3D pose sequence of the shooter, using MediaPipe Pose Landmarker.

First the object detector finds people and balls in every frame, and a sparse look poses each
person to tell who is shooting. The shooter's box is then followed through the clip, and every
frame is posed for one person with everything outside that box blanked: pose is never run on
bare background. Both passes are split across processes. A tap on the shooter instead follows
that person, forwards and backwards from the tapped frame.
"""
import multiprocessing
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from . import detect as objects
from . import tracking, trajectory

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"
MAX_SIDE = 960
MAX_HEIGHT = 540
MAX_FPS = 15.0
STALL_S = 300              # a tracking pass that takes this long has hung
SCOUT_FPS = 3.0
SCOUT_PEOPLE = 4           # the biggest boxes (and anyone with a ball) posed in the sparse look
MIN_PARALLEL_FRAMES = 90   # shorter clips are not worth handing to other processes
WARMUP = 10                # frames each process tracks before its own stretch, to settle
# One-Euro filter on the 3D joints: heavy when still, light when fast, so the release is not delayed.
# Set on real clips; lower EURO_BETA flattened peak elbow extension and speed.
EURO_MIN_CUTOFF = 1.5      # Hz for a still joint
EURO_BETA = 30.0           # Hz added per metre/second of joint speed
EURO_SPEED_CUTOFF = 1.0    # Hz, smoothing of that speed
EURO_MAX_GAP_S = 0.25      # start afresh after a longer gap
TAP_ZOOMS = (0.18, 0.3, 1.0)  # half-height of the looks around a tap, in frame heights
TAP_ROOM = 1.6             # extra space around a tapped (usually small) player
MAX_SECONDS = 600.0
TAP_WAIT_S = 1.0           # the tapped player must be detected this close to the tap
HIP_JUMP = 0.6             # box heights the hips cannot move between frames: another body
HIP_GAP_S = 0.4            # after this long without them, hips may be anywhere in the box


@dataclass
class PoseSequence:
    t: np.ndarray      # (N,) seconds in real time
    world: np.ndarray  # (N, 33, 3) metres, hip-centred, y points down
    image: np.ndarray  # (N, 33, 2) normalised 0..1 image coordinates, for the overlay
    vis: np.ndarray    # (N, 33) visibility 0..1
    valid: np.ndarray  # (N,) True where a person was found
    aspect: float = 1.0  # frame width / height, to measure distances in the image

    def take(self, frames) -> "PoseSequence":
        """Just these frames (a slice or an array of indices)."""
        return PoseSequence(self.t[frames], self.world[frames], self.image[frames], self.vis[frames],
                            self.valid[frames], self.aspect)


def read_frames(path, start: float | None = None, end: float | None = None,
                max_height: int | None = MAX_HEIGHT, wanted=None):
    """Yield (seconds_in_video, bgr_frame) between start and end, at most MAX_FPS of them a second.

    Frames are shrunk to max_height (None only limits the longer side to MAX_SIDE). Which frames come out depends
    only on the file and the range, so index i is the same picture for every caller. wanted(i)
    false skips the work of converting frame i and yields None in its place.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    begin = start or 0.0
    last = -1.0
    due = -np.inf
    index = kept = 0
    try:
        while True:
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t <= last:  # some containers report no or repeated timestamps
                t = max(index / fps, last + 1.0 / fps)
            last, index = t, index + 1
            if t < begin:
                continue
            if end is not None and t > end:
                break
            if t - begin > MAX_SECONDS:
                raise ValueError(f"Clip is longer than {MAX_SECONDS / 60:.0f} minutes; pass start/end.")
            if t < due - 0.004:
                continue
            due = max(due + 1.0 / MAX_FPS, t + 0.5 / MAX_FPS) if kept else t + 1.0 / MAX_FPS
            frame = None
            if wanted is None or wanted(kept):
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if max_height:
                    scale = min(max_height / frame.shape[0], MAX_SIDE / max(frame.shape[:2]))
                else:
                    scale = MAX_SIDE / max(frame.shape[:2])
                if scale < 1:
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            kept += 1
            yield t, frame
    finally:
        cap.release()


# ---- detection, in this process or a worker --------------------------------------------------------

def _delegate():
    """The GPU is about twice as fast on a Mac. Set PERFECT_SHOT_GPU=0 to use the CPU."""
    gpu = sys.platform == "darwin" and os.environ.get("PERFECT_SHOT_GPU", "1") != "0"
    return mp_tasks.BaseOptions.Delegate.GPU if gpu else mp_tasks.BaseOptions.Delegate.CPU


def _create(people: int, video: bool):
    def make(delegate):
        return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_poses=people))

    try:
        return make(_delegate())
    except Exception:  # no usable GPU, e.g. a headless session
        return make(mp_tasks.BaseOptions.Delegate.CPU)


class _Model:
    """A loaded landmarker and, for video ones, the clock it has reached (it may only move forward)."""

    def __init__(self, people: int, video: bool):
        self.landmarker, self.video, self.clock = _create(people, video), video, -1


_idle: dict = {}  # (people, video) -> loaded models waiting for their next use


@contextmanager
def _model(people: int, video: bool):
    """Borrow a model, loading one only if none is waiting."""
    waiting = _idle.setdefault((people, video), [])
    model = waiting.pop() if waiting else _Model(people, video)
    if video and model.clock >= 0:  # a blank frame makes it forget whoever it was following
        model.clock += 1000
        blank = np.zeros((256, 256, 3), np.uint8)
        model.landmarker.detect_for_video(_mp_image(blank), model.clock)
        model.clock += 1000
    yield model
    waiting.append(model)  # not reached after an error: a broken model is not reused


@contextmanager
def _detector():
    """Borrow an object detector, as _model does a landmarker."""
    waiting = _idle.setdefault("objects", [])
    if waiting:
        detector = waiting.pop()
    else:
        try:
            detector = objects.create(mp_tasks.BaseOptions(model_asset_path=str(objects.MODEL_PATH),
                                                           delegate=_delegate()))
        except Exception:  # no usable GPU
            detector = objects.create(mp_tasks.BaseOptions(model_asset_path=str(objects.MODEL_PATH),
                                                           delegate=mp_tasks.BaseOptions.Delegate.CPU))
    yield detector
    waiting.append(detector)


def _require_models() -> None:
    for name, path in (("pose", MODEL_PATH), ("object detector", objects.MODEL_PATH)):
        if not path.exists():
            raise FileNotFoundError(f"Missing {name} model at {path}; see README.")


def load_models() -> None:
    """Load what one tracking process needs, ahead of the first video."""
    if not (MODEL_PATH.exists() and objects.MODEL_PATH.exists()):
        return
    with _model(1, True), _model(1, False) as scout, _detector() as detector:
        blank = np.zeros((256, 256, 3), np.uint8)
        scout.landmarker.detect(_mp_image(blank))
        objects.detect(detector, blank)


def _start_worker() -> None:
    cv2.setNumThreads(1)
    load_models()


def _cut(frame: np.ndarray, window):
    """The pixels inside a normalised window, and the window those pixels really cover."""
    height, width = frame.shape[:2]
    if window is None:
        return frame, (0.0, 0.0, 1.0, 1.0)
    x0, y0 = int(window[0] * width), int(window[1] * height)
    x1, y1 = max(int(np.ceil(window[2] * width)), x0 + 16), max(int(np.ceil(window[3] * height)), y0 + 16)
    part = frame[y0:y1, x0:x1]
    return part, (x0 / width, y0 / height, (x0 + part.shape[1]) / width, (y0 + part.shape[0]) / height)


def _mp_image(frame: np.ndarray):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _poses(result, window) -> list:
    """[(world, image, visibility)] with image points mapped back to the full frame."""
    x0, y0, x1, y1 = window
    return [(np.array([[p.x, p.y, p.z] for p in world]),
             np.array([[x0 + p.x * (x1 - x0), y0 + p.y * (y1 - y0)] for p in image]),
             np.array([p.visibility for p in world]))
            for world, image in zip(result.pose_world_landmarks, result.pose_landmarks)]


def _blank_outside(frame: np.ndarray, box, window):
    """The window of the frame with everything outside the box blacked out, and the window really covered."""
    part, covered = _cut(frame, window)
    height, width = frame.shape[:2]
    x0, y0 = int(covered[0] * width + 0.5), int(covered[1] * height + 0.5)
    left, top = max(int(box[0] * width) - x0, 0), max(int(box[1] * height) - y0, 0)
    right, bottom = max(int(np.ceil(box[2] * width)) - x0, 0), max(int(np.ceil(box[3] * height)) - y0, 0)
    masked = np.zeros_like(part)
    masked[top:bottom, left:right] = part[top:bottom, left:right]
    return masked, covered


def _inside(pose, box) -> bool:
    """True if the pose's hips are in the box: the body found is the one the box is for."""
    x, y = pose[1][list(tracking.HIPS)].mean(0)
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _pose_in(frame: np.ndarray, box, landmarker):
    """The pose of the person in this (already grown) box, or None."""
    crop, covered = _cut(frame, box)
    return next((p for p in _poses(landmarker.detect(_mp_image(crop)), covered) if _inside(p, box)), None)


def _scout(task: dict) -> dict:
    """This worker's share of the keyframes: people, their colours and balls, and (unless tapped) their poses."""
    step, part, parts = task["step"], task["part"], task["parts"]
    mine = lambda i: i % step == 0 and (i // step) % parts == part
    found, samples, times, aspect = [], [], [], 1.0
    with _model(1, False) as model, _detector() as detector:
        for i, (t, frame) in enumerate(read_frames(task["path"], task["start"], task["end"], None, mine)):
            times.append(t)
            if frame is None:
                continue
            aspect = frame.shape[1] / frame.shape[0]
            people, balls = objects.detect(detector, frame)
            found.append((i, t, people, balls, [trajectory.look(frame, box) for box, _ in people]))
            if task["tapped"]:
                continue
            area = lambda p: -(p[0][2] - p[0][0]) * (p[0][3] - p[0][1]) * p[1]
            boxes = [box for box, _ in sorted(people, key=area)]
            holder = tracking.ball_box(boxes, balls, aspect)
            chosen = boxes[:SCOUT_PEOPLE] + ([boxes[holder]] if holder >= SCOUT_PEOPLE else [])
            poses = [p for box in chosen if (p := _pose_in(frame, tracking.grow(box), model.landmarker)) is not None]
            held = tracking.give_balls([(image, vis) for _, image, vis in poses], balls, aspect)
            everyone = [replace(tracking.person(image, vis, task["hand"], aspect), ball=ball)
                        for (_, image, vis), ball in zip(poses, held)]
            samples.append((i, t, tracking.dedupe(everyone, aspect)))
    return {"found": found, "samples": samples, "times": times, "aspect": aspect}


def _nearest(poses: list, where, aspect: float):
    """The detected body that is where the shooter should be, or None."""
    (_, y0, _, y1), hip, torso = where
    reach = max(0.35 * (y1 - y0), torso)
    scored = [(tracking.distance(image[list(tracking.HIPS)].mean(0), hip, aspect), k)
              for k, (_, image, _) in enumerate(poses)]
    return poses[min(scored)[1]] if scored and min(scored)[0] <= reach else None


def _whereabouts(pose, aspect: float) -> tuple:
    """(box, hip, torso) of a tracked pose, to look for it in the next frame."""
    p = tracking.person(pose[1], pose[2], "right", aspect)
    return p.box, p.hip, p.torso


class _Tracker:
    """A single-person video tracker on a borrowed model."""

    def __init__(self):
        self._loan = _model(1, True)
        self.model = self._loan.__enter__()
        self.base = self.model.clock + 1

    def __call__(self, frame: np.ndarray, t: float, window, box=None) -> list:
        """box: if given, everything in the window outside it is blanked first."""
        crop, window = _cut(frame, window) if box is None else _blank_outside(frame, box, window)
        model = self.model
        model.clock = max(self.base + int(t * 1000), model.clock + 1)
        return _poses(model.landmarker.detect_for_video(_mp_image(crop), model.clock), window)

    def close(self) -> None:
        self._loan.__exit__(None, None, None)


def _follow(task: dict, progress=None) -> list:
    """Pose the shooter in frames [first, last) from their planned box. Returns [(t, pose or None)].

    A video tracker sees a steady crop with everything outside the person's box blanked; if it loses them,
    the box alone is looked at again. A frame with no box is not posed at all.
    """
    first, last, plan = task["first"], task["last"], task["plan"]
    begin = max(first - WARMUP, 0)
    needed = lambda i: i >= begin and (last is None or i < last)
    out = []
    main = _Tracker()
    hip, hip_at = None, 0.0
    frames = read_frames(task["path"], task["start"], task["end"], None, needed)
    try:
        with _model(1, False) as spare:
            for i, (t, frame) in enumerate(frames):
                if last is not None and i >= last:
                    break
                if frame is None:
                    continue
                at = min(i, len(plan["boxes"]) - 1)
                box, found = plan["boxes"][at], None
                if box is not None:
                    poses = main(frame, t, plan["windows"][at], box)
                    found = poses[0] if poses and _inside(poses[0], box) else None
                    if found is None:
                        found = _pose_in(frame, box, spare.landmarker)
                if found is not None:
                    now = found[1][list(tracking.HIPS)].mean(0)
                    aspect = frame.shape[1] / frame.shape[0]
                    if hip is not None and t - hip_at <= HIP_GAP_S \
                            and tracking.distance(now, hip, aspect) > HIP_JUMP * (box[3] - box[1]):
                        found = None
                    else:
                        hip, hip_at = now, t
                if i >= first:
                    out.append((t, found))
                    if progress and len(out) % 15 == 0:
                        progress(len(out))
    finally:
        frames.close()
        main.close()
    return out


# ---- following a tapped player ---------------------------------------------------------------------

def _tapped_pose(frame: np.ndarray, tap, hand: str, detector):
    """The pose under the tap, looking closely first so that a small, far-off player is found."""
    aspect = frame.shape[1] / frame.shape[0]
    x, y = tap[0], tap[1]
    for half in TAP_ZOOMS:
        crop, window = _cut(frame, (max(x - half / aspect, 0.0), max(y - half, 0.0),
                                    min(x + half / aspect, 1.0), min(y + half, 1.0)))
        poses = _poses(detector.detect(_mp_image(crop)), window)
        k = tracking.under_tap([tracking.person(image, vis, hand, aspect) for _, image, vis in poses], x, y, aspect)
        if k >= 0:
            return poses[k]
    return None


def _walk(frames, where, detector, finder) -> list:
    """Follow one person through (t, frame) pairs, in the order given, on a crop that moves with them.

    Their detector box, when there is one, is all the pose model sees; when the detector misses them the
    crop around their last position is used whole.
    """
    tracker, window, out, lost = _Tracker(), None, [], 0
    try:
        for clock, (t, frame) in enumerate(frames):
            aspect = frame.shape[1] / frame.shape[0]
            room = TAP_ROOM * (1 + min(lost, 30) / 15)  # search wider the longer they have been gone
            boxes = [box for box, _ in objects.detect(finder, frame)[0]]
            k = tracking.match_box(where[0], boxes, aspect)
            box = tracking.grow(boxes[k]) if k >= 0 else None
            window = tracking.follow_window(boxes[k] if k >= 0 else where[0], aspect,
                                            None if lost else window, room=room)
            found = _nearest(tracker(frame, clock / MAX_FPS, window, box), where, aspect)
            if found is None:
                crop, covered = _cut(frame, box or window)
                found = _nearest(_poses(detector.detect(_mp_image(crop)), covered), where, aspect)
            lost = 0 if found is not None else lost + 1
            if found is not None:
                where = _whereabouts(found, aspect)
            out.append((t, found))
    finally:
        tracker.close()
    return out


def _follow_tap(path, start, end, tap, hand: str, progress=None) -> tuple[list, float]:
    """([(t, pose or None)] for every frame, aspect), following whoever is under tap = (x, y, t)."""
    before, after, where, aspect = [], [], None, 1.0
    with _model(3, False) as model, _detector() as finder:
        detector = model.landmarker
        def later(frames):
            for count, (t, frame) in enumerate(frames, 1):
                if progress and count % 15 == 0:
                    progress(len(before) + count)
                yield t, frame

        frames = read_frames(path, start, end, None)
        for t, frame in frames:
            aspect = frame.shape[1] / frame.shape[0]
            found = _tapped_pose(frame, tap, hand, detector) if tap[2] - 0.02 <= t <= tap[2] + 1.0 else None
            if found is not None:
                where = _whereabouts(found, aspect)
                after = [(t, found)]
                break
            # kept compressed until we know who to look for, then walked backwards
            before.append((t, cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]))
            if t > tap[2] + 1.0:
                break
        if where is None:
            raise ValueError("No player found where you tapped. Tap on the shooter and try again.")
        after += _walk(later(frames), where, detector, finder)
        back = _walk(((t, cv2.imdecode(data, cv2.IMREAD_COLOR)) for t, data in reversed(before)), where,
                     detector, finder)
    return back[::-1] + after, aspect


# ---- the process pool ------------------------------------------------------------------------------

_pool = None
_pool_lock = threading.Lock()


def workers() -> int:
    if multiprocessing.parent_process() is not None:
        return 1  # never nest pools
    return max(int(os.environ.get("PERFECT_SHOT_WORKERS") or min(os.cpu_count() or 1, 6)), 1)


def _executor() -> ProcessPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            # spawn: forking a process that holds MediaPipe or server threads can deadlock
            _pool = ProcessPoolExecutor(workers(), mp_context=multiprocessing.get_context("spawn"),
                                        initializer=_start_worker)
        return _pool


def warm() -> None:
    """Start the worker processes now, so the first video does not wait for them."""
    if workers() > 1:
        for _ in range(workers()):
            _executor().submit(os.getpid)


def _run(function, tasks: list, done=lambda result: None) -> list:
    """function(task) for each task, in the pool when there are several. Results keep their order."""
    global _pool
    if len(tasks) > 1:
        try:
            futures = {_executor().submit(function, task): k for k, task in enumerate(tasks)}
            results = [None] * len(tasks)
            for future in as_completed(futures, timeout=STALL_S):
                results[futures[future]] = future.result()
                done(results[futures[future]])
            return results
        except FutureTimeout:
            with _pool_lock:
                _pool.shutdown(wait=False, cancel_futures=True)
                _pool = None
            raise ValueError("Tracking stalled. Try a shorter clip.")
        except BrokenProcessPool:  # e.g. a caller that spawn cannot re-import: carry on alone
            with _pool_lock:
                _pool = None
    results = [function(task) for task in tasks]
    for result in results:
        done(result)
    return results


def _plan(found: list, samples: list, times: list, aspect: float, tap=None) -> dict | None:
    """The box to pose in each frame and a steady crop around it; None if nobody was detected under the tap.

    found: [(frame index, t, people, balls, looks)] per keyframe; samples index frames the same way.
    """
    indices = [row[0] for row in found]
    keys = [(t, [box for box, _ in people], looks) for _, t, people, _, looks in found]
    if tap is not None:
        near = sorted((k for k in range(len(keys)) if abs(keys[k][0] - tap[2]) <= TAP_WAIT_S),
                      key=lambda k: abs(keys[k][0] - tap[2]))
        seeds = ((k, trajectory.under_tap(keys[k][1], tap)) for k in near)
        start, chosen = next(((k, c) for k, c in seeds if c >= 0), (None, None))
        if start is None:
            return None
        got = trajectory.follow(keys, start, chosen, aspect)
    else:
        position = {i: k for k, i in enumerate(indices)}
        got = trajectory.choose([(t, people, balls) for _, t, people, balls, _ in found], keys,
                                [(position[i], t, people) for i, t, people in samples], aspect)
        if not got:
            return {"boxes": [None] * len(times), "windows": [None] * len(times)}
    others = [t for k, (t, boxes, _) in enumerate(keys) if got and any(  # a box apart from theirs is someone else
        tracking.iou(box, got.get(k, got[min(got, key=lambda j: abs(keys[j][0] - t))])) < 0.3 for box in boxes)]
    boxes = trajectory.between(got, indices, times, others)
    steady = tracking.windows([(box,) if box else None for box in boxes], times, aspect)
    return {"boxes": tracking.around(boxes), "windows": steady}


def _sequence(frames: list, aspect: float, slowmo: float) -> PoseSequence:
    blank = (np.zeros((33, 3)), np.zeros((33, 2)), np.zeros(33))
    world, image, vis = (np.asarray([(pose or blank)[k] for _, pose in frames], float) for k in range(3))
    ts = np.asarray([t for t, _ in frames])
    ts = (ts - ts[0]) / slowmo
    return one_euro(PoseSequence(ts, world, image, vis,
                                 np.asarray([pose is not None for _, pose in frames], bool), aspect))


def one_euro(seq: PoseSequence) -> PoseSequence:
    """Adaptive low-pass on the world joints, frame to frame. static/live/tracker.mjs does the same."""
    world = seq.world.copy()
    value = speed = None
    last = 0.0

    def share(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff * dt))

    for i, t in enumerate(seq.t):
        if not seq.valid[i]:
            continue
        if value is None or not 0 < t - last <= EURO_MAX_GAP_S:
            value, speed = seq.world[i].copy(), np.zeros_like(seq.world[i])
        else:
            dt = t - last
            speed = speed + share(EURO_SPEED_CUTOFF, dt) * ((seq.world[i] - value) / dt - speed)
            cutoff = EURO_MIN_CUTOFF + EURO_BETA * np.linalg.norm(speed, axis=1, keepdims=True)
            value = value + share(cutoff, dt) * (seq.world[i] - value)
        world[i], last = value, t
    return replace(seq, world=world)


def extract_pose(path, start=None, end=None, slowmo: float = 1.0, progress=None,
                 hand: str = "right", lock=None) -> PoseSequence:
    """slowmo: playback slowdown of the source (4 means 4x slow motion).

    lock: optional (x, y, t) tap on the shooter, x and y normalised 0..1, t in seconds of the video.
    """
    _require_models()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.release()
    if end is not None:
        seconds = min(seconds, end)
    rate = min(fps, MAX_FPS)
    parts = workers() if (seconds - (start or 0.0)) * rate >= MIN_PARALLEL_FRAMES else 1
    common = {"path": str(path), "start": start, "end": end, "hand": hand, "tapped": lock is not None}

    step = max(round(rate / SCOUT_FPS), 1)  # a detector keyframe: every 5th frame at 15 FPS
    scouted = _run(_scout, [{**common, "step": step, "part": k, "parts": parts} for k in range(parts)])
    times = scouted[0]["times"]
    if not times:
        raise ValueError("No frames found in the selected time range.")
    aspect = scouted[0]["aspect"]
    found = sorted((row for r in scouted for row in r["found"]), key=lambda row: row[0])
    samples = sorted((s for r in scouted for s in r["samples"]), key=lambda s: s[0])
    plan = _plan(found, samples, times, aspect, lock)
    if plan is None:  # too small for the detector: find them with the pose model around the tap instead
        frames, aspect = _follow_tap(path, start, end, lock[:3], hand, progress)
        return _sequence(frames, aspect, slowmo)
    counted = [0]

    def report(chunk):
        counted[0] = min(counted[0] + len(chunk), len(times))
        if progress:
            progress(counted[0])

    edges = [len(times) * k // parts for k in range(parts)] + [None]
    tasks = [{**common, "first": a, "last": b, "plan": plan} for a, b in zip(edges, edges[1:])]
    chunks = [_follow(tasks[0], progress)] if parts == 1 else _run(_follow, tasks, report)
    return _sequence([frame for chunk in chunks for frame in chunk], aspect, slowmo)


def smooth(seq: PoseSequence, sigma: float = 0.04, max_gap: float = 0.25) -> PoseSequence:
    """Visibility-weighted Gaussian smoothing in time; also bridges short detection gaps."""
    world = seq.world.copy()
    image = seq.image.copy()
    vis = seq.vis.copy()
    valid = seq.valid.copy()
    lo = np.searchsorted(seq.t, seq.t - max_gap, side="left")
    hi = np.searchsorted(seq.t, seq.t + max_gap, side="right")
    for i, (a, b) in enumerate(zip(lo, hi)):
        found = seq.valid[a:b]
        before = found[seq.t[a:b] <= seq.t[i]].any()
        after = found[seq.t[a:b] >= seq.t[i]].any()
        if not seq.valid[i] and not (before and after):
            continue
        near = np.exp(-0.5 * ((seq.t[a:b] - seq.t[i]) / sigma) ** 2) * found
        if near.sum() < 1e-12:  # gap much wider than sigma: fall back to a flat average
            near = found.astype(float)
        weight = near[:, None] * np.maximum(seq.vis[a:b], 0.05)
        world[i] = np.einsum("ij,ijk->jk", weight, seq.world[a:b]) / weight.sum(0)[:, None]
        image[i] = np.einsum("ij,ijk->jk", weight, seq.image[a:b]) / weight.sum(0)[:, None]
        if not seq.valid[i]:
            vis[i] = (near[:, None] * seq.vis[a:b]).sum(0) / near.sum()
            valid[i] = True
    return replace(seq, world=world, image=image, vis=vis, valid=valid)
