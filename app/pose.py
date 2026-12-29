"""Video -> time-stamped 3D pose sequence using MediaPipe Pose Landmarker."""
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"
MAX_SIDE = 960
MAX_SECONDS = 600.0


@dataclass
class PoseSequence:
    t: np.ndarray      # (N,) seconds in real time
    world: np.ndarray  # (N, 33, 3) metres, hip-centred, y points down
    image: np.ndarray  # (N, 33, 2) normalised 0..1 image coordinates, for the overlay
    vis: np.ndarray    # (N, 33) visibility 0..1
    valid: np.ndarray  # (N,) True where a person was found
    aspect: float = 1.0  # frame width / height, to measure distances in the image


def read_frames(path, start: float | None = None, end: float | None = None):
    """Yield (seconds_in_video, bgr_frame) between start and end."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    begin = start or 0.0
    last = -1.0
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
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
            scale = MAX_SIDE / max(frame.shape[:2])
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield t, frame
    finally:
        cap.release()


def extract_pose(path, start=None, end=None, slowmo: float = 1.0, progress=None) -> PoseSequence:
    """slowmo: playback slowdown of the source (4 means 4x slow motion)."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing pose model at {MODEL_PATH}; see README.")
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
    )
    ts, world, image, vis, valid = [], [], [], [], []
    last_ms = -1
    aspect = 1.0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for t, frame in read_frames(path, start, end):
            last_ms = max(int(t * 1000), last_ms + 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)
            found = bool(result.pose_world_landmarks)
            aspect = frame.shape[1] / frame.shape[0]
            if found:
                w, n = result.pose_world_landmarks[0], result.pose_landmarks[0]
                world.append([[p.x, p.y, p.z] for p in w])
                image.append([[p.x, p.y] for p in n])
                vis.append([p.visibility for p in w])
            else:
                world.append(np.zeros((33, 3)))
                image.append(np.zeros((33, 2)))
                vis.append(np.zeros(33))
            ts.append(t)
            valid.append(found)
            if progress and len(ts) % 15 == 0:
                progress(len(ts))
    if not ts:
        raise ValueError("No frames found in the selected time range.")
    ts = (np.asarray(ts) - ts[0]) / slowmo
    return PoseSequence(ts, np.asarray(world, float), np.asarray(image, float),
                        np.asarray(vis, float), np.asarray(valid, bool), aspect)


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
