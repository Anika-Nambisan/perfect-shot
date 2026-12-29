"""Render the skeleton overlay as a browser-playable H.264 MP4."""
import cv2
import imageio_ffmpeg
import numpy as np

from .pose import PoseSequence, read_frames

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]
GREEN, ORANGE, WHITE, BLACK = (80, 255, 80), (0, 165, 255), (255, 255, 255), (0, 0, 0)
BANNER_S = 0.8


def output_fps(seq: PoseSequence, slowmo: float) -> float:
    """Average playback frame rate, so phones with variable frame rates keep their duration."""
    duration = seq.t[-1] * slowmo
    return float(np.clip((len(seq.t) - 1) / duration, 1, 240)) if duration > 0 else 30.0


def _text(frame, text, origin, scale, colour):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_DUPLEX, scale, BLACK, 6, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_DUPLEX, scale, colour, 2, cv2.LINE_AA)


def render(video, start, end, seq: PoseSequence, reps, hand: str, path, slowmo: float = 1.0) -> float:
    """Returns the output frame rate; frame i of the output plays at i / fps seconds."""
    fps = output_fps(seq, slowmo)
    arm = {(12, 14), (14, 16)} if hand == "right" else {(11, 13), (13, 15)}
    labels = {}
    for rep in reps:
        labels.update({rep.dip: "DIP", rep.set_point: "SET", rep.release: "RELEASE"})
    writer = None
    held, held_until, count = "", -1, 0
    try:
        for i, (_, frame) in enumerate(read_frames(video, start, end)):
            if i >= len(seq.t):
                break
            height, width = frame.shape[0] // 2 * 2, frame.shape[1] // 2 * 2
            frame = np.ascontiguousarray(frame[:height, :width])
            if writer is None:
                writer = imageio_ffmpeg.write_frames(
                    str(path), (width, height), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                    macro_block_size=2, output_params=["-movflags", "+faststart"])
                writer.send(None)
            if seq.valid[i]:
                points = (seq.image[i] * [width, height]).astype(int)
                for a, b in BONES:
                    if min(seq.vis[i, a], seq.vis[i, b]) > 0.5:
                        colour = ORANGE if (a, b) in arm else GREEN
                        cv2.line(frame, tuple(points[a]), tuple(points[b]), colour, 4, cv2.LINE_AA)
                        for j in (a, b):
                            cv2.circle(frame, tuple(points[j]), 5, WHITE, -1, cv2.LINE_AA)
            scale = width / 640
            count += sum(rep.release == i for rep in reps)
            if i in labels:
                held, held_until = labels[i], i + int(BANNER_S * fps / 2)
            _text(frame, f"REPS {count}", (12, int(36 * scale) + 4), scale, WHITE)
            if i <= held_until:
                _text(frame, held, (12, int(76 * scale) + 4), scale, ORANGE)
            writer.send(frame)
    finally:
        if writer is not None:
            writer.close()
    return fps
