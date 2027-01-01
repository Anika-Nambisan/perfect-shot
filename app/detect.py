"""People and basketballs in a frame, from MediaPipe's ObjectDetector (EfficientDet-Lite0).

The detector looks at a 320 x 320 copy of the frame, so small or motion-blurred balls are often missed;
tracking.py has to cope with that. static/live/detect.mjs does the same in the browser.
"""
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "efficientdet_lite0.tflite"
PERSON_SCORE = 0.2
BALL_SCORE = 0.2


def create(base_options):
    # No category_allowlist: with this model MediaPipe 1.5's GPU delegate then aborts the whole process.
    return vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
        base_options=base_options, score_threshold=min(PERSON_SCORE, BALL_SCORE), max_results=100))


def detect(detector, frame) -> tuple[list, list]:
    """(people [((x0, y0, x1, y1), score)], balls [(x, y)]), normalised 0..1."""
    height, width = frame.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    people, balls = [], []
    for found in detector.detect(image).detections:
        name, score, box = found.categories[0].category_name, found.categories[0].score, found.bounding_box
        corners = (max(box.origin_x / width, 0.0), max(box.origin_y / height, 0.0),
                   min((box.origin_x + box.width) / width, 1.0), min((box.origin_y + box.height) / height, 1.0))
        if name == "person" and score >= PERSON_SCORE:
            people.append((corners, float(score)))
        elif name == "sports ball" and score >= BALL_SCORE:
            balls.append(((corners[0] + corners[2]) / 2, (corners[1] + corners[3]) / 2))
    return people, balls
