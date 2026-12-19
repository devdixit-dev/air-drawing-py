"""First-run blank canvas cursor-only demo for Air Drawing (Engineering Brief v1.0).

Displays only a mirrored blank canvas with a single dot tracking the thumb tip
(MediaPipe hand landmark 4). Never displays the camera feed and never saves
frames, images, videos, or motion logs to disk.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL_FILENAME = "hand_landmarker.task"
WINDOW_NAME = "Air Drawing - Cursor Demo"
THUMB_TIP_INDEX = 4
CURSOR_COLOR_BGR = (90, 230, 190)
CURSOR_RADIUS = 8


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve hand_landmarker.task relative to this file, with cwd fallback."""
    if model_path is not None:
        return Path(model_path)
    sibling_path = Path(__file__).resolve().parent / MODEL_FILENAME
    if sibling_path.is_file():
        return sibling_path
    cwd_path = Path.cwd() / MODEL_FILENAME
    if cwd_path.is_file():
        return cwd_path
    return sibling_path


def is_window_closed(window_name: str = WINDOW_NAME) -> bool:
    """Return True when the user has closed the OpenCV window."""
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run_demo(camera_index: int = 0, model_path: str | Path | None = None) -> None:
    """Run the cursor-only blank canvas thumb-tip demo."""
    resolved_model = resolve_model_path(model_path)
    if not resolved_model.is_file():
        raise FileNotFoundError(
            f"MediaPipe model not found at {resolved_model}. "
            f"Place {MODEL_FILENAME} in {Path(__file__).resolve().parent}."
        )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved_model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )

    cap = cv2.VideoCapture(camera_index)
    landmarker: mp.tasks.vision.HandLandmarker | None = None
    last_ms = -1

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {camera_index}.")

        landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        window_created = False

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            # Mirror horizontally once before inference so screen movement matches the user.
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]

            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            now_ms = time.monotonic_ns() // 1_000_000
            timestamp_ms = max(last_ms + 1, now_ms)
            last_ms = timestamp_ms

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                if len(landmarks) > THUMB_TIP_INDEX:
                    tip = landmarks[THUMB_TIP_INDEX]
                    x_px = int(round(float(np.clip(tip.x, 0.0, 1.0)) * (width - 1)))
                    y_px = int(round(float(np.clip(tip.y, 0.0, 1.0)) * (height - 1)))
                    cv2.circle(
                        canvas,
                        (x_px, y_px),
                        CURSOR_RADIUS,
                        CURSOR_COLOR_BGR,
                        thickness=-1,
                        lineType=cv2.LINE_AA,
                    )

            cv2.imshow(WINDOW_NAME, canvas)
            window_created = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if window_created and is_window_closed(WINDOW_NAME):
                break
    finally:
        if landmarker is not None:
            landmarker.close()
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    run_demo()
