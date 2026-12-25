"""Desktop entry point for Astra air drawing and chess coach."""

import argparse
import math
import os
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import copykitten
import cv2

from canvas import Canvas
from controls import Controls
from photo_clipboard import copy_photo
from photo_storage import save_photo
from shutter import PinchShutter
from tracker import ThumbTracker

WINDOW = "Astra | Air drawing"


def open_window():
    """Initialize the bundled X11-only Qt plugin without probing Wayland."""
    plugins = Path(os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")) / "platforms"
    if (
        os.environ.get("XDG_SESSION_TYPE") == "wayland"
        and os.environ.get("DISPLAY")
        and not os.environ.get("QT_QPA_PLATFORM")
        and cv2.currentUIFramework() == "QT"
        and (plugins / "libqxcb.so").is_file()
        and not any(plugins.glob("*wayland*"))
    ):
        # Qt checks XDG_SESSION_TYPE on first window creation. Restore it
        # immediately for the desktop picker, settings and launched apps.
        session = os.environ.pop("XDG_SESSION_TYPE")
        try:
            cv2.namedWindow(WINDOW)
        finally:
            os.environ["XDG_SESSION_TYPE"] = session
    else:
        cv2.namedWindow(WINDOW)


@dataclass(frozen=True)
class RunStats:
    frames: int
    detected: int
    seconds: float

    def __str__(self):
        fps = self.frames / self.seconds if self.seconds > 0 else 0
        coverage = 100 * self.detected / self.frames if self.frames else 0
        return (
            f"{self.frames} frames in {self.seconds:.2f} s ({fps:.1f} fps), "
            f"tip tracked in {self.detected} frames ({coverage:.1f}%)"
        )


def capture_photo(frame) -> str:
    """Try both destinations even if one is unavailable."""
    try:
        save_photo(frame)
        saved = True
    except (OSError, cv2.error) as error:
        print(f"Astra save error: {error}", file=sys.stderr)
        saved = False

    try:
        copy_photo(frame)
    except (
        OSError,
        subprocess.SubprocessError,
        copykitten.CopykittenError,
        cv2.error,
    ) as error:
        print(f"Astra clipboard error: {error}", file=sys.stderr)
        return "Saved - copy failed" if saved else "Save and copy failed"
    return "Saved and copied" if saved else "Copied - save failed"


def draw(camera, tracker, seconds: float | None = None) -> RunStats:
    with closing(Controls()) as controls:
        return camera_loop(camera, tracker, seconds, controls)


def dispatch(action, frame, canvas, controls):
    if not canvas.action_enabled(action):
        controls.report("Switch to Move first")
        return
    if action == "photo":
        controls.report(capture_photo(frame))
    elif action == "record":
        controls.toggle_recording()
    elif action == "settings":
        controls.settings()
    elif action in ("draw", "clear"):
        if controls.phase:
            controls.report("Canvas paused")
        else:
            canvas.handle_key(32 if action == "draw" else ord("c"))
    elif action:
        controls.launch(action)


KEY_ACTIONS = {
    "p": "photo",
    "r": "record",
    "s": "settings",
    " ": "draw",
    "c": "clear",
}


def camera_loop(camera, tracker, seconds, controls):
    canvas = Canvas()
    shutter = PinchShutter()
    frames = detected = interval_frames = 0
    fps = None
    start = interval_start = time.monotonic_ns()
    while True:
        ok, frame = camera.read()
        if not ok or frame is None or not frame.size:
            raise RuntimeError("Camera disconnected or failed to deliver a frame.")
        now = time.monotonic_ns()
        height, width = frame.shape[:2]
        # Inference and the live preview share the same mirrored pixels.
        frame = cv2.flip(frame, 1)
        thumb = tracker.detect(frame, now)
        controls.poll()
        if controls.chess_requested:
            raise OpenChess
        if controls.dialog is None:
            action = shutter.update(
                tracker.hands, (width, height), now, controls.bindings,
                drawing=canvas.drawing,
            )
            if action:
                dispatch(action, frame, canvas, controls)
        else:
            shutter = PinchShutter()
        point = canvas.update(
            thumb,
            now,
            (width, height),
            restart=tracker.primary_changed,
            paused=bool(controls.phase or controls.dialog),
        )
        view = canvas.preview(
            point,
            fps,
            frame,
            thumb,
            tracker.hands,
            controls.notice,
            controls.recording_status(),
        )
        if frames == 0:
            open_window()
        cv2.imshow(WINDOW, view)
        if frames == 0:
            cv2.setMouseCallback(WINDOW, canvas.click)
        key = cv2.waitKey(1) & 0xFF
        action = canvas.clicked or KEY_ACTIONS.get(chr(key).lower())
        canvas.clicked = None
        if action:
            dispatch(action, frame, canvas, controls)
            key = -1
        del frame, view

        frames += 1
        detected += thumb is not None
        interval_frames += 1
        end = time.monotonic_ns()
        if end - interval_start >= 500_000_000:
            fps = interval_frames * 1e9 / (end - interval_start)
            interval_start, interval_frames = end, 0

        elapsed = (end - start) / 1e9
        if not canvas.handle_key(key) or (seconds is not None and elapsed >= seconds):
            break
        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            # Some backends delete the handle as soon as the user closes it.
            break
    return RunStats(frames, detected, elapsed)


def run(camera_index: int = 0, seconds: float | None = None) -> RunStats:
    with closing(ThumbTracker()) as tracker:
        camera = cv2.VideoCapture(camera_index)
        try:
            if not camera.isOpened():
                raise RuntimeError(
                    f"Cannot open camera {camera_index}. Check permissions, "
                    "close other camera apps or try --camera 1."
                )
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return draw(camera, tracker, seconds)
        finally:
            camera.release()
            cv2.destroyAllWindows()


class OpenChess(Exception):
    """Leave the camera loop and release its resources before opening chess."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam index (default 0)"
    )
    parser.add_argument("--seconds", type=float, help="Stop after this many seconds")
    parser.add_argument(
        "--chess",
        action="store_true",
        help="Open the chess coach without starting air drawing",
    )
    args = parser.parse_args()
    if args.seconds is not None and (
        not math.isfinite(args.seconds) or args.seconds <= 0
    ):
        parser.error("--seconds must be positive and finite")
    try:
        if not args.chess:
            try:
                print(run(args.camera, args.seconds))
                return 0
            except OpenChess:
                pass
        from chess_coach import main as coach

        coach(args.camera)
    except (RuntimeError, OSError, ValueError, cv2.error) as error:
        print(f"Astra: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
