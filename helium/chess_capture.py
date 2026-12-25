"""Screen-recording and webcam frame capture source for the Chess Assistant."""

from __future__ import annotations

from collections.abc import Callable
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np

from chess_settings import VALID_INPUT_SOURCES


def crop_to_region(
    frame_bgr: np.ndarray,
    board_region: tuple[int, int, int, int] | None,
) -> np.ndarray:
    """Safely crop ``frame_bgr`` to ``(left, top, width, height)`` clamped to bounds."""
    if board_region is None or frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    left, top, rw, rh = board_region
    x1 = max(0, min(w - 1, int(left)))
    y1 = max(0, min(h - 1, int(top)))
    x2 = max(x1 + 1, min(w, x1 + max(1, int(rw))))
    y2 = max(y1 + 1, min(h, y1 + max(1, int(rh))))
    return np.ascontiguousarray(frame_bgr[y1:y2, x1:x2])


def select_region_interactive(
    frame_bgr: np.ndarray,
    window_name: str = "Select Chessboard Region (Enter=OK, Esc=Cancel)",
) -> tuple[int, int, int, int] | None:
    """Open OpenCV ROI selector safely and return ``(left, top, width, height)`` or None."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    try:
        roi = cv2.selectROI(window_name, frame_bgr, showCrosshair=True, fromCenter=False)
    except cv2.error:
        return None
    finally:
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            pass

    x, y, w, h = (int(v) for v in roi)
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


class FrameCaptureSource:
    """Unified capture source supporting ``"screen"`` and ``"camera"`` modes.

    Supports full dependency injection for headless unit tests without a live
    monitor, display server, or physical webcam.
    """

    def __init__(
        self,
        input_source: str = "screen",
        *,
        camera_index: int = 0,
        board_region: tuple[int, int, int, int] | None = None,
        screen_grabber: Callable[
            [tuple[int, int, int, int] | None], tuple[np.ndarray | None, str | None]
        ]
        | None = None,
        camera_factory: Callable[[int], Any] | None = None,
        which_fn: Callable[[str], str | None] = shutil.which,
        run_fn: Callable[..., Any] = subprocess.run,
    ) -> None:
        normalized = str(input_source).strip().lower()
        if normalized not in VALID_INPUT_SOURCES:
            raise ValueError(
                f"Invalid input_source {input_source!r}; expected one of {VALID_INPUT_SOURCES}."
            )
        self.input_source: str = normalized
        self.camera_index: int = int(camera_index)
        self.board_region: tuple[int, int, int, int] | None = board_region
        self._screen_grabber = screen_grabber
        self._camera_factory = camera_factory
        self._which_fn = which_fn
        self._run_fn = run_fn
        self._cap: Any | None = None

    def _grab_screen_mss(self) -> tuple[np.ndarray | None, str | None]:
        try:
            import mss
        except ImportError as exc:
            return (None, f"mss unavailable: {exc}")

        try:
            with mss.mss() as sct:
                if self.board_region is not None:
                    left, top, rw, rh = self.board_region
                    monitor = {"left": left, "top": top, "width": rw, "height": rh}
                else:
                    monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                shot = sct.grab(monitor)
                bgra = np.asarray(shot, dtype=np.uint8)
                if bgra.size == 0:
                    return (None, "mss returned empty frame")
                bgr = np.ascontiguousarray(cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR))
                return (bgr, None)
        except Exception as exc:  # mss raises ScreenShotError across backends
            return (None, f"mss capture failed: {exc}")

    def _grab_screen_pil(self) -> tuple[np.ndarray | None, str | None]:
        try:
            from PIL import ImageGrab
        except ImportError as exc:
            return (None, f"PIL.ImageGrab unavailable: {exc}")

        try:
            bbox = None
            if self.board_region is not None:
                left, top, rw, rh = self.board_region
                bbox = (left, top, left + rw, top + rh)
            img = ImageGrab.grab(bbox=bbox)
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            if rgb.size == 0:
                return (None, "ImageGrab returned empty frame")
            bgr = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            return (bgr, None)
        except Exception as exc:
            return (None, f"ImageGrab failed: {exc}")

    def _grab_screen_grim(self) -> tuple[np.ndarray | None, str | None]:
        grim_path = self._which_fn("grim")
        if not grim_path:
            return (None, "grim not installed")
        cmd = [grim_path]
        if self.board_region is not None:
            left, top, rw, rh = self.board_region
            cmd.extend(["-g", f"{left},{top} {rw}x{rh}"])
        cmd.append("-")
        try:
            proc = self._run_fn(
                cmd,
                capture_output=True,
                check=False,
                timeout=2.0,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return (None, f"grim error: {exc}")

        if getattr(proc, "returncode", 1) != 0 or not getattr(proc, "stdout", b""):
            return (None, f"grim failed (exit {getattr(proc, 'returncode', 'unknown')})")
        buf = np.frombuffer(proc.stdout, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return (None, "grim returned invalid PNG data")
        return (frame, None)

    def _grab_screen(self) -> tuple[np.ndarray | None, str | None]:
        if self._screen_grabber is not None:
            frame, err = self._screen_grabber(self.board_region)
            if frame is None:
                return (None, err or "Screen capture failed")
            return (frame, err)

        errors: list[str] = []
        for fn in (self._grab_screen_mss, self._grab_screen_pil, self._grab_screen_grim):
            frame, err = fn()
            if frame is not None and frame.size > 0:
                return (frame, None)
            if err:
                errors.append(err)

        detail = "; ".join(errors) if errors else "no backend available"
        return (
            None,
            f"Screen capture unavailable ({detail}). "
            "Switch to Camera mode, install 'grim' on Wayland, or run under XWayland.",
        )

    def _ensure_camera(self) -> tuple[Any | None, str | None]:
        if self._cap is not None:
            return (self._cap, None)
        factory = cv2.VideoCapture if self._camera_factory is None else self._camera_factory
        try:
            cap = factory(self.camera_index)
        except Exception as exc:
            return (None, f"Camera open error: {exc}")
        if cap is None or not cap.isOpened():
            if cap is not None and hasattr(cap, "release"):
                cap.release()
            return (None, f"Could not open webcam index {self.camera_index}.")
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
        self._cap = cap
        return (self._cap, None)

    def _grab_camera(self) -> tuple[np.ndarray | None, str | None]:
        cap, err = self._ensure_camera()
        if cap is None:
            return (None, err)
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return (None, f"Failed to read frame from webcam {self.camera_index}.")
        return (crop_to_region(frame, self.board_region), None)

    def grab(self) -> tuple[np.ndarray | None, str | None]:
        """Grab a single BGR frame from the active input source."""
        if self.input_source == "camera":
            return self._grab_camera()
        return self._grab_screen()

    def reconfigure(
        self,
        input_source: str,
        *,
        camera_index: int = 0,
        board_region: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Switch input source, camera index, or crop region cleanly."""
        normalized = str(input_source).strip().lower()
        if normalized not in VALID_INPUT_SOURCES:
            raise ValueError(
                f"Invalid input_source {input_source!r}; expected one of {VALID_INPUT_SOURCES}."
            )
        if normalized != self.input_source or int(camera_index) != self.camera_index:
            self.close()
        self.input_source = normalized
        self.camera_index = int(camera_index)
        self.board_region = board_region

    def close(self) -> None:
        """Release any open webcam resource idempotently."""
        cap = self._cap
        self._cap = None
        if cap is not None and hasattr(cap, "release"):
            cap.release()

    def __enter__(self) -> FrameCaptureSource:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
