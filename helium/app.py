"""Main Air Drawing desktop application (Engineering Brief v1.0).

Owns the webcam capture loop, single horizontal mirror flip, monotonic
timestamps, modes (DRAW / PHOTO / RECORD), unified single-screen overlay view
(with side-by-side and canvas-only modes via V), clean photo capture and video
recording (no canvas ink, cursor, labels, or HUD in saved media), custom
finger-pair shortcuts via settings.json (shell=False), window-close detection,
and cleanup.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from canvas import AirCanvas, draw_finger_overlays
from clipboard import DEFAULT_CAPTURE_DIR, copy_image_to_clipboard, save_image
from motion import FingerPairDetector, MotionSnapshot, MotionTracker, PinchDetector, PinchEvent
from recorder import DEFAULT_RECORDINGS_DIR, VideoRecorder
from settings import (
    DEFAULT_SETTINGS_PATH,
    VALID_MODES,
    AppSettings,
    ShortcutConfig,
    launch_app,
    load_settings,
    run_configure_cli,
)
from settings_ui import SettingsPanel
from tracker import ThumbTracker

WINDOW_NAME = "Air Drawing"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
ESCAPE_KEY = 27
VIEW_MODES: tuple[str, ...] = ("overlay", "side-by-side", "canvas-only")
APP_MODES: tuple[str, ...] = VALID_MODES
CAMERA_LABEL_TEXT = "Camera (mirrored input)"
NO_THUMB_TEXT = "No thumb"
CAMERA_TOGGLE_HINT = "V: Cycle view"
MODE_ACTION_HINTS: dict[str, str] = {
    "draw": "Space: Draw/Move | C: Clear",
    "photo": "Pinch Thumb+Index: Photo & copy",
    "record": "Pinch Thumb+Index: Start/Stop Rec",
}
PINCH_HINT_TEXT = MODE_ACTION_HINTS["photo"]
MODE_HINT_TEXT = "1:Draw  2:Photo  3:Record  M:Mode  R:Rec  V:View  S:Settings"
RAW_MARKER_COLOR_BGR = (0, 215, 255)
RAW_MARKER_RADIUS = 6
PINCH_LINE_COLOR_BGR = (255, 255, 255)
FLASH_DURATION_S = 0.15
TOAST_DURATION_S = 2.0
DEFAULT_RECORDING_FPS = 20.0
DEFAULT_INFERENCE_WIDTH = 0
DEFAULT_NUM_HANDS = 2
DEFAULT_TARGET_FPS = 60
_REAL_VIDEO_CAPTURE = cv2.VideoCapture


class ThreadedCamera:
    """Low-latency camera wrapper whose daemon thread keeps only the newest frame."""

    def __init__(self, camera: Any) -> None:
        self._camera = camera
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frame_ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0
        self._last_read_seq: int = 0
        self._eof: bool = False
        self._released: bool = False

    def start(self) -> ThreadedCamera:
        """Start the background capture thread and return self."""
        if self._thread is not None or self._released:
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return self

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._camera.read()
            if not ok or frame is None:
                with self._lock:
                    self._eof = True
                self._frame_ready.set()
                return
            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1
            self._frame_ready.set()

    def read(self, timeout_s: float = 0.5) -> tuple[bool, np.ndarray | None]:
        """Return the newest captured frame, waiting briefly if none arrived yet."""
        if self._thread is None:
            return self._camera.read()

        while not self._stop_event.is_set():
            with self._lock:
                if self._frame_seq > self._last_read_seq and self._latest_frame is not None:
                    self._last_read_seq = self._frame_seq
                    return (True, self._latest_frame)
                if self._eof:
                    return (False, None)
                self._frame_ready.clear()

            if not self._frame_ready.wait(timeout=timeout_s):
                with self._lock:
                    if self._eof and self._frame_seq <= self._last_read_seq:
                        return (False, None)
                    if self._latest_frame is not None and self._frame_seq > self._last_read_seq:
                        self._last_read_seq = self._frame_seq
                        return (True, self._latest_frame)
                    if self._stop_event.is_set():
                        return (False, None)
        return (False, None)

    def isOpened(self) -> bool:
        """Proxy underlying camera open state."""
        return bool(self._camera.isOpened())

    def set(self, prop: int, value: Any) -> bool:
        """Proxy property setting to the underlying camera."""
        return bool(self._camera.set(prop, value))

    def release(self) -> None:
        """Stop background capture thread and release the underlying camera."""
        if self._released:
            return
        self._released = True
        self._stop_event.set()
        self._frame_ready.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._camera.release()


@dataclass
class ViewState:
    """Mutable display, mode, and recording-toggle state driven by keyboard input."""

    show_camera: bool = True
    view_mode: str = "overlay"
    app_mode: str = "draw"
    toggle_record_requested: bool = False

    def __post_init__(self) -> None:
        if self.view_mode not in VIEW_MODES:
            self.view_mode = "overlay"
        if self.app_mode not in APP_MODES:
            self.app_mode = "draw"
        if not self.show_camera and self.view_mode != "canvas-only":
            self.view_mode = "canvas-only"
        elif self.view_mode == "canvas-only":
            self.show_camera = False

    def cycle_view(self) -> str:
        """Cycle unified overlay -> side-by-side -> canvas-only."""
        idx = VIEW_MODES.index(self.view_mode)
        self.view_mode = VIEW_MODES[(idx + 1) % len(VIEW_MODES)]
        self.show_camera = self.view_mode != "canvas-only"
        return self.view_mode

    def toggle_camera(self) -> bool:
        """Toggle camera visibility (backward-compatible helper)."""
        if self.show_camera:
            self.view_mode = "canvas-only"
            self.show_camera = False
        else:
            self.view_mode = "side-by-side"
            self.show_camera = True
        return self.show_camera

    def set_mode(self, mode: str) -> str:
        """Set active mode to draw, photo, or record."""
        normalized = str(mode).strip().lower()
        if normalized in APP_MODES:
            self.app_mode = normalized
        return self.app_mode

    def cycle_mode(self) -> str:
        """Cycle draw -> photo -> record."""
        idx = APP_MODES.index(self.app_mode)
        self.app_mode = APP_MODES[(idx + 1) % len(APP_MODES)]
        return self.app_mode


@dataclass
class CaptureState:
    """Transient visual feedback state for photo captures, recording, and shortcuts."""

    flash_until_s: float = 0.0
    status_text: str | None = None
    status_ok: bool = True
    status_until_s: float = 0.0
    capture_count: int = 0
    last_saved_path: str | None = None


def _put_outlined_text(
    image: np.ndarray,
    text: str,
    org: tuple[int, int],
    font_scale: float = 0.55,
    color: tuple[int, int, int] = (235, 240, 245),
    thickness: int = 1,
) -> None:
    """Draw readable text with a thin dark outline on a preview copy."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, text, org, font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, org, font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_pinch_line(
    panel: np.ndarray,
    detected_hands: Sequence[Any],
    pinch_event: PinchEvent,
) -> None:
    """Draw a subtle connector between Thumb and Index on the active pinched hand copy."""
    target_hand: Any | None = None
    if pinch_event.hand_id is not None:
        for hand in detected_hands:
            if getattr(hand, "hand_id", None) == pinch_event.hand_id:
                target_hand = hand
                break
    if target_hand is None:
        for hand in detected_hands:
            fingers = getattr(hand, "fingers", None) or {}
            if "Thumb" in fingers and "Index" in fingers:
                target_hand = hand
                break
    if target_hand is None:
        return

    fingers = getattr(target_hand, "fingers", None) or {}
    thumb = fingers.get("Thumb")
    index = fingers.get("Index")
    if thumb is None or index is None:
        return

    h, w = panel.shape[:2]
    tx = int(round(float(np.clip(thumb[0], 0.0, 1.0)) * (w - 1)))
    ty = int(round(float(np.clip(thumb[1], 0.0, 1.0)) * (h - 1)))
    ix = int(round(float(np.clip(index[0], 0.0, 1.0)) * (w - 1)))
    iy = int(round(float(np.clip(index[1], 0.0, 1.0)) * (h - 1)))
    cv2.line(panel, (tx, ty), (ix, iy), (0, 0, 0), 4, lineType=cv2.LINE_AA)
    cv2.line(panel, (tx, ty), (ix, iy), PINCH_LINE_COLOR_BGR, 2, lineType=cv2.LINE_AA)


def _draw_mode_and_recording_badges(
    image: np.ndarray,
    *,
    app_mode: str | None = None,
    recorder: VideoRecorder | None = None,
    timestamp_s: float | None = None,
    show_hints: bool = False,
) -> None:
    """Draw compact mode badge, optional REC MM:SS badge, and hint bar on preview copy."""
    h, w = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    if app_mode is not None:
        mode_text = f"MODE: {app_mode.upper()}"
        mode_colors = {
            "draw": (90, 230, 190),
            "photo": (0, 215, 255),
            "record": (90, 110, 255),
        }
        accent = mode_colors.get(app_mode, (230, 235, 240))
        (tw, th), baseline = cv2.getTextSize(mode_text, font, 0.5, 1)
        x1 = max(8, (w - (tw + 18)) // 2)
        y1 = 8
        cv2.rectangle(image, (x1, y1), (x1 + tw + 18, y1 + th + baseline + 10), (20, 24, 28), -1)
        cv2.rectangle(image, (x1, y1), (x1 + tw + 18, y1 + th + baseline + 10), accent, 1)
        cv2.putText(
            image,
            mode_text,
            (x1 + 9, y1 + th + 5),
            font,
            0.5,
            accent,
            1,
            lineType=cv2.LINE_AA,
        )

    if recorder is not None and recorder.is_recording:
        secs = int(recorder.elapsed_s(timestamp_s))
        rec_text = f"REC {secs // 60:02d}:{secs % 60:02d}"
        (tw, th), baseline = cv2.getTextSize(rec_text, font, 0.54, 2)
        box_w = tw + 34
        box_h = th + baseline + 10
        x1 = max(8, w - box_w - 12)
        y1 = 38
        cv2.rectangle(image, (x1, y1), (x1 + box_w, y1 + box_h), (20, 20, 28), -1)
        cv2.rectangle(image, (x1, y1), (x1 + box_w, y1 + box_h), (70, 70, 255), 1)
        cv2.circle(image, (x1 + 13, y1 + box_h // 2), 6, (50, 50, 255), -1, lineType=cv2.LINE_AA)
        cv2.putText(
            image,
            rec_text,
            (x1 + 25, y1 + th + 5),
            font,
            0.54,
            (240, 240, 255),
            2,
            lineType=cv2.LINE_AA,
        )

    if show_hints:
        _put_outlined_text(
            image,
            MODE_HINT_TEXT,
            (14, max(20, h - 34)),
            font_scale=0.43,
            color=(215, 222, 230),
        )


def _apply_capture_feedback(
    image: np.ndarray,
    capture_state: CaptureState | None,
    timestamp_s: float | None,
    *,
    copy_on_mutate: bool = False,
) -> np.ndarray:
    """Overlay transient shutter flash and status toast without mutating source frames."""
    if capture_state is None or timestamp_s is None:
        return image

    show_flash = timestamp_s < capture_state.flash_until_s
    show_toast = bool(capture_state.status_text) and timestamp_s < capture_state.status_until_s
    if not show_flash and not show_toast:
        return image

    out = image.copy() if copy_on_mutate else image

    if show_flash:
        white = np.full_like(out, 255)
        out = cv2.addWeighted(white, 0.55, out, 0.45, 0.0)

    if show_toast and capture_state.status_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.58
        thickness = 2
        text = capture_state.status_text
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
        h, w = out.shape[:2]
        pad_x = 14
        pad_y = 8
        box_w = min(w - 16, text_w + pad_x * 2)
        box_h = text_h + baseline + pad_y * 2
        x1 = max(8, (w - box_w) // 2)
        y1 = min(max(8, 62), max(8, h - box_h - 8))
        x2 = min(w - 8, x1 + box_w)
        y2 = min(h - 8, y1 + box_h)
        cv2.rectangle(out, (x1, y1), (x2, y2), (20, 24, 28), -1)
        accent = (90, 230, 150) if capture_state.status_ok else (80, 120, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), accent, 1)
        cv2.putText(
            out,
            text,
            (x1 + pad_x, y1 + pad_y + text_h),
            font,
            scale,
            accent,
            thickness,
            lineType=cv2.LINE_AA,
        )

    return out


def compose_preview(
    camera_frame_bgr: np.ndarray,
    canvas_preview_bgr: np.ndarray,
    raw_point_norm: tuple[float, float] | None = None,
    *,
    show_camera: bool = True,
    detected_hands: Sequence[Any] | None = None,
    pinch_event: PinchEvent | None = None,
    capture_state: CaptureState | None = None,
    timestamp_s: float | None = None,
    app_mode: str = "draw",
) -> np.ndarray:
    """Compose the side-by-side ``[camera | canvas]`` frame (or canvas-only).

    When ``show_camera`` is ``False``, returns ``canvas_preview_bgr`` unchanged
    (unless transient capture feedback is active, in which case overlays are
    drawn on a copy). When ``show_camera`` is ``True``, copies
    ``camera_frame_bgr`` (never mutates it), resizes to match the canvas preview
    if needed, overlays labels/fingers/pinch line, and stacks
    ``[camera_panel | canvas_preview]`` horizontally with optional flash/toast.
    """
    if not show_camera:
        return _apply_capture_feedback(
            canvas_preview_bgr,
            capture_state,
            timestamp_s,
            copy_on_mutate=True,
        )

    canvas_h, canvas_w = canvas_preview_bgr.shape[:2]
    cam_panel = camera_frame_bgr.copy()
    if cam_panel.shape[:2] != (canvas_h, canvas_w):
        cam_panel = cv2.resize(cam_panel, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA)

    _put_outlined_text(cam_panel, CAMERA_LABEL_TEXT, (14, 28), font_scale=0.55)

    if detected_hands:
        draw_finger_overlays(cam_panel, detected_hands, draw_hand_summary=True)
        if app_mode != "draw" and pinch_event is not None and pinch_event.is_pinched:
            _draw_pinch_line(cam_panel, detected_hands, pinch_event)
    elif raw_point_norm is not None:
        rx = int(round(float(np.clip(raw_point_norm[0], 0.0, 1.0)) * (canvas_w - 1)))
        ry = int(round(float(np.clip(raw_point_norm[1], 0.0, 1.0)) * (canvas_h - 1)))
        cv2.circle(
            cam_panel,
            (rx, ry),
            RAW_MARKER_RADIUS + 1,
            (0, 0, 0),
            -1,
            lineType=cv2.LINE_AA,
        )
        cv2.circle(
            cam_panel,
            (rx, ry),
            RAW_MARKER_RADIUS,
            RAW_MARKER_COLOR_BGR,
            -1,
            lineType=cv2.LINE_AA,
        )
        _put_outlined_text(
            cam_panel,
            "raw",
            (min(canvas_w - 36, rx + 10), max(18, ry + 5)),
            font_scale=0.42,
            color=RAW_MARKER_COLOR_BGR,
        )
    else:
        _put_outlined_text(
            cam_panel,
            NO_THUMB_TEXT,
            (14, 52),
            font_scale=0.5,
            color=(120, 180, 255),
        )

    hint_text = MODE_ACTION_HINTS.get(app_mode, MODE_ACTION_HINTS["draw"])
    _put_outlined_text(
        cam_panel,
        hint_text,
        (14, max(20, canvas_h - 34)),
        font_scale=0.45,
        color=(210, 218, 226),
    )
    _put_outlined_text(
        cam_panel,
        CAMERA_TOGGLE_HINT,
        (14, max(20, canvas_h - 14)),
        font_scale=0.48,
        color=(210, 218, 226),
    )

    display = np.hstack([cam_panel, canvas_preview_bgr])
    return _apply_capture_feedback(display, capture_state, timestamp_s, copy_on_mutate=False)


def _set_toast(
    capture_state: CaptureState | None,
    text: str,
    *,
    ok: bool = True,
    now_s: float | None = None,
    flash: bool = False,
) -> None:
    if capture_state is None:
        return
    now = time.monotonic() if now_s is None else float(now_s)
    capture_state.status_text = text
    capture_state.status_ok = bool(ok)
    capture_state.status_until_s = now + TOAST_DURATION_S
    if flash:
        capture_state.flash_until_s = now + FLASH_DURATION_S


def handle_key(
    key: int,
    canvas: AirCanvas,
    motion: MotionTracker | None = None,
    view_state: ViewState | None = None,
    capture_state: CaptureState | None = None,
    settings_path: str | Path | None = None,
    settings_panel: SettingsPanel | None = None,
    *,
    now_s: float | None = None,
) -> bool:
    """Process one OpenCV key code regardless of hand visibility.

    Returns:
        ``True`` to continue running, ``False`` to exit the loop.
    """
    del motion  # Reserved for caller convenience; keep motion telemetry smooth.
    if key is None or key < 0:
        return True

    code = int(key) & 0xFF
    if code == ord(" "):
        canvas.toggle_drawing()
        return True
    if code in (ord("c"), ord("C")):
        canvas.clear()
        return True
    if code in (ord("1"), ord("2"), ord("3")):
        if view_state is not None:
            new_mode = APP_MODES[code - ord("1")]
            view_state.set_mode(new_mode)
            if new_mode != "draw":
                canvas.break_stroke()
            _set_toast(capture_state, f"Mode: {new_mode.upper()}", ok=True, now_s=now_s)
        return True
    if code in (ord("m"), ord("M")):
        if view_state is not None:
            new_mode = view_state.cycle_mode()
            if new_mode != "draw":
                canvas.break_stroke()
            _set_toast(capture_state, f"Mode: {new_mode.upper()}", ok=True, now_s=now_s)
        return True
    if code in (ord("r"), ord("R")):
        if view_state is not None:
            view_state.toggle_record_requested = True
        return True
    if code in (ord("v"), ord("V")):
        if view_state is not None:
            new_view = view_state.cycle_view()
            _set_toast(capture_state, f"View: {new_view}", ok=True, now_s=now_s)
        return True
    if code in (ord("s"), ord("S")):
        if settings_panel is not None:
            opened = settings_panel.toggle()
            _set_toast(
                capture_state,
                "Settings opened" if opened else "Settings closed",
                ok=True,
                now_s=now_s,
            )
        else:
            name = (
                Path(settings_path).name
                if settings_path is not None
                else DEFAULT_SETTINGS_PATH.name
            )
            _set_toast(
                capture_state,
                f"Edit {name} or run --configure",
                ok=True,
                now_s=now_s,
            )
        return True
    if code in (ord("q"), ord("Q"), ESCAPE_KEY):
        return False
    return True


def process_frame(
    frame_bgr: np.ndarray,
    tracker: ThumbTracker | Any,
    motion: MotionTracker,
    canvas: AirCanvas,
    timestamp_ns: int | None = None,
    *,
    mirror: bool = True,
) -> tuple[np.ndarray, MotionSnapshot]:
    """Process a single BGR frame into a preview image and motion snapshot.

    The camera frame is mirrored horizontally at most once before inference
    and is never retained or shown in the returned preview image.
    """
    frame = cv2.flip(frame_bgr, 1) if mirror else frame_bgr
    height, width = frame.shape[:2]

    canvas.ensure_size(width, height)

    now_ns = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
    timestamp_ms = now_ns // 1_000_000
    timestamp_s = now_ns / 1_000_000_000.0

    landmark = tracker.detect(frame, timestamp_ms=timestamp_ms)
    snapshot = motion.update(landmark, width, height, timestamp_s=timestamp_s)

    canvas.update_point(
        snapshot.cursor_px if snapshot.has_tracking else None,
        timestamp_s=timestamp_s,
        is_fresh_start=snapshot.is_fresh_start,
    )

    preview = canvas.render_preview(
        cursor_px=snapshot.cursor_px,
        status_snapshot=snapshot,
        lost_tracking=not snapshot.has_tracking,
    )
    return preview, snapshot


def _extract_primary_thumb(hands: Sequence[Any]) -> tuple[float, float, float] | None:
    """Return the first detected hand's Thumb (x, y, z) for primary drawing/motion."""
    for hand in hands:
        fingers = getattr(hand, "fingers", None)
        if fingers:
            thumb = fingers.get("Thumb")
            if thumb is not None:
                return thumb
    return None


def _perform_photo_capture(
    clean_photo: np.ndarray,
    hand_id: str | None,
    *,
    capture_state: CaptureState | None,
    timestamp_s: float,
    copy_photo_fn: Callable[[np.ndarray], tuple[bool, str]] | None,
    save_photo_fn: Callable[[np.ndarray, str | None], tuple[bool, Path | str]] | None,
) -> None:
    """Save (when save_photo_fn is provided) and clipboard-copy a clean mirrored photo."""
    copier = copy_image_to_clipboard if copy_photo_fn is None else copy_photo_fn
    if save_photo_fn is None:
        copied_ok, copy_msg = copier(clean_photo)
        if capture_state is not None:
            if copied_ok:
                capture_state.capture_count += 1
                hand_label = hand_id or "Hand"
                _set_toast(
                    capture_state,
                    f"Photo copied! ({hand_label})",
                    ok=True,
                    now_s=timestamp_s,
                    flash=True,
                )
            else:
                _set_toast(
                    capture_state,
                    f"Copy failed: {copy_msg}",
                    ok=False,
                    now_s=timestamp_s,
                    flash=True,
                )
        return

    saved_ok, saved_result = save_photo_fn(clean_photo, hand_id)
    copied_ok, copy_msg = copier(clean_photo)
    if capture_state is None:
        return

    if saved_ok:
        saved_path_str = str(saved_result)
        saved_name = Path(saved_path_str).name
        capture_state.last_saved_path = saved_path_str
        capture_state.capture_count += 1
        msg = (
            f"Saved {saved_name} & copied!"
            if copied_ok
            else f"Saved {saved_name} (copy failed)"
        )
        _set_toast(capture_state, msg, ok=True, now_s=timestamp_s, flash=True)
    elif copied_ok:
        capture_state.capture_count += 1
        _set_toast(
            capture_state,
            f"Copied! (save failed: {saved_result})",
            ok=False,
            now_s=timestamp_s,
            flash=True,
        )
    else:
        _set_toast(
            capture_state,
            f"Photo failed: {saved_result}; {copy_msg}",
            ok=False,
            now_s=timestamp_s,
            flash=True,
        )


def _toggle_recording(
    recorder: VideoRecorder | None,
    width: int,
    height: int,
    fps: float,
    *,
    recordings_dir: str | Path,
    timestamp_s: float,
    capture_state: CaptureState | None,
    writer_factory: Callable[[str, int, float, tuple[int, int]], Any] | None = None,
) -> None:
    """Start or stop clean camera video recording and update toast state."""
    if recorder is None:
        _set_toast(capture_state, "Recorder unavailable", ok=False, now_s=timestamp_s)
        return

    if recorder.is_recording:
        ok, result = recorder.stop()
        if ok:
            name = Path(str(result)).name
            _set_toast(capture_state, f"Saved recording {name}", ok=True, now_s=timestamp_s)
        else:
            _set_toast(capture_state, f"Stop failed: {result}", ok=False, now_s=timestamp_s)
    else:
        safe_fps = fps if fps and fps >= 1.0 else DEFAULT_RECORDING_FPS
        ok, result = recorder.start(
            width,
            height,
            fps=safe_fps,
            output_dir=recordings_dir,
            now_s=timestamp_s,
            writer_factory=writer_factory,
        )
        if ok:
            name = Path(str(result)).name
            _set_toast(capture_state, f"Recording {name}", ok=True, now_s=timestamp_s)
        else:
            _set_toast(capture_state, f"Record failed: {result}", ok=False, now_s=timestamp_s)


def build_shortcut_detectors(
    settings: AppSettings,
) -> list[tuple[ShortcutConfig, FingerPairDetector]]:
    """Build FingerPairDetector instances for all enabled custom shortcuts."""
    detectors: list[tuple[ShortcutConfig, FingerPairDetector]] = []
    for shortcut in settings.shortcuts:
        if not shortcut.enabled:
            continue
        detector = FingerPairDetector(
            shortcut.fingers[0],
            shortcut.fingers[1],
            threshold_px=settings.pinch_threshold_px,
            release_px=settings.pinch_release_px,
            cooldown_s=settings.gesture_cooldown_s,
        )
        detectors.append((shortcut, detector))
    return detectors


def process_frame_with_camera(
    frame_bgr: np.ndarray,
    tracker: ThumbTracker | Any,
    motion: MotionTracker,
    canvas: AirCanvas,
    timestamp_ns: int | None = None,
    *,
    mirror: bool = True,
    show_camera: bool = True,
    view_mode: str | None = None,
    view_state: ViewState | None = None,
    pinch_detector: PinchDetector | None = None,
    capture_state: CaptureState | None = None,
    copy_photo_fn: Callable[[np.ndarray], tuple[bool, str]] | None = None,
    save_photo_fn: Callable[[np.ndarray, str | None], tuple[bool, Path | str]] | None = None,
    recorder: VideoRecorder | None = None,
    recordings_dir: str | Path = DEFAULT_RECORDINGS_DIR,
    recording_writer_factory: Callable[[str, int, float, tuple[int, int]], Any] | None = None,
    shortcut_detectors: Sequence[tuple[ShortcutConfig, FingerPairDetector]] | None = None,
    launch_app_fn: Callable[[Sequence[str] | str], tuple[bool, str]] | None = None,
) -> tuple[np.ndarray, MotionSnapshot]:
    """Process one BGR frame and compose overlay, side-by-side, or canvas-only output.

    The camera frame is flipped horizontally at most once before inference.
    Photos (``save_photo_fn`` / ``copy_photo_fn``) and video recordings
    (``recorder.write``) ALWAYS receive a clean copy of the mirrored camera
    frame with zero canvas ink, cursor, labels, or HUD overlays.
    """
    mirrored = cv2.flip(frame_bgr, 1) if mirror else frame_bgr
    height, width = mirrored.shape[:2]

    canvas.ensure_size(width, height)

    now_ns = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
    timestamp_ms = now_ns // 1_000_000
    timestamp_s = now_ns / 1_000_000_000.0

    if hasattr(tracker, "detect_hands"):
        detected_hands: list[Any] = list(tracker.detect_hands(mirrored, timestamp_ms=timestamp_ms))
        landmark = _extract_primary_thumb(detected_hands)
    else:
        detected_hands = []
        landmark = tracker.detect(mirrored, timestamp_ms=timestamp_ms)

    snapshot = motion.update(landmark, width, height, timestamp_s=timestamp_s)

    if view_mode is not None:
        effective_view = view_mode if view_mode in VIEW_MODES else "overlay"
    elif view_state is not None:
        effective_view = view_state.view_mode
    else:
        effective_view = "side-by-side" if show_camera else "canvas-only"

    active_mode = view_state.app_mode if view_state is not None else "draw"
    if active_mode == "draw":
        canvas.update_point(
            snapshot.cursor_px if snapshot.has_tracking else None,
            timestamp_s=timestamp_s,
            is_fresh_start=snapshot.is_fresh_start,
        )
    else:
        canvas.break_stroke()

    # Handle explicit R key recording toggle request.
    if view_state is not None and view_state.toggle_record_requested:
        view_state.toggle_record_requested = False
        _toggle_recording(
            recorder,
            width,
            height,
            snapshot.fps or DEFAULT_RECORDING_FPS,
            recordings_dir=recordings_dir,
            timestamp_s=timestamp_s,
            capture_state=capture_state,
            writer_factory=recording_writer_factory,
        )

    # Built-in Thumb+Index pinch strictly respects active mode:
    # - draw: disabled (resets detector, no capture/record/flash/toast/connector).
    # - photo: captures clean photo (save + clipboard copy).
    # - record: toggles clean camera recording on/off.
    # Switching modes while holding a pinch waits for release before firing.
    pinch_event: PinchEvent | None = None
    if pinch_detector is not None:
        last_mode = getattr(pinch_detector, "_last_app_mode", None)
        if last_mode is not None and last_mode != active_mode:
            pinch_detector.reset()
            setattr(pinch_detector, "_await_release", True)
        setattr(pinch_detector, "_last_app_mode", active_mode)

        if active_mode == "draw":
            pinch_detector.reset()
            pinch_event = None
        else:
            raw_pinch = pinch_detector.update(
                detected_hands, width, height, timestamp_s=timestamp_s
            )
            if getattr(pinch_detector, "_await_release", False):
                if raw_pinch.is_pinched:
                    pinch_event = None
                else:
                    setattr(pinch_detector, "_await_release", False)
                    pinch_detector.reset()
                    pinch_event = raw_pinch
            else:
                pinch_event = raw_pinch

            if pinch_event is not None and pinch_event.triggered:
                if active_mode == "record":
                    _toggle_recording(
                        recorder,
                        width,
                        height,
                        snapshot.fps or DEFAULT_RECORDING_FPS,
                        recordings_dir=recordings_dir,
                        timestamp_s=timestamp_s,
                        capture_state=capture_state,
                        writer_factory=recording_writer_factory,
                    )
                elif active_mode == "photo":
                    _perform_photo_capture(
                        mirrored.copy(),
                        pinch_event.hand_id,
                        capture_state=capture_state,
                        timestamp_s=timestamp_s,
                        copy_photo_fn=copy_photo_fn,
                        save_photo_fn=save_photo_fn,
                    )

    # Custom finger-pair shortcuts configured in settings.json.
    if shortcut_detectors:
        launcher = launch_app if launch_app_fn is None else launch_app_fn
        for shortcut, detector in shortcut_detectors:
            ev = detector.update(detected_hands, width, height, timestamp_s=timestamp_s)
            if not ev.triggered:
                continue
            action = shortcut.action
            if action == "open_app":
                ok, msg = launcher(shortcut.command)
                _set_toast(capture_state, msg, ok=ok, now_s=timestamp_s)
            elif action == "capture_photo":
                _perform_photo_capture(
                    mirrored.copy(),
                    ev.hand_id,
                    capture_state=capture_state,
                    timestamp_s=timestamp_s,
                    copy_photo_fn=copy_photo_fn,
                    save_photo_fn=save_photo_fn,
                )
            elif action == "toggle_recording":
                _toggle_recording(
                    recorder,
                    width,
                    height,
                    snapshot.fps or DEFAULT_RECORDING_FPS,
                    recordings_dir=recordings_dir,
                    timestamp_s=timestamp_s,
                    capture_state=capture_state,
                    writer_factory=recording_writer_factory,
                )
            elif action == "clear_canvas":
                canvas.clear()
                _set_toast(capture_state, "Canvas cleared", ok=True, now_s=timestamp_s)
            elif action == "cycle_mode" and view_state is not None:
                new_mode = view_state.cycle_mode()
                if new_mode != "draw":
                    canvas.break_stroke()
                _set_toast(capture_state, f"Mode: {new_mode.upper()}", ok=True, now_s=timestamp_s)

    # Always record a clean copy of the mirrored camera frame (no ink/HUD/labels).
    if recorder is not None and recorder.is_recording:
        recorder.write(mirrored.copy())

    if effective_view == "overlay":
        display = canvas.render_preview(
            cursor_px=snapshot.cursor_px,
            status_snapshot=snapshot,
            lost_tracking=not snapshot.has_tracking,
            detected_hands=detected_hands,
            background_bgr=mirrored,
        )
        if (
            active_mode != "draw"
            and pinch_event is not None
            and pinch_event.is_pinched
            and detected_hands
        ):
            _draw_pinch_line(display, detected_hands, pinch_event)
        _draw_mode_and_recording_badges(
            display,
            app_mode=active_mode if view_state is not None else None,
            recorder=recorder,
            timestamp_s=timestamp_s,
            show_hints=True,
        )
        display = _apply_capture_feedback(display, capture_state, timestamp_s, copy_on_mutate=False)
        return display, snapshot

    canvas_preview = canvas.render_preview(
        cursor_px=snapshot.cursor_px,
        status_snapshot=snapshot,
        lost_tracking=not snapshot.has_tracking,
        detected_hands=detected_hands,
    )
    display = compose_preview(
        mirrored,
        canvas_preview,
        raw_point_norm=snapshot.raw_norm,
        show_camera=(effective_view == "side-by-side"),
        detected_hands=detected_hands,
        pinch_event=pinch_event,
        capture_state=capture_state,
        timestamp_s=timestamp_s,
        app_mode=active_mode,
    )
    if (view_state is not None) or (recorder is not None and recorder.is_recording):
        display = display.copy()
        _draw_mode_and_recording_badges(
            display,
            app_mode=active_mode if view_state is not None else None,
            recorder=recorder,
            timestamp_s=timestamp_s,
            show_hints=False,
        )
    return display, snapshot


def is_window_closed(window_name: str = WINDOW_NAME) -> bool:
    """Return True when the user has closed the OpenCV window."""
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def cleanup_resources(
    cap: Any | None,
    tracker: Any | None,
    canvas: AirCanvas | None,
    motion: MotionTracker | None,
    recorder: VideoRecorder | None = None,
) -> None:
    """Stop recorder, release camera/tracker, discard canvas/motion, destroy windows."""
    if recorder is not None:
        recorder.stop()
    if cap is not None:
        cap.release()
    if tracker is not None:
        tracker.close()
    if canvas is not None:
        canvas.discard()
    if motion is not None:
        motion.reset()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def _resolve_dir(raw_dir: str | Path, base_dir: Path) -> Path:
    path = Path(raw_dir)
    return path if path.is_absolute() else (base_dir / path)


def _reload_detectors(
    settings: AppSettings,
    pinch_detector: PinchDetector,
) -> list[tuple[ShortcutConfig, FingerPairDetector]]:
    """Hot-reload pinch thresholds and enabled custom gesture detectors."""
    pinch_detector.threshold_px = settings.pinch_threshold_px
    pinch_detector.release_px = settings.pinch_release_px
    pinch_detector.cooldown_s = settings.pinch_cooldown_s
    return build_shortcut_detectors(settings)


def _configure_camera_low_latency(
    cap: Any,
    width: int | None,
    height: int | None,
    fps: int | None,
) -> None:
    """Apply best-effort low-latency capture settings to a camera object."""
    settings: list[tuple[int, Any]] = [
        (cv2.CAP_PROP_BUFFERSIZE, 1),
        (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
    ]
    if width is not None:
        settings.append((cv2.CAP_PROP_FRAME_WIDTH, width))
    if height is not None:
        settings.append((cv2.CAP_PROP_FRAME_HEIGHT, height))
    if fps is not None and fps > 0:
        settings.append((cv2.CAP_PROP_FPS, fps))
    for prop, value in settings:
        try:
            cap.set(prop, value)
        except cv2.error:
            pass


def run_app(
    camera_index: int = 0,
    width: int | None = DEFAULT_WIDTH,
    height: int | None = DEFAULT_HEIGHT,
    model_path: str | Path | None = None,
    window_name: str = WINDOW_NAME,
    *,
    show_camera: bool = True,
    view_mode: str = "overlay",
    app_mode: str | None = None,
    settings_path: str | Path = DEFAULT_SETTINGS_PATH,
    capture_dir: str | Path | None = None,
    recordings_dir: str | Path | None = None,
    open_settings: bool = False,
    inference_width: int | None = DEFAULT_INFERENCE_WIDTH,
    num_hands: int = DEFAULT_NUM_HANDS,
    fps: int | None = DEFAULT_TARGET_FPS,
    threaded: bool = True,
    low_light_boost: bool = True,
) -> None:
    """Run the interactive Air Drawing webcam loop."""
    resolved_settings_path = Path(settings_path)
    settings = load_settings(resolved_settings_path)
    base_dir = resolved_settings_path.resolve().parent

    resolved_capture_dir = (
        Path(capture_dir)
        if capture_dir is not None
        else _resolve_dir(settings.capture_dir, base_dir)
    )
    resolved_recordings_dir = (
        Path(recordings_dir)
        if recordings_dir is not None
        else _resolve_dir(settings.recordings_dir, base_dir)
    )
    initial_mode = app_mode if app_mode in APP_MODES else settings.mode
    initial_view = view_mode if show_camera else "canvas-only"

    cap: Any | None = None
    tracker: ThumbTracker | None = None
    motion = MotionTracker(adaptive_smoothing=True)
    resolved_inference_width = (
        None if (inference_width is None or inference_width == 0) else int(inference_width)
    )
    pinch_detector = PinchDetector(
        pinch_threshold_px=settings.pinch_threshold_px,
        release_threshold_px=settings.pinch_release_px,
        cooldown_s=settings.pinch_cooldown_s,
    )
    shortcut_detectors = build_shortcut_detectors(settings)
    settings_panel = SettingsPanel(is_open=open_settings)
    pending_clicks: list[tuple[int, int]] = []
    recorder = VideoRecorder()
    capture_state = CaptureState()
    canvas = AirCanvas(
        width=width if width is not None else DEFAULT_WIDTH,
        height=height if height is not None else DEFAULT_HEIGHT,
    )
    view_state = ViewState(
        show_camera=(initial_view != "canvas-only"),
        view_mode=initial_view,
        app_mode=initial_mode,
    )

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            pending_clicks.append((int(x), int(y)))

    try:
        raw_cap = cv2.VideoCapture(camera_index)
        if not raw_cap.isOpened():
            raw_cap.release()
            raise RuntimeError(f"Could not open webcam index {camera_index}.")

        _configure_camera_low_latency(raw_cap, width, height, fps)
        cap = (
            ThreadedCamera(raw_cap).start()
            if (threaded and isinstance(raw_cap, _REAL_VIDEO_CAPTURE))
            else raw_cap
        )

        tracker = ThumbTracker(
            model_path=model_path,
            num_hands=num_hands,
            inference_width=resolved_inference_width,
            low_light_boost=low_light_boost,
        )
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        try:
            cv2.setMouseCallback(window_name, _on_mouse)
        except cv2.error:
            pass
        window_created = False

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if pending_clicks:
                clicks = pending_clicks[:]
                pending_clicks.clear()
                for cx, cy in clicks:
                    prev_mode = view_state.app_mode
                    _consumed, msg, reload_needed = settings_panel.handle_click(
                        cx, cy, settings, view_state, resolved_settings_path
                    )
                    if view_state.app_mode != prev_mode:
                        pinch_detector.reset()
                        setattr(pinch_detector, "_await_release", True)
                    if view_state.app_mode != "draw":
                        canvas.break_stroke()
                    if msg:
                        _set_toast(capture_state, msg, ok=("Invalid" not in msg))
                    if reload_needed:
                        shortcut_detectors = _reload_detectors(settings, pinch_detector)

            display, _snapshot = process_frame_with_camera(
                frame,
                tracker,
                motion,
                canvas,
                timestamp_ns=time.monotonic_ns(),
                mirror=True,
                show_camera=view_state.show_camera,
                view_mode=view_state.view_mode,
                view_state=view_state,
                pinch_detector=pinch_detector,
                capture_state=capture_state,
                copy_photo_fn=copy_image_to_clipboard,
                save_photo_fn=lambda img, hand_id: save_image(
                    img, resolved_capture_dir, hand_id=hand_id
                ),
                recorder=recorder,
                recordings_dir=resolved_recordings_dir,
                shortcut_detectors=shortcut_detectors,
                launch_app_fn=launch_app,
            )

            # Render clickable toolbar and optional Settings panel in-place on display copy ONLY.
            display = settings_panel.render(display, settings, view_state, in_place=True)

            cv2.imshow(window_name, display)
            window_created = True

            # Process keyboard events on every frame even when no hand is visible.
            key = cv2.waitKey(1)
            if settings_panel.editing_command and key >= 0:
                consumed, msg, reload_needed = settings_panel.handle_key(
                    key, settings, resolved_settings_path
                )
                if msg:
                    _set_toast(capture_state, msg, ok=("Invalid" not in msg))
                if reload_needed:
                    shortcut_detectors = _reload_detectors(settings, pinch_detector)
                if consumed:
                    if window_created and is_window_closed(window_name):
                        break
                    continue

            prev_mode = view_state.app_mode
            if not handle_key(
                key,
                canvas,
                motion,
                view_state,
                capture_state,
                resolved_settings_path,
                settings_panel=settings_panel,
            ):
                break
            if view_state.app_mode != prev_mode:
                pinch_detector.reset()
                setattr(pinch_detector, "_await_release", True)

            if window_created and is_window_closed(window_name):
                break
    finally:
        pinch_detector.reset()
        for _sc, det in shortcut_detectors:
            det.reset()
        cleanup_resources(cap, tracker, canvas, motion, recorder=recorder)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Air Drawing with Draw/Photo/Record modes and custom finger shortcuts."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
        help=f"Requested capture width (default: {DEFAULT_WIDTH}).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
        help=f"Requested capture height (default: {DEFAULT_HEIGHT}).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional path to hand_landmarker.task.",
    )
    parser.add_argument(
        "--view",
        choices=VIEW_MODES,
        default="overlay",
        help="Display layout: overlay (default), side-by-side, or canvas-only.",
    )
    parser.add_argument(
        "--mode",
        choices=APP_MODES,
        default=None,
        help="Initial mode: draw, photo, or record (defaults to settings.json).",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        default=DEFAULT_SETTINGS_PATH,
        help=f"Path to settings JSON file (default: {DEFAULT_SETTINGS_PATH}).",
    )
    parser.add_argument(
        "--configure",
        action="store_true",
        help="Open interactive CLI to edit custom gesture shortcuts and exit.",
    )
    parser.add_argument(
        "--chess",
        action="store_true",
        help="Launch the Chess Move Analyzer popup instead of Air Drawing.",
    )
    parser.add_argument(
        "--capture-dir",
        type=Path,
        default=None,
        help=f"Directory to save captured photos (default: settings.json / {DEFAULT_CAPTURE_DIR}).",
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=None,
        help=(
            "Directory to save clean camera recordings "
            f"(default: settings.json / {DEFAULT_RECORDINGS_DIR})."
        ),
    )
    parser.add_argument(
        "--inference-width",
        type=int,
        default=DEFAULT_INFERENCE_WIDTH,
        help=(
            f"Width used for MediaPipe inference copy only (default: {DEFAULT_INFERENCE_WIDTH}, "
            "0 = full resolution)."
        ),
    )
    parser.add_argument(
        "--num-hands",
        type=int,
        choices=(1, 2),
        default=DEFAULT_NUM_HANDS,
        help=f"Max hands tracked simultaneously (default: {DEFAULT_NUM_HANDS}).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_TARGET_FPS,
        help=f"Requested webcam capture FPS (default: {DEFAULT_TARGET_FPS}).",
    )
    parser.add_argument(
        "--no-low-light-boost",
        action="store_true",
        help="Disable automatic dark-room gamma boost on the inference copy.",
    )
    parser.add_argument(
        "--open-settings",
        action="store_true",
        help="Open the in-window Settings panel immediately on launch.",
    )
    parser.add_argument(
        "--no-camera-preview",
        action="store_true",
        help="Start in canvas-only mode (cycle views anytime with V).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.chess:
        import chess_app

        chess_app.main([])
        return
    if args.configure:
        run_configure_cli(args.settings)
        return
    view_mode = "canvas-only" if args.no_camera_preview else args.view
    run_app(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        model_path=args.model,
        show_camera=(view_mode != "canvas-only"),
        view_mode=view_mode,
        app_mode=args.mode,
        settings_path=args.settings,
        capture_dir=args.capture_dir,
        recordings_dir=args.recordings_dir,
        open_settings=args.open_settings,
        inference_width=args.inference_width,
        num_hands=args.num_hands,
        fps=args.fps,
        low_light_boost=not args.no_low_light_boost,
    )


if __name__ == "__main__":
    main()
