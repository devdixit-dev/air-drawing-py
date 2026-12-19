"""Integration tests for helium/tracker.py and helium/app.py."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from datetime import datetime

import cv2
import numpy as np
import pytest

from app import (
    CaptureState,
    DEFAULT_INFERENCE_WIDTH,
    RAW_MARKER_COLOR_BGR,
    ThreadedCamera,
    ViewState,
    build_shortcut_detectors,
    cleanup_resources,
    compose_preview,
    handle_key,
    is_window_closed,
    process_frame,
    process_frame_with_camera,
    run_app,
)
from canvas import AirCanvas, FINGER_COLORS_BGR, draw_finger_overlays
from clipboard import (
    DEFAULT_CAPTURE_DIR,
    copy_image_to_clipboard,
    encode_image_png,
    save_image,
)
from demo import is_window_closed as demo_is_window_closed
from motion import MotionTracker, PinchDetector
from recorder import VideoRecorder
from settings import (
    AppSettings,
    DEFAULT_SETTINGS_PATH,
    ShortcutConfig,
    launch_app,
    load_settings,
    save_settings,
)
from settings_ui import SettingsPanel
from tracker import FINGER_TIP_INDICES, THUMB_TIP_INDEX, ThumbTracker, maybe_boost_low_light


class _FakeLandmarker:
    def __init__(
        self,
        landmarks_seq: list[list[list[SimpleNamespace]]],
        handedness_seq: list[list[list[SimpleNamespace]]] | None = None,
    ) -> None:
        self.landmarks_seq = landmarks_seq
        self.handedness_seq = handedness_seq
        self.calls: list[tuple[np.ndarray, int]] = []
        self.closed = False

    def detect_for_video(self, image: np.ndarray, timestamp_ms: int) -> SimpleNamespace:
        self.calls.append((image, timestamp_ms))
        idx = len(self.calls) - 1
        hand_landmarks = self.landmarks_seq[idx] if idx < len(self.landmarks_seq) else []
        handedness = (
            self.handedness_seq[idx]
            if self.handedness_seq is not None and idx < len(self.handedness_seq)
            else []
        )
        return SimpleNamespace(hand_landmarks=hand_landmarks, handedness=handedness)

    def close(self) -> None:
        self.closed = True


class _FakeCapture:
    def __init__(self) -> None:
        self.released = False

    def release(self) -> None:
        self.released = True


def _make_hand_landmarks(thumb_xyz: tuple[float, float, float]) -> list[list[SimpleNamespace]]:
    hand = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]
    hand[THUMB_TIP_INDEX] = SimpleNamespace(
        x=thumb_xyz[0], y=thumb_xyz[1], z=thumb_xyz[2]
    )
    return [hand]


def test_thumb_tracker_bgr_to_rgb_timestamps_and_landmark_4() -> None:
    """16. BGR->RGB conversion, strictly increasing ms timestamps, landmark 4, None on miss."""
    seen_rgb: list[np.ndarray] = []

    def image_factory(rgb: np.ndarray) -> np.ndarray:
        seen_rgb.append(rgb.copy())
        return rgb

    fake = _FakeLandmarker(
        [
            _make_hand_landmarks((0.25, 0.75, -0.03)),
            [],
            _make_hand_landmarks((0.50, 0.50, -0.01)),
        ]
    )
    tracker = ThumbTracker(landmarker=fake, image_factory=image_factory)

    # Pure BGR red pixel: (B=0, G=10, R=255) -> RGB must be (255, 10, 0).
    frame_bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    frame_bgr[..., 0] = 0
    frame_bgr[..., 1] = 10
    frame_bgr[..., 2] = 255

    tip1 = tracker.detect(frame_bgr, timestamp_ms=100)
    tip2 = tracker.detect(frame_bgr, timestamp_ms=100)  # duplicate timestamp
    tip3 = tracker.detect(frame_bgr, timestamp_ms=50)   # backwards timestamp

    assert tip1 == pytest.approx((0.25, 0.75, -0.03))
    assert tip2 is None
    assert tip3 == pytest.approx((0.50, 0.50, -0.01))

    assert tuple(seen_rgb[0][0, 0]) == (255, 10, 0)
    timestamps = [ts for _img, ts in fake.calls]
    assert timestamps == [100, 101, 102]
    assert tracker.last_timestamp_ms == 102

    tracker.close()
    tracker.close()  # idempotent
    assert fake.closed is True


def test_key_handling_without_hand_and_cleanup_discards_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """17. Space/C/c/Q/q/Esc work with no hand visible; cleanup discards canvas & motion."""
    destroy_calls: list[str] = []
    monkeypatch.setattr("app.cv2.destroyAllWindows", lambda: destroy_calls.append("called"))

    canvas = AirCanvas(width=320, height=240)
    motion = MotionTracker()
    fake_tracker = _FakeLandmarker([])
    fake_cap = _FakeCapture()

    # No hand visible at any point.
    assert handle_key(-1, canvas, motion) is True
    assert handle_key(ord(" "), canvas, motion) is True
    assert canvas.drawing is True

    # Draw something, then clear with lowercase 'c' and uppercase 'C'.
    canvas.update_point((20, 20), timestamp_s=1.00)
    canvas.update_point((120, 120), timestamp_s=1.04)
    assert canvas.ink_layer is not None and np.any(canvas.ink_layer > 0)
    assert handle_key(ord("c"), canvas, motion) is True
    assert np.all(canvas.ink_layer == 0)

    canvas.update_point((30, 30), timestamp_s=1.08)
    canvas.update_point((130, 130), timestamp_s=1.12)
    assert np.any(canvas.ink_layer > 0)
    assert handle_key(ord("C"), canvas, motion) is True
    assert np.all(canvas.ink_layer == 0)

    # Exit keys return False.
    assert handle_key(ord("q"), canvas, motion) is False
    assert handle_key(ord("Q"), canvas, motion) is False
    assert handle_key(27, canvas, motion) is False

    # Seed motion history and verify cleanup releases/discards everything.
    motion.update((0.4, 0.5, -0.02), width=320, height=240, timestamp_s=1.20)
    cleanup_resources(fake_cap, fake_tracker, canvas, motion)
    assert fake_cap.released is True
    assert fake_tracker.closed is True
    assert canvas.ink_layer is None
    assert canvas.drawing is False
    assert len(destroy_calls) == 1

    # After motion.reset(), next point must behave as a fresh start.
    snap = motion.update((0.8, 0.8, -0.01), width=320, height=240, timestamp_s=1.24)
    assert snap.is_fresh_start is True
    assert snap.speed_px_s is None


def test_privacy_no_files_created_during_frame_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """18. Synthetic frame processing loop creates no image, video, or motion log files."""
    monkeypatch.chdir(tmp_path)

    fake = _FakeLandmarker(
        [
            _make_hand_landmarks((0.2, 0.5, -0.01)),
            _make_hand_landmarks((0.3, 0.5, -0.02)),
            [],
            _make_hand_landmarks((0.7, 0.5, -0.03)),
        ]
    )
    tracker = ThumbTracker(landmarker=fake, image_factory=lambda rgb: rgb)
    motion = MotionTracker()
    canvas = AirCanvas(width=320, height=240)
    canvas.toggle_drawing()

    # Use a distinct left/right stripe so we also confirm horizontal mirror runs once.
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, :10, 2] = 255

    base_ns = 1_000_000_000
    for i in range(4):
        preview, _snapshot = process_frame(
            frame,
            tracker,
            motion,
            canvas,
            timestamp_ns=base_ns + i * 40_000_000,
            mirror=True,
        )
        assert preview.shape == (240, 320, 3)

    # First frame sent to landmarker must be mirrored horizontally (stripe on right edge).
    mirrored_rgb, _ts = fake.calls[0]
    assert mirrored_rgb[120, 315, 0] == 255
    assert mirrored_rgb[120, 5, 0] == 0

    # Zero files created anywhere under tmp_path.
    assert list(tmp_path.rglob("*")) == []


def test_compose_preview_and_camera_toggle() -> None:
    """19. compose_preview stacks [camera | canvas] safely and V/v toggles ViewState."""
    cam = np.full((120, 160, 3), 40, dtype=np.uint8)
    cam_before = cam.copy()
    canvas_preview = np.zeros((240, 320, 3), dtype=np.uint8)
    canvas_preview[10:20, 10:20] = (90, 230, 190)

    # show_camera=False returns the canvas preview unchanged.
    hidden = compose_preview(cam, canvas_preview, raw_point_norm=(0.5, 0.5), show_camera=False)
    assert hidden.shape == (240, 320, 3)
    assert np.array_equal(hidden, canvas_preview)

    # show_camera=True resizes camera to match canvas, keeps source unmutated, draws raw dot.
    shown = compose_preview(cam, canvas_preview, raw_point_norm=(0.5, 0.5), show_camera=True)
    assert shown.shape == (240, 640, 3)
    assert np.array_equal(cam, cam_before)
    assert np.array_equal(shown[:, 320:], canvas_preview)
    rx = int(round(0.5 * (320 - 1)))
    ry = int(round(0.5 * (240 - 1)))
    assert tuple(shown[ry, rx]) == RAW_MARKER_COLOR_BGR

    # When tracking is lost (None), camera panel stays visible and omits the raw marker dot.
    lost = compose_preview(cam, canvas_preview, raw_point_norm=None, show_camera=True)
    assert lost.shape == (240, 640, 3)
    assert tuple(lost[ry, rx]) == (40, 40, 40)
    assert np.any(lost[36:60, 10:120] != 40)

    # V / v cycles view_mode: overlay -> side-by-side -> canvas-only -> overlay.
    canvas = AirCanvas(width=320, height=240)
    view_state = ViewState(view_mode="overlay", show_camera=True)
    assert handle_key(ord("v"), canvas, view_state=view_state) is True
    assert view_state.view_mode == "side-by-side"
    assert view_state.show_camera is True
    assert handle_key(ord("V"), canvas, view_state=view_state) is True
    assert view_state.view_mode == "canvas-only"
    assert view_state.show_camera is False
    assert handle_key(ord("v"), canvas, view_state=view_state) is True
    assert view_state.view_mode == "overlay"
    assert view_state.show_camera is True


def test_process_frame_with_camera_mirrors_once_and_preserves_ink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """20. process_frame_with_camera mirrors once, preserves ink/privacy, respects flag."""
    monkeypatch.chdir(tmp_path)

    fake = _FakeLandmarker([_make_hand_landmarks((0.25, 0.5, -0.02))])
    tracker = ThumbTracker(landmarker=fake, image_factory=lambda rgb: rgb)
    motion = MotionTracker()
    canvas = AirCanvas(width=320, height=240)

    # Place a bright blue stripe on the left edge of the unmirrored BGR frame.
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[:, :10, 0] = 255
    frame_before = frame.copy()

    display, snapshot = process_frame_with_camera(
        frame,
        tracker,
        motion,
        canvas,
        timestamp_ns=1_000_000_000,
        mirror=True,
        show_camera=True,
    )

    assert display.shape == (240, 640, 3)
    assert np.array_equal(frame, frame_before)
    assert canvas.ink_layer is not None and np.all(canvas.ink_layer == 0)
    assert snapshot.raw_norm == pytest.approx((0.25, 0.5))

    # Left panel matches the single horizontal mirror sent to MediaPipe (stripe on right edge).
    mirrored_rgb, _ts = fake.calls[0]
    assert mirrored_rgb[120, 315, 2] == 255
    assert mirrored_rgb[120, 5, 2] == 0
    assert display[120, 315, 0] == 255
    assert display[120, 5, 0] == 0

    # show_camera=False returns single canvas panel only.
    canvas_only, _snap2 = process_frame_with_camera(
        frame,
        tracker,
        motion,
        canvas,
        timestamp_ns=1_040_000_000,
        mirror=True,
        show_camera=False,
    )
    assert canvas_only.shape == (240, 320, 3)

    # Still zero files created on disk.
    assert list(tmp_path.rglob("*")) == []


def _make_full_hand(
    finger_xyz: dict[str, tuple[float, float, float]],
) -> list[SimpleNamespace]:
    hand = [SimpleNamespace(x=0.5, y=0.8, z=0.0) for _ in range(21)]
    for name, idx in FINGER_TIP_INDICES.items():
        x, y, z = finger_xyz[name]
        hand[idx] = SimpleNamespace(x=x, y=y, z=z)
    return hand


def test_detect_hands_two_hands_all_five_fingers_and_disambiguation() -> None:
    """21. detect_hands returns 2 hands with all 5 named fingertips and handles labels."""
    left_fingers = {
        "Thumb": (0.15, 0.60, -0.01),
        "Index": (0.20, 0.30, -0.02),
        "Middle": (0.25, 0.25, -0.03),
        "Ring": (0.30, 0.32, -0.04),
        "Pinky": (0.35, 0.42, -0.05),
    }
    right_fingers = {
        "Thumb": (0.65, 0.60, -0.01),
        "Index": (0.70, 0.30, -0.02),
        "Middle": (0.75, 0.25, -0.03),
        "Ring": (0.80, 0.32, -0.04),
        "Pinky": (0.85, 0.42, -0.05),
    }
    two_hands = [_make_full_hand(left_fingers), _make_full_hand(right_fingers)]

    fake = _FakeLandmarker(
        landmarks_seq=[two_hands, two_hands, two_hands, two_hands],
        handedness_seq=[
            [[SimpleNamespace(category_name="Left")], [SimpleNamespace(category_name="Right")]],
            [[SimpleNamespace(category_name="Left")], [SimpleNamespace(category_name="Left")]],
            [],
            [[SimpleNamespace(category_name="Right")], [SimpleNamespace(category_name="Left")]],
        ],
    )
    tracker = ThumbTracker(landmarker=fake, image_factory=lambda rgb: rgb)
    assert tracker.num_hands == 2

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    # 1) Normal Left + Right with all 5 named fingertips.
    hands = tracker.detect_hands(frame, timestamp_ms=10)
    assert [h.hand_id for h in hands] == ["Left", "Right"]
    assert set(hands[0].fingers.keys()) == set(FINGER_TIP_INDICES.keys())
    assert set(hands[1].fingers.keys()) == set(FINGER_TIP_INDICES.keys())
    for name, coords in left_fingers.items():
        assert hands[0].fingers[name] == pytest.approx(coords)
    for name, coords in right_fingers.items():
        assert hands[1].fingers[name] == pytest.approx(coords)
    assert hands[0].landmarks is not None and len(hands[0].landmarks) == 21

    # 2) Duplicate handedness labels are disambiguated.
    dup = tracker.detect_hands(frame, timestamp_ms=20)
    assert [h.hand_id for h in dup] == ["Left", "Left #2"]

    # 3) Missing handedness falls back cleanly to Hand 1 / Hand 2.
    fallback = tracker.detect_hands(frame, timestamp_ms=30)
    assert [h.hand_id for h in fallback] == ["Hand 1", "Hand 2"]
    assert fallback[0].handedness is None

    # 4) Backward-compatible detect() returns first hand's Thumb (x, y, z).
    assert tracker.detect(frame, timestamp_ms=40) == pytest.approx(left_fingers["Thumb"])


def test_multi_hand_finger_overlays_preserve_ink_and_render_both_panes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """22. Multi-hand all-finger overlays render on both panes without mutating ink/frame."""
    monkeypatch.chdir(tmp_path)

    hand1 = {
        "Thumb": (0.20, 0.70, -0.02),
        "Index": (0.25, 0.40, -0.01),
        "Middle": (0.30, 0.35, -0.01),
        "Ring": (0.35, 0.40, -0.01),
        "Pinky": (0.40, 0.48, -0.01),
    }
    hand2 = {
        "Thumb": (0.60, 0.70, -0.03),
        "Index": (0.65, 0.40, -0.01),
        "Middle": (0.70, 0.35, -0.01),
        "Ring": (0.75, 0.40, -0.01),
        "Pinky": (0.80, 0.48, -0.01),
    }
    fake = _FakeLandmarker(
        landmarks_seq=[[_make_full_hand(hand1), _make_full_hand(hand2)]],
        handedness_seq=[
            [[SimpleNamespace(category_name="Left")], [SimpleNamespace(category_name="Right")]]
        ],
    )
    tracker = ThumbTracker(landmarker=fake, image_factory=lambda rgb: rgb)
    motion = MotionTracker()
    canvas = AirCanvas(width=480, height=320)

    # Direct draw_finger_overlays check with empty hands leaves frame untouched.
    blank = np.zeros((320, 480, 3), dtype=np.uint8)
    assert np.all(draw_finger_overlays(blank, []) == 0)

    frame = np.full((320, 480, 3), 25, dtype=np.uint8)
    frame_before = frame.copy()
    display, snapshot = process_frame_with_camera(
        frame,
        tracker,
        motion,
        canvas,
        timestamp_ns=2_000_000_000,
        mirror=True,
        show_camera=True,
    )

    assert display.shape == (320, 960, 3)
    assert np.array_equal(frame, frame_before)
    assert canvas.ink_layer is not None and np.all(canvas.ink_layer == 0)
    # Primary motion/cursor stays anchored to first hand's Thumb.
    assert snapshot.raw_norm == pytest.approx((0.20, 0.70))

    # Colored fingertip dots appear on BOTH left camera panel and right canvas panel.
    for finger_name, color_bgr in FINGER_COLORS_BGR.items():
        fx, fy, _fz = hand2[finger_name]
        px = int(round(fx * (480 - 1)))
        py = int(round(fy * (320 - 1)))
        assert tuple(display[py, px]) == color_bgr
        assert tuple(display[py, 480 + px]) == color_bgr

    # Top-right summary area is populated on both panes ("Hands: 2 | Fingers: 10").
    assert np.any(display[8:36, 260:478] != 25)
    assert np.any(display[8:36, 740:958] > 0)

    # Ensure no files written to disk.
    assert list(tmp_path.rglob("*")) == []


def test_clipboard_memory_only_wayland_x11_and_error_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Memory-only PNG clipboard prefers wl-copy on Wayland, xclip on X11, handles failures."""
    monkeypatch.chdir(tmp_path)
    img = np.zeros((12, 16, 3), dtype=np.uint8)
    img[:, :, 1] = 180

    png_bytes = encode_image_png(img)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    calls: list[tuple[list[str], bytes]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        calls.append((cmd, kwargs["input"]))  # type: ignore[arg-type]
        return SimpleNamespace(returncode=0)

    # Wayland prefers wl-copy.
    ok_wl, msg_wl = copy_image_to_clipboard(
        img,
        which_fn=lambda name: f"/usr/bin/{name}",
        run_fn=fake_run,
        env={"WAYLAND_DISPLAY": "wayland-0"},
    )
    assert ok_wl is True
    assert msg_wl == "Copied via wl-copy"
    assert calls[-1][0] == ["/usr/bin/wl-copy", "--type", "image/png"]
    assert calls[-1][1] == png_bytes

    # Non-Wayland prefers xclip.
    ok_x11, msg_x11 = copy_image_to_clipboard(
        img,
        which_fn=lambda name: f"/usr/bin/{name}",
        run_fn=fake_run,
        env={},
    )
    assert ok_x11 is True
    assert msg_x11 == "Copied via xclip"
    assert calls[-1][0] == ["/usr/bin/xclip", "-selection", "clipboard", "-t", "image/png", "-i"]

    # Missing tools return clean failure without raising.
    ok_missing, msg_missing = copy_image_to_clipboard(
        img,
        which_fn=lambda _name: None,
        run_fn=fake_run,
        env={"WAYLAND_DISPLAY": "wayland-0"},
    )
    assert ok_missing is False
    assert "wl-clipboard" in msg_missing

    # First tool error falls back to second tool cleanly.
    def flaky_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        if "wl-copy" in cmd[0]:
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)

    ok_fb, msg_fb = copy_image_to_clipboard(
        img,
        which_fn=lambda name: f"/usr/bin/{name}",
        run_fn=flaky_run,
        env={"WAYLAND_DISPLAY": "wayland-0"},
    )
    assert ok_fb is True
    assert msg_fb == "Copied via xclip"

    # Zero files created on disk.
    assert list(tmp_path.rglob("*")) == []


def test_pinch_triggers_clean_photo_copy_flash_and_toast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pinch triggers single clean mirrored photo copy with flash/toast and zero disk I/O."""
    monkeypatch.chdir(tmp_path)

    pinched_hand = _make_full_hand(
        {
            "Thumb": (0.40, 0.50, -0.02),
            "Index": (0.42, 0.50, -0.02),  # ~6.4 px apart on 320px width
            "Middle": (0.50, 0.35, -0.01),
            "Ring": (0.55, 0.40, -0.01),
            "Pinky": (0.60, 0.48, -0.01),
        }
    )
    fake = _FakeLandmarker(
        landmarks_seq=[[pinched_hand], [pinched_hand], [pinched_hand]],
        handedness_seq=[
            [[SimpleNamespace(category_name="Left")]],
            [[SimpleNamespace(category_name="Left")]],
            [[SimpleNamespace(category_name="Left")]],
        ],
    )
    tracker = ThumbTracker(landmarker=fake, image_factory=lambda rgb: rgb)
    motion = MotionTracker()
    canvas = AirCanvas(width=320, height=240)
    pinch_detector = PinchDetector()
    capture_state = CaptureState()

    copied_photos: list[np.ndarray] = []

    def copy_ok(photo: np.ndarray) -> tuple[bool, str]:
        copied_photos.append(photo.copy())
        return (True, "Copied via mock")

    # Distinct left-edge stripe to verify mirrored orientation of captured photo.
    frame = np.full((240, 320, 3), 20, dtype=np.uint8)
    frame[:, :10, 2] = 255
    frame_before = frame.copy()

    # Frame 1: pinch in photo mode triggers capture, copies clean mirrored frame, shows shutter flash.
    photo_view = ViewState(view_mode="side-by-side", app_mode="photo")
    display1, _snap1 = process_frame_with_camera(
        frame,
        tracker,
        motion,
        canvas,
        timestamp_ns=1_000_000_000,
        mirror=True,
        view_state=photo_view,
        pinch_detector=pinch_detector,
        capture_state=capture_state,
        copy_photo_fn=copy_ok,
    )
    assert len(copied_photos) == 1
    assert np.array_equal(copied_photos[0], np.ascontiguousarray(frame[:, ::-1, :]))
    assert np.array_equal(frame, frame_before)
    assert canvas.ink_layer is not None and np.all(canvas.ink_layer == 0)
    assert capture_state.capture_count == 1
    assert capture_state.status_ok is True
    assert capture_state.status_text == "Photo copied! (Left)"
    # Flash overlay brightens preview frame compared to un-flashed background value 20.
    assert display1.mean() > 40.0

    # Frame 2 (held pinch): must NOT trigger a duplicate copy.
    _display2, _snap2 = process_frame_with_camera(
        frame,
        tracker,
        motion,
        canvas,
        timestamp_ns=1_050_000_000,
        mirror=True,
        view_state=photo_view,
        pinch_detector=pinch_detector,
        capture_state=capture_state,
        copy_photo_fn=copy_ok,
    )
    assert len(copied_photos) == 1

    # Failure path sets status_ok=False toast without raising.
    pinch_detector.reset()
    _display3, _snap3 = process_frame_with_camera(
        frame,
        tracker,
        motion,
        canvas,
        timestamp_ns=3_000_000_000,
        mirror=True,
        view_state=photo_view,
        pinch_detector=pinch_detector,
        capture_state=capture_state,
        copy_photo_fn=lambda _p: (False, "no tool"),
    )
    assert capture_state.capture_count == 1
    assert capture_state.status_ok is False
    assert "no tool" in (capture_state.status_text or "")

    assert list(tmp_path.rglob("*")) == []


def test_is_window_closed_and_cleanup_handle_cv2_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: QT5 NULL guiReceiver cv2.error returns True and run_app orders calls safely."""
    def raise_qt_null(_name: str, _prop: int) -> float:
        raise cv2.error("NULL guiReceiver (please create a window)")

    monkeypatch.setattr("app.cv2.getWindowProperty", raise_qt_null)
    assert is_window_closed("Air Drawing") is True
    assert demo_is_window_closed("Air Drawing - Cursor Demo") is True

    monkeypatch.setattr("app.cv2.getWindowProperty", lambda _name, _prop: 0.0)
    assert is_window_closed("Air Drawing") is True
    monkeypatch.setattr("app.cv2.getWindowProperty", lambda _name, _prop: 1.0)
    assert is_window_closed("Air Drawing") is False

    # cleanup_resources must tolerate cv2.error from destroyAllWindows().
    def raise_destroy() -> None:
        raise cv2.error("no window")

    monkeypatch.setattr("app.cv2.destroyAllWindows", raise_destroy)
    fake_cap = _FakeCapture()
    fake_tracker = _FakeLandmarker([])
    canvas = AirCanvas(width=64, height=48)
    cleanup_resources(fake_cap, fake_tracker, canvas, MotionTracker())
    assert fake_cap.released is True
    assert fake_tracker.closed is True
    assert canvas.ink_layer is None

    # run_app must only call getWindowProperty AFTER imshow and waitKey.
    events: list[str] = []
    frame = np.zeros((48, 64, 3), dtype=np.uint8)

    class _OneFrameCap:
        def __init__(self, frames: list[tuple[bool, np.ndarray | None]]) -> None:
            self._frames = list(frames)

        def isOpened(self) -> bool:
            return True

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            return self._frames.pop(0) if self._frames else (False, None)

        def release(self) -> None:
            events.append("release")

    real_tracker_cls = ThumbTracker
    monkeypatch.setattr(
        "app.ThumbTracker",
        lambda **_kw: real_tracker_cls(
            landmarker=_FakeLandmarker([]), image_factory=lambda rgb: rgb
        ),
    )
    monkeypatch.setattr("app.cv2.namedWindow", lambda *_a, **_kw: events.append("namedWindow"))
    monkeypatch.setattr("app.cv2.imshow", lambda *_a, **_kw: events.append("imshow"))
    monkeypatch.setattr("app.cv2.waitKey", lambda *_a, **_kw: (events.append("waitKey"), -1)[1])
    monkeypatch.setattr(
        "app.cv2.getWindowProperty",
        lambda *_a, **_kw: (events.append("getWindowProperty"), 1.0)[1],
    )
    monkeypatch.setattr("app.cv2.destroyAllWindows", lambda: events.append("destroyAllWindows"))

    # Case 1: no frames read -> getWindowProperty never called.
    monkeypatch.setattr("app.cv2.VideoCapture", lambda _idx: _OneFrameCap([]))
    run_app(camera_index=0, width=64, height=48)
    assert "getWindowProperty" not in events
    assert "imshow" not in events
    assert events[-1] == "destroyAllWindows"

    # Case 2: one frame read -> strict order namedWindow -> imshow -> waitKey -> getWindowProperty.
    events.clear()
    monkeypatch.setattr("app.cv2.VideoCapture", lambda _idx: _OneFrameCap([(True, frame)]))
    run_app(camera_index=0, width=64, height=48)
    assert events[:4] == ["namedWindow", "imshow", "waitKey", "getWindowProperty"]
    assert events[-1] == "destroyAllWindows"


def test_save_image_creates_dir_unique_names_and_handles_errors(tmp_path: Path) -> None:
    """save_image creates dir on valid encode, sanitizes hand_id, avoids collisions, handles errors."""
    assert DEFAULT_CAPTURE_DIR.name == "captured_images"

    img = np.zeros((16, 24, 3), dtype=np.uint8)
    img[4:12, 6:18] = (90, 200, 150)
    fixed_ts = datetime(2026, 12, 20, 1, 2, 3, 456789)

    out_dir = tmp_path / "captured_images"
    ok1, path1 = save_image(img, out_dir, timestamp=fixed_ts, hand_id="Left #2")
    assert ok1 is True and isinstance(path1, Path)
    assert path1.parent == out_dir
    assert path1.name == "photo_20261220_010203_456789_left_2.png"
    assert path1.read_bytes() == encode_image_png(img)
    decoded = cv2.imdecode(np.frombuffer(path1.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(decoded, img)

    # Identical timestamp & hand_id gets a collision suffix instead of overwriting.
    ok2, path2 = save_image(img, out_dir, timestamp=fixed_ts, hand_id="Left #2")
    assert ok2 is True and isinstance(path2, Path)
    assert path2 != path1
    assert path2.name == "photo_20261220_010203_456789_left_2_2.png"

    # Empty image fails gracefully without creating a new directory.
    empty_dir = tmp_path / "should_not_exist"
    ok_empty, err_empty = save_image(np.array([], dtype=np.uint8), empty_dir)
    assert ok_empty is False and isinstance(err_empty, str)
    assert not empty_dir.exists()


def test_pinch_save_and_copy_all_toast_branches(tmp_path: Path) -> None:
    """process_frame_with_camera handles all 4 save/copy outcome toast branches cleanly."""
    pinched_hand = _make_full_hand(
        {
            "Thumb": (0.40, 0.50, -0.02),
            "Index": (0.42, 0.50, -0.02),
            "Middle": (0.50, 0.35, -0.01),
            "Ring": (0.55, 0.40, -0.01),
            "Pinky": (0.60, 0.48, -0.01),
        }
    )
    frame = np.full((240, 320, 3), 30, dtype=np.uint8)
    frame[:, :8, 0] = 255  # left stripe to verify mirrored clean photo saved
    expected_photo = np.ascontiguousarray(frame[:, ::-1, :])

    def _run_case(
        save_fn,
        copy_fn,
    ) -> CaptureState:
        fake = _FakeLandmarker(
            landmarks_seq=[[pinched_hand]],
            handedness_seq=[[[SimpleNamespace(category_name="Right")]]],
        )
        tracker = ThumbTracker(landmarker=fake, image_factory=lambda rgb: rgb)
        motion = MotionTracker()
        canvas = AirCanvas(width=320, height=240)
        pinch_detector = PinchDetector()
        state = CaptureState()
        process_frame_with_camera(
            frame,
            tracker,
            motion,
            canvas,
            timestamp_ns=1_000_000_000,
            mirror=True,
            view_state=ViewState(view_mode="side-by-side", app_mode="photo"),
            pinch_detector=pinch_detector,
            capture_state=state,
            copy_photo_fn=copy_fn,
            save_photo_fn=save_fn,
        )
        return state

    # 1) Saved + copied
    s1 = _run_case(
        lambda img, hand_id: save_image(img, tmp_path, hand_id=hand_id),
        lambda _img: (True, "Copied via mock"),
    )
    assert s1.status_ok is True
    assert s1.capture_count == 1
    assert s1.last_saved_path is not None
    saved_path = Path(s1.last_saved_path)
    assert saved_path.is_file()
    assert s1.status_text == f"Saved {saved_path.name} & copied!"
    decoded = cv2.imdecode(np.frombuffer(saved_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(decoded, expected_photo)

    # 2) Saved + copy failed -> still status_ok=True
    s2 = _run_case(
        lambda img, hand_id: save_image(img, tmp_path, hand_id=hand_id),
        lambda _img: (False, "no tool"),
    )
    assert s2.status_ok is True
    assert s2.capture_count == 1
    assert s2.last_saved_path is not None
    assert s2.status_text == f"Saved {Path(s2.last_saved_path).name} (copy failed)"

    # 3) Save failed + copied -> status_ok=False, capture_count incremented
    s3 = _run_case(
        lambda _img, _hand_id: (False, "disk full"),
        lambda _img: (True, "Copied via mock"),
    )
    assert s3.status_ok is False
    assert s3.capture_count == 1
    assert s3.last_saved_path is None
    assert s3.status_text == "Copied! (save failed: disk full)"

    # 4) Save failed + copy failed -> status_ok=False, capture_count unchanged (0)
    s4 = _run_case(
        lambda _img, _hand_id: (False, "disk full"),
        lambda _img: (False, "no tool"),
    )
    assert s4.status_ok is False
    assert s4.capture_count == 0
    assert s4.last_saved_path is None
    assert s4.status_text == "Photo failed: disk full; no tool"


def test_settings_load_save_and_safe_launch_app(tmp_path: Path) -> None:
    """Settings handle defaults/corrupt JSON/roundtrip and launch_app enforces shell=False."""
    # Default repo settings.json loads cleanly with disabled Thumb+Pinky open_app entry.
    repo_settings = load_settings(DEFAULT_SETTINGS_PATH)
    assert repo_settings.mode == "draw"
    assert any(
        sc.fingers == ("Thumb", "Pinky") and sc.action == "open_app" and sc.enabled is False
        for sc in repo_settings.shortcuts
    )

    # Missing and malformed files fall back cleanly to defaults.
    assert load_settings(tmp_path / "missing.json").mode == "draw"
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert load_settings(bad_json).mode == "draw"

    # Roundtrip save -> load.
    custom = AppSettings(
        mode="record",
        shortcuts=[
            ShortcutConfig(
                id="tp_calc",
                name="Open Calc",
                fingers=("Thumb", "Pinky"),
                action="open_app",
                command=("gnome-calculator", "--mode", "basic"),
                enabled=True,
            )
        ],
    )
    cfg_path = tmp_path / "settings.json"
    save_settings(custom, cfg_path)
    loaded = load_settings(cfg_path)
    assert loaded.mode == "record"
    assert loaded.shortcuts[0].command == ("gnome-calculator", "--mode", "basic")
    assert loaded.shortcuts[0].enabled is True

    # launch_app refuses empty command, uses shell=False, and handles missing binaries.
    assert launch_app(())[0] is False
    assert launch_app("   ")[0] is False

    popen_calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_popen(args: list[str], **kwargs: object) -> SimpleNamespace:
        popen_calls.append((args, kwargs))
        return SimpleNamespace(pid=1234)

    ok, msg = launch_app(
        'my-app --flag "hello world"',
        which_fn=lambda name: f"/usr/bin/{name}",
        popen_fn=fake_popen,
    )
    assert ok is True and "my-app" in msg
    assert popen_calls[0][0] == ["/usr/bin/my-app", "--flag", "hello world"]
    assert popen_calls[0][1]["shell"] is False

    ok_missing, msg_missing = launch_app(
        ("no-such-binary",),
        which_fn=lambda _name: None,
        popen_fn=fake_popen,
    )
    assert ok_missing is False and "not found" in msg_missing.lower()


def test_modes_clean_recording_and_custom_shortcut_flow(tmp_path: Path) -> None:
    """Modes (1/2/3/M/R/S), clean VideoRecorder with XVID fallback, and Thumb+Pinky shortcut."""
    canvas = AirCanvas(width=320, height=240)
    view_state = ViewState()
    capture_state = CaptureState()

    # Key handling works with no hand visible.
    assert view_state.app_mode == "draw"
    assert handle_key(ord("2"), canvas, view_state=view_state) is True
    assert view_state.app_mode == "photo"
    assert handle_key(ord("3"), canvas, view_state=view_state) is True
    assert view_state.app_mode == "record"
    assert handle_key(ord("m"), canvas, view_state=view_state) is True
    assert view_state.app_mode == "draw"
    assert handle_key(ord("r"), canvas, view_state=view_state) is True
    assert view_state.toggle_record_requested is True
    assert handle_key(ord("s"), canvas, view_state=view_state, capture_state=capture_state, now_s=1.0) is True
    assert capture_state.status_text is not None and "settings" in capture_state.status_text.lower()

    # VideoRecorder tries mp4v first, falls back to XVID, writes clean frames, stops idempotently.
    written_frames: list[np.ndarray] = []
    writer_paths: list[str] = []

    class _FakeWriter:
        def __init__(self, opened: bool) -> None:
            self._opened = opened
            self.released = False

        def isOpened(self) -> bool:
            return self._opened

        def write(self, img: np.ndarray) -> None:
            written_frames.append(img.copy())

        def release(self) -> None:
            self.released = True

    def fallback_factory(path_str: str, _fourcc: int, _fps: float, _size: tuple[int, int]) -> _FakeWriter:
        writer_paths.append(path_str)
        # Fail mp4v (.mp4), succeed on XVID (.avi).
        return _FakeWriter(opened=path_str.endswith(".avi"))

    recorder = VideoRecorder()
    pinched_thumb_index = _make_full_hand(
        {
            "Thumb": (0.40, 0.50, -0.02),
            "Index": (0.42, 0.50, -0.02),  # triggers pinch in record mode
            "Middle": (0.60, 0.25, -0.01),
            "Ring": (0.70, 0.30, -0.01),
            "Pinky": (0.85, 0.45, -0.01),
        }
    )
    thumb_pinky_touch = _make_full_hand(
        {
            "Thumb": (0.30, 0.50, -0.02),
            "Index": (0.70, 0.20, -0.01),
            "Middle": (0.75, 0.25, -0.01),
            "Ring": (0.80, 0.30, -0.01),
            "Pinky": (0.31, 0.50, -0.02),  # triggers Thumb+Pinky shortcut (~3.2 px)
        }
    )
    fake = _FakeLandmarker(
        landmarks_seq=[[pinched_thumb_index], [thumb_pinky_touch]],
        handedness_seq=[
            [[SimpleNamespace(category_name="Left")]],
            [[SimpleNamespace(category_name="Left")]],
        ],
    )
    tracker = ThumbTracker(landmarker=fake, image_factory=lambda rgb: rgb)
    motion = MotionTracker()
    pinch_detector = PinchDetector()
    view_state = ViewState(view_mode="overlay", app_mode="record")
    capture_state = CaptureState()

    settings = AppSettings(
        shortcuts=[
            ShortcutConfig(
                id="tp_open",
                name="Open Editor",
                fingers=("Thumb", "Pinky"),
                action="open_app",
                command=("fake-editor",),
                enabled=True,
            )
        ]
    )
    shortcut_detectors = build_shortcut_detectors(settings)
    launched: list[tuple[str, ...]] = []

    frame = np.full((240, 320, 3), 25, dtype=np.uint8)
    frame[:, :8, 1] = 220
    expected_clean = np.ascontiguousarray(frame[:, ::-1, :])

    # Frame 1 (record mode): Thumb+Index pinch starts recording; overlay returns single 320x240 screen.
    canvas.toggle_drawing()
    canvas.update_point((50, 50), timestamp_s=1.00)
    canvas.update_point((250, 180), timestamp_s=1.02)
    display1, _ = process_frame_with_camera(
        frame,
        tracker,
        motion,
        canvas,
        timestamp_ns=1_040_000_000,
        mirror=True,
        view_state=view_state,
        pinch_detector=pinch_detector,
        capture_state=capture_state,
        recorder=recorder,
        recordings_dir=tmp_path,
        recording_writer_factory=fallback_factory,
        shortcut_detectors=shortcut_detectors,
        launch_app_fn=lambda cmd: (launched.append(tuple(cmd)), (True, "Opened fake-editor"))[1],
    )
    assert display1.shape == (240, 320, 3)  # single unified screen!
    assert recorder.is_recording is True
    assert writer_paths[0].endswith(".mp4") and writer_paths[1].endswith(".avi")
    assert len(written_frames) == 1
    # Recorded frame MUST be strictly the clean mirrored camera frame (no ink/cursor/HUD/labels).
    assert np.array_equal(written_frames[0], expected_clean)

    # Frame 2: Thumb+Pinky shortcut launches configured app and records another clean frame.
    process_frame_with_camera(
        frame,
        tracker,
        motion,
        canvas,
        timestamp_ns=1_080_000_000,
        mirror=True,
        view_state=view_state,
        pinch_detector=pinch_detector,
        capture_state=capture_state,
        recorder=recorder,
        recordings_dir=tmp_path,
        recording_writer_factory=fallback_factory,
        shortcut_detectors=shortcut_detectors,
        launch_app_fn=lambda cmd: (launched.append(tuple(cmd)), (True, "Opened fake-editor"))[1],
    )
    assert launched == [("fake-editor",)]
    assert recorder.frame_count == 2

    ok_stop, _saved = recorder.stop()
    assert ok_stop is True and recorder.is_recording is False
    assert recorder.stop()[0] is False  # idempotent


def test_settings_panel_click_edit_save_and_key_swallowing(tmp_path: Path) -> None:
    """In-window SettingsPanel supports exact hit-testing, inline command edit, and hot-reload."""
    settings_path = tmp_path / "settings.json"
    settings = AppSettings()
    view_state = ViewState(view_mode="overlay", app_mode="draw")
    panel = SettingsPanel(is_open=False)

    base = np.full((480, 640, 3), 30, dtype=np.uint8)
    base_before = base.copy()

    def _center(btn_id: str) -> tuple[int, int]:
        for btn in panel.last_buttons:
            if btn.id == btn_id:
                return ((btn.x1 + btn.x2) // 2, (btn.y1 + btn.y2) // 2)
        raise AssertionError(f"Button {btn_id!r} not found in {[b.id for b in panel.last_buttons]}")

    # Closed render shows toolbar without mutating source frame.
    closed_img = panel.render(base, settings, view_state)
    assert np.array_equal(base, base_before)
    assert closed_img.shape == base.shape

    # Clicking [S Settings] opens panel.
    sx, sy = _center("settings_toggle")
    consumed, _msg, _reload = panel.handle_click(sx, sy, settings, view_state, settings_path)
    assert consumed is True and panel.is_open is True

    # Open render records all interactive buttons without mutating source frame.
    panel.render(base, settings, view_state)
    assert np.array_equal(base, base_before)

    # Cycling Finger A/B never creates duplicate pair; Action cycles cleanly.
    orig_pair = settings.shortcuts[0].fingers
    fx, fy = _center("finger_a")
    panel.handle_click(fx, fy, settings, view_state, settings_path)
    assert settings.shortcuts[0].fingers[0] != settings.shortcuts[0].fingers[1]
    assert settings.shortcuts[0].fingers[0] != orig_pair[0]

    bx, by = _center("finger_b")
    panel.handle_click(bx, by, settings, view_state, settings_path)
    assert settings.shortcuts[0].fingers[0] != settings.shortcuts[0].fingers[1]

    orig_action = settings.shortcuts[0].action
    ax, ay = _center("shortcut_action")
    panel.handle_click(ax, ay, settings, view_state, settings_path)
    assert settings.shortcuts[0].action != orig_action
    # Restore open_app so we test auto-enable on command commit.
    settings.shortcuts[0].action = "open_app"
    settings.shortcuts[0].enabled = False

    # Click command box -> type 'q' & 'c' (consumed), Backspace, unclosed quote error, Esc cancel.
    cx, cy = _center("command_input")
    panel.handle_click(cx, cy, settings, view_state, settings_path)
    assert panel.editing_command is True
    for ch in 'q"':
        c, _m, _r = panel.handle_key(ord(ch), settings, settings_path)
        assert c is True
    assert panel.command_buffer == 'q"'
    consumed_err, err_msg, reload_err = panel.handle_key(13, settings, settings_path)
    assert consumed_err is True and reload_err is False and panel.editing_command is True
    assert err_msg is not None and "quote" in err_msg.lower()

    # Esc cancels editing cleanly without closing the panel.
    c_esc, _m_esc, _r_esc = panel.handle_key(27, settings, settings_path)
    assert c_esc is True and panel.editing_command is False and panel.is_open is True

    # Enter after typing valid command saves settings.json, auto-enables open_app, signals reload.
    panel.handle_click(cx, cy, settings, view_state, settings_path)
    for ch in "echo hi!":
        assert panel.handle_key(ord(ch), settings, settings_path)[0] is True
    assert panel.handle_key(8, settings, settings_path)[0] is True  # Backspace drops '!'
    c_ok, _m_ok, reload_ok = panel.handle_key(13, settings, settings_path)
    assert c_ok is True and reload_ok is True and panel.editing_command is False
    assert settings.shortcuts[0].command == ("echo", "hi")
    assert settings.shortcuts[0].enabled is True
    assert settings_path.is_file()
    assert load_settings(settings_path).shortcuts[0].command == ("echo", "hi")

    # Save & Apply triggers reload, Close [S] closes panel.
    svx, svy = _center("save_apply")
    assert panel.handle_click(svx, svy, settings, view_state, settings_path)[2] is True
    clx, cly = _center("close_panel")
    panel.handle_click(clx, cly, settings, view_state, settings_path)
    assert panel.is_open is False


def test_run_app_wires_settings_panel_and_hot_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_app registers mouse callback, toggles panel on 'S', and swallows 'q' while typing."""
    events: list[str] = []
    shown_frames: list[np.ndarray] = []
    callbacks: list[object] = []
    frame = np.full((240, 320, 3), 20, dtype=np.uint8)
    settings_path = tmp_path / "settings.json"

    # Keys: 's' opens panel, 'q' quits (when NOT editing).
    keys = [ord("s"), ord("q")]

    class _LoopCap:
        def __init__(self) -> None:
            self.n = 0

        def isOpened(self) -> bool:
            return True

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            self.n += 1
            return (True, frame.copy()) if self.n <= 4 else (False, None)

        def release(self) -> None:
            events.append("release")

    real_tracker_cls = ThumbTracker
    monkeypatch.setattr(
        "app.ThumbTracker",
        lambda **_kw: real_tracker_cls(
            landmarker=_FakeLandmarker([]), image_factory=lambda rgb: rgb
        ),
    )
    monkeypatch.setattr("app.cv2.VideoCapture", lambda _idx: _LoopCap())
    monkeypatch.setattr("app.cv2.namedWindow", lambda *_a, **_kw: events.append("namedWindow"))
    monkeypatch.setattr(
        "app.cv2.setMouseCallback",
        lambda _name, cb: (events.append("setMouseCallback"), callbacks.append(cb))[0],
    )
    monkeypatch.setattr(
        "app.cv2.imshow",
        lambda _name, img: (events.append("imshow"), shown_frames.append(img.copy()))[0],
    )
    monkeypatch.setattr(
        "app.cv2.waitKey",
        lambda *_a, **_kw: (events.append("waitKey"), keys.pop(0) if keys else -1)[1],
    )
    monkeypatch.setattr("app.cv2.getWindowProperty", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr("app.cv2.destroyAllWindows", lambda: events.append("destroyAllWindows"))

    run_app(
        camera_index=0,
        width=320,
        height=240,
        settings_path=settings_path,
        capture_dir=tmp_path / "captured",
        recordings_dir=tmp_path / "recordings",
    )

    assert events[:4] == ["namedWindow", "setMouseCallback", "imshow", "waitKey"]
    assert len(callbacks) == 1
    assert len(shown_frames) == 2
    # Frame 2 (after pressing 's') has the semi-transparent Settings panel drawn on top.
    assert shown_frames[1].mean() != shown_frames[0].mean()
    # Clean exit without creating stray media files.
    assert not (tmp_path / "captured").exists()
    assert not (tmp_path / "recordings").exists()


def test_draw_mode_ignores_pinch_and_mode_switch_awaits_release(tmp_path: Path) -> None:
    """Regression: draw mode ignores Thumb+Index pinch; mode switch suppresses held pinch."""
    pinched = _make_full_hand(
        {
            "Thumb": (0.40, 0.50, -0.02),
            "Index": (0.42, 0.50, -0.02),
            "Middle": (0.60, 0.25, -0.01),
            "Ring": (0.70, 0.30, -0.01),
            "Pinky": (0.85, 0.45, -0.01),
        }
    )
    released = _make_full_hand(
        {
            "Thumb": (0.20, 0.60, -0.02),
            "Index": (0.60, 0.20, -0.01),
            "Middle": (0.65, 0.25, -0.01),
            "Ring": (0.70, 0.30, -0.01),
            "Pinky": (0.80, 0.45, -0.01),
        }
    )
    fake = _FakeLandmarker(
        landmarks_seq=[[pinched], [pinched], [released], [pinched], [pinched], [released], [pinched]],
        handedness_seq=[[[SimpleNamespace(category_name="Left")]] for _ in range(7)],
    )
    tracker = ThumbTracker(landmarker=fake, image_factory=lambda rgb: rgb)
    motion = MotionTracker()
    canvas = AirCanvas(width=320, height=240)
    pinch_detector = PinchDetector()
    capture_state = CaptureState()
    view_state = ViewState(view_mode="overlay", app_mode="draw")
    recorder = VideoRecorder()

    copies: list[int] = []
    saves: list[int] = []

    def _copy(_img: np.ndarray) -> tuple[bool, str]:
        copies.append(1)
        return (True, "ok")

    def _save(_img: np.ndarray, _hand_id: str | None) -> tuple[bool, Path]:
        saves.append(1)
        return (True, tmp_path / "photo.png")

    class _NoopWriter:
        def isOpened(self) -> bool:
            return True

        def write(self, _img: np.ndarray) -> None:
            pass

        def release(self) -> None:
            pass

    frame = np.full((240, 320, 3), 25, dtype=np.uint8)

    def _step(ts_ns: int) -> np.ndarray:
        disp, _ = process_frame_with_camera(
            frame,
            tracker,
            motion,
            canvas,
            timestamp_ns=ts_ns,
            mirror=True,
            view_state=view_state,
            pinch_detector=pinch_detector,
            capture_state=capture_state,
            copy_photo_fn=_copy,
            save_photo_fn=_save,
            recorder=recorder,
            recordings_dir=tmp_path,
            recording_writer_factory=lambda *_a: _NoopWriter(),
        )
        return disp

    # 1) Pinched in draw mode -> NO copy, NO save, NO record, NO flash, NO toast.
    _step(1_000_000_000)
    assert copies == [] and saves == []
    assert capture_state.capture_count == 0
    assert capture_state.status_text is None
    assert capture_state.flash_until_s == 0.0
    assert recorder.is_recording is False

    # 2) Switch draw -> photo while STILL pinched -> must NOT misfire.
    view_state.set_mode("photo")
    _step(1_100_000_000)
    assert copies == [] and saves == []

    # 3) Release then pinch again in photo mode -> captures photo cleanly.
    _step(1_200_000_000)
    _step(1_300_000_000)
    assert len(copies) == 1 and len(saves) == 1
    assert capture_state.capture_count == 1

    # 4) Switch photo -> record while STILL pinched -> must NOT start recording yet.
    view_state.set_mode("record")
    _step(1_400_000_000)
    assert recorder.is_recording is False

    # 5) Release then pinch again in record mode -> starts recording cleanly.
    _step(1_500_000_000)
    _step(1_600_000_000)
    assert recorder.is_recording is True
    recorder.stop()


def test_thumb_tracker_inference_width_downscales_without_mutation() -> None:
    """ThumbTracker(inference_width=320) resizes only the inference copy and keeps input untouched."""
    seen_shapes: list[tuple[int, int, int]] = []

    def record_image(rgb: np.ndarray) -> np.ndarray:
        seen_shapes.append(rgb.shape)
        return rgb

    frame = np.full((480, 640, 3), 42, dtype=np.uint8)
    frame_before = frame.copy()

    t_scaled = ThumbTracker(
        landmarker=_FakeLandmarker([]),
        image_factory=record_image,
        inference_width=320,
    )
    assert t_scaled.inference_width == 320
    t_scaled.detect_hands(frame, timestamp_ms=10)
    assert seen_shapes[-1] == (240, 320, 3)
    assert frame.shape == (480, 640, 3)
    assert np.array_equal(frame, frame_before)

    t_full = ThumbTracker(
        landmarker=_FakeLandmarker([]),
        image_factory=record_image,
        inference_width=None,
    )
    assert t_full.inference_width is None
    t_full.detect_hands(frame, timestamp_ms=20)
    assert seen_shapes[-1] == (480, 640, 3)


def test_threaded_camera_newest_frame_and_settings_in_place() -> None:
    """ThreadedCamera returns newest frame & stops cleanly on EOF; SettingsPanel supports in_place."""
    import threading

    gate = threading.Event()
    frames = [
        np.full((8, 8, 3), 1, dtype=np.uint8),
        np.full((8, 8, 3), 2, dtype=np.uint8),
        np.full((8, 8, 3), 3, dtype=np.uint8),
    ]

    class _BurstCap:
        def __init__(self) -> None:
            self.idx = 0
            self.released = False

        def isOpened(self) -> bool:
            return True

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self.idx < len(frames):
                img = frames[self.idx]
                self.idx += 1
                if self.idx == len(frames):
                    gate.set()
                return (True, img)
            gate.wait(timeout=0.5)
            return (False, None)

        def release(self) -> None:
            self.released = True

    cap = _BurstCap()
    threaded = ThreadedCamera(cap).start()
    try:
        assert gate.wait(timeout=1.0)
        ok, latest = threaded.read(timeout_s=0.5)
        assert ok is True and latest is not None
        # Should deliver newest frame (value 3), not stale frame 1.
        assert int(latest[0, 0, 0]) == 3
    finally:
        threaded.release()
    assert cap.released is True

    # SettingsPanel.render in_place=True mutates passed copy directly; False keeps source intact.
    panel = SettingsPanel(is_open=False)
    settings = AppSettings()
    view_state = ViewState()
    buf = np.zeros((240, 320, 3), dtype=np.uint8)
    copied = panel.render(buf, settings, view_state, in_place=False)
    assert copied is not buf
    assert np.all(buf == 0)
    in_place_out = panel.render(buf, settings, view_state, in_place=True)
    assert in_place_out is buf
    assert np.any(buf > 0)


def test_low_light_boost_and_tracker_defaults() -> None:
    """Low-light gamma LUT boosts dark inference copies only; DEFAULT_INFERENCE_WIDTH is 0."""
    assert DEFAULT_INFERENCE_WIDTH == 0

    dark = np.full((64, 64, 3), 20, dtype=np.uint8)
    dark_before = dark.copy()
    boosted, did_boost = maybe_boost_low_light(dark, threshold=75.0)
    assert did_boost is True
    assert boosted.mean() > 50.0
    assert np.array_equal(dark, dark_before)

    bright = np.full((64, 64, 3), 140, dtype=np.uint8)
    not_boosted, did_boost_bright = maybe_boost_low_light(bright, threshold=75.0)
    assert did_boost_bright is False
    assert np.array_equal(not_boosted, bright)

    seen_means: list[float] = []
    tracker = ThumbTracker(
        landmarker=_FakeLandmarker([]),
        image_factory=lambda rgb: (seen_means.append(float(rgb.mean())), rgb)[1],
        low_light_boost=True,
    )
    tracker.detect_hands(dark, timestamp_ms=10)
    assert seen_means[-1] > 50.0
    assert np.array_equal(dark, dark_before)
