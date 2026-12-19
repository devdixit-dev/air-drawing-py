"""Unit tests for helium/canvas.py covering stroke separation and preview safety."""

from __future__ import annotations

import math

import numpy as np

from canvas import AirCanvas, LOST_TRACKING_TEXT, composite_canvas_on_camera
from motion import MotionSnapshot


def _draw_circle(
    canvas: AirCanvas,
    cx: int,
    cy: int,
    radius: int,
    start_ts: float,
    steps: int = 16,
) -> float:
    ts = start_ts
    for i in range(steps + 1):
        angle = 2.0 * math.pi * (i / steps)
        px = int(round(cx + radius * math.cos(angle)))
        py = int(round(cy + radius * math.sin(angle)))
        canvas.update_point((px, py), timestamp_s=ts)
        ts += 0.02
    return ts


def test_two_circles_separated_by_move_mode_no_connecting_line() -> None:
    """11. Two circles separated by Space toggle have no connecting line between them."""
    canvas = AirCanvas(width=400, height=200)
    assert canvas.drawing is False

    # Enable draw mode and draw left circle around (80, 100).
    canvas.toggle_drawing()
    assert canvas.drawing is True
    ts = _draw_circle(canvas, cx=80, cy=100, radius=25, start_ts=1.0)

    # Toggle back to move mode (Space), move across canvas, then toggle draw again.
    canvas.toggle_drawing()
    assert canvas.drawing is False
    canvas.update_point((200, 100), timestamp_s=ts)
    ts += 0.02

    canvas.toggle_drawing()
    assert canvas.drawing is True
    _draw_circle(canvas, cx=320, cy=100, radius=25, start_ts=ts)

    assert canvas.ink_layer is not None
    # Both circles must contain ink.
    assert np.any(canvas.ink_layer[:, :130] > 0)
    assert np.any(canvas.ink_layer[:, 270:] > 0)
    # The gap corridor between the two circles must remain strictly black.
    assert np.all(canvas.ink_layer[:, 130:270] == 0)


def test_clear_erases_ink_without_cursor_mark() -> None:
    """12. Clear (C) zeros the persistent ink layer and breaks active stroke."""
    canvas = AirCanvas(width=320, height=240)
    canvas.toggle_drawing()
    canvas.update_point((40, 40), timestamp_s=1.00)
    canvas.update_point((200, 200), timestamp_s=1.04)
    assert canvas.ink_layer is not None
    assert np.any(canvas.ink_layer > 0)

    # Rendering preview before clear should not leave a cursor mark after clear.
    canvas.render_preview(cursor_px=(200, 200), lost_tracking=False)
    canvas.clear()
    assert np.all(canvas.ink_layer == 0)

    # Single point after clear must not connect back to (200, 200).
    canvas.update_point((50, 180), timestamp_s=1.08)
    assert np.all(canvas.ink_layer == 0)


def test_render_preview_copies_ink_hides_none_and_prompts_on_loss() -> None:
    """13. Preview never mutates ink, hides None values, shows prompt & hides cursor on loss."""
    canvas = AirCanvas(width=480, height=320)
    canvas.toggle_drawing()
    canvas.update_point((60, 160), timestamp_s=1.00)
    canvas.update_point((140, 160), timestamp_s=1.04)
    assert canvas.ink_layer is not None
    ink_before = canvas.ink_layer.copy()

    # Tracking lost: cursor dot must be hidden and prompt rendered on copy only.
    lost_snapshot = MotionSnapshot(has_tracking=False)
    lost_preview = canvas.render_preview(
        cursor_px=(300, 200),
        status_snapshot=lost_snapshot,
        lost_tracking=True,
    )
    assert np.array_equal(canvas.ink_layer, ink_before)
    assert np.all(lost_preview[200, 300] == 0)
    # Prompt text ("Show your thumb") renders in the center region of the frame.
    assert LOST_TRACKING_TEXT == "Show your thumb"
    assert np.any(lost_preview[120:190, 120:360] > 0)

    # Active tracking with None telemetry hides unavailable lines vs populated snapshot.
    sparse_snapshot = MotionSnapshot(
        cursor_px=(300, 200),
        direction=None,
        speed_px_s=None,
        depth_z=None,
        fps=None,
        has_tracking=True,
    )
    sparse_preview = canvas.render_preview(
        cursor_px=(300, 200),
        status_snapshot=sparse_snapshot,
        lost_tracking=False,
    )
    full_snapshot = MotionSnapshot(
        cursor_px=(300, 200),
        direction="right",
        speed_px_s=120.0,
        depth_z=-0.04,
        fps=30.0,
        has_tracking=True,
    )
    full_preview = canvas.render_preview(
        cursor_px=(300, 200),
        status_snapshot=full_snapshot,
        lost_tracking=False,
    )

    assert np.array_equal(canvas.ink_layer, ink_before)
    # Cursor dot appears at (300, 200) on preview copy when tracking is active.
    assert np.any(sparse_preview[200, 300] > 0)
    # Status region below "Mode:" (y ~ 38..110) stays empty when values are None, populated otherwise.
    assert np.all(sparse_preview[38:110, 14:220] == 0)
    assert np.any(full_preview[38:110, 14:220] > 0)


def test_resolution_change_recreates_ink_layer_and_resets_stroke() -> None:
    """14. Resolution change allocates fresh black ink layer and resets previous point."""
    canvas = AirCanvas(width=320, height=240)
    canvas.toggle_drawing()
    canvas.update_point((50, 50), timestamp_s=1.00)
    canvas.update_point((120, 120), timestamp_s=1.04)
    assert canvas.ink_layer is not None
    assert np.any(canvas.ink_layer > 0)

    changed = canvas.ensure_size(640, 480)
    assert changed is True
    assert (canvas.width, canvas.height) == (640, 480)
    assert canvas.ink_layer.shape == (480, 640, 3)
    assert canvas.ink_layer.dtype == np.uint8
    assert np.all(canvas.ink_layer == 0)

    # First point after resize must not connect from old (120, 120).
    canvas.update_point((500, 400), timestamp_s=1.08)
    assert np.all(canvas.ink_layer == 0)


def test_tracking_loss_while_drawing_ends_stroke() -> None:
    """15. Tracking loss during drawing breaks stroke; returning starts a separate stroke."""
    canvas = AirCanvas(width=400, height=200)
    canvas.toggle_drawing()
    assert canvas.drawing is True

    # Draw left segment.
    canvas.update_point((40, 100), timestamp_s=1.00)
    canvas.update_point((100, 100), timestamp_s=1.04)

    # Lose tracking.
    canvas.update_point(None, timestamp_s=1.08)

    # Return far away and draw right segment while still in draw mode.
    canvas.update_point((300, 100), timestamp_s=1.12)
    canvas.update_point((360, 100), timestamp_s=1.16)

    assert canvas.ink_layer is not None
    assert np.any(canvas.ink_layer[:, 40:101] > 0)
    assert np.any(canvas.ink_layer[:, 300:361] > 0)
    # No connecting line between x=100 and x=300.
    assert np.all(canvas.ink_layer[:, 120:280] == 0)


def test_composite_canvas_on_camera_and_overlay_preview() -> None:
    """Unified single-screen overlay floats ink over camera without mutating either buffer."""
    cam = np.full((120, 160, 3), 50, dtype=np.uint8)
    cam_before = cam.copy()

    canvas = AirCanvas(width=160, height=120)
    canvas.toggle_drawing()
    canvas.update_point((40, 60), timestamp_s=1.00)
    canvas.update_point((120, 60), timestamp_s=1.04)
    assert canvas.ink_layer is not None
    ink_before = canvas.ink_layer.copy()

    # None ink returns unmutated copy of camera.
    plain = composite_canvas_on_camera(cam, None)
    assert np.array_equal(plain, cam)
    assert plain is not cam

    # Full-alpha overlay keeps camera background where ink is black and paints ink on top.
    comp = composite_canvas_on_camera(cam, canvas.ink_layer, alpha=1.0)
    assert np.array_equal(cam, cam_before)
    assert np.array_equal(canvas.ink_layer, ink_before)
    assert tuple(comp[10, 10]) == (50, 50, 50)
    assert tuple(comp[60, 80]) == canvas.ink_color

    # Half-alpha blends ink and camera cleanly.
    blended = composite_canvas_on_camera(cam, canvas.ink_layer, alpha=0.5)
    assert tuple(blended[60, 80]) != (50, 50, 50)
    assert tuple(blended[60, 80]) != canvas.ink_color

    # render_preview with background_bgr leaves both background and ink_layer untouched.
    preview = canvas.render_preview(
        cursor_px=(120, 60),
        lost_tracking=False,
        background_bgr=cam,
    )
    assert preview.shape == cam.shape
    assert np.array_equal(cam, cam_before)
    assert np.array_equal(canvas.ink_layer, ink_before)
    assert tuple(preview[60, 80]) == canvas.ink_color
