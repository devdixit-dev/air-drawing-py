"""Persistent ink layer and non-mutating preview renderer for Air Drawing."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Sequence

import cv2
import numpy as np

if TYPE_CHECKING:
    from motion import MotionSnapshot

DEFAULT_MAX_GAP_S: float = 0.2
INK_COLOR_BGR: tuple[int, int, int] = (90, 230, 190)
INK_THICKNESS: int = 4
CURSOR_COLOR_BGR: tuple[int, int, int] = (90, 230, 190)
CURSOR_RADIUS: int = 8
LOST_TRACKING_TEXT: str = "Show your thumb"
KEY_HINT_TEXT: str = "Space: Draw/Move  C: Clear  Q/Esc: Quit"
FINGER_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Thumb": (90, 230, 190),
    "Index": (255, 190, 60),
    "Middle": (0, 215, 255),
    "Ring": (255, 120, 200),
    "Pinky": (80, 120, 255),
}
_DEFAULT_FINGER_COLOR_BGR: tuple[int, int, int] = (220, 220, 220)


def _clamp_text_origin(
    x: int,
    y: int,
    text_w: int,
    text_h: int,
    frame_w: int,
    frame_h: int,
    margin: int = 6,
) -> tuple[int, int]:
    """Clamp OpenCV text baseline origin (x, y) strictly inside frame bounds."""
    max_x = max(margin, frame_w - text_w - margin)
    min_y = min(max(margin + text_h, text_h), max(margin + text_h, frame_h - margin))
    max_y = max(min_y, frame_h - margin)
    return (int(np.clip(x, margin, max_x)), int(np.clip(y, min_y, max_y)))


def _put_outlined_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    font: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Draw text with a crisp dark drop shadow so it stays legible over camera and canvas."""
    cv2.putText(
        frame,
        text,
        origin,
        font,
        scale,
        (0, 0, 0),
        thickness + 2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        origin,
        font,
        scale,
        color,
        thickness,
        lineType=cv2.LINE_AA,
    )


def _norm_to_px(x: float, y: float, width: int, height: int) -> tuple[int, int] | None:
    """Convert normalized (x, y) to clamped pixel coordinates, or None if non-finite."""
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    px = int(round(float(np.clip(x, 0.0, 1.0)) * (width - 1)))
    py = int(round(float(np.clip(y, 0.0, 1.0)) * (height - 1)))
    return (px, py)


def draw_finger_overlays(
    frame: np.ndarray,
    hands: Sequence[Any],
    *,
    draw_hand_summary: bool = True,
) -> np.ndarray:
    """Draw named fingertip markers, hand badges, and summary onto a copied frame.

    Mutates ``frame`` in-place and returns it; callers must pass a copy when
    preserving an underlying ink layer or camera buffer.
    """
    if not hands:
        return frame

    height, width = frame.shape[:2]
    if width < 1 or height < 1:
        return frame

    font = cv2.FONT_HERSHEY_SIMPLEX
    finger_scale = 0.44
    badge_scale = 0.52
    summary_scale = 0.52
    total_fingers = 0

    for hand in hands:
        hand_id = str(getattr(hand, "hand_id", "Hand"))
        fingers = getattr(hand, "fingers", None) or {}
        hand_pts: list[tuple[int, int]] = []

        for finger_name, coords in fingers.items():
            if coords is None or len(coords) < 2:
                continue
            pt = _norm_to_px(float(coords[0]), float(coords[1]), width, height)
            if pt is None:
                continue
            px, py = pt
            hand_pts.append(pt)
            total_fingers += 1
            color = FINGER_COLORS_BGR.get(finger_name, _DEFAULT_FINGER_COLOR_BGR)

            cv2.circle(frame, (px, py), 6, (0, 0, 0), -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, (px, py), 5, color, -1, lineType=cv2.LINE_AA)

            (tw, th), _ = cv2.getTextSize(finger_name, font, finger_scale, 1)
            tx, ty = _clamp_text_origin(px + 8, py + 4, tw, th, width, height)
            _put_outlined_text(frame, finger_name, (tx, ty), font, finger_scale, color, 1)

        badge_anchor: tuple[int, int] | None = None
        landmarks = getattr(hand, "landmarks", None)
        if landmarks and len(landmarks) > 0 and len(landmarks[0]) >= 2:
            badge_anchor = _norm_to_px(float(landmarks[0][0]), float(landmarks[0][1]), width, height)
        if badge_anchor is None and hand_pts:
            avg_x = int(round(sum(p[0] for p in hand_pts) / len(hand_pts)))
            avg_y = int(round(sum(p[1] for p in hand_pts) / len(hand_pts))) + 18
            badge_anchor = (avg_x, avg_y)

        if badge_anchor is not None:
            (bw, bh), _ = cv2.getTextSize(hand_id, font, badge_scale, 1)
            bx, by = _clamp_text_origin(
                badge_anchor[0] - bw // 2,
                badge_anchor[1] + bh + 6,
                bw,
                bh,
                width,
                height,
            )
            _put_outlined_text(frame, hand_id, (bx, by), font, badge_scale, (245, 245, 250), 1)

    if draw_hand_summary:
        summary_text = f"Hands: {len(hands)} | Fingers: {total_fingers}"
        (sw, sh), _ = cv2.getTextSize(summary_text, font, summary_scale, 1)
        sx, sy = _clamp_text_origin(width - sw - 14, 28, sw, sh, width, height)
        _put_outlined_text(frame, summary_text, (sx, sy), font, summary_scale, (230, 235, 240), 1)

    return frame


def composite_canvas_on_camera(
    camera_frame_bgr: np.ndarray,
    ink_layer: np.ndarray | None,
    *,
    alpha: float = 1.0,
    has_ink: bool = True,
    copy: bool = True,
) -> np.ndarray:
    """Composite non-black ink pixels onto ``camera_frame_bgr``.

    When ``copy=True`` (default), returns a copy and never mutates
    ``camera_frame_bgr`` or ``ink_layer``. Passing ``has_ink=False`` skips the
    full-frame mask scan entirely.
    """
    out = camera_frame_bgr.copy() if copy else camera_frame_bgr
    if not has_ink or ink_layer is None or ink_layer.size == 0 or out.size == 0:
        return out

    blend = float(np.clip(alpha, 0.0, 1.0))
    if blend <= 0.0:
        return out

    cam_h, cam_w = out.shape[:2]
    if ink_layer.shape[:2] != (cam_h, cam_w):
        ink = cv2.resize(ink_layer, (cam_w, cam_h), interpolation=cv2.INTER_LINEAR)
    else:
        ink = ink_layer

    # Fast SIMD non-black pixel mask (exact for any channel > 0).
    b, g, r = cv2.split(ink)
    mask = cv2.bitwise_or(cv2.bitwise_or(b, g), r)

    if blend >= 1.0:
        cv2.copyTo(ink, mask, out)
    else:
        if cv2.countNonZero(mask) == 0:
            return out
        blended = cv2.addWeighted(ink, blend, out, 1.0 - blend, 0.0)
        cv2.copyTo(blended, mask, out)
    return out


class AirCanvas:
    """Black persistent ink layer with move/draw mode and overlay preview."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        ink_color: tuple[int, int, int] = INK_COLOR_BGR,
        ink_thickness: int = INK_THICKNESS,
        cursor_color: tuple[int, int, int] = CURSOR_COLOR_BGR,
        cursor_radius: int = CURSOR_RADIUS,
        max_gap_s: float = DEFAULT_MAX_GAP_S,
    ) -> None:
        if width < 1 or height < 1:
            raise ValueError(f"Canvas dimensions must be positive, got ({width}, {height})")
        if ink_thickness < 1:
            raise ValueError(f"ink_thickness must be >= 1, got {ink_thickness}")
        if cursor_radius < 1:
            raise ValueError(f"cursor_radius must be >= 1, got {cursor_radius}")
        if max_gap_s <= 0.0:
            raise ValueError(f"max_gap_s must be > 0, got {max_gap_s}")

        self.width = width
        self.height = height
        self.ink_color = ink_color
        self.ink_thickness = ink_thickness
        self.cursor_color = cursor_color
        self.cursor_radius = cursor_radius
        self.max_gap_s = max_gap_s

        self.drawing: bool = False
        self.ink_layer: np.ndarray | None = np.zeros((height, width, 3), dtype=np.uint8)
        self._has_ink: bool = False
        self._prev_point_px: tuple[int, int] | None = None
        self._prev_raw_point_px: tuple[int, int] | None = None
        self._prev_mid_px: tuple[float, float] | None = None
        self._last_timestamp_s: float | None = None

    @property
    def has_ink(self) -> bool:
        """Whether at least one stroke segment has been drawn since creation/clear."""
        return self._has_ink

    def ensure_size(self, width: int, height: int) -> bool:
        """Ensure ink layer matches (height, width); recreate and reset if changed."""
        if width < 1 or height < 1:
            raise ValueError(f"Canvas dimensions must be positive, got ({width}, {height})")
        if (
            width != self.width
            or height != self.height
            or self.ink_layer is None
            or self.ink_layer.shape != (height, width, 3)
        ):
            self.width = width
            self.height = height
            self.ink_layer = np.zeros((height, width, 3), dtype=np.uint8)
            self._has_ink = False
            self.break_stroke()
            return True
        return False

    def break_stroke(self) -> None:
        """Clear previous stroke curve history and timestamp so the next point starts fresh."""
        self._prev_point_px = None
        self._prev_raw_point_px = None
        self._prev_mid_px = None
        self._last_timestamp_s = None

    def toggle_drawing(self) -> bool:
        """Toggle between move and draw mode and break the active stroke."""
        self.drawing = not self.drawing
        self.break_stroke()
        return self.drawing

    def clear(self) -> None:
        """Erase all ink on the persistent layer and break the active stroke."""
        if self.ink_layer is not None:
            self.ink_layer.fill(0)
        self._has_ink = False
        self.break_stroke()

    def update_point(
        self,
        point_px: tuple[int, int] | None,
        timestamp_s: float | None = None,
        is_fresh_start: bool = False,
    ) -> None:
        """Update stroke state with the latest cursor pixel coordinate."""
        if point_px is None:
            self.break_stroke()
            return

        now = time.monotonic() if timestamp_s is None else float(timestamp_s)
        gap_exceeded = (
            self._last_timestamp_s is not None
            and (now - self._last_timestamp_s) > self.max_gap_s
        )
        if is_fresh_start or gap_exceeded:
            self.break_stroke()

        if not self.drawing:
            self.break_stroke()
            return

        if self.ink_layer is None:
            self.ink_layer = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        pt = (
            int(np.clip(point_px[0], 0, self.width - 1)),
            int(np.clip(point_px[1], 0, self.height - 1)),
        )
        if self._prev_point_px is not None:
            p1 = self._prev_point_px
            mid = ((p1[0] + pt[0]) * 0.5, (p1[1] + pt[1]) * 0.5)
            if self._prev_raw_point_px is None or self._prev_mid_px is None:
                # Second point in stroke: draw smoothly from first point to midpoint.
                mid_i = (int(round(mid[0])), int(round(mid[1])))
                cv2.line(
                    self.ink_layer,
                    p1,
                    mid_i,
                    self.ink_color,
                    self.ink_thickness,
                    lineType=cv2.LINE_AA,
                )
            else:
                # Third+ point in stroke: C1-smooth midpoint quadratic Bezier curve.
                m0 = self._prev_mid_px
                chord = math.hypot(mid[0] - m0[0], mid[1] - m0[1])
                if chord < 2.0:
                    cv2.line(
                        self.ink_layer,
                        (int(round(m0[0])), int(round(m0[1]))),
                        (int(round(mid[0])), int(round(mid[1]))),
                        self.ink_color,
                        self.ink_thickness,
                        lineType=cv2.LINE_AA,
                    )
                else:
                    steps = min(16, max(4, int(math.ceil(chord / 4.0))))
                    inv_steps = 1.0 / steps
                    coords = np.empty((steps + 1, 1, 2), dtype=np.int32)
                    m0x, m0y = m0
                    p1x, p1y = float(p1[0]), float(p1[1])
                    m1x, m1y = mid
                    for i in range(steps + 1):
                        t = i * inv_steps
                        u = 1.0 - t
                        uu = u * u
                        ut2 = 2.0 * u * t
                        tt = t * t
                        coords[i, 0, 0] = int(round(uu * m0x + ut2 * p1x + tt * m1x))
                        coords[i, 0, 1] = int(round(uu * m0y + ut2 * p1y + tt * m1y))
                    cv2.polylines(
                        self.ink_layer,
                        [coords],
                        isClosed=False,
                        color=self.ink_color,
                        thickness=self.ink_thickness,
                        lineType=cv2.LINE_AA,
                    )
            self._has_ink = True
            self._prev_raw_point_px = p1
            self._prev_mid_px = mid

        self._prev_point_px = pt
        if self._last_timestamp_s is None or now >= self._last_timestamp_s:
            self._last_timestamp_s = now

    def render_preview(
        self,
        cursor_px: tuple[int, int] | None = None,
        status_snapshot: MotionSnapshot | None = None,
        lost_tracking: bool | None = None,
        *,
        detected_hands: Sequence[Any] | None = None,
        background_bgr: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return a copied frame with cursor, finger overlays, status text, and prompt.

        When ``background_bgr`` is provided, composites the persistent black-background
        ink layer onto a copy of ``background_bgr`` for a unified single-screen view.
        Never mutates ``self.ink_layer`` or ``background_bgr``.
        """
        if lost_tracking is not None:
            is_lost = bool(lost_tracking)
        elif status_snapshot is not None:
            is_lost = not status_snapshot.has_tracking
        else:
            is_lost = cursor_px is None

        use_camera_bg = background_bgr is not None
        if use_camera_bg:
            preview = composite_canvas_on_camera(
                background_bgr,
                self.ink_layer,
                has_ink=self._has_ink,
                copy=True,
            )
        elif self.ink_layer is not None:
            preview = self.ink_layer.copy()
        else:
            preview = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        view_h, view_w = preview.shape[:2]

        if not is_lost and cursor_px is not None:
            cx = cursor_px[0]
            cy = cursor_px[1]
            if (view_w, view_h) != (self.width, self.height):
                scale_x = (view_w - 1) / max(1, self.width - 1)
                scale_y = (view_h - 1) / max(1, self.height - 1)
                cx = round(cx * scale_x)
                cy = round(cy * scale_y)
            cx = int(np.clip(cx, 0, view_w - 1))
            cy = int(np.clip(cy, 0, view_h - 1))
            cv2.circle(
                preview,
                (cx, cy),
                self.cursor_radius,
                self.cursor_color,
                -1,
                lineType=cv2.LINE_AA,
            )
            if self.drawing:
                cv2.circle(
                    preview,
                    (cx, cy),
                    self.cursor_radius + 3,
                    (255, 255, 255),
                    1,
                    lineType=cv2.LINE_AA,
                )

        if detected_hands:
            draw_finger_overlays(preview, detected_hands, draw_hand_summary=True)

        mode_label = "DRAW" if self.drawing else "MOVE"
        status_lines = [f"Mode: {mode_label}"]
        if status_snapshot is not None:
            if status_snapshot.direction is not None:
                status_lines.append(f"Dir: {status_snapshot.direction}")
            if status_snapshot.speed_px_s is not None:
                status_lines.append(f"Speed: {status_snapshot.speed_px_s:.1f} px/s")
            if status_snapshot.depth_z is not None:
                status_lines.append(f"Rel Z: {status_snapshot.depth_z:+.3f}")
            if status_snapshot.fps is not None:
                status_lines.append(f"FPS: {status_snapshot.fps:.1f}")

        y_pos = 28
        for line in status_lines:
            if use_camera_bg:
                _put_outlined_text(
                    preview,
                    line,
                    (14, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 235, 240),
                    1,
                )
            else:
                cv2.putText(
                    preview,
                    line,
                    (14, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 235, 240),
                    1,
                    lineType=cv2.LINE_AA,
                )
            y_pos += 22

        if is_lost:
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.85
            thickness = 2
            (text_w, text_h), _ = cv2.getTextSize(LOST_TRACKING_TEXT, font, scale, thickness)
            text_x = max(14, (view_w - text_w) // 2)
            text_y = max(text_h + 14, view_h // 2)
            if use_camera_bg:
                _put_outlined_text(
                    preview,
                    LOST_TRACKING_TEXT,
                    (text_x, text_y),
                    font,
                    scale,
                    (120, 180, 255),
                    thickness,
                )
            else:
                cv2.putText(
                    preview,
                    LOST_TRACKING_TEXT,
                    (text_x, text_y),
                    font,
                    scale,
                    (120, 180, 255),
                    thickness,
                    lineType=cv2.LINE_AA,
                )

        if use_camera_bg:
            _put_outlined_text(
                preview,
                KEY_HINT_TEXT,
                (14, max(20, view_h - 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (210, 220, 230),
                1,
            )
        else:
            cv2.putText(
                preview,
                KEY_HINT_TEXT,
                (14, max(20, view_h - 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (160, 170, 180),
                1,
                lineType=cv2.LINE_AA,
            )

        return preview

    def discard(self) -> None:
        """Zero and release the ink layer and reset stroke state on exit."""
        if self.ink_layer is not None:
            self.ink_layer.fill(0)
        self.ink_layer = None
        self._has_ink = False
        self.drawing = False
        self.break_stroke()
