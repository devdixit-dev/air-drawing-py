"""Motion tracking, smoothing, coordinate mapping, and FPS helpers for Air Drawing.

Pure module with no camera or MediaPipe dependencies so it can be unit-tested
directly with synthetic thumb-tip points.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import numpy as np

DEFAULT_SMOOTHING_ALPHA: float = 0.35
DEFAULT_MAX_GAP_S: float = 0.2
DEFAULT_MIN_MOVE_PX: float = 2.0
DEFAULT_FPS_WINDOW: int = 30
DEFAULT_PINCH_THRESHOLD_PX: float = 32.0
DEFAULT_PINCH_RELEASE_PX: float = 48.0
DEFAULT_PINCH_COOLDOWN_S: float = 1.0

_DIRECTION_LABELS: tuple[tuple[float, float, str], ...] = (
    (-22.5, 22.5, "right"),
    (22.5, 67.5, "down-right"),
    (67.5, 112.5, "down"),
    (112.5, 157.5, "down-left"),
    (-157.5, -112.5, "up-left"),
    (-112.5, -67.5, "up"),
    (-67.5, -22.5, "up-right"),
)


@dataclass(frozen=True)
class MotionSnapshot:
    """Per-frame motion output derived from a single thumb-tip landmark."""

    raw_norm: tuple[float, float] | None = None
    raw_px: tuple[int, int] | None = None
    smoothed_px: tuple[float, float] | None = None
    cursor_px: tuple[int, int] | None = None
    distance_px: float | None = None
    speed_px_s: float | None = None
    direction: str | None = None
    depth_z: float | None = None
    fps: float | None = None
    is_fresh_start: bool = False
    has_tracking: bool = False


def map_normalized_to_pixel(
    x: float,
    y: float,
    width: int,
    height: int,
) -> tuple[int, int]:
    """Clip normalized (x, y) to [0, 1] and map to canvas pixel coordinates."""
    if width < 1 or height < 1:
        raise ValueError(f"Canvas dimensions must be positive, got ({width}, {height})")
    x_px = int(round(float(np.clip(x, 0.0, 1.0)) * (width - 1)))
    y_px = int(round(float(np.clip(y, 0.0, 1.0)) * (height - 1)))
    return (x_px, y_px)


def smooth_point(
    prev_smooth: tuple[float, float] | None,
    current: tuple[float, float],
    alpha: float = DEFAULT_SMOOTHING_ALPHA,
) -> tuple[float, float]:
    """Apply exponential smoothing separately to x and y coordinates."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"Smoothing alpha must be in (0, 1], got {alpha}")
    curr_x = float(current[0])
    curr_y = float(current[1])
    if prev_smooth is None:
        return (curr_x, curr_y)
    beta = 1.0 - alpha
    return (
        alpha * curr_x + beta * float(prev_smooth[0]),
        alpha * curr_y + beta * float(prev_smooth[1]),
    )


def adaptive_alpha(
    distance_px: float,
    *,
    base_alpha: float = DEFAULT_SMOOTHING_ALPHA,
    max_alpha: float = 0.92,
    slow_px: float = 3.0,
    fast_px: float = 18.0,
) -> float:
    """Ramp smoothing alpha from ``base_alpha`` (slow) to ``max_alpha`` (fast).

    Uses a smoothstep curve so small jitter stays damped while fast hand sweeps
    track closely with minimal lag.
    """
    if not (0.0 < base_alpha <= 1.0):
        raise ValueError(f"base_alpha must be in (0, 1], got {base_alpha}")
    if not (base_alpha <= max_alpha <= 1.0):
        raise ValueError(f"max_alpha must be in [base_alpha, 1], got {max_alpha}")
    if slow_px < 0.0:
        raise ValueError(f"slow_px must be >= 0, got {slow_px}")
    if fast_px < slow_px:
        raise ValueError(f"fast_px ({fast_px}) must be >= slow_px ({slow_px})")

    if not math.isfinite(distance_px) or distance_px <= slow_px:
        return float(base_alpha)
    if fast_px == slow_px or distance_px >= fast_px:
        return float(max_alpha)
    t = (float(distance_px) - slow_px) / (fast_px - slow_px)
    s = t * t * (3.0 - 2.0 * t)
    return float(base_alpha + s * (max_alpha - base_alpha))


def classify_direction(
    dx: float,
    dy: float,
    min_move_px: float = DEFAULT_MIN_MOVE_PX,
) -> str:
    """Classify 2D displacement direction where positive y points downward."""
    if min_move_px < 0.0:
        raise ValueError(f"min_move_px must be non-negative, got {min_move_px}")
    distance = math.hypot(dx, dy)
    if distance < min_move_px:
        return "still"
    angle_deg = math.degrees(math.atan2(dy, dx))
    for low, high, label in _DIRECTION_LABELS:
        if low <= angle_deg < high:
            return label
    return "left"


def compute_motion(
    prev_point: tuple[float, float] | None,
    curr_point: tuple[float, float],
    elapsed_s: float | None,
    min_move_px: float = DEFAULT_MIN_MOVE_PX,
) -> tuple[float | None, float | None, str | None]:
    """Compute (distance_px, speed_px_s, direction) between two pixel points.

    Speed is skipped (``None``) for the first point or a nonpositive interval.
    """
    if prev_point is None:
        return (None, None, None)
    dx = float(curr_point[0]) - float(prev_point[0])
    dy = float(curr_point[1]) - float(prev_point[1])
    distance = math.hypot(dx, dy)
    direction = classify_direction(dx, dy, min_move_px=min_move_px)
    if elapsed_s is None or elapsed_s <= 0.0:
        return (distance, None, direction)
    return (distance, distance / float(elapsed_s), direction)


class FPSTracker:
    """Rolling monotonic-clock processed FPS estimator."""

    def __init__(self, window_size: int = DEFAULT_FPS_WINDOW) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = window_size
        self._timestamps: deque[float] = deque(maxlen=window_size + 1)

    def tick(self, timestamp_s: float | None = None) -> float | None:
        """Record a processed frame timestamp and return current FPS or None."""
        now = time.monotonic() if timestamp_s is None else float(timestamp_s)
        if not math.isfinite(now):
            return None
        if self._timestamps and now < self._timestamps[-1]:
            return None
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return None
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0.0:
            return None
        return (len(self._timestamps) - 1) / elapsed

    def reset(self) -> None:
        """Discard recorded frame timestamps."""
        self._timestamps.clear()


class MotionTracker:
    """Stateful per-frame thumb motion estimator with smoothing and gap reset."""

    def __init__(
        self,
        alpha: float = DEFAULT_SMOOTHING_ALPHA,
        max_gap_s: float = DEFAULT_MAX_GAP_S,
        min_move_px: float = DEFAULT_MIN_MOVE_PX,
        fps_window: int = DEFAULT_FPS_WINDOW,
        *,
        adaptive_smoothing: bool = False,
        max_alpha: float = 0.92,
        slow_px: float = 3.0,
        fast_px: float = 18.0,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if max_gap_s <= 0.0:
            raise ValueError(f"max_gap_s must be > 0, got {max_gap_s}")
        if min_move_px < 0.0:
            raise ValueError(f"min_move_px must be >= 0, got {min_move_px}")
        if not (0.0 < max_alpha <= 1.0):
            raise ValueError(f"max_alpha must be in (0, 1], got {max_alpha}")
        if adaptive_smoothing and max_alpha < alpha:
            raise ValueError(
                f"max_alpha ({max_alpha}) must be >= alpha ({alpha}) when adaptive_smoothing is True"
            )
        if slow_px < 0.0:
            raise ValueError(f"slow_px must be >= 0, got {slow_px}")
        if fast_px < slow_px:
            raise ValueError(f"fast_px ({fast_px}) must be >= slow_px ({slow_px})")

        self.alpha = alpha
        self.max_gap_s = max_gap_s
        self.min_move_px = min_move_px
        self.adaptive_smoothing = bool(adaptive_smoothing)
        self.max_alpha = float(max(alpha, max_alpha)) if not adaptive_smoothing else float(max_alpha)
        self.slow_px = float(slow_px)
        self.fast_px = float(fast_px)
        self._fps_tracker = FPSTracker(window_size=fps_window)
        self._prev_smooth_px: tuple[float, float] | None = None
        self._last_timestamp_s: float | None = None
        self._last_size: tuple[int, int] | None = None

    def _reset_tracking_state(self) -> None:
        self._prev_smooth_px = None
        self._last_timestamp_s = None

    def reset(self) -> None:
        """Clear smoothing history, previous point, timestamp, and FPS window."""
        self._reset_tracking_state()
        self._last_size = None
        self._fps_tracker.reset()

    def update(
        self,
        landmark: Sequence[float] | None,
        width: int,
        height: int,
        timestamp_s: float | None = None,
    ) -> MotionSnapshot:
        """Process one frame's normalized thumb tip (x, y[, z]) or None."""
        if width < 1 or height < 1:
            raise ValueError(f"Canvas dimensions must be positive, got ({width}, {height})")

        now = time.monotonic() if timestamp_s is None else float(timestamp_s)
        fps = self._fps_tracker.tick(now)

        if self._last_size is not None and self._last_size != (width, height):
            self._reset_tracking_state()
        self._last_size = (width, height)

        if landmark is None or len(landmark) < 2:
            self._reset_tracking_state()
            return MotionSnapshot(fps=fps, is_fresh_start=False, has_tracking=False)

        x = float(landmark[0])
        y = float(landmark[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            self._reset_tracking_state()
            return MotionSnapshot(fps=fps, is_fresh_start=False, has_tracking=False)

        depth_z: float | None = None
        if len(landmark) >= 3 and landmark[2] is not None:
            z_val = float(landmark[2])
            if math.isfinite(z_val):
                depth_z = z_val

        raw_px = map_normalized_to_pixel(x, y, width, height)
        elapsed_s: float | None = (
            None if self._last_timestamp_s is None else (now - self._last_timestamp_s)
        )

        if (
            self._prev_smooth_px is None
            or elapsed_s is None
            or elapsed_s > self.max_gap_s
        ):
            self._reset_tracking_state()
            smoothed_px = smooth_point(None, (float(raw_px[0]), float(raw_px[1])), self.alpha)
            distance_px = None
            speed_px_s = None
            direction = None
            is_fresh_start = True
        else:
            effective_alpha = self.alpha
            if self.adaptive_smoothing:
                raw_dist = math.hypot(
                    float(raw_px[0]) - self._prev_smooth_px[0],
                    float(raw_px[1]) - self._prev_smooth_px[1],
                )
                effective_alpha = adaptive_alpha(
                    raw_dist,
                    base_alpha=self.alpha,
                    max_alpha=self.max_alpha,
                    slow_px=self.slow_px,
                    fast_px=self.fast_px,
                )
            smoothed_px = smooth_point(
                self._prev_smooth_px,
                (float(raw_px[0]), float(raw_px[1])),
                effective_alpha,
            )
            distance_px, speed_px_s, direction = compute_motion(
                self._prev_smooth_px,
                smoothed_px,
                elapsed_s,
                min_move_px=self.min_move_px,
            )
            is_fresh_start = False

        cursor_px = (int(round(smoothed_px[0])), int(round(smoothed_px[1])))
        self._prev_smooth_px = smoothed_px
        if elapsed_s is None or elapsed_s >= 0.0:
            self._last_timestamp_s = now

        return MotionSnapshot(
            raw_norm=(x, y),
            raw_px=raw_px,
            smoothed_px=smoothed_px,
            cursor_px=cursor_px,
            distance_px=distance_px,
            speed_px_s=speed_px_s,
            direction=direction,
            depth_z=depth_z,
            fps=fps,
            is_fresh_start=is_fresh_start,
            has_tracking=True,
        )


@dataclass(frozen=True)
class PinchEvent:
    """Edge-triggered Thumb + Index pinch state for photo capture."""

    triggered: bool = False
    is_pinched: bool = False
    distance_px: float | None = None
    hand_id: str | None = None
    cooldown_remaining_s: float = 0.0


def pinch_distance_px(
    thumb_norm: Sequence[float],
    index_norm: Sequence[float],
    width: int,
    height: int,
) -> float | None:
    """Compute Euclidean pixel distance between clipped normalized Thumb and Index points."""
    if width <= 0 or height <= 0:
        return None
    if thumb_norm is None or index_norm is None or len(thumb_norm) < 2 or len(index_norm) < 2:
        return None
    tx = float(thumb_norm[0])
    ty = float(thumb_norm[1])
    ix = float(index_norm[0])
    iy = float(index_norm[1])
    if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(ix) and math.isfinite(iy)):
        return None
    t_px_x = float(np.clip(tx, 0.0, 1.0)) * (width - 1)
    t_px_y = float(np.clip(ty, 0.0, 1.0)) * (height - 1)
    i_px_x = float(np.clip(ix, 0.0, 1.0)) * (width - 1)
    i_px_y = float(np.clip(iy, 0.0, 1.0)) * (height - 1)
    return math.hypot(i_px_x - t_px_x, i_px_y - t_px_y)


class FingerPairDetector:
    """Edge-triggered detector for any named pair of fingertips with hysteresis and cooldown."""

    def __init__(
        self,
        finger_a: str,
        finger_b: str,
        *,
        threshold_px: float = DEFAULT_PINCH_THRESHOLD_PX,
        release_px: float = DEFAULT_PINCH_RELEASE_PX,
        cooldown_s: float = DEFAULT_PINCH_COOLDOWN_S,
    ) -> None:
        if not finger_a or not finger_b:
            raise ValueError("finger_a and finger_b must be non-empty finger names")
        if threshold_px <= 0.0:
            raise ValueError(f"threshold_px must be > 0, got {threshold_px}")
        if release_px < threshold_px:
            raise ValueError(
                f"release_px ({release_px}) must be >= threshold_px ({threshold_px})"
            )
        if cooldown_s < 0.0:
            raise ValueError(f"cooldown_s must be >= 0, got {cooldown_s}")

        self._finger_a = str(finger_a)
        self._finger_b = str(finger_b)
        self.threshold_px = float(threshold_px)
        self.release_px = float(release_px)
        self.cooldown_s = float(cooldown_s)
        self._is_pinched: bool = False
        self._last_trigger_s: float | None = None

    @property
    def finger_a(self) -> str:
        """Name of the first tracked fingertip."""
        return self._finger_a

    @property
    def finger_b(self) -> str:
        """Name of the second tracked fingertip."""
        return self._finger_b

    @property
    def pair_label(self) -> str:
        """Human-readable label such as ``'Thumb+Pinky'``."""
        return f"{self._finger_a}+{self._finger_b}"

    def reset(self) -> None:
        """Clear latch and cooldown state."""
        self._is_pinched = False
        self._last_trigger_s = None

    def update(
        self,
        hands: Sequence[Any],
        width: int,
        height: int,
        timestamp_s: float | None = None,
    ) -> PinchEvent:
        """Evaluate detected hands and return the current frame's ``PinchEvent``."""
        now = time.monotonic() if timestamp_s is None else float(timestamp_s)

        if self._last_trigger_s is None or not math.isfinite(now):
            cooldown_remaining = 0.0
        else:
            cooldown_remaining = max(0.0, self.cooldown_s - (now - self._last_trigger_s))

        min_dist: float | None = None
        closest_hand_id: str | None = None
        for hand in hands or ():
            fingers = getattr(hand, "fingers", None) or {}
            pt_a = fingers.get(self._finger_a)
            pt_b = fingers.get(self._finger_b)
            if pt_a is None or pt_b is None:
                continue
            dist = pinch_distance_px(pt_a, pt_b, width, height)
            if dist is None:
                continue
            if min_dist is None or dist < min_dist:
                min_dist = dist
                closest_hand_id = str(getattr(hand, "hand_id", "Hand"))

        if min_dist is None:
            self._is_pinched = False
            return PinchEvent(
                triggered=False,
                is_pinched=False,
                distance_px=None,
                hand_id=None,
                cooldown_remaining_s=cooldown_remaining,
            )

        triggered = False
        if not self._is_pinched:
            if min_dist <= self.threshold_px:
                self._is_pinched = True
                if cooldown_remaining <= 0.0 and math.isfinite(now):
                    self._last_trigger_s = now
                    triggered = True
                    cooldown_remaining = self.cooldown_s
        elif min_dist >= self.release_px:
            self._is_pinched = False

        return PinchEvent(
            triggered=triggered,
            is_pinched=self._is_pinched,
            distance_px=min_dist,
            hand_id=closest_hand_id,
            cooldown_remaining_s=cooldown_remaining,
        )


class PinchDetector(FingerPairDetector):
    """Edge-triggered Thumb + Index pinch detector with hysteresis and cooldown."""

    def __init__(
        self,
        pinch_threshold_px: float = DEFAULT_PINCH_THRESHOLD_PX,
        release_threshold_px: float = DEFAULT_PINCH_RELEASE_PX,
        cooldown_s: float = DEFAULT_PINCH_COOLDOWN_S,
    ) -> None:
        if pinch_threshold_px <= 0.0:
            raise ValueError(f"pinch_threshold_px must be > 0, got {pinch_threshold_px}")
        if release_threshold_px < pinch_threshold_px:
            raise ValueError(
                f"release_threshold_px ({release_threshold_px}) must be >= "
                f"pinch_threshold_px ({pinch_threshold_px})"
            )
        super().__init__(
            "Thumb",
            "Index",
            threshold_px=pinch_threshold_px,
            release_px=release_threshold_px,
            cooldown_s=cooldown_s,
        )
        self.pinch_threshold_px = float(pinch_threshold_px)
        self.release_threshold_px = float(release_threshold_px)
