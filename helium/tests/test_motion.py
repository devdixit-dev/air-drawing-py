"""Unit tests for helium/motion.py covering Engineering Brief v1.0 criteria."""

from __future__ import annotations

import math

from types import SimpleNamespace

import pytest

from motion import (
    FPSTracker,
    FingerPairDetector,
    MotionTracker,
    PinchDetector,
    adaptive_alpha,
    classify_direction,
    compute_motion,
    map_normalized_to_pixel,
    pinch_distance_px,
    smooth_point,
)


def test_zero_movement() -> None:
    """1. Same point twice yields distance 0, speed 0.0, and direction 'still'."""
    tracker = MotionTracker(alpha=0.35)
    first = tracker.update((0.5, 0.5, -0.02), width=641, height=481, timestamp_s=1.00)
    second = tracker.update((0.5, 0.5, -0.02), width=641, height=481, timestamp_s=1.05)

    assert first.is_fresh_start is True
    assert first.speed_px_s is None
    assert second.is_fresh_start is False
    assert second.distance_px == pytest.approx(0.0)
    assert second.speed_px_s == pytest.approx(0.0)
    assert second.direction == "still"


def test_brief_100_px_per_sec_example() -> None:
    """2. (100, 100) to (103, 104) in 0.05 s -> 5 px, 'down-right', 100.0 px/s."""
    distance, speed, direction = compute_motion((100, 100), (103, 104), elapsed_s=0.05)
    assert distance == pytest.approx(5.0)
    assert speed == pytest.approx(100.0)
    assert direction == "down-right"

    # Also confirm via MotionTracker with alpha=1.0 (unsmoothed) on exact integer coords.
    tracker = MotionTracker(alpha=1.0)
    tracker.update((100 / 200, 100 / 200, 0.0), width=201, height=201, timestamp_s=10.00)
    snap = tracker.update((103 / 200, 104 / 200, 0.0), width=201, height=201, timestamp_s=10.05)
    assert snap.raw_px == (103, 104)
    assert snap.distance_px == pytest.approx(5.0)
    assert snap.speed_px_s == pytest.approx(100.0)
    assert snap.direction == "down-right"


def test_exponential_smoothing_weight_035() -> None:
    """3. Smoothing weight 0.35 applied separately to x and y, init on first point."""
    assert smooth_point(None, (100.0, 200.0), alpha=0.35) == (100.0, 200.0)
    sx, sy = smooth_point((100.0, 200.0), (200.0, 100.0), alpha=0.35)
    assert sx == pytest.approx(0.35 * 200.0 + 0.65 * 100.0)
    assert sy == pytest.approx(0.35 * 100.0 + 0.65 * 200.0)

    tracker = MotionTracker(alpha=0.35)
    first = tracker.update((0.0, 0.0), width=101, height=201, timestamp_s=1.00)
    assert first.smoothed_px == (0.0, 0.0)
    second = tracker.update((1.0, 1.0), width=101, height=201, timestamp_s=1.05)
    assert second.smoothed_px == (pytest.approx(35.0), pytest.approx(70.0))
    assert second.cursor_px == (35, 70)


def test_clipped_edges() -> None:
    """4. Normalized coordinates outside [0, 1] clamp cleanly to [0, w-1] and [0, h-1]."""
    assert map_normalized_to_pixel(-0.25, -1.5, width=640, height=480) == (0, 0)
    assert map_normalized_to_pixel(1.25, 2.5, width=640, height=480) == (639, 479)

    tracker = MotionTracker(alpha=0.35)
    low = tracker.update((-0.5, 1.7), width=640, height=480, timestamp_s=0.10)
    assert low.raw_px == (0, 479)
    assert low.cursor_px == (0, 479)
    high = tracker.update((1.8, -0.3), width=640, height=480, timestamp_s=0.15)
    assert high.raw_px == (639, 0)


def test_missing_points_reset_state_no_speed_spike() -> None:
    """5. None resets previous point, smoothing, and speed; return is a fresh start."""
    tracker = MotionTracker(alpha=0.35)
    tracker.update((0.1, 0.1, -0.05), width=640, height=480, timestamp_s=1.00)
    lost = tracker.update(None, width=640, height=480, timestamp_s=1.04)
    assert lost.has_tracking is False
    assert lost.smoothed_px is None
    assert lost.cursor_px is None
    assert lost.speed_px_s is None
    assert lost.direction is None
    assert lost.depth_z is None

    returned = tracker.update((0.9, 0.9, -0.01), width=640, height=480, timestamp_s=1.08)
    assert returned.has_tracking is True
    assert returned.is_fresh_start is True
    assert returned.speed_px_s is None
    assert returned.distance_px is None
    assert returned.direction is None
    assert returned.smoothed_px == (float(returned.raw_px[0]), float(returned.raw_px[1]))


def test_gap_over_200ms_resets_state_no_speed_spike() -> None:
    """6. Gap > 200 ms resets state; gap < 200 ms continues tracking normally."""
    tracker = MotionTracker(alpha=0.35, max_gap_s=0.2)
    tracker.update((0.1, 0.1), width=640, height=480, timestamp_s=2.00)
    within = tracker.update((0.2, 0.1), width=640, height=480, timestamp_s=2.19)
    assert within.is_fresh_start is False
    assert within.speed_px_s is not None and within.speed_px_s > 0.0

    after_gap = tracker.update((0.9, 0.9), width=640, height=480, timestamp_s=2.45)
    assert after_gap.is_fresh_start is True
    assert after_gap.speed_px_s is None
    assert after_gap.distance_px is None
    assert after_gap.direction is None
    assert after_gap.smoothed_px == (float(after_gap.raw_px[0]), float(after_gap.raw_px[1]))


def test_nonpositive_elapsed_time_skips_speed() -> None:
    """7. dt <= 0 skips speed (returns None) without raising."""
    d_zero, s_zero, dir_zero = compute_motion((10, 10), (20, 10), elapsed_s=0.0)
    assert d_zero == pytest.approx(10.0)
    assert s_zero is None
    assert dir_zero == "right"

    d_neg, s_neg, dir_neg = compute_motion((10, 10), (20, 10), elapsed_s=-0.05)
    assert d_neg == pytest.approx(10.0)
    assert s_neg is None
    assert dir_neg == "right"

    tracker = MotionTracker(alpha=1.0)
    tracker.update((0.1, 0.1), width=101, height=101, timestamp_s=5.00)
    same_ts = tracker.update((0.2, 0.1), width=101, height=101, timestamp_s=5.00)
    back_ts = tracker.update((0.3, 0.1), width=101, height=101, timestamp_s=4.95)
    assert same_ts.speed_px_s is None
    assert back_ts.speed_px_s is None


def test_direction_threshold_and_positive_y_down() -> None:
    """8. Movement < 2 px is 'still'; positive y points downward across all 8 labels."""
    assert classify_direction(1.4, 1.4, min_move_px=2.0) == "still"  # ~1.98 px
    assert classify_direction(1.99, 0.0, min_move_px=2.0) == "still"
    assert math.hypot(1.4, 1.4) < 2.0

    assert classify_direction(5.0, 0.0) == "right"
    assert classify_direction(5.0, 5.0) == "down-right"
    assert classify_direction(0.0, 5.0) == "down"
    assert classify_direction(-5.0, 5.0) == "down-left"
    assert classify_direction(-5.0, 0.0) == "left"
    assert classify_direction(-5.0, -5.0) == "up-left"
    assert classify_direction(0.0, -5.0) == "up"
    assert classify_direction(5.0, -5.0) == "up-right"


def test_relative_depth_z_separate_and_hidden_on_loss() -> None:
    """9. Relative depth z is reported separately and becomes None when unavailable."""
    tracker = MotionTracker()
    with_z = tracker.update((0.4, 0.5, -0.075), width=640, height=480, timestamp_s=1.00)
    assert with_z.depth_z == pytest.approx(-0.075)

    without_z = tracker.update((0.4, 0.5), width=640, height=480, timestamp_s=1.05)
    assert without_z.depth_z is None

    lost = tracker.update(None, width=640, height=480, timestamp_s=1.10)
    assert lost.depth_z is None


def test_fps_tracker_unavailable_and_positive_rate() -> None:
    """10. FPSTracker returns None when unavailable and positive rate once advancing."""
    fps = FPSTracker(window_size=4)
    assert fps.tick(1.00) is None  # single sample
    assert fps.tick(1.00) is None  # zero elapsed
    assert fps.tick(0.90) is None  # backwards clock ignored

    rate = fps.tick(1.05)
    assert rate is not None and rate > 0.0

    # Window holds 4 intervals across 5 ticks spaced 0.05 s apart -> 20.0 FPS.
    fps.reset()
    rates = [fps.tick(i * 0.05) for i in range(6)]
    assert rates[0] is None
    assert rates[-1] == pytest.approx(20.0)


def test_pinch_detector_hysteresis_cooldown_and_closest_hand() -> None:
    """11 (motion). PinchDetector is edge-triggered with hysteresis, cooldown, and 2-hand pick."""
    # Exact pixel distance: (0, 0) to (3, 4) on 101x101 -> 5.0 px.
    assert pinch_distance_px((0.0, 0.0), (0.03, 0.04), width=101, height=101) == pytest.approx(5.0)
    assert pinch_distance_px((0.0, 0.0), (0.5, 0.5), width=0, height=100) is None
    assert pinch_distance_px((float("nan"), 0.0), (0.5, 0.5), width=100, height=100) is None

    def hand(hand_id: str, thumb: tuple[float, float], index: tuple[float, float]) -> SimpleNamespace:
        return SimpleNamespace(hand_id=hand_id, fingers={"Thumb": thumb, "Index": index})

    detector = PinchDetector(pinch_threshold_px=32.0, release_threshold_px=48.0, cooldown_s=1.0)
    # Open hands (> 48 px on 101x101).
    ev_open = detector.update([hand("Left", (0.1, 0.1), (0.7, 0.1))], 101, 101, timestamp_s=1.0)
    assert ev_open.triggered is False
    assert ev_open.is_pinched is False

    # Right hand closer and pinched (10 px <= 32 px) -> triggers once.
    ev_pinch = detector.update(
        [
            hand("Left", (0.1, 0.1), (0.3, 0.1)),   # 20 px
            hand("Right", (0.5, 0.5), (0.6, 0.5)),  # 10 px (closest)
        ],
        101,
        101,
        timestamp_s=1.1,
    )
    assert ev_pinch.triggered is True
    assert ev_pinch.is_pinched is True
    assert ev_pinch.hand_id == "Right"
    assert ev_pinch.distance_px == pytest.approx(10.0)
    assert ev_pinch.cooldown_remaining_s == pytest.approx(1.0)

    # Stay latched inside hysteresis band (40 px < 48 px) -> does not re-trigger.
    ev_hold = detector.update([hand("Right", (0.1, 0.5), (0.5, 0.5))], 101, 101, timestamp_s=1.3)
    assert ev_hold.triggered is False
    assert ev_hold.is_pinched is True

    # Release (>= 48 px), then re-pinch before cooldown expires -> latched, not triggered.
    ev_rel = detector.update([hand("Right", (0.1, 0.5), (0.6, 0.5))], 101, 101, timestamp_s=1.4)
    assert ev_rel.is_pinched is False
    ev_cool = detector.update([hand("Right", (0.5, 0.5), (0.55, 0.5))], 101, 101, timestamp_s=1.6)
    assert ev_cool.is_pinched is True
    assert ev_cool.triggered is False
    assert ev_cool.cooldown_remaining_s == pytest.approx(0.5)

    # Missing hand releases latch; pinching after cooldown fires again.
    ev_lost = detector.update([], 101, 101, timestamp_s=1.8)
    assert ev_lost.is_pinched is False
    assert ev_lost.hand_id is None

    ev_again = detector.update([hand("Left", (0.2, 0.2), (0.25, 0.2))], 101, 101, timestamp_s=2.2)
    assert ev_again.triggered is True
    assert ev_again.hand_id == "Left"


def test_finger_pair_detector_thumb_pinky() -> None:
    """FingerPairDetector generalizes edge-trigger, hysteresis, and cooldown to Thumb+Pinky."""
    detector = FingerPairDetector(
        "Thumb", "Pinky", threshold_px=30.0, release_px=45.0, cooldown_s=1.0
    )
    assert detector.finger_a == "Thumb"
    assert detector.finger_b == "Pinky"
    assert detector.pair_label == "Thumb+Pinky"

    def make_hand(hand_id: str, thumb: tuple[float, float], pinky: tuple[float, float]) -> SimpleNamespace:
        return SimpleNamespace(
            hand_id=hand_id,
            fingers={"Thumb": thumb, "Index": (0.9, 0.9), "Pinky": pinky},
        )

    # Missing Pinky -> no trigger.
    missing = SimpleNamespace(hand_id="Left", fingers={"Thumb": (0.2, 0.2)})
    ev_missing = detector.update([missing], 101, 101, timestamp_s=1.0)
    assert ev_missing.triggered is False and ev_missing.is_pinched is False

    # Close Thumb+Pinky (10 px) fires once and picks closest hand.
    ev1 = detector.update(
        [make_hand("Left", (0.1, 0.1), (0.3, 0.1)), make_hand("Right", (0.5, 0.5), (0.6, 0.5))],
        101,
        101,
        timestamp_s=1.1,
    )
    assert ev1.triggered is True and ev1.is_pinched is True and ev1.hand_id == "Right"

    # Hysteresis holds latch at 40 px (< 45 px); no duplicate trigger.
    ev_hold = detector.update([make_hand("Right", (0.1, 0.5), (0.5, 0.5))], 101, 101, timestamp_s=1.3)
    assert ev_hold.triggered is False and ev_hold.is_pinched is True

    # Release at 50 px (>= 45 px), then re-trigger after cooldown elapses.
    assert detector.update([make_hand("Right", (0.1, 0.5), (0.6, 0.5))], 101, 101, timestamp_s=1.4).is_pinched is False
    ev2 = detector.update([make_hand("Left", (0.2, 0.2), (0.25, 0.2))], 101, 101, timestamp_s=2.2)
    assert ev2.triggered is True and ev2.hand_id == "Left"


def test_adaptive_alpha_and_adaptive_smoothing_tracker() -> None:
    """adaptive_alpha ramps smoothly from 0.35 (slow) to 0.92 (fast) to cut sweep lag."""
    assert adaptive_alpha(0.0) == pytest.approx(0.35)
    assert adaptive_alpha(3.0) == pytest.approx(0.35)
    mid = adaptive_alpha(10.5)
    assert 0.35 < mid < 0.92
    assert adaptive_alpha(18.0) == pytest.approx(0.92)
    assert adaptive_alpha(100.0) == pytest.approx(0.92)

    const_tracker = MotionTracker(alpha=0.35, adaptive_smoothing=False)
    adapt_tracker = MotionTracker(alpha=0.35, adaptive_smoothing=True)

    const_tracker.update((0.0, 0.5), width=201, height=201, timestamp_s=1.00)
    adapt_tracker.update((0.0, 0.5), width=201, height=201, timestamp_s=1.00)

    # Small move (2 px <= 3 px): both use base alpha 0.35 identically.
    c_small = const_tracker.update((2 / 200, 0.5), width=201, height=201, timestamp_s=1.02)
    a_small = adapt_tracker.update((2 / 200, 0.5), width=201, height=201, timestamp_s=1.02)
    assert a_small.smoothed_px == pytest.approx(c_small.smoothed_px)

    # Fast sweep (+100 px): adaptive tracks far closer to raw point (alpha=0.92 vs 0.35).
    c_fast = const_tracker.update((102 / 200, 0.5), width=201, height=201, timestamp_s=1.04)
    a_fast = adapt_tracker.update((102 / 200, 0.5), width=201, height=201, timestamp_s=1.04)
    assert a_fast.smoothed_px[0] > c_fast.smoothed_px[0] + 50.0
