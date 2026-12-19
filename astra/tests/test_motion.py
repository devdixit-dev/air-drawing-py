from math import hypot

import pytest

from motion import MotionTracker

MS = 1_000_000


def test_first_sample_and_repeated_point():
    motion = MotionTracker(201, 201)
    first = motion.update((0.5, 0.5, -0.125), 0)
    assert first.pixel == (100, 100)
    assert first.speed is first.direction is None
    assert first.z == -0.125
    repeated = motion.update((0.5, 0.5, 0.25), 50 * MS)
    assert repeated.speed == 0
    assert repeated.direction == "Still"
    assert repeated.z == 0.25


def test_three_four_five_example_in_pixel_coordinates():
    motion = MotionTracker(201, 201, weight=1)
    motion.update((0.5, 0.5, 0), 0)
    point = motion.update((0.515, 0.52, 0), 50 * MS)
    assert point.pixel == (103, 104)
    assert point.speed == pytest.approx(100)
    assert point.direction == "Down-right"


def test_clips_to_last_valid_column_and_row():
    tracker = MotionTracker(640, 480, weight=1)
    assert tracker.update((-1, 1.2, 0), 0).pixel == (0, 479)
    assert tracker.update((1.01, -0.2, 0), 10 * MS).pixel == (639, 0)


def test_smoothing_uses_subpixels_and_real_elapsed_time():
    motion = MotionTracker(101, 101)
    motion.update((0, 1, 0), 0)
    p = motion.update((0.1, 0.8, 0), 50 * MS)
    assert (p.x, p.y) == pytest.approx((3.5, 93))
    assert p.direction == "Up-right"
    p = motion.update((0.1, 0.8, 0), 150 * MS)
    assert (p.x, p.y) == pytest.approx((5.775, 88.45))
    assert p.speed == pytest.approx(hypot(2.275, 4.55) / 0.1)


def test_still_threshold_does_not_suppress_speed():
    motion = MotionTracker(101, 101, weight=1)
    motion.update((0, 0, 0), 0)
    small = motion.update((0.01, 0, 0), 50 * MS)
    assert small.direction == "Still" and small.speed == 20
    assert motion.update((0.03, 0, 0), 100 * MS).direction == "Right"


def test_missing_sample_resets_smoothing_and_speed():
    motion = MotionTracker(101, 101)
    motion.update((0, 0, 0), 0)
    assert motion.update(None, 10 * MS) is None
    point = motion.update((1, 1, 0), 20 * MS)
    assert point.pixel == (100, 100)
    assert point.speed is point.direction is None


def test_exact_gap_limit_and_invalid_intervals():
    motion = MotionTracker(101, 101)
    motion.update((0, 0, 0), 0)
    assert motion.update((1, 0, 0), 200 * MS).speed == pytest.approx(175)
    for time_ns in (400 * MS + 1, 400 * MS + 1, 399 * MS):
        assert motion.update((0, 0, 0), time_ns).speed is None
