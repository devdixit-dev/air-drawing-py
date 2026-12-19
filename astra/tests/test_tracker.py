from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from silhouette import upright_tip
from tracker import ThumbTracker


def sample_hand(x):
    marks = [SimpleNamespace(x=x, y=0.8, z=0.0) for _ in range(21)]
    for i, landmark in enumerate((4, 8, 12, 16, 20)):
        marks[landmark] = SimpleNamespace(x=x + (i - 2) * 0.06, y=0.25, z=-i / 16)
    return marks


def detection(*hands):
    return SimpleNamespace(
        hand_landmarks=[landmarks for side, landmarks in hands],
        handedness=[[SimpleNamespace(category_name=side)] for side, landmarks in hands],
    )


def test_mirrored_inference_tracks_ten_tips_across_reordering_and_loss(monkeypatch):
    detector = Mock()
    # Categories are returned for mirrored input, before anatomical correction.
    left, right = ("Right", sample_hand(0.25)), ("Left", sample_hand(0.75))
    detector.detect_for_video.side_effect = [
        detection(left), detection(right, left), detection(left, right),
        detection(right), detection(),
    ]
    factory = Mock(return_value=detector)
    monkeypatch.setattr("tracker.mp.tasks.vision.HandLandmarker.create_from_options", factory)
    tracker = ThumbTracker()
    assert factory.call_args.args[0].num_hands == 2
    bgr = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
    initial = tracker.detect(bgr, 2_100_000)
    assert initial == (0.13, 0.25, 0)
    for timestamp in (2_900_000, 4_000_000):
        assert tracker.detect(bgr, timestamp) == initial
        assert not tracker.primary_changed
        assert [h.side for h in tracker.hands] == ["Left", "Right"]
        for hand in tracker.hands:
            assert list(hand.tips) == ["Thumb", "Index", "Middle", "Ring", "Pinky"]
            assert [t[2] for t in hand.tips.values()] == [-i / 16 for i in range(5)]
    assert tracker.detect(bgr, 5_000_000) == (0.63, 0.25, 0)
    assert tracker.primary_changed and len(tracker.hands) == 1
    assert tracker.detect(bgr, 6_000_000) is None and not tracker.hands
    first, second = detector.detect_for_video.call_args_list[:2]
    assert first.args[0].numpy_view().tolist() == [[[3, 2, 1], [6, 5, 4]]]
    assert (first.args[1], second.args[1]) == (2, 3)
    tracker.close()
    detector.close.assert_called_once()


def cropped_thumb():
    """Synthetic raised tip, partly visible fist and unrelated edge regions."""
    frame = np.full((218, 378, 3), 23, np.uint8)
    cv2.ellipse(frame, (0, 20), (34, 65), 0, 0, 360, (120, 134, 165), -1)
    cv2.rectangle(frame, (316, 30), (377, 158), (40, 58, 88), -1)
    cv2.line(frame, (192, 101), (170, 201), (96, 102, 157), 35)
    cv2.ellipse(frame, (192, 105), (17, 23), 10, 0, 360, (147, 155, 186), -1)
    cv2.ellipse(frame, (204, 212), (50, 29), 0, 0, 360, (92, 109, 150), -1)
    frame[202:] = 23
    noise = np.random.default_rng(17).normal(0, 10, frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)


def test_local_model_and_cropped_thumb_recovery():
    tracker = ThumbTracker()
    try:
        frame = np.zeros((480, 640, 3), np.uint8)
        assert tracker.detect(frame, 0) is None
        sample = cv2.resize(cropped_thumb(), (640, 480))
        tip = tracker.detect(sample, 33_000_000)
        assert tip is not None and tip[2] is None
        np.testing.assert_allclose(tip[:2], (0.51, 0.40), atol=0.03)
        assert tracker.detect(frame, 66_000_000) is None
    finally:
        tracker.close()

    # Reject broad, straight-edged and ambiguous warm-colored regions.
    color = (100, 115, 160)
    cv2.rectangle(frame, (200, 160), (290, 479), color, -1)
    assert upright_tip(frame) is None
    cv2.circle(frame, (245, 160), 45, color, -1)
    assert upright_tip(frame) is not None
    cv2.line(frame, (400, 160), (400, 479), color, 90)
    assert upright_tip(frame) is None
    frame.fill(0)
    cv2.ellipse(frame, (300, 270), (140, 190), 0, 0, 360, color, -1)
    assert upright_tip(frame) is None


def test_cropped_thumbs_at_all_four_corners_reach_canvas_edges():
    from canvas import Canvas

    for x, edge_x in [(8, 0), (631, 639)]:
        for y, edge_y in [(8, 0), (418, 479)]:
            frame = np.zeros((480, 640, 3), np.uint8)
            cv2.line(frame, (x, y + 21), (x, 480), (95, 112, 160), 42)
            tip = upright_tip(frame)
            assert tip is not None and tip[2] is None
            assert abs(tip[0] * 639 - x) < 8
            assert abs(tip[1] * 479 - y) < 10
            canvas = Canvas()
            canvas.handle_key(32)
            canvas.update((0.5, 0.5, None), 0, (640, 480))
            for i in range(1, 21):
                p = canvas.update(tip, 30_000_000 * i, (640, 480))
            assert p.pixel == (edge_x, edge_y)
            assert canvas.ink[edge_y, edge_x].any()


def test_corner_fallback_rejects_rectangles_noise_and_ambiguous_tips():
    frame = np.zeros((480, 640, 3), np.uint8)
    color = (95, 112, 160)
    cv2.rectangle(frame, (605, 390), (639, 479), color, -1)
    assert upright_tip(frame) is None
    frame.fill(0)
    cv2.circle(frame, (630, 472), 6, color, -1)
    assert upright_tip(frame) is None
    for x in (8, 631):
        cv2.line(frame, (x, 420), (x, 480), color, 42)
    assert upright_tip(frame) is None
