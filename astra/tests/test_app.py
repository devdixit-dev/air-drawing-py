from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import app
import controls
import photo_storage
from canvas import HEADER, TEXT
from shortcuts import DEFAULTS
from shutter import PinchShutter
from tracker import FINGER_TIPS, Hand


@pytest.fixture
def desktop(monkeypatch, tmp_path):
    monkeypatch.setattr(controls, "load_settings", DEFAULTS.copy)
    camera, tracker, ui = Mock(), Mock(), Mock(spec=app.cv2)
    ui.flip = app.cv2.flip
    camera.isOpened.return_value = True
    camera.read.return_value = True, np.full((480, 640, 3), 255, np.uint8)
    tracker.detect.return_value = None
    tracker.primary_changed = False
    tracker.hands = ()
    ui.VideoCapture.return_value = camera
    ui.waitKey.return_value = -1
    ui.getWindowProperty.return_value = 1
    ui.error = app.cv2.error
    monkeypatch.setattr(app, "cv2", ui)
    monkeypatch.setattr(app, "copy_photo", Mock())
    monkeypatch.setattr(photo_storage, "CAPTURE_DIR", tmp_path / "captured_images")
    monkeypatch.setattr(app, "ThumbTracker", lambda: tracker)
    ticks = count(step=10_000_000)
    monkeypatch.setattr(app, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks)))
    yield camera, tracker, ui
    camera.release.assert_called_once()
    tracker.close.assert_called_once()
    ui.destroyAllWindows.assert_called_once()


def test_controls_during_loss_and_quit(desktop):
    camera, tracker, ui = desktop
    source = camera.read.return_value[1]
    source[:, :80] = (12, 45, 78)
    tracker.detect.side_effect = [None, (0.1, 0.1, 0), (0.3, 0.1, 0), None, None]
    ui.waitKey.side_effect = [32, -1, -1, ord("c"), ord("q")]
    stats = app.run()
    assert (stats.frames, stats.detected) == (5, 2)
    previews = [call.args[1] for call in ui.imshow.call_args_list]
    # Inference and the preview use the same mirror, including during loss.
    mirrored = source[:, ::-1]
    np.testing.assert_array_equal(tracker.detect.call_args.args[0], mirrored)
    for index in (0, 4):
        np.testing.assert_array_equal(previews[index][HEADER : HEADER + 480], mirrored)
    # Ink survives loss on the same camera view. Clearing restores the clean feed.
    # At y=0.10, Draw mode extends the pen toward the top edge.
    np.testing.assert_array_equal(previews[2][HEADER + 39, 109], TEXT)
    assert not np.array_equal(previews[3][HEADER : HEADER + 480], mirrored)
    np.testing.assert_array_equal(source[:, 0, :], np.tile((12, 45, 78), (480, 1)))


def test_toggle_preview_during_loss_then_escape(desktop):
    _, _, ui = desktop
    ui.waitKey.side_effect = [ord("v"), ord("V"), 27]
    assert app.run().frames == 3
    views = [call.args[1] for call in ui.imshow.call_args_list]
    assert [view.shape[1] for view in views] == [640, 640, 640]
    np.testing.assert_array_equal(views[0], views[2])
    assert views[0][HEADER + 10, 10].all()
    assert not views[1][HEADER + 10, 10].any()


def test_ten_finger_labels_and_window_close(desktop, monkeypatch):
    camera, tracker, ui = desktop
    frame = camera.read.return_value[1]
    hands = []
    for side, x in (("Right", 0.75), ("Left", 0.25)):
        tips = {
            name: (x + (i - 2) * 0.08, 0.2, 0) for i, name in enumerate(FINGER_TIPS)
        }
        hands.append(
            Hand(side, (x, 0.75), tips, (x - 0.08, 0.5), (x, 0.5), (x + 0.08, 0.5))
        )
    tracker.hands = tuple(hands)
    tracker.detect.return_value = hands[0].tips["Thumb"]
    drawn = []
    put_text = cv2.putText

    def capture_text(image, text, *args):
        drawn.append(text)
        return put_text(image, text, *args)

    monkeypatch.setattr(cv2, "putText", capture_text)
    ui.getWindowProperty.side_effect = [1, 0]
    assert app.run().frames == 2
    assert drawn.count("2 hands / 10 tips") == 2
    assert drawn.count("Left") == drawn.count("Right") == 2
    for name in FINGER_TIPS:
        assert drawn.count(name) == 4
    assert np.all(frame == 255)
    view = ui.imshow.call_args.args[1]
    for hand in hands:
        for x, y, _ in hand.tips.values():
            row, col = HEADER + round(y * 479), round(x * 639)
            assert np.any(view[row - 10 : row + 11, col - 10 : col + 11] != 255)


def test_capture_failure_releases_everything(desktop):
    camera, _, _ = desktop
    camera.read.return_value = False, None
    with pytest.raises(RuntimeError, match="disconnected"):
        app.run()


def test_timed_run_measures_processed_frames_and_coverage(desktop, monkeypatch):
    _, tracker, _ = desktop
    tracker.detect.side_effect = [None, (0.3, 0.5, 0.2)]
    ticks = iter([0, 100_000_000, 500_000_000, 900_000_000, 1_000_000_000])
    monkeypatch.setattr(app, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks)))
    stats = app.run(seconds=1)
    assert stats == app.RunStats(2, 1, 1.0)
    assert "2.0 fps" in str(stats) and "50.0%" in str(stats)


def gesture(side, gap):
    x = 0.3 if side == "Left" else 0.65
    tips = {"Thumb": (x, 0.35, 0), "Index": (x + gap, 0.35, 0)}
    return Hand(side, (x, 0.8), tips, (x - 0.1, 0.5), (x, 0.5), (x + 0.1, 0.5))


def test_pinch_requires_same_hand_contact_and_release():
    shutter = PinchShutter()
    left = gesture("Left", 0.02)
    right = gesture("Right", 0.01)
    open_hand = gesture("Right", 0.19)

    def trigger(ms, *hands):
        return shutter.update(hands, (640, 480), ms * 1_000_000)

    assert not trigger(0, left)
    assert not trigger(100, right)  # Different hand, no continuous pinch.
    assert not trigger(150)
    assert not trigger(200, left)
    assert not trigger(600, left)  # Stale sample.
    assert trigger(700, left, open_hand)
    assert not trigger(800, left, right)
    assert not trigger(900)
    assert not trigger(1000, left)
    assert not trigger(1100, gesture("Left", 0.08))  # Between thresholds.
    assert not trigger(1200, left)
    assert not trigger(1300, open_hand)
    assert not trigger(1400, open_hand)
    assert not trigger(1500, left, right)
    assert trigger(1600, right, left)
    assert not trigger(1700, right, left)


def test_photo_is_clean_mirrored_and_clipboard_failure_is_nonfatal(
    desktop, monkeypatch
):
    camera, tracker, ui = desktop
    source = camera.read.return_value[1]
    source[:, :60] = (10, 20, 30)
    closed, released = gesture("Right", 0.01), gesture("Right", 0.19)
    poses = iter([closed, closed, closed, released, released, closed, closed])
    ticks = count(step=50_000_000)
    monkeypatch.setattr(app, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks)))

    def detect(frame, now):
        hand = next(poses)
        tracker.hands = (hand,)
        return hand.tips["Thumb"]

    tracker.detect.side_effect = detect
    app.copy_photo.side_effect = [None, OSError("Unavailable")]
    ui.waitKey.side_effect = [-1, -1, -1, ord("v"), -1, -1, 27]
    messages = []
    original = cv2.putText

    def record(image, text, *args):
        messages.append(text)
        return original(image, text, *args)

    monkeypatch.setattr(cv2, "putText", record)
    assert app.run().frames == 7
    assert app.copy_photo.call_count == 2
    for call in app.copy_photo.call_args_list:
        np.testing.assert_array_equal(call.args[0], source[:, ::-1])
    assert "Saved and copied" in messages and "Saved - copy failed" in messages
    photos = list(photo_storage.CAPTURE_DIR.glob("photo_*.png"))
    assert len(photos) == 2
    for photo in photos:
        np.testing.assert_array_equal(cv2.imread(str(photo)), source[:, ::-1])


def test_draw_blocks_capture_until_released_in_move(desktop, monkeypatch):
    _, tracker, ui = desktop
    closed, released = gesture("Right", 0.01), gesture("Right", 0.19)
    poses = iter([released, closed, closed, closed, closed, closed,
                  released, released, closed, closed])
    ticks = count(step=50_000_000)
    monkeypatch.setattr(app, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks)))
    record = Mock()
    monkeypatch.setattr(controls.Controls, "toggle_recording", record)

    def detect(frame, now):
        hand = next(poses)
        tracker.hands = (hand,)
        return hand.tips["Thumb"]

    tracker.detect.side_effect = detect
    keys = iter([32, ord("p"), ord("r"), 32, -1, -1, -1, -1, -1, 27])

    def wait_key(delay):
        key = next(keys)
        if key != 27:
            app.copy_photo.assert_not_called()
            assert not photo_storage.CAPTURE_DIR.exists()
        return key

    ui.waitKey.side_effect = wait_key
    assert app.run().frames == 10
    record.assert_not_called()
    app.copy_photo.assert_called_once()
    assert len(list(photo_storage.CAPTURE_DIR.glob("*.png"))) == 1


def test_save_failure_preserves_existing_file_and_still_copies(monkeypatch, tmp_path):
    blocked = tmp_path / "captured_images"
    blocked.write_bytes(b"existing file")
    monkeypatch.setattr(photo_storage, "CAPTURE_DIR", blocked)
    copy = Mock()
    monkeypatch.setattr(app, "copy_photo", copy)
    frame = np.zeros((20, 20, 3), np.uint8)
    assert app.capture_photo(frame) == "Copied - save failed"
    copy.assert_called_once_with(frame)
    copy.side_effect = OSError("Clipboard unavailable")
    assert app.capture_photo(frame) == "Save and copy failed"
    assert blocked.read_bytes() == b"existing file"


def test_x11_only_qt_window_restores_wayland_environment(tmp_path, monkeypatch):
    import os

    plugins = tmp_path / "platforms"
    plugins.mkdir()
    (plugins / "libqxcb.so").touch()
    monkeypatch.setenv("QT_QPA_PLATFORM_PLUGIN_PATH", str(tmp_path))
    monkeypatch.setenv("DISPLAY", ":77")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.setattr(cv2, "currentUIFramework", lambda: "QT")
    sessions = []
    monkeypatch.setattr(
        cv2, "namedWindow", lambda name: sessions.append(os.getenv("XDG_SESSION_TYPE"))
    )
    app.open_window()
    assert os.environ["XDG_SESSION_TYPE"] == "wayland"
    monkeypatch.setenv("QT_QPA_PLATFORM", "wayland")
    app.open_window()
    assert sessions == [None, "wayland"]
