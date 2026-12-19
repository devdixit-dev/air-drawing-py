import math

import cv2
import numpy as np

from canvas import FOOTER, HEADER, TEXT, Canvas

SIZE = (640, 480)
MS = 1_000_000


def test_starts_in_move_and_preview_leaves_no_ink():
    c = Canvas()
    c.update((0, 0, 0), 0, SIZE)
    p = c.update((0.5, 0.5, 0), 20 * MS, SIZE)
    x, y = p.pixel
    assert c.preview(p, 30)[HEADER + y, x].any()
    assert not c.drawing and not c.ink.any()


def test_draw_toolbar_disables_capture_controls_until_move():
    c = Canvas()
    c.update(None, 0, SIZE)
    c.preview(None, None)
    buttons = {action: (x, y) for x, y, _, _, action in c.buttons}
    c.handle_key(32)
    c.preview(None, None)
    assert {button[-1] for button in c.buttons} == {"draw", "clear", "settings"}
    for action in ("photo", "record"):
        x, y = buttons[action]
        c.click(cv2.EVENT_LBUTTONUP, x + 5, y + 5, 0, None)
        assert c.clicked is None
    c.handle_key(32)
    c.preview(None, None)
    assert {button[-1] for button in c.buttons} == set(buttons)


def test_two_circles_separated_by_move_mode():
    c = Canvas()
    time = 0
    for center in (0.25, 0.75):
        for _ in range(20):
            time += 20 * MS
            c.update((center + 0.1, 0.5, 0), time, SIZE)
        c.handle_key(ord(" "))
        for i in range(80):
            time += 20 * MS
            angle = i * math.pi / 36
            thumb = (center + 0.1 * math.cos(angle), 0.5 + 0.133 * math.sin(angle), 0)
            c.update(thumb, time, SIZE)
        c.handle_key(ord(" "))
    assert c.ink[:, :240].any() and c.ink[:, 400:].any()
    assert not c.ink[:, 240:400].any()


def test_clear_erases_ink_and_resets_active_stroke():
    c = Canvas()
    c.handle_key(32)
    c.update((0, 0, 0), 0, SIZE)
    c.update((0.5, 0.5, 0), 40 * MS, SIZE)
    assert c.ink.any()
    c.handle_key(ord("C"))
    point = c.update((1, 1, 0), 80 * MS, SIZE)
    c.preview(point, None)
    assert c.drawing and not c.ink.any()


def test_loss_removes_cursor_and_does_not_connect_on_return():
    c = Canvas()
    c.handle_key(32)
    c.update((0.1, 0.1, 0), 0, SIZE)
    lost = c.update(None, 30 * MS, SIZE)
    preview = c.preview(lost, 30)
    assert not preview[HEADER + 48, 64].any()
    assert preview[HEADER + 210 : HEADER + 270].any()
    c.update((0.9, 0.9, 0), 60 * MS, SIZE)
    assert not c.ink.any()
    c.update((1, 1, 0), 90 * MS, SIZE)
    assert c.ink.any()


def test_long_gap_and_detector_changes_start_separate_strokes():
    c = Canvas()
    c.handle_key(32)
    c.update((0, 0, 0), 0, SIZE)
    fresh = c.update((1, 1, 0), 201 * MS, SIZE)
    assert fresh.pixel == (639, 479)
    assert fresh.speed is None and not c.ink.any()
    estimate = (0.2, 0.5, None)
    p = c.update(estimate, 240 * MS, SIZE)
    assert p.z is None and p.speed is None and not c.ink.any()
    c.preview(p, 30, np.zeros_like(c.ink), estimate)
    c.update((0.3, 0.5, None), 270 * MS, SIZE)
    assert c.ink.any()
    before = c.ink.copy()
    p = c.update((1, 1, 0.1), 300 * MS, SIZE)
    assert p.speed is None and p.z == 0.1
    np.testing.assert_array_equal(c.ink, before)
    switched = c.update((0.1, 0.2, 0), 330 * MS, SIZE, restart=True)
    assert switched.pixel == (64, 96) and switched.speed is None
    np.testing.assert_array_equal(c.ink, before)


def test_resize_recreates_ink_and_resets_motion():
    c = Canvas()
    c.handle_key(32)
    c.update((0, 0, 0), 0, SIZE)
    c.update((0.5, 0.5, 0), 30 * MS, SIZE)
    assert np.count_nonzero(c.ink)
    point = c.update((1, 1, 0), 60 * MS, (320, 240))
    assert c.ink.shape == (240, 320, 3)
    assert not c.ink.any() and point.speed is None
    assert point.pixel == (319, 239)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    thumb = (1, 1, 0)
    point = c.update(thumb, 90 * MS, (1920, 1080))
    view = c.preview(point, 30, frame, thumb)
    assert view.shape == (HEADER + 540 + FOOTER, 960, 3)
    np.testing.assert_array_equal(view[HEADER + 539, 959], TEXT)
    assert not frame.any() and not c.ink.any()


def test_screen_recording_hides_and_preserves_canvas_and_toolbar_works():
    c = Canvas()
    c.handle_key(32)
    camera = np.full((480, 640, 3), (15, 23, 45), dtype=np.uint8)
    c.update((0.1, 0.1, 0), 0, SIZE)
    point = c.update((0.6, 0.6, 0), 40 * MS, SIZE)
    ink = c.ink.copy()
    assert ink.any()
    assert not np.array_equal(c.preview(point, 30, camera)[HEADER:-FOOTER], camera)
    for status in ("Choose screen", "REC 00:01", "Finishing"):
        point = c.update((0.9, 0.9, 0), 60 * MS, SIZE, paused=True)
        view = c.preview(point, 30, camera, recording=status)
        np.testing.assert_array_equal(view[HEADER:-FOOTER], camera)
    np.testing.assert_array_equal(c.ink, ink)
    assert c.anchor is None

    for left, top, right, bottom, action in c.buttons:
        c.click(cv2.EVENT_LBUTTONUP, (left + right) // 2, (top + bottom) // 2, 0, None)
        assert c.clicked == action


def test_draw_edge_assist_does_not_change_move_or_draw_on_mode_switch():
    c = Canvas()
    thumb = (0.96, 0.87, -0.2)
    assert c.update(thumb, 0, SIZE).pixel == (613, 417)
    c.handle_key(32)
    assert c.update(thumb, 30 * MS, SIZE).pixel == (639, 479)
    assert not c.ink.any()
    c.handle_key(32)
    assert c.update(thumb, 60 * MS, SIZE).pixel == (613, 417)
    c.handle_key(32)
    assert c.update((0.5, 0.5, 0), 90 * MS, SIZE).pixel == (320, 240)
