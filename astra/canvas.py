"""Persistent ink and a separate, disposable desktop preview."""

from typing import TYPE_CHECKING

import cv2
import numpy as np

from annotations import draw_hands
from motion import Motion, MotionTracker, Thumb, drawing_point
from shortcuts import DRAW_ACTIONS

if TYPE_CHECKING:
    from tracker import Hand

INK = (189, 229, 62)
MOVE = (91, 192, 255)
TEXT = (242, 244, 243)
MUTED = (174, 167, 157)
BAR = (29, 25, 22)
FONT = cv2.FONT_HERSHEY_DUPLEX
HEADER = 48
FOOTER = 84
RED = (132, 144, 255)


def label(image, text, x, y, color=TEXT, scale=0.5, *, center=False):
    if center:
        x -= cv2.getTextSize(text, FONT, scale, 1)[0][0] // 2
    cv2.putText(image, text, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def marker(image, pixel, accent):
    cv2.circle(image, pixel, 10, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.circle(image, pixel, 10, accent, 2, cv2.LINE_AA)
    cv2.circle(image, pixel, 3, TEXT, -1, cv2.LINE_AA)


class Canvas:
    def __init__(self):
        self.drawing = False
        self.show_camera = True
        self.clicked = None
        self.buttons = []
        self.ink: np.ndarray | None = None
        self.anchor: tuple[int, int] | None = None
        self.motion: MotionTracker | None = None

    def action_enabled(self, action):
        return not self.drawing or action in DRAW_ACTIONS

    def handle_key(self, key: int) -> bool:
        """Return False to exit, even if tracking is currently missing."""
        if key in (27, ord("q"), ord("Q")):
            return False
        if key == ord(" "):
            self.drawing = not self.drawing
            # Don't smooth across the change in pen reach at the borders.
            self.motion = None
            self.anchor = None
        elif key in (ord("v"), ord("V")):
            self.show_camera = not self.show_camera
        elif key in (ord("c"), ord("C")):
            if self.ink is not None:
                self.ink.fill(0)
            self.anchor = None
        return True

    def update(
        self,
        thumb: Thumb | None,
        now_ns: int,
        size: tuple[int, int],
        *,
        restart=False,
        paused=False,
    ) -> Motion | None:
        width, height = size
        if self.ink is None or self.ink.shape[:2] != (height, width):
            self.ink = np.zeros((height, width, 3), dtype=np.uint8)
            restart = True
        if restart or self.motion is None:
            self.motion = MotionTracker(width, height)
            self.anchor = None
        if self.drawing and thumb is not None:
            thumb = drawing_point(thumb)
        point = self.motion.update(thumb, now_ns)
        if point is None or not self.drawing or paused:
            self.anchor = None
        else:
            # A missing speed marks the first sample of a new motion sequence.
            if self.anchor is not None and point.speed is not None:
                cv2.line(self.ink, self.anchor, point.pixel, INK, 4, cv2.LINE_AA)
            self.anchor = point.pixel
        return point

    def toolbar(self, view, y, recording, status, notice):
        width = view.shape[1]
        self.buttons = []
        if notice:
            status = notice
        color = INK if notice else TEXT
        label(view, status, 16, y + 23, color, 0.46)
        if recording:
            label(view, recording, width // 2, y + 23, RED, 0.47, center=True)
        preview = "Hide video" if self.show_camera else "Show video"
        label(view, "V  " + preview, width - 194, y + 23, MUTED, 0.43)
        label(view, "Q  Quit", width - 67, y + 23, MUTED, 0.43)
        record = "Cancel" if recording == "Choose screen" else "Stop"
        buttons = [
            ("P", "Photo", "photo"),
            ("R", record if recording else "Record", "record"),
            ("Space", "Move" if self.drawing else "Draw", "draw"),
            ("C", "Clear", "clear"),
            ("S", "Settings", "settings"),
        ]
        for i, (key, title, action) in enumerate(buttons):
            left = 10 + i * (width - 14) // len(buttons)
            right = 4 + (i + 1) * (width - 14) // len(buttons)
            top, bottom = y + 36, y + 73
            enabled = self.action_enabled(action)
            if enabled:
                self.buttons.append((left, top, right, bottom, action))
            fill = (53, 47, 42)
            if not enabled:
                fill = (38, 34, 31)
            elif recording and action == "record":
                fill = (55, 46, 115)
            cv2.rectangle(view, (left, top), (right, bottom), fill, -1)
            hint = RED if action == "record" else INK
            label(
                view, key, left + 9, top + 24, hint if enabled else MUTED, 0.43
            )
            label(
                view, title, left + (58 if key == "Space" else 29), top + 24,
                TEXT if enabled else MUTED, 0.46
            )

    def click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONUP:
            for left, top, right, bottom, action in self.buttons:
                if left <= x <= right and top <= y <= bottom:
                    self.clicked = action
                    break

    def preview(
        self,
        point: Motion | None,
        fps: float | None,
        frame: np.ndarray | None = None,
        thumb: Thumb | None = None,
        hands: tuple["Hand", ...] = (),
        notice: str | None = None,
        recording: str = "",
    ) -> np.ndarray:
        if self.ink is None:
            raise RuntimeError("Update the canvas before rendering")
        ink_h, ink_w = self.ink.shape[:2]
        scale = min(1.0, 960 / ink_w, 600 / ink_h)
        w, h = max(1, round(ink_w * scale)), max(1, round(ink_h * scale))
        width = max(640, w)
        left = (width - w) // 2
        view = np.empty((HEADER + h + FOOTER, width, 3), np.uint8)
        cv2.rectangle(view, (0, 0), (width - 1, len(view) - 1), BAR, -1)
        area = view[HEADER : HEADER + h, left : left + w]
        camera_visible = self.show_camera and frame is not None
        if camera_visible:
            cv2.resize(frame, (w, h), dst=area, interpolation=cv2.INTER_AREA)
        else:
            area.fill(0)
        # The camera buffer never receives ink, labels, the cursor or controls.
        if not recording:
            ink = cv2.resize(self.ink, (w, h), interpolation=cv2.INTER_AREA)
            cv2.copyTo(ink, cv2.cvtColor(ink, cv2.COLOR_BGR2GRAY), area)

        accent = INK if self.drawing and not recording else MOVE
        mode = "DRAW" if self.drawing else "MOVE"
        if recording and self.drawing:
            mode = "PAUSED"
        cv2.circle(view, (22, 24), 5, accent, -1, cv2.LINE_AA)
        label(view, mode, 37, 30, accent, 0.52)
        if fps is not None:
            label(view, f"{fps:.1f} fps", width - 58, 30, MUTED, center=True)

        status = "Show your thumb"
        if point is not None:
            if point.direction is not None:
                label(view, point.direction, width // 2 - 133, 30, center=True)
            if point.speed is not None:
                label(view, f"{point.speed:.0f} px/s", width // 2, 30, center=True)
            depth = "Estimated tip" if point.z is None else f"z {point.z:+.3f}"
            label(view, depth, width // 2 + 127, 30, center=True)
            status = "Tip estimate" if point.z is None else "Thumb detected"
            if not recording:
                x = round(point.x * (w - 1) / max(1, ink_w - 1))
                y = round(point.y * (h - 1) / max(1, ink_h - 1))
                if camera_visible and hands:
                    count = draw_hands(area, hands, (x, y))
                    status = f"{len(hands)} hand{'s' if len(hands) > 1 else ''} / {count} tips"
                marker(area, (x, y), accent)
        elif not camera_visible and not recording:
            label(
                area, status, w // 2, h // 2 + 6, TEXT, min(0.68, w / 310), center=True
            )
        if recording:
            status = "Canvas paused"
        self.toolbar(view, HEADER + h, recording, status, notice)
        return view
