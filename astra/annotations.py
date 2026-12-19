"""Place fingertip names on the camera panel without changing the source frame."""

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from tracker import Hand

DARK = (28, 23, 20)
AQUA = (193, 239, 74)
GOLD = (93, 203, 255)
FONT = cv2.FONT_HERSHEY_DUPLEX


def _place_label(pixel, size, bounds, occupied, above):
    """Find a nearby text box that avoids the other labels and fingertip dots."""
    x, y = pixel
    w, h = size
    width, height = bounds
    best = None
    for row in range(5):
        offset = 14 + h // 2 + row * (h + 3)
        vertical = -offset if above else offset
        for dx, dy in (
            (0, vertical),
            (0, -vertical),
            (-w // 2 - offset, 0),
            (w // 2 + offset, 0),
            (-w, vertical),
            (w, vertical),
            (-w, -vertical),
            (w, -vertical),
        ):
            left = max(0, min(x + dx - w // 2, width - w))
            top = max(0, min(y + dy - h // 2, height - h))
            right, bottom = left + w, top + h
            box = left, top, right, bottom
            overlap = sum(
                max(0, min(right, r + 2) - max(left, l - 2))
                * max(0, min(bottom, b + 2) - max(top, t - 2))
                for l, t, r, b in occupied
            )
            if not overlap:
                return box
            if best is None or overlap < best[0]:
                best = overlap, box
    return best[1]


def draw_hands(
    camera: np.ndarray, hands: tuple["Hand", ...], cursor: tuple[int, int]
) -> int:
    """Draw the in-frame landmarks, returning the number of labelled tips."""
    h, w = camera.shape[:2]
    scale = 0.43 if w >= 500 else 0.35
    labels = []
    wrists = []
    for index, hand in enumerate(hands):
        side = hand.side
        if len(hands) == 2 and hands[0].side == hands[1].side:
            side = f"{side} {index + 1}"
            color = (AQUA, GOLD)[index]
        else:
            color = GOLD if side == "Right" else AQUA
        wx, wy = hand.wrist
        wrist = round(wx * (w - 1)), round(wy * (h - 1))
        wrists.append((side, wrist, color, wy < 0.5))
        for name, (x, y, _) in hand.tips.items():
            if 0 <= x <= 1 and 0 <= y <= 1:
                pixel = round(x * (w - 1)), round(y * (h - 1))
                labels.append((name, pixel, color, y < wy))

    occupied = [(x - 8, y - 8, x + 8, y + 8) for _, (x, y), *_ in labels]
    cx, cy = cursor
    occupied.append((cx - 13, cy - 13, cx + 13, cy + 13))
    for i, (name, pixel, color, above) in enumerate(labels + wrists):
        (tw, th), base = cv2.getTextSize(name, FONT, scale, 1)
        box = _place_label(pixel, (tw + 10, th + base + 6), (w, h), occupied, above)
        occupied.append(box)
        left, top, right, bottom = box
        x, y = pixel
        endpoint = min(right, max(left, x)), min(bottom, max(top, y))
        cv2.line(camera, pixel, endpoint, DARK, 3, cv2.LINE_AA)
        cv2.line(camera, pixel, endpoint, color, 1, cv2.LINE_AA)
        background, ink = (DARK, color) if i < len(labels) else (color, DARK)
        cv2.rectangle(camera, (left, top), (right, bottom), background, -1)
        cv2.putText(
            camera, name, (left + 5, top + th + 3), FONT, scale, ink, 1, cv2.LINE_AA
        )
    for _, pixel, color, _ in labels:
        cv2.circle(camera, pixel, 5, DARK, 4, cv2.LINE_AA)
        cv2.circle(camera, pixel, 5, color, -1, cv2.LINE_AA)
    return len(labels)
