"""Conservative 2D fallback for a raised thumb entering from below."""

import cv2
import numpy as np

from motion import Thumb


def _span(row: np.ndarray, x: int) -> tuple[int, float]:
    """Width and center of the foreground run crossing x."""
    if not row[x]:
        return 0, float(x)
    before = np.flatnonzero(row[:x] == 0)
    after = np.flatnonzero(row[x:] == 0)
    left = int(before[-1]) + 1 if before.size else 0
    right = x + int(after[0]) if after.size else len(row)
    return right - left, (left + right - 1) / 2


def _tip(mask: np.ndarray, contour: np.ndarray) -> tuple[float, float] | None:
    height, width = mask.shape
    left, top, w, h = cv2.boundingRect(contour)
    # Restrict the search to a substantial shape emerging near the bottom.
    if top < 2 or top + h < 0.8 * height or h < 0.24 * height:
        return None
    if left == 0 or left + w == width or w < 0.04 * height:
        return None

    # Follow the shaft down from its highest point. A thumb can lean slightly
    # and broaden into a fist, so measure only the upper half of the shape.
    peak = contour[contour[:, 0, 1] == top, 0, 0]
    x = float(np.mean(peak))
    spans = []
    for fraction in (0.16, 0.33, 0.50):
        row = mask[top + round(h * fraction)]
        breadth, x = _span(row, round(x))
        if not 0.04 * height <= breadth <= min(0.25 * height, 0.52 * h):
            return None
        spans.append((breadth, x))

    widths, centers = zip(*spans)
    if min(widths) < 0.6 * max(widths) or abs(centers[-1] - centers[0]) > max(widths):
        return None

    # A rounded end narrows near the apex. Reject straight-edged objects.
    diameter = widths[0]
    cap = mask[top + max(1, round(0.06 * diameter))]
    cap_width, tip_x = _span(cap, round(centers[0]))
    if not 0 < cap_width < 0.88 * diameter:
        return None
    return tip_x, top + 0.15 * diameter


def upright_tip(frame: np.ndarray) -> Thumb | None:
    """Estimate one unambiguous upright tip, with no invented depth value."""
    height, width = frame.shape[:2]
    if min(height, width) < 32:
        return None
    if max(height, width) > 400:
        scale = 400 / max(height, width)
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = frame.shape[:2]
    # Separate chroma from brightness, then close small gaps from camera noise.
    ycrcb = cv2.cvtColor(cv2.blur(frame, (3, 3)), cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (20, 134, 75), (248, 185, 132))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = [tip for c in contours if (tip := _tip(mask, c)) is not None]
    if len(candidates) != 1:
        return None
    x, y = candidates[0]
    return x / (width - 1), y / (height - 1), None
