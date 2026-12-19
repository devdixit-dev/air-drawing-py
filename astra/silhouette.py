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
    # A thumb approaching a bottom corner can lose both its base and one
    # side. Require the visible part to have a rounded cap and a shaft.
    side_clipped = left == 0 or left + w == width
    bottom_clipped = top + h >= height - 2
    cropped = bottom_clipped or side_clipped
    min_height = 0.10 if cropped else 0.24
    min_width = max(5, (0.02 if side_clipped else 0.04) * height)
    if top + h < 0.8 * height or h < min_height * height or w < min_width:
        return None

    # Follow the shaft down from its highest point. A thumb can lean slightly
    # and broaden into a fist, so measure only the upper half of the shape.
    peak = contour[contour[:, 0, 1] == top, 0, 0]
    peak_x = x = float(np.mean(peak))
    max_width = min(0.25 * height, (0.80 if cropped else 0.52) * h)
    spans = []
    for fraction in (0.17, 0.28, 0.40):
        row = mask[top + round(h * fraction)]
        breadth, x = _span(row, round(x))
        if not min_width <= breadth <= max_width:
            return None
        spans.append((breadth, x))

    widths, centers = zip(*spans)
    # A shaft leaning in from a side can be much narrower at its cut end.
    min_ratio = 0.42 if side_clipped else 0.55
    if (
        min(widths) < min_ratio * max(widths)
        or abs(centers[-1] - centers[0]) > max(widths)
    ):
        return None

    # A rounded end narrows near the apex. Reject straight-edged objects.
    diameter = widths[0]
    cap = mask[top + (0 if top == 0 else max(1, round(0.06 * diameter)))]
    cap_width, tip_x = _span(cap, round(peak_x))
    if not 0 < cap_width < 0.88 * diameter:
        return None
    if side_clipped:
        # The midpoint of a sliced shaft is biased away from the border.
        tip_x = peak_x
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
