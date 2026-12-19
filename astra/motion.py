"""Turn normalized thumb landmarks into motion on a pixel grid."""

from dataclasses import dataclass
from math import atan2, degrees, hypot

# A silhouette estimate has no wrist landmark and therefore no depth.
Thumb = tuple[float, float, float | None]
MAX_GAP_NS = 200_000_000
DIRECTIONS = (
    "Right",
    "Down-right",
    "Down",
    "Down-left",
    "Left",
    "Up-left",
    "Up",
    "Up-right",
)


def project(thumb: Thumb, width: int, height: int) -> tuple[float, float]:
    """Map a normalized detection to the visible pixel bounds."""
    u, v, _ = thumb
    return min(1, max(0, u)) * (width - 1), min(1, max(0, v)) * (height - 1)


def drawing_point(thumb: Thumb) -> Thumb:
    """Extend the pen's reach at the edges without moving camera landmarks."""
    x, y, z = thumb

    def edge(distance: float, band: float, margin: float) -> float:
        # Leave the center unchanged. The extra reach grows smoothly from
        # zero at the start of the band to the full margin at the border.
        if distance >= band:
            return distance
        progress = (band - distance) / (band - margin)
        return max(0.0, distance - margin * progress**2)

    # An upright thumb needs more room for its base at the bottom.
    x = edge(x, 0.10, 0.05) if x < 0.5 else 1 - edge(1 - x, 0.10, 0.05)
    y = edge(y, 0.15, 0.06) if y < 0.5 else 1 - edge(1 - y, 0.30, 0.14)
    return x, y, z


@dataclass(frozen=True)
class Motion:
    x: float
    y: float
    z: float | None
    speed: float | None = None
    direction: str | None = None

    @property
    def pixel(self) -> tuple[int, int]:
        return round(self.x), round(self.y)


class MotionTracker:
    def __init__(self, width: int, height: int, weight: float = 0.35):
        if not 0 < weight <= 1:
            raise ValueError("Smoothing weight must be in (0, 1]")
        self.width, self.height = width, height
        self.weight = weight
        self.previous: tuple[float, float, int] | None = None
        self.estimated = False

    def update(self, thumb: Thumb | None, now_ns: int) -> Motion | None:
        if thumb is None:
            self.previous = None
            return None

        x, y = project(thumb, self.width, self.height)
        speed = direction = None
        # The two detectors locate slightly different parts of the fingertip.
        # Start a fresh stroke when switching, just as after tracking loss.
        estimated = thumb[2] is None
        if self.previous is not None and estimated == self.estimated:
            old_x, old_y, last_ns = self.previous
            elapsed = now_ns - last_ns
            if 0 < elapsed <= MAX_GAP_NS:
                x = old_x + self.weight * (x - old_x)
                y = old_y + self.weight * (y - old_y)
                dx, dy = x - old_x, y - old_y
                distance = hypot(dx, dy)
                speed = distance * 1e9 / elapsed
                # Image coordinates increase downwards, so angles run clockwise.
                sector = int((degrees(atan2(dy, dx)) + 22.5) // 45) % 8
                direction = "Still" if distance < 2 else DIRECTIONS[sector]

        self.previous = x, y, now_ns
        self.estimated = estimated
        return Motion(x, y, thumb[2], speed, direction)
