"""Recognise a single deliberate thumb-to-finger pinch on either hand."""

from math import hypot
from typing import TYPE_CHECKING

from shortcuts import DEFAULTS, DRAW_ACTIONS

if TYPE_CHECKING:
    from tracker import Hand

CLOSE_RATIO = 0.28
OPEN_RATIO = 0.48
HOLD_NS = 90_000_000
MAX_INTERVAL_NS = 250_000_000


def closest_finger(hand: "Hand", width: int, height: int):
    """Scale the tip gap by palm size so distance from the camera matters less."""

    def distance(a, b):
        return hypot((a[0] - b[0]) * width, (a[1] - b[1]) * height)

    palm = max(
        distance(hand.wrist, hand.middle_base),
        distance(hand.index_base, hand.pinky_base),
    )
    thumb = hand.tips["Thumb"]
    if palm < 12 or not (0 <= thumb[0] <= 1 and 0 <= thumb[1] <= 1):
        return None
    return min(
        (
            (distance(thumb, tip) / palm, name)
            for name, tip in hand.tips.items()
            if name in DEFAULTS and 0 <= tip[0] <= 1 and 0 <= tip[1] <= 1
        ),
        default=None,
    )


class PinchShutter:
    def __init__(self):
        self.latched = False
        self.pinch_since = {}
        self.release_since = None
        self.last_ns = None

    def update(
        self,
        hands: tuple["Hand", ...],
        size: tuple[int, int],
        now_ns: int,
        bindings=None,
        *,
        drawing=False,
    ) -> str | None:
        """Return one action and require release before accepting any other."""
        if bindings is None:
            bindings = DEFAULTS
        if (
            self.last_ns is not None
            and not 0 < now_ns - self.last_ns <= MAX_INTERVAL_NS
        ):
            self.pinch_since.clear()
            self.release_since = None
        self.last_ns = now_ns
        gaps = [(hand.side, closest_finger(hand, *size)) for hand in hands]
        if self.latched:
            if not gaps or any(
                pair is None or pair[0] < OPEN_RATIO for _, pair in gaps
            ):
                self.release_since = None
            elif self.release_since is None:
                self.release_since = now_ns
            elif now_ns - self.release_since >= HOLD_NS:
                self.latched = False
                self.release_since = None
            return None

        self.pinch_since = {
            (side, pair[1]): self.pinch_since.get((side, pair[1]), now_ns)
            for side, pair in gaps
            if pair is not None and pair[0] <= CLOSE_RATIO
        }
        for (_, finger), start in self.pinch_since.items():
            action = bindings[finger]
            if action == "off":
                continue
            # Consume a blocked pinch immediately, even if the user switches
            # to Move before the normal hold timer would have elapsed.
            if drawing and action not in DRAW_ACTIONS:
                self.latched = True
                self.pinch_since = {}
                return None
            hold = HOLD_NS if action == "photo" else 350_000_000
            if now_ns - start >= hold:
                self.latched = True
                self.pinch_since = {}
                return action
        return None
