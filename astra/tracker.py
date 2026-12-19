"""Two-hand MediaPipe inference with a stable drawing thumb."""

from dataclasses import dataclass
from math import dist
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from motion import Thumb
from silhouette import upright_tip

MODEL = Path(__file__).resolve().with_name("hand_landmarker.task")
FINGER_TIPS = {"Thumb": 4, "Index": 8, "Middle": 12, "Ring": 16, "Pinky": 20}
MIRRORED_SIDE = {"Right": "Left", "Left": "Right"}


@dataclass(frozen=True)
class Hand:
    side: str
    wrist: tuple[float, float]
    tips: dict[str, Thumb]
    index_base: tuple[float, float]
    middle_base: tuple[float, float]
    pinky_base: tuple[float, float]


def read_hands(result) -> list[Hand]:
    hands = []
    for index, landmarks in enumerate(result.hand_landmarks):
        categories = result.handedness[index]
        # The Tasks model sees a horizontally flipped camera frame. Restore
        # the user's anatomical side while leaving the displayed points alone.
        raw_side = categories[0].category_name if categories else None
        side = MIRRORED_SIDE.get(raw_side, "Hand")
        tips = {}
        for name, landmark_id in FINGER_TIPS.items():
            tip = landmarks[landmark_id]
            tips[name] = (tip.x, tip.y, tip.z)
        wrist, index_base, middle_base, pinky_base = (
            (landmarks[i].x, landmarks[i].y) for i in (0, 5, 9, 17)
        )
        hands.append(Hand(side, wrist, tips, index_base, middle_base, pinky_base))
    return hands


class ThumbTracker:
    def __init__(self, model: Path = MODEL):
        if not model.is_file():
            raise FileNotFoundError(
                f"Missing {model}. See README.md for the model link."
            )
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.last_ms = -1
        self.hands: tuple[Hand, ...] = ()
        self.primary_changed = False

    def detect(self, frame: np.ndarray, now_ns: int) -> Thumb | None:
        """Update all fingertips and return the drawing thumb in mirrored coordinates."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO requires increasing milliseconds even for very fast captures.
        self.last_ms = max(self.last_ms + 1, now_ns // 1_000_000)
        result = self.detector.detect_for_video(image, self.last_ms)
        hands = read_hands(result)
        self.primary_changed = False
        if not hands:
            self.hands = ()
            return upright_tip(frame)

        # MediaPipe may reorder detections between frames. Keep the current
        # drawing hand first even when a second hand comes into view.
        if self.hands:
            previous = self.hands[0]
            hands.sort(
                key=lambda h: (h.side != previous.side, dist(h.wrist, previous.wrist))
            )
            self.primary_changed = (
                hands[0].side != previous.side
                or dist(hands[0].wrist, previous.wrist) > 0.35
            )
        else:
            hands.sort(key=lambda h: (h.side != "Right", h.wrist[0]))
        self.hands = tuple(hands)
        return hands[0].tips["Thumb"]

    def close(self):
        self.detector.close()
