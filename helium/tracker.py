"""MediaPipe HandLandmarker wrapper tracking all 5 named fingertips across up to 2 hands."""

from __future__ import annotations

from dataclasses import dataclass
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODEL_FILENAME = "hand_landmarker.task"
THUMB_TIP_INDEX = 4
FINGER_TIP_INDICES: dict[str, int] = {
    "Thumb": 4,
    "Index": 8,
    "Middle": 12,
    "Ring": 16,
    "Pinky": 20,
}
DEFAULT_MIN_DETECTION_CONFIDENCE: float = 0.35
DEFAULT_MIN_PRESENCE_CONFIDENCE: float = 0.35
DEFAULT_MIN_TRACKING_CONFIDENCE: float = 0.30
DEFAULT_LOW_LIGHT_THRESHOLD: float = 75.0
DEFAULT_LOW_LIGHT_GAMMA: float = 0.55

_GAMMA_LUT: np.ndarray = np.array(
    [
        min(255, int(round(((i / 255.0) ** DEFAULT_LOW_LIGHT_GAMMA) * 255.0)))
        for i in range(256)
    ],
    dtype=np.uint8,
)


def maybe_boost_low_light(
    frame_bgr: np.ndarray,
    threshold: float = DEFAULT_LOW_LIGHT_THRESHOLD,
) -> tuple[np.ndarray, bool]:
    """Apply fast SIMD gamma=0.55 lift when frame mean brightness is below threshold.

    Always leaves ``frame_bgr`` unmutated (``cv2.LUT`` allocates a new array).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return (frame_bgr, False)
    mean_luma = float(frame_bgr[::8, ::8].mean())
    if mean_luma < threshold:
        return (cv2.LUT(frame_bgr, _GAMMA_LUT), True)
    return (frame_bgr, False)


@dataclass(frozen=True)
class HandDetection:
    """Single detected hand with named fingertip coordinates (normalized x, y, z)."""

    hand_id: str
    handedness: str | None
    fingers: dict[str, tuple[float, float, float]]
    landmarks: tuple[tuple[float, float, float], ...] | None = None


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve hand_landmarker.task relative to this module, with cwd fallback."""
    if model_path is not None:
        return Path(model_path)
    sibling_path = Path(__file__).resolve().parent / MODEL_FILENAME
    if sibling_path.is_file():
        return sibling_path
    cwd_path = Path.cwd() / MODEL_FILENAME
    if cwd_path.is_file():
        return cwd_path
    return sibling_path


def _default_image_factory(rgb_frame: np.ndarray) -> Any:
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)


def _create_default_landmarker(
    model_path: Path,
    num_hands: int,
    *,
    min_hand_detection_confidence: float = DEFAULT_MIN_DETECTION_CONFIDENCE,
    min_hand_presence_confidence: float = DEFAULT_MIN_PRESENCE_CONFIDENCE,
    min_tracking_confidence: float = DEFAULT_MIN_TRACKING_CONFIDENCE,
) -> Any:
    import mediapipe as mp

    if not model_path.is_file():
        raise FileNotFoundError(
            f"MediaPipe model not found at {model_path}. "
            f"Place {MODEL_FILENAME} in {Path(__file__).resolve().parent}."
        )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=min_hand_detection_confidence,
        min_hand_presence_confidence=min_hand_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def _extract_handedness_label(handedness_list: Any, index: int) -> str | None:
    """Safely extract MediaPipe's category_name for a detected hand index."""
    if not handedness_list or index >= len(handedness_list):
        return None
    categories = handedness_list[index]
    if not categories:
        return None
    name = getattr(categories[0], "category_name", None)
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    return cleaned or None


class ThumbTracker:
    """Tracks named fingertips (and thumb tip) using MediaPipe VIDEO mode.

    Supports up to ``num_hands`` hands simultaneously (default: ``2``) and
    dependency injection via ``landmarker`` or ``landmarker_factory`` so unit
    tests can run without a webcam, display, or model file.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        landmarker: Any | None = None,
        landmarker_factory: Callable[[Path], Any] | None = None,
        num_hands: int = 2,
        inference_width: int | None = None,
        min_hand_detection_confidence: float = DEFAULT_MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence: float = DEFAULT_MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = DEFAULT_MIN_TRACKING_CONFIDENCE,
        low_light_boost: bool = True,
        image_factory: Callable[[np.ndarray], Any] | None = None,
        clock_ns: Callable[[], int] | None = None,
    ) -> None:
        if num_hands < 1:
            raise ValueError(f"num_hands must be >= 1, got {num_hands}")
        if inference_width is not None and inference_width < 0:
            raise ValueError(f"inference_width must be >= 0 or None, got {inference_width}")
        self.model_path = resolve_model_path(model_path)
        self._num_hands = num_hands
        self._inference_width: int | None = (
            None if (inference_width is None or inference_width == 0) else int(inference_width)
        )
        self._low_light_boost = bool(low_light_boost)
        self._min_hand_detection_confidence = float(min_hand_detection_confidence)
        self._min_hand_presence_confidence = float(min_hand_presence_confidence)
        self._min_tracking_confidence = float(min_tracking_confidence)
        self._image_factory = image_factory or _default_image_factory
        self._clock_ns = clock_ns or time.monotonic_ns
        self._last_timestamp_ms: int = -1
        self._closed = False

        if landmarker is not None:
            self._landmarker = landmarker
        elif landmarker_factory is not None:
            self._landmarker = landmarker_factory(self.model_path)
        else:
            self._landmarker = _create_default_landmarker(
                self.model_path,
                self._num_hands,
                min_hand_detection_confidence=self._min_hand_detection_confidence,
                min_hand_presence_confidence=self._min_hand_presence_confidence,
                min_tracking_confidence=self._min_tracking_confidence,
            )

    @property
    def num_hands(self) -> int:
        """Maximum number of hands requested from MediaPipe."""
        return self._num_hands

    @property
    def inference_width(self) -> int | None:
        """Optional downscaled width used for inference only (None = full resolution)."""
        return self._inference_width

    @property
    def last_timestamp_ms(self) -> int:
        """Most recent strictly increasing millisecond timestamp sent to MediaPipe."""
        return self._last_timestamp_ms

    def _next_timestamp_ms(self, timestamp_ms: int | None) -> int:
        candidate = self._clock_ns() // 1_000_000 if timestamp_ms is None else int(timestamp_ms)
        next_ts = max(self._last_timestamp_ms + 1, candidate)
        self._last_timestamp_ms = next_ts
        return next_ts

    def _run_detection(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> Any | None:
        """Convert BGR->RGB, enforce strictly increasing timestamp, run VIDEO inference."""
        if self._closed or self._landmarker is None:
            raise RuntimeError("ThumbTracker is closed.")
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        work_frame = frame_bgr
        if (
            self._inference_width is not None
            and frame_bgr.shape[1] > self._inference_width
        ):
            height, width = frame_bgr.shape[:2]
            new_w = self._inference_width
            new_h = max(1, int(round(height * (new_w / width))))
            work_frame = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        if self._low_light_boost:
            work_frame, _boosted = maybe_boost_low_light(work_frame)

        rgb = np.ascontiguousarray(cv2.cvtColor(work_frame, cv2.COLOR_BGR2RGB))
        mp_image = self._image_factory(rgb)
        ts_ms = self._next_timestamp_ms(timestamp_ms)
        return self._landmarker.detect_for_video(mp_image, ts_ms)

    def detect_hands(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> list[HandDetection]:
        """Detect up to ``num_hands`` hands and all named fingertips in a BGR frame.

        Args:
            frame_bgr: Already-mirrored BGR image frame (H, W, 3).
            timestamp_ms: Optional monotonic timestamp in milliseconds. A strictly
                increasing millisecond value is always enforced.

        Returns:
            List of ``HandDetection`` entries containing normalized ``(x, y, z)``
            coordinates for each fingertip present in ``FINGER_TIP_INDICES``.
        """
        result = self._run_detection(frame_bgr, timestamp_ms=timestamp_ms)
        if result is None:
            return []

        hand_landmarks_list = getattr(result, "hand_landmarks", None)
        if not hand_landmarks_list:
            return []
        handedness_list = getattr(result, "handedness", None)

        detections: list[HandDetection] = []
        label_counts: dict[str, int] = {}

        for idx, hand_landmarks in enumerate(hand_landmarks_list[: self._num_hands]):
            if not hand_landmarks:
                continue

            fingers: dict[str, tuple[float, float, float]] = {}
            for finger_name, tip_idx in FINGER_TIP_INDICES.items():
                if len(hand_landmarks) > tip_idx:
                    tip = hand_landmarks[tip_idx]
                    fingers[finger_name] = (float(tip.x), float(tip.y), float(tip.z))

            if not fingers:
                continue

            raw_label = _extract_handedness_label(handedness_list, idx)
            if raw_label is not None:
                count = label_counts.get(raw_label, 0) + 1
                label_counts[raw_label] = count
                hand_id = raw_label if count == 1 else f"{raw_label} #{count}"
            else:
                hand_id = f"Hand {idx + 1}"

            landmarks_tuple = tuple(
                (float(lm.x), float(lm.y), float(lm.z)) for lm in hand_landmarks
            )
            detections.append(
                HandDetection(
                    hand_id=hand_id,
                    handedness=raw_label,
                    fingers=fingers,
                    landmarks=landmarks_tuple,
                )
            )

        return detections

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> tuple[float, float, float] | None:
        """Detect the primary thumb tip (landmark 4) in a BGR frame.

        Args:
            frame_bgr: Already-mirrored BGR image frame (H, W, 3).
            timestamp_ms: Optional monotonic timestamp in milliseconds. A strictly
                increasing millisecond value is always enforced.

        Returns:
            Normalized ``(x, y, z)`` coordinates of the first detected hand's
            thumb tip (relative depth ``z`` is relative to the wrist), or
            ``None`` if no hand/thumb is detected.
        """
        hands = self.detect_hands(frame_bgr, timestamp_ms=timestamp_ms)
        for hand in hands:
            thumb = hand.fingers.get("Thumb")
            if thumb is not None:
                return thumb
        return None

    def close(self) -> None:
        """Release underlying MediaPipe resources cleanly and idempotently."""
        if self._closed:
            return
        self._closed = True
        landmarker = self._landmarker
        self._landmarker = None
        if landmarker is not None and hasattr(landmarker, "close"):
            landmarker.close()

    def __enter__(self) -> ThumbTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
