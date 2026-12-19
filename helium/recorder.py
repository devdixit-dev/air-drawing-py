"""Clean webcam video recorder writing MP4 (mp4v) with AVI (XVID) fallback."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

DEFAULT_RECORDINGS_DIR: Path = Path(__file__).resolve().parent / "recordings"
_CODEC_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("mp4v", ".mp4"),
    ("XVID", ".avi"),
)


def _default_writer_factory(
    path_str: str,
    fourcc: int,
    fps: float,
    frame_size: tuple[int, int],
) -> Any:
    return cv2.VideoWriter(path_str, fourcc, fps, frame_size)


def _next_unique_path(output_dir: Path, stem: str, ext: str) -> Path:
    suffix = 1
    while True:
        filename = f"{stem}{ext}" if suffix == 1 else f"{stem}_{suffix}{ext}"
        candidate = output_dir / filename
        if not candidate.exists():
            return candidate
        suffix += 1


class VideoRecorder:
    """Records clean mirrored BGR frames into timestamped local video files."""

    def __init__(self) -> None:
        self._writer: Any | None = None
        self._current_path: Path | None = None
        self._size: tuple[int, int] | None = None
        self._frame_count: int = 0
        self._started_at_s: float | None = None

    @property
    def is_recording(self) -> bool:
        """True while a video writer is actively open."""
        return self._writer is not None

    @property
    def current_path(self) -> Path | None:
        """Output path of the active recording, or None when idle."""
        return self._current_path

    @property
    def frame_count(self) -> int:
        """Number of frames written in the current or most recent recording."""
        return self._frame_count

    def elapsed_s(self, now_s: float | None = None) -> float:
        """Elapsed recording duration in seconds (0.0 when not recording)."""
        if not self.is_recording or self._started_at_s is None:
            return 0.0
        now = time.monotonic() if now_s is None else float(now_s)
        return max(0.0, now - self._started_at_s)

    def start(
        self,
        width: int,
        height: int,
        fps: float = 20.0,
        *,
        output_dir: str | Path = DEFAULT_RECORDINGS_DIR,
        now_s: float | None = None,
        timestamp: datetime | None = None,
        writer_factory: Callable[[str, int, float, tuple[int, int]], Any] | None = None,
    ) -> tuple[bool, Path | str]:
        """Open a new timestamped video recording in ``output_dir``."""
        if self.is_recording:
            name = self._current_path.name if self._current_path is not None else "active video"
            return (False, f"Already recording {name}")

        if width < 1 or height < 1:
            return (False, f"Invalid recording size: {width}x{height}")

        safe_fps = float(fps) if math.isfinite(fps) and fps > 0.0 else 20.0
        ts = datetime.now() if timestamp is None else timestamp
        stem = f"rec_{ts.strftime('%Y%m%d_%H%M%S_%f')}"
        target_dir = Path(output_dir)
        factory = _default_writer_factory if writer_factory is None else writer_factory

        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return (False, f"Cannot create recordings dir: {exc}")

        frame_size = (int(width), int(height))
        for codec_name, ext in _CODEC_CANDIDATES:
            candidate = _next_unique_path(target_dir, stem, ext)
            fourcc = cv2.VideoWriter_fourcc(*codec_name)
            try:
                writer = factory(str(candidate), fourcc, safe_fps, frame_size)
            except (OSError, cv2.error):
                writer = None

            if writer is not None and writer.isOpened():
                self._writer = writer
                self._current_path = candidate
                self._size = frame_size
                self._frame_count = 0
                self._started_at_s = time.monotonic() if now_s is None else float(now_s)
                return (True, candidate)

            if writer is not None and hasattr(writer, "release"):
                writer.release()
            try:
                if candidate.exists() and candidate.stat().st_size == 0:
                    candidate.unlink()
            except OSError:
                pass

        return (False, "Failed to open video encoder (tried mp4v and XVID)")

    def write(self, clean_frame_bgr: np.ndarray) -> bool:
        """Write a single clean BGR frame to the active recording."""
        if not self.is_recording or self._writer is None or self._size is None:
            return False
        if clean_frame_bgr is None or clean_frame_bgr.size == 0:
            return False

        target_w, target_h = self._size
        frame = clean_frame_bgr
        if frame.shape[1] != target_w or frame.shape[0] != target_h:
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

        self._writer.write(frame)
        self._frame_count += 1
        return True

    def stop(self) -> tuple[bool, Path | str]:
        """Close the active recording idempotently and return its saved path."""
        if not self.is_recording or self._writer is None:
            return (False, "Not recording")

        writer = self._writer
        saved_path = self._current_path
        self._writer = None
        self._current_path = None
        self._size = None
        self._started_at_s = None

        writer.release()
        if saved_path is None:
            return (True, "Recording stopped")
        return (True, saved_path)
