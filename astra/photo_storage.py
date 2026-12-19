"""Keep each pinched camera frame as a separate, lossless photo."""

from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

CAPTURE_DIR = Path(__file__).resolve().parent / "captured_images"


def save_photo(frame: np.ndarray) -> Path:
    CAPTURE_DIR.mkdir(exist_ok=True)
    ok, png = cv2.imencode(".png", frame)
    if not ok:
        raise OSError("Could not encode the camera frame as PNG")

    # An exclusive, unique filename also handles captures in the same second.
    prefix = datetime.now().strftime("photo_%Y%m%d_%H%M%S_")
    path = None
    try:
        with NamedTemporaryFile(
            dir=CAPTURE_DIR, prefix=prefix, suffix=".png", delete=False
        ) as photo:
            path = Path(photo.name)
            photo.write(png)
    except OSError:
        if path is not None:
            path.unlink(missing_ok=True)
        raise
    return path
