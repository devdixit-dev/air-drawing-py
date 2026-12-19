"""Copy raw RGBA pixels to the desktop clipboard without an image file."""

import os
import subprocess
import sys
from pathlib import Path

import copykitten


def copy_photo(frame):
    import cv2

    height, width = frame.shape[:2]
    pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA).tobytes()
    if sys.platform != "linux":
        copykitten.copy_image(pixels, width, height)
        return

    # Linux clipboard ownership can outlive the app. Isolate the clipboard
    # provider so it cannot inherit the webcam or OpenCV window descriptors.
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise OSError("No desktop display for the clipboard")
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(width), str(height)],
        input=pixels,
        check=True,
        timeout=3,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


if __name__ == "__main__":
    copykitten.copy_image(
        sys.stdin.buffer.read(), int(sys.argv[1]), int(sys.argv[2]), detach=True
    )
