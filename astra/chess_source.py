"""Read only the latest frame from a local camera or the screen portal worker."""

import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np

WORKER = Path(__file__).resolve().with_name("screen_recorder.py")


def read_frame(stream):
    header = stream.read(4)
    if not header:
        return None
    n = int.from_bytes(header, "big")
    if len(header) != 4 or not 0 < n <= 64 * 1024 * 1024:
        raise ValueError("Invalid frame from screen recorder")
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Screen stream ended during a frame")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Screen image could not be decoded")
    return image


class FrameSource:
    def __init__(self, kind, index=0):
        self.frame = None
        self.error = ""
        self.stop = threading.Event()
        self.worker = None
        self.index = index
        if kind == "screen":
            self.worker = subprocess.Popen(
                ["/usr/bin/python3", str(WORKER), "--chess"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        camera = None
        try:
            if self.worker:
                while True:
                    image = read_frame(self.worker.stdout)
                    if image is None:
                        code = self.worker.wait()
                        self.error = {
                            0: "Sharing ended. Recording saved.",
                            2: "Screen selection cancelled.",
                        }.get(
                            code,
                            "Screen capture failed. Check the desktop portal and GStreamer.",
                        )
                        return
                    if not self.stop.is_set():
                        self.frame = image
            else:
                camera = cv2.VideoCapture(self.index)
                if not camera.isOpened():
                    raise OSError(
                        f"Camera {self.index} is unavailable. Close other camera apps."
                    )
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                while not self.stop.is_set():
                    ok, image = camera.read()
                    if not ok or image is None:
                        raise OSError("Camera disconnected")
                    self.frame = image
        except (OSError, ValueError, cv2.error) as error:
            self.error = str(error)
        finally:
            if camera is not None:
                camera.release()

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.stdin.close()
            try:
                self.worker.wait(timeout=7)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
        self.reader.join(timeout=2)
        if self.worker:
            self.worker.stdout.close()
        self.frame = None
