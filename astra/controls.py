"""Keep desktop dialogs and video encoding out of the camera loop."""

import os
import subprocess
import sys
import time

from shortcuts import DEFAULTS, ROOT, launch_app, load_settings


class Controls:
    def __init__(self):
        self.dialog = None
        self.chess_requested = False
        self.recorder = None
        self.launches = []
        self.phase = ""
        self.started = 0
        self.notice = None
        self.deadline = 0
        self.bindings = DEFAULTS.copy()
        self.reload()

    def reload(self):
        try:
            self.bindings = load_settings()
        except (OSError, ValueError) as error:
            self.report("Check gesture settings", error)

    def report(self, text, error=None):
        if error is not None:
            print(f"Astra: {error}", file=sys.stderr)
        self.notice = text
        self.deadline = time.monotonic() + 2.5

    def settings(self):
        if self.dialog is not None:
            return
        try:
            self.dialog = subprocess.Popen(
                ["/usr/bin/python3", str(ROOT / "settings_dialog.py")]
            )
        except OSError as error:
            self.report("Settings unavailable", error)

    def launch(self, action):
        try:
            self.launches.append(launch_app(action))
            self.report("Opening application")
        except (OSError, ValueError) as error:
            self.report("App unavailable", error)

    def toggle_recording(self):
        if self.recorder is None:
            try:
                self.recorder = subprocess.Popen(
                    ["/usr/bin/python3", str(ROOT / "screen_recorder.py")],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
                os.set_blocking(self.recorder.stdout.fileno(), False)
                self.phase = "Choose screen"
            except OSError as error:
                self.report("Recorder unavailable", error)
        elif self.phase != "Finishing":
            self.recorder.stdin.close()
            self.phase = "Finishing"
            self.stopping = time.monotonic()

    def poll(self):
        now = time.monotonic()
        if now >= self.deadline:
            self.notice = None
        if self.dialog is not None and (code := self.dialog.poll()) is not None:
            self.dialog = None
            if code == 0:
                self.report("Settings saved")
                self.reload()
            elif code == 3:
                if self.phase:
                    self.report("Stop recording first")
                else:
                    self.chess_requested = True
            elif code != 2:
                self.report("Settings unavailable")
        for child in self.launches.copy():
            if (code := child.poll()) is not None:
                self.launches.remove(child)
                if code:
                    self.report("App could not open")
        if self.recorder is None:
            return
        code = self.recorder.poll()
        if code is not None:
            self.recorder.stdin.close()
            self.recorder.stdout.close()
            self.recorder = None
            self.phase = ""
            if code == 0:
                self.report("Recording saved")
            elif code in (2, -15):
                self.report("Recording cancelled")
            else:
                self.report("Recording failed")
        elif self.phase == "Choose screen" and self.recorder.stdout.read(64):
            self.phase = "Recording"
            self.started = now
        elif self.phase == "Finishing" and now - self.stopping > 6:
            self.recorder.kill()

    def recording_status(self):
        if self.phase == "Recording":
            seconds = int(time.monotonic() - self.started)
            return f"REC {seconds // 60:02}:{seconds % 60:02}"
        return self.phase

    def close(self):
        if self.dialog is not None:
            self.dialog.terminate()
            self.dialog.wait()
        if self.recorder is not None:
            self.toggle_recording()
            try:
                self.recorder.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self.recorder.kill()
                self.recorder.wait()
            self.poll()
