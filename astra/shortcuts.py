"""User-selected pinch actions and desktop applications."""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "settings.json"
DEFAULTS = {"Index": "photo", "Middle": "record", "Ring": "off", "Pinky": "off"}
DRAW_ACTIONS = frozenset({"draw", "clear", "settings"})
ACTIONS = {
    "off": "No action",
    "photo": "Capture photo",
    "record": "Start / stop screen recording",
    "draw": "Toggle drawing",
    "clear": "Clear drawing",
}


def launch_command(action):
    """Return an argument list, never a command interpreted by a shell."""
    kind, _, target = action.partition(":")
    if kind == "desktop" and re.fullmatch(r"[\w][\w.+-]*\.desktop", target):
        return ["gtk-launch", target]
    if (
        kind == "file"
        and Path(target).is_absolute()
        and Path(target).is_file()
        and os.access(target, os.X_OK)
    ):
        return [target]
    raise ValueError("Choose an installed application or an executable file")


def validate(bindings):
    if not isinstance(bindings, dict) or bindings.keys() != DEFAULTS.keys():
        raise ValueError("Expected a binding for each finger")
    for action in bindings.values():
        if not isinstance(action, str) or not action:
            raise ValueError("Invalid gesture binding")
        if action not in ACTIONS:
            launch_command(action)
    return bindings


def load_settings():
    if not CONFIG.exists():
        return DEFAULTS.copy()
    return validate(json.loads(CONFIG.read_text(encoding="utf-8")))


def save_settings(bindings):
    data = json.dumps(validate(bindings), indent=2)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=CONFIG.parent, delete=False) as output:
            temp = Path(output.name)
            output.write(data.encode("utf-8"))
        temp.replace(CONFIG)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def launch_app(action):
    env = os.environ.copy()
    # OpenCV's private Qt plug-ins are incompatible with some desktop apps.
    for key in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "/cv2/" in env.get(key, ""):
            env.pop(key)
    return subprocess.Popen(
        launch_command(action), cwd=Path.home(), env=env, start_new_session=True
    )


CHESS_CONFIG = ROOT / "chess_settings.json"
CHESS_OPTIONS = {
    "source": ("screen", "camera"),
    "side": ("white", "black"),
    "bottom": ("white", "black"),
}


def chess_options():
    try:
        saved = json.loads(CHESS_CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    return {
        key: saved[key] if saved.get(key) in choices else choices[0]
        for key, choices in CHESS_OPTIONS.items()
    }


def save_chess_options(options):
    if any(options.get(k) not in values for k, values in CHESS_OPTIONS.items()):
        raise ValueError("Invalid chess settings")
    CHESS_CONFIG.write_text(json.dumps(options, indent=2), encoding="utf-8")
