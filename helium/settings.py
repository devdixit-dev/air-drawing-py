"""Settings loader, safe app launcher (shell=False), and CLI configurator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Any

DEFAULT_SETTINGS_PATH: Path = Path(__file__).resolve().parent / "settings.json"
VALID_MODES: tuple[str, ...] = ("draw", "photo", "record")
VALID_ACTIONS: tuple[str, ...] = (
    "capture_photo",
    "toggle_recording",
    "cycle_mode",
    "clear_canvas",
    "open_app",
)
VALID_FINGERS: tuple[str, ...] = ("Thumb", "Index", "Middle", "Ring", "Pinky")
_FINGER_LOOKUP: dict[str, str] = {name.lower(): name for name in VALID_FINGERS}


@dataclass
class ShortcutConfig:
    """User-configurable finger-pair gesture mapped to a built-in action or app."""

    id: str
    name: str
    fingers: tuple[str, str]
    action: str
    command: tuple[str, ...] = ()
    enabled: bool = False


def _default_shortcuts() -> list[ShortcutConfig]:
    return [
        ShortcutConfig(
            id="thumb_pinky_app",
            name="Open custom app",
            fingers=("Thumb", "Pinky"),
            action="open_app",
            command=(),
            enabled=False,
        )
    ]


@dataclass
class AppSettings:
    """Persistent configuration stored in helium/settings.json."""

    mode: str = "draw"
    capture_dir: str = "captured_images"
    recordings_dir: str = "recordings"
    pinch_threshold_px: float = 32.0
    pinch_release_px: float = 48.0
    pinch_cooldown_s: float = 1.0
    gesture_cooldown_s: float = 1.5
    shortcuts: list[ShortcutConfig] = field(default_factory=_default_shortcuts)


def default_settings() -> AppSettings:
    """Return a fresh AppSettings instance with default values."""
    return AppSettings()


def _normalize_command(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return ()
        try:
            return tuple(shlex.split(stripped))
        except ValueError:
            return ()
    if isinstance(raw, (list, tuple)):
        return tuple(str(part) for part in raw if str(part).strip())
    return ()


def _normalize_fingers(raw: Any) -> tuple[str, str] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    a = _FINGER_LOOKUP.get(str(raw[0]).strip().lower())
    b = _FINGER_LOOKUP.get(str(raw[1]).strip().lower())
    if a is None or b is None or a == b:
        return None
    return (a, b)


def _positive_float(raw: Any, fallback: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return fallback
    return value if value > 0.0 else fallback


def load_settings(path: str | Path = DEFAULT_SETTINGS_PATH) -> AppSettings:
    """Load settings from JSON, falling back cleanly to defaults if missing or invalid."""
    target = Path(path)
    if not target.is_file():
        return default_settings()
    try:
        raw_data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default_settings()
    if not isinstance(raw_data, dict):
        return default_settings()

    defaults = default_settings()
    mode_raw = str(raw_data.get("mode", defaults.mode)).strip().lower()
    mode = mode_raw if mode_raw in VALID_MODES else defaults.mode

    capture_dir = str(raw_data.get("capture_dir", defaults.capture_dir)).strip() or defaults.capture_dir
    recordings_dir = (
        str(raw_data.get("recordings_dir", defaults.recordings_dir)).strip()
        or defaults.recordings_dir
    )

    pinch_threshold = _positive_float(
        raw_data.get("pinch_threshold_px"), defaults.pinch_threshold_px
    )
    pinch_release = _positive_float(
        raw_data.get("pinch_release_px"), defaults.pinch_release_px
    )
    if pinch_release < pinch_threshold:
        pinch_release = max(pinch_threshold, defaults.pinch_release_px)
    pinch_cooldown = _positive_float(
        raw_data.get("pinch_cooldown_s"), defaults.pinch_cooldown_s
    )
    gesture_cooldown = _positive_float(
        raw_data.get("gesture_cooldown_s"), defaults.gesture_cooldown_s
    )

    shortcuts: list[ShortcutConfig] = []
    raw_shortcuts = raw_data.get("shortcuts")
    if isinstance(raw_shortcuts, list):
        for idx, item in enumerate(raw_shortcuts):
            if not isinstance(item, dict):
                continue
            fingers = _normalize_fingers(item.get("fingers"))
            action = str(item.get("action", "")).strip()
            if fingers is None or action not in VALID_ACTIONS:
                continue
            sc_id = str(item.get("id", f"shortcut_{idx + 1}")).strip() or f"shortcut_{idx + 1}"
            name = str(item.get("name", f"{fingers[0]}+{fingers[1]} {action}")).strip() or sc_id
            command = _normalize_command(item.get("command", ()))
            enabled = bool(item.get("enabled", False))
            shortcuts.append(
                ShortcutConfig(
                    id=sc_id,
                    name=name,
                    fingers=fingers,
                    action=action,
                    command=command,
                    enabled=enabled,
                )
            )
    else:
        shortcuts = _default_shortcuts()

    return AppSettings(
        mode=mode,
        capture_dir=capture_dir,
        recordings_dir=recordings_dir,
        pinch_threshold_px=pinch_threshold,
        pinch_release_px=pinch_release,
        pinch_cooldown_s=pinch_cooldown,
        gesture_cooldown_s=gesture_cooldown,
        shortcuts=shortcuts,
    )


def save_settings(
    settings: AppSettings,
    path: str | Path = DEFAULT_SETTINGS_PATH,
) -> Path:
    """Persist AppSettings to a pretty-printed JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(settings)
    for sc in payload["shortcuts"]:
        sc["fingers"] = list(sc["fingers"])
        sc["command"] = list(sc["command"])
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def launch_app(
    command: Sequence[str] | str,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    popen_fn: Callable[..., Any] = subprocess.Popen,
) -> tuple[bool, str]:
    """Launch an application safely with ``shell=False``.

    Returns:
        ``(True, "Opened <exe>")`` on success or ``(False, reason)`` on failure.
    """
    if isinstance(command, str):
        stripped = command.strip()
        if not stripped:
            return (False, "No app command configured")
        try:
            args = shlex.split(stripped)
        except ValueError as exc:
            return (False, f"Invalid command syntax: {exc}")
    else:
        args = [str(part) for part in command if str(part).strip()]

    if not args:
        return (False, "No app command configured")

    exe = args[0]
    has_sep = os.sep in exe or (os.altsep is not None and os.altsep in exe)
    if has_sep:
        exe_path = Path(exe)
        if not (exe_path.is_file() and os.access(exe_path, os.X_OK)):
            return (False, f"Executable not found: {exe}")
        resolved_exe = str(exe_path)
    else:
        found = which_fn(exe)
        if not found:
            return (False, f"Executable not found: {exe}")
        resolved_exe = found

    launch_args = [resolved_exe, *args[1:]]
    try:
        popen_fn(
            launch_args,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        return (False, f"Failed to open {exe}: {exc}")

    return (True, f"Opened {exe}")


def _prompt(text: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    reply = input(f"{text}{suffix}: ").strip()
    return reply if reply else default


def run_configure_cli(settings_path: str | Path = DEFAULT_SETTINGS_PATH) -> None:
    """Interactive terminal menu to customize finger-pair shortcuts and save settings."""
    path = Path(settings_path)
    settings = load_settings(path)
    print(f"Air Drawing Settings ({path})")
    print(f"Default mode: {settings.mode}")
    print(f"Valid fingers: {', '.join(VALID_FINGERS)}")
    print(f"Valid actions: {', '.join(VALID_ACTIONS)}\n")

    try:
        while True:
            print("Configured shortcuts:")
            if not settings.shortcuts:
                print("  (none)")
            for idx, sc in enumerate(settings.shortcuts, start=1):
                state = "ON" if sc.enabled else "OFF"
                cmd_text = f" -> {' '.join(sc.command)}" if sc.command else ""
                print(
                    f"  {idx}. [{state}] {sc.fingers[0]}+{sc.fingers[1]} : "
                    f"{sc.action}{cmd_text} ({sc.name})"
                )
            print("\nOptions: [e]dit #<n>, [a]dd, [m]ode, [s]ave & quit, [q]uit without saving")
            choice = input("> ").strip().lower()

            if choice in ("q", "quit"):
                print("Exited without saving.")
                return
            if choice in ("s", "save"):
                saved = save_settings(settings, path)
                print(f"Saved settings to {saved}")
                return
            if choice in ("m", "mode"):
                new_mode = _prompt(f"Default mode ({'/'.join(VALID_MODES)})", settings.mode).lower()
                if new_mode in VALID_MODES:
                    settings.mode = new_mode
                else:
                    print(f"Invalid mode: {new_mode}")
                continue
            if choice in ("a", "add"):
                raw_a = _prompt("First finger", "Thumb")
                raw_b = _prompt("Second finger", "Pinky")
                fingers = _normalize_fingers((raw_a, raw_b))
                if fingers is None:
                    print("Invalid finger pair (pick two distinct valid fingers).")
                    continue
                action = _prompt(f"Action ({'/'.join(VALID_ACTIONS)})", "open_app")
                if action not in VALID_ACTIONS:
                    print(f"Invalid action: {action}")
                    continue
                cmd: tuple[str, ...] = ()
                if action == "open_app":
                    cmd = _normalize_command(_prompt("App command (e.g. gnome-calculator)", ""))
                name = _prompt("Display name", f"{fingers[0]}+{fingers[1]} {action}")
                enabled_raw = _prompt("Enabled (y/n)", "y").lower()
                sc_id = f"{fingers[0].lower()}_{fingers[1].lower()}_{len(settings.shortcuts) + 1}"
                settings.shortcuts.append(
                    ShortcutConfig(
                        id=sc_id,
                        name=name,
                        fingers=fingers,
                        action=action,
                        command=cmd,
                        enabled=enabled_raw in ("y", "yes", "true", "1"),
                    )
                )
                continue
            if choice.startswith("e"):
                idx_str = choice[1:].strip() or _prompt("Shortcut number", "1")
                try:
                    sc_idx = int(idx_str) - 1
                except ValueError:
                    print("Enter a valid shortcut number.")
                    continue
                if not (0 <= sc_idx < len(settings.shortcuts)):
                    print("Shortcut number out of range.")
                    continue
                sc = settings.shortcuts[sc_idx]
                raw_a = _prompt("First finger", sc.fingers[0])
                raw_b = _prompt("Second finger", sc.fingers[1])
                fingers = _normalize_fingers((raw_a, raw_b))
                if fingers is not None:
                    sc.fingers = fingers
                action = _prompt(f"Action ({'/'.join(VALID_ACTIONS)})", sc.action)
                if action in VALID_ACTIONS:
                    sc.action = action
                if sc.action == "open_app":
                    sc.command = _normalize_command(
                        _prompt("App command (empty to clear)", " ".join(sc.command))
                    )
                sc.name = _prompt("Display name", sc.name)
                enabled_raw = _prompt("Enabled (y/n)", "y" if sc.enabled else "n").lower()
                sc.enabled = enabled_raw in ("y", "yes", "true", "1")
                continue
            print("Unknown option.")
    except (EOFError, KeyboardInterrupt):
        print("\nExited without saving.")
