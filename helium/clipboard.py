"""Memory-only PNG clipboard helper and timestamped photo saver.

``copy_image_to_clipboard()`` never writes images or temporary files to disk;
PNG bytes are piped directly to the clipboard utility via stdin.
``save_image()`` writes the exact same clean PNG bytes into ``captured_images/``
when requested by the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np

DEFAULT_CLIPBOARD_TIMEOUT_S: float = 2.0
DEFAULT_CAPTURE_DIR: Path = Path(__file__).resolve().parent / "captured_images"
_MISSING_TOOL_MESSAGE = "Clipboard tool not found (install wl-clipboard or xclip)"


def encode_image_png(image_bgr: np.ndarray) -> bytes:
    """Encode a BGR numpy image into PNG bytes strictly in memory."""
    if image_bgr is None or image_bgr.size == 0:
        raise RuntimeError("Cannot encode empty image to PNG.")
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok or encoded is None:
        raise RuntimeError("cv2.imencode failed to encode image as PNG.")
    return encoded.tobytes()


def _sanitize_hand_id(hand_id: str | None) -> str:
    """Convert a hand label like 'Left #2' into a safe filename token 'left_2'."""
    if not hand_id:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", hand_id.strip()).strip("_").lower()
    return cleaned


def save_image(
    image_bgr: np.ndarray,
    capture_dir: str | Path = DEFAULT_CAPTURE_DIR,
    *,
    timestamp: datetime | None = None,
    hand_id: str | None = None,
) -> tuple[bool, Path | str]:
    """Save a BGR image as a uniquely named PNG inside ``capture_dir``.

    Returns:
        ``(True, saved_path)`` on success, or ``(False, error_message)`` on failure.
    """
    try:
        png_bytes = encode_image_png(image_bgr)
    except (RuntimeError, cv2.error) as exc:
        return (False, f"PNG encode failed: {exc}")

    ts = datetime.now() if timestamp is None else timestamp
    stem = f"photo_{ts.strftime('%Y%m%d_%H%M%S_%f')}"
    hand_token = _sanitize_hand_id(hand_id)
    if hand_token:
        stem = f"{stem}_{hand_token}"

    target_dir = Path(capture_dir)
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        suffix_num = 1
        while True:
            filename = f"{stem}.png" if suffix_num == 1 else f"{stem}_{suffix_num}.png"
            target_path = target_dir / filename
            try:
                with open(target_path, "xb") as fh:
                    fh.write(png_bytes)
                return (True, target_path)
            except FileExistsError:
                suffix_num += 1
    except OSError as exc:
        return (False, f"Save failed: {exc}")


def _candidate_commands(env: Mapping[str, str]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    wl_cmd = ("wl-copy", ("--type", "image/png"))
    xclip_cmd = ("xclip", ("-selection", "clipboard", "-t", "image/png", "-i"))
    if env.get("WAYLAND_DISPLAY"):
        return (wl_cmd, xclip_cmd)
    return (xclip_cmd, wl_cmd)


def copy_image_to_clipboard(
    image_bgr: np.ndarray,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
    env: Mapping[str, str] | None = None,
    timeout_s: float = DEFAULT_CLIPBOARD_TIMEOUT_S,
) -> tuple[bool, str]:
    """Copy a BGR image as PNG bytes to the system clipboard without disk I/O.

    Returns:
        ``(ok, message)`` describing success or a concise failure reason.
    """
    try:
        png_bytes = encode_image_png(image_bgr)
    except (RuntimeError, cv2.error) as exc:
        return (False, f"PNG encode failed: {exc}")

    active_env = os.environ if env is None else env
    last_error: str | None = None

    for tool_name, args in _candidate_commands(active_env):
        tool_path = which_fn(tool_name)
        if not tool_path:
            continue
        cmd = [tool_path, *args]
        try:
            proc = run_fn(
                cmd,
                input=png_bytes,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            last_error = f"{tool_name} timed out"
            continue
        except (OSError, subprocess.SubprocessError) as exc:
            last_error = f"{tool_name} error: {exc}"
            continue

        if getattr(proc, "returncode", 1) == 0:
            return (True, f"Copied via {tool_name}")
        last_error = f"{tool_name} failed (exit {getattr(proc, 'returncode', 'unknown')})"

    if last_error is not None:
        return (False, last_error)
    return (False, _MISSING_TOOL_MESSAGE)
