"""Pure OpenCV in-window Settings panel with clickable hit-testing and hot-reload.

Draws an always-visible compact toolbar (mode pills, view cycle, ``[S] Settings``)
and an optional semi-transparent Settings overlay panel onto a **preview copy**
only — never mutates the camera frame, persistent ink layer, or saved media.
Zero extra GUI dependencies required (no tkinter/Qt imports).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shlex
from typing import Any

import cv2
import numpy as np

from settings import (
    VALID_ACTIONS,
    VALID_FINGERS,
    AppSettings,
    ShortcutConfig,
    save_settings,
)


@dataclass(frozen=True)
class ButtonRect:
    """Clickable pixel rectangle recorded during render() for exact hit-testing."""

    id: str
    label: str
    x1: int
    y1: int
    x2: int
    y2: int

    def contains(self, x: int, y: int) -> bool:
        """Return True if pixel coordinate (x, y) lies inside this button."""
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


_MODE_ITEMS: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("draw", "1 Draw", (90, 230, 190)),
    ("photo", "2 Photo", (0, 215, 255)),
    ("record", "3 Rec", (90, 110, 255)),
)

_VIEW_ITEMS: tuple[tuple[str, str], ...] = (
    ("overlay", "Overlay"),
    ("side-by-side", "Side"),
    ("canvas-only", "Canvas"),
)


def _draw_button(
    image: np.ndarray,
    rect: ButtonRect,
    *,
    bg: tuple[int, int, int] = (34, 40, 48),
    border: tuple[int, int, int] = (120, 132, 146),
    text_color: tuple[int, int, int] = (235, 240, 245),
    font_scale: float = 0.44,
    thickness: int = 1,
) -> None:
    cv2.rectangle(image, (rect.x1, rect.y1), (rect.x2, rect.y2), bg, -1)
    cv2.rectangle(image, (rect.x1, rect.y1), (rect.x2, rect.y2), border, 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _baseline = cv2.getTextSize(rect.label, font, font_scale, thickness)
    tx = rect.x1 + max(4, (rect.x2 - rect.x1 - tw) // 2)
    ty = rect.y1 + max(th + 2, (rect.y2 - rect.y1 + th) // 2)
    cv2.putText(image, rect.label, (tx, ty), font, font_scale, text_color, thickness, cv2.LINE_AA)


def _next_finger(current: str, avoid: str) -> str:
    idx = VALID_FINGERS.index(current) if current in VALID_FINGERS else 0
    for step in range(1, len(VALID_FINGERS) + 1):
        candidate = VALID_FINGERS[(idx + step) % len(VALID_FINGERS)]
        if candidate != avoid:
            return candidate
    return current


def _next_action(current: str) -> str:
    idx = VALID_ACTIONS.index(current) if current in VALID_ACTIONS else -1
    return VALID_ACTIONS[(idx + 1) % len(VALID_ACTIONS)]


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 3 or len(text) <= max_chars:
        return text
    return "..." + text[-(max_chars - 3) :]


class SettingsPanel:
    """Interactive in-window Settings overlay state machine for OpenCV preview."""

    def __init__(self, *, is_open: bool = False) -> None:
        self.is_open: bool = bool(is_open)
        self.editing_command: bool = False
        self.command_buffer: str = ""
        self.selected_shortcut_idx: int = 0
        self.last_buttons: list[ButtonRect] = []

    def open(self) -> None:
        """Open the Settings overlay panel."""
        self.is_open = True

    def close(self) -> None:
        """Close the Settings overlay panel and clear any active text edit."""
        self.is_open = False
        self.editing_command = False
        self.command_buffer = ""

    def toggle(self) -> bool:
        """Toggle Settings panel open/closed and return new open state."""
        if self.is_open:
            self.close()
        else:
            self.open()
        return self.is_open

    def _active_shortcut(self, settings: AppSettings) -> ShortcutConfig | None:
        if not settings.shortcuts:
            return None
        if not (0 <= self.selected_shortcut_idx < len(settings.shortcuts)):
            self.selected_shortcut_idx = 0
        return settings.shortcuts[self.selected_shortcut_idx]

    def _render_toolbar(
        self,
        out: np.ndarray,
        view_state: Any,
        buttons: list[ButtonRect],
    ) -> None:
        h, w = out.shape[:2]
        active_mode = getattr(view_state, "app_mode", "draw")
        btn_h = 24
        y2 = max(btn_h + 4, h - 42)
        y1 = y2 - btn_h
        gap = 4

        specs: list[tuple[str, str, int, tuple[int, int, int], tuple[int, int, int]]] = []
        for mode_id, label, color in _MODE_ITEMS:
            is_active = active_mode == mode_id
            bg = (22, 48, 46) if (is_active and mode_id == "draw") else (30, 36, 44)
            if is_active and mode_id == "photo":
                bg = (26, 46, 58)
            elif is_active and mode_id == "record":
                bg = (48, 24, 30)
            border = color if is_active else (96, 108, 122)
            specs.append((f"mode_{mode_id}", label, 60, bg, border))
        specs.append(("view_cycle", "V", 28, (30, 36, 44), (110, 122, 136)))
        s_border = (90, 230, 190) if self.is_open else (140, 160, 178)
        s_bg = (26, 56, 52) if self.is_open else (34, 42, 52)
        specs.append(("settings_toggle", "S Settings", 88, s_bg, s_border))

        total_w = sum(item[2] for item in specs) + gap * (len(specs) - 1)
        x = max(8, w - 10 - total_w)

        for btn_id, label, bw, bg, border in specs:
            if x + bw > w - 4 and btn_id != "settings_toggle":
                continue
            x1 = max(4, min(x, w - bw - 4))
            rect = ButtonRect(btn_id, label, x1, y1, x1 + bw, y2)
            buttons.append(rect)
            _draw_button(out, rect, bg=bg, border=border, font_scale=0.41)
            x = x1 + bw + gap

    def _render_panel(
        self,
        out: np.ndarray,
        settings: AppSettings,
        view_state: Any,
        buttons: list[ButtonRect],
    ) -> None:
        h, w = out.shape[:2]
        panel_w = min(max(260, w - 24), 540)
        panel_h = min(max(200, h - 24), 322)
        px1 = max(6, (w - panel_w) // 2)
        py1 = max(6, (h - panel_h) // 2)
        px2 = min(w - 6, px1 + panel_w)
        py2 = min(h - 6, py1 + panel_h)
        pw = px2 - px1
        ph = py2 - py1

        roi = out[py1:py2, px1:px2]
        backdrop = np.full_like(roi, (18, 22, 28))
        out[py1:py2, px1:px2] = cv2.addWeighted(backdrop, 0.88, roi, 0.12, 0.0)
        cv2.rectangle(out, (px1, py1), (px2, py2), (90, 230, 190), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            out,
            "Settings (live edit -> settings.json)",
            (px1 + 14, py1 + 24),
            font,
            0.52,
            (235, 242, 248),
            1,
            cv2.LINE_AA,
        )

        # Compute responsive vertical spacing across 6 rows.
        inner_x = px1 + 14
        inner_w = pw - 28
        row_top = py1 + 36
        usable_h = max(140, ph - 46)
        row_step = max(26, usable_h // 6)
        btn_h = min(28, max(22, row_step - 8))

        # Row 1: Mode selector.
        y1 = row_top
        y2 = y1 + btn_h
        cv2.putText(out, "Mode:", (inner_x, y1 + btn_h - 7), font, 0.44, (190, 200, 212), 1, cv2.LINE_AA)
        active_mode = getattr(view_state, "app_mode", settings.mode)
        bx = inner_x + 62
        bw = max(56, (inner_w - 62 - 12) // 3)
        for mode_id, label, color in _MODE_ITEMS:
            is_active = active_mode == mode_id
            rect = ButtonRect(f"mode_{mode_id}", label[2:], bx, y1, bx + bw, y2)
            buttons.append(rect)
            _draw_button(
                out,
                rect,
                bg=(28, 56, 52) if is_active else (34, 40, 48),
                border=color if is_active else (96, 108, 122),
            )
            bx += bw + 6

        # Row 2: View selector.
        y1 = row_top + row_step
        y2 = y1 + btn_h
        cv2.putText(out, "View:", (inner_x, y1 + btn_h - 7), font, 0.44, (190, 200, 212), 1, cv2.LINE_AA)
        active_view = getattr(view_state, "view_mode", "overlay")
        bx = inner_x + 62
        for view_id, label in _VIEW_ITEMS:
            is_active = active_view == view_id
            rect = ButtonRect(f"view_{view_id}", label, bx, y1, bx + bw, y2)
            buttons.append(rect)
            _draw_button(
                out,
                rect,
                bg=(28, 52, 66) if is_active else (34, 40, 48),
                border=(0, 215, 255) if is_active else (96, 108, 122),
            )
            bx += bw + 6

        # Row 3: Shortcut selector + Enabled toggle.
        y1 = row_top + row_step * 2
        y2 = y1 + btn_h
        sc = self._active_shortcut(settings)
        if sc is None:
            rect = ButtonRect("add_shortcut", "+ Add Thumb+Pinky Shortcut", inner_x, y1, inner_x + inner_w, y2)
            buttons.append(rect)
            _draw_button(out, rect, bg=(32, 48, 56), border=(90, 230, 190))
        else:
            prev_r = ButtonRect("shortcut_prev", "<", inner_x, y1, inner_x + 28, y2)
            next_r = ButtonRect("shortcut_next", ">", inner_x + 32, y1, inner_x + 60, y2)
            toggle_w = 88
            toggle_r = ButtonRect(
                "shortcut_toggle",
                "ON" if sc.enabled else "OFF",
                inner_x + inner_w - toggle_w,
                y1,
                inner_x + inner_w,
                y2,
            )
            buttons.extend([prev_r, next_r, toggle_r])
            _draw_button(out, prev_r)
            _draw_button(out, next_r)
            _draw_button(
                out,
                toggle_r,
                bg=(26, 66, 46) if sc.enabled else (62, 34, 34),
                border=(90, 230, 150) if sc.enabled else (90, 100, 220),
            )
            label_text = _truncate_text(
                f"{self.selected_shortcut_idx + 1}/{len(settings.shortcuts)}: {sc.name}",
                max(10, (inner_w - 68 - toggle_w - 10) // 8),
            )
            cv2.putText(
                out,
                label_text,
                (inner_x + 68, y1 + btn_h - 7),
                font,
                0.44,
                (230, 236, 242),
                1,
                cv2.LINE_AA,
            )

            # Row 4: Finger A / Finger B / Action.
            y1 = row_top + row_step * 3
            y2 = y1 + btn_h
            fa_w = max(84, (inner_w - 12) // 3 - 10)
            fb_w = fa_w
            act_w = max(96, inner_w - fa_w - fb_w - 12)
            r_fa = ButtonRect("finger_a", f"A: {sc.fingers[0]}", inner_x, y1, inner_x + fa_w, y2)
            r_fb = ButtonRect(
                "finger_b",
                f"B: {sc.fingers[1]}",
                r_fa.x2 + 6,
                y1,
                r_fa.x2 + 6 + fb_w,
                y2,
            )
            r_act = ButtonRect(
                "shortcut_action",
                _truncate_text(sc.action, max(8, act_w // 8)),
                r_fb.x2 + 6,
                y1,
                inner_x + inner_w,
                y2,
            )
            buttons.extend([r_fa, r_fb, r_act])
            _draw_button(out, r_fa, border=(90, 230, 190))
            _draw_button(out, r_fb, border=(0, 215, 255))
            _draw_button(out, r_act, border=(255, 190, 60))

            # Row 5: Inline Command input box.
            y1 = row_top + row_step * 4
            y2 = y1 + btn_h
            if self.editing_command:
                display_cmd = self.command_buffer + "|"
                cmd_bg = (22, 34, 42)
                cmd_border = (90, 230, 190)
                hint = "Enter: save  |  Esc: cancel  |  Backspace: delete"
            else:
                joined = " ".join(sc.command)
                display_cmd = joined if joined else "(click to type app command)"
                cmd_bg = (26, 30, 36)
                cmd_border = (110, 122, 138)
                hint = "Click box to type command (e.g. gnome-calculator)"
            max_chars = max(12, (inner_w - 16) // 8)
            cmd_rect = ButtonRect(
                "command_input",
                _truncate_text(display_cmd, max_chars),
                inner_x,
                y1,
                inner_x + inner_w,
                y2,
            )
            buttons.append(cmd_rect)
            _draw_button(
                out,
                cmd_rect,
                bg=cmd_bg,
                border=cmd_border,
                text_color=(240, 246, 250) if (self.editing_command or sc.command) else (150, 162, 174),
                font_scale=0.42,
            )
            cv2.putText(
                out,
                hint,
                (inner_x, min(py2 - 42, y2 + 13)),
                font,
                0.38,
                (170, 182, 196),
                1,
                cv2.LINE_AA,
            )

        # Row 6: Save & Apply / Close [S].
        y2 = py2 - 12
        y1 = max(py1 + 20, y2 - max(24, btn_h))
        half_w = (inner_w - 10) // 2
        save_r = ButtonRect("save_apply", "Save & Apply", inner_x, y1, inner_x + half_w, y2)
        close_r = ButtonRect(
            "close_panel", "Close [S]", inner_x + half_w + 10, y1, inner_x + inner_w, y2
        )
        buttons.extend([save_r, close_r])
        _draw_button(out, save_r, bg=(26, 68, 52), border=(90, 230, 150))
        _draw_button(out, close_r, bg=(46, 48, 56), border=(150, 160, 172))

    def render(
        self,
        frame: np.ndarray,
        settings: AppSettings,
        view_state: Any,
        *,
        settings_button_only: bool = False,
        in_place: bool = False,
    ) -> np.ndarray:
        """Draw toolbar buttons and optional Settings overlay onto a frame copy (or in-place)."""
        out = frame if in_place else frame.copy()
        buttons: list[ButtonRect] = []
        self._render_toolbar(out, view_state, buttons)
        if self.is_open and not settings_button_only:
            self._render_panel(out, settings, view_state, buttons)
        self.last_buttons = buttons
        return out

    def _commit_command_buffer(self, sc: ShortcutConfig) -> tuple[bool, str]:
        stripped = self.command_buffer.strip()
        if not stripped:
            sc.command = ()
            return (True, "Cleared command")
        try:
            args = shlex.split(stripped)
        except ValueError:
            return (False, "Invalid quotes in command")
        sc.command = tuple(args)
        if args and sc.action == "open_app":
            sc.enabled = True
        return (True, f"Command: {' '.join(args)}")

    def handle_click(
        self,
        x: int,
        y: int,
        settings: AppSettings,
        view_state: Any,
        settings_path: Path | None = None,
    ) -> tuple[bool, str | None, bool]:
        """Hit-test a mouse click against ``last_buttons``.

        Returns:
            ``(consumed, toast_message, reload_needed)``
        """
        matched: ButtonRect | None = None
        for rect in reversed(self.last_buttons):
            if rect.contains(x, y):
                matched = rect
                break
        if matched is None:
            return (False, None, False)

        bid = matched.id
        if bid == "settings_toggle":
            opened = self.toggle()
            return (True, "Settings opened" if opened else "Settings closed", False)
        if bid == "close_panel":
            self.close()
            return (True, "Settings closed", False)
        if bid == "view_cycle":
            if hasattr(view_state, "cycle_view"):
                new_view = view_state.cycle_view()
                return (True, f"View: {new_view}", False)
            return (True, None, False)
        if bid.startswith("mode_"):
            mode = bid[len("mode_") :]
            if hasattr(view_state, "set_mode"):
                view_state.set_mode(mode)
            settings.mode = mode
            return (True, f"Mode: {mode.upper()}", False)
        if bid.startswith("view_"):
            view_mode = bid[len("view_") :]
            if hasattr(view_state, "view_mode"):
                view_state.view_mode = view_mode
                view_state.show_camera = view_mode != "canvas-only"
            return (True, f"View: {view_mode}", False)
        if bid == "add_shortcut":
            settings.shortcuts.append(
                ShortcutConfig(
                    id="thumb_pinky_app",
                    name="Open custom app",
                    fingers=("Thumb", "Pinky"),
                    action="open_app",
                    command=(),
                    enabled=False,
                )
            )
            self.selected_shortcut_idx = len(settings.shortcuts) - 1
            return (True, "Added Thumb+Pinky shortcut", False)

        sc = self._active_shortcut(settings)
        if bid == "shortcut_prev" and settings.shortcuts:
            self.editing_command = False
            self.selected_shortcut_idx = (self.selected_shortcut_idx - 1) % len(settings.shortcuts)
            return (True, None, False)
        if bid == "shortcut_next" and settings.shortcuts:
            self.editing_command = False
            self.selected_shortcut_idx = (self.selected_shortcut_idx + 1) % len(settings.shortcuts)
            return (True, None, False)
        if bid == "shortcut_toggle" and sc is not None:
            sc.enabled = not sc.enabled
            state = "ON" if sc.enabled else "OFF"
            return (True, f"{sc.fingers[0]}+{sc.fingers[1]}: {state}", False)
        if bid == "finger_a" and sc is not None:
            sc.fingers = (_next_finger(sc.fingers[0], sc.fingers[1]), sc.fingers[1])
            return (True, f"Pair: {sc.fingers[0]}+{sc.fingers[1]}", False)
        if bid == "finger_b" and sc is not None:
            sc.fingers = (sc.fingers[0], _next_finger(sc.fingers[1], sc.fingers[0]))
            return (True, f"Pair: {sc.fingers[0]}+{sc.fingers[1]}", False)
        if bid == "shortcut_action" and sc is not None:
            sc.action = _next_action(sc.action)
            return (True, f"Action: {sc.action}", False)
        if bid == "command_input" and sc is not None:
            self.editing_command = True
            self.command_buffer = " ".join(sc.command)
            return (True, "Type app command, Enter to save", False)
        if bid == "save_apply":
            if self.editing_command and sc is not None:
                ok, msg = self._commit_command_buffer(sc)
                if not ok:
                    return (True, msg, False)
                self.editing_command = False
            if hasattr(view_state, "app_mode"):
                settings.mode = view_state.app_mode
            if settings_path is not None:
                save_settings(settings, settings_path)
            active_count = sum(1 for item in settings.shortcuts if item.enabled)
            return (True, f"Settings saved & applied ({active_count} active)", True)

        return (False, None, False)

    def handle_key(
        self,
        key: int,
        settings: AppSettings,
        settings_path: Path | None = None,
    ) -> tuple[bool, str | None, bool]:
        """Handle inline command text input while ``editing_command`` is True.

        Returns:
            ``(consumed, toast_message, reload_needed)``
        """
        if not self.editing_command or key is None or key < 0:
            return (False, None, False)

        code = int(key) & 0xFF
        if code == 27:  # Escape cancels edit without quitting app.
            self.editing_command = False
            self.command_buffer = ""
            return (True, "Command edit cancelled", False)

        if code in (10, 13):  # Enter commits & saves.
            sc = self._active_shortcut(settings)
            if sc is None:
                self.editing_command = False
                return (True, "No active shortcut", False)
            ok, msg = self._commit_command_buffer(sc)
            if not ok:
                return (True, msg, False)
            self.editing_command = False
            if settings_path is not None:
                save_settings(settings, settings_path)
            return (True, f"Saved {msg}" if sc.command else "Saved cleared command", True)

        if code in (8, 127):  # Backspace deletes last character.
            self.command_buffer = self.command_buffer[:-1]
            return (True, None, False)

        if 32 <= code <= 126:  # Printable ASCII.
            self.command_buffer += chr(code)
            return (True, None, False)

        # Swallow other keys while typing so app hotkeys never fire accidentally.
        return (True, None, False)
