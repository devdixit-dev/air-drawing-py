from unittest.mock import Mock

import pytest

import controls
import shortcuts
from shutter import PinchShutter
from tracker import Hand


def test_bindings_roundtrip_and_executable_path(tmp_path, monkeypatch):
    monkeypatch.setattr(shortcuts, "CONFIG", tmp_path / "settings.json")
    assert shortcuts.load_settings() == shortcuts.DEFAULTS
    path = tmp_path / "Sample app"
    path.touch(mode=0o700)
    bindings = dict(
        shortcuts.DEFAULTS, Pinky=f"file:{path}", Ring="desktop:org.example.App.desktop"
    )
    shortcuts.save_settings(bindings)
    assert shortcuts.load_settings() == bindings
    assert shortcuts.launch_command(bindings["Pinky"]) == [str(path)]
    assert shortcuts.launch_command(bindings["Ring"]) == [
        "gtk-launch",
        "org.example.App.desktop",
    ]
    with pytest.raises(ValueError):
        shortcuts.save_settings(dict(bindings, Pinky="desktop:foo;bar.desktop"))
    assert shortcuts.load_settings() == bindings


def test_thumb_pinky_action_requires_hold_then_release():
    bindings = dict(shortcuts.DEFAULTS, Pinky="desktop:org.example.App.desktop")
    shutter = PinchShutter()
    tips = {"Thumb": (0.2, 0.4, 0), "Index": (0.5, 0.4, 0), "Pinky": (0.21, 0.4, 0)}
    hand = Hand("Left", (0.2, 0.8), tips, (0.1, 0.5), (0.2, 0.5), (0.3, 0.5))

    def trigger(ms):
        return shutter.update((hand,), (640, 480), ms * 1_000_000, bindings)

    assert not trigger(0) and not trigger(200)
    assert trigger(400) == bindings["Pinky"]
    assert not trigger(600)
    tips["Pinky"] = (0.6, 0.4, 0)
    assert not trigger(700) and not trigger(800)
    tips["Middle"] = (0.2, 0.41, 0)
    assert not trigger(900) and not trigger(1100)
    assert trigger(1300) == "record"


def test_short_pinch_started_in_draw_cannot_trigger_an_app_after_switch():
    bindings = dict(shortcuts.DEFAULTS, Pinky="desktop:org.example.App.desktop")
    tips = {"Thumb": (0.2, 0.4, 0), "Pinky": (0.21, 0.4, 0)}
    hand = Hand("Left", (0.2, 0.8), tips, (0.1, 0.5), (0.2, 0.5), (0.3, 0.5))
    shutter = PinchShutter()
    assert shutter.update((hand,), (640, 480), 0, bindings, drawing=True) is None
    for ms in (50, 250, 450, 650):
        assert shutter.update((hand,), (640, 480), ms * 1_000_000, bindings) is None


def test_record_session_start_stop_and_cancel(monkeypatch):
    monkeypatch.setattr(controls, "load_settings", shortcuts.DEFAULTS.copy)
    child = Mock()
    child.poll.return_value = None
    child.stdout.read.return_value = b"recording\n"
    monkeypatch.setattr(controls.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(controls.os, "set_blocking", Mock())
    ui = controls.Controls()
    ui.toggle_recording()
    assert ui.phase == "Choose screen"
    ui.poll()
    assert ui.recording_status().startswith("REC ")
    ui.toggle_recording()
    assert ui.phase == "Finishing"
    child.stdin.close.assert_called_once()
    child.poll.return_value = 0
    ui.poll()
    assert not ui.phase and ui.notice == "Recording saved"
    ui.toggle_recording()
    child.poll.return_value = 2
    ui.poll()
    assert not ui.phase and ui.notice == "Recording cancelled"
