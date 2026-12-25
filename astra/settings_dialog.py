"""Native Linux gesture preferences, run using the desktop Python installation."""

import sys
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import Gio, Gtk

from shortcuts import (
    ACTIONS,
    DEFAULTS,
    chess_options,
    load_settings,
    save_chess_options,
    save_settings,
)


class Settings(Gtk.Dialog):
    def __init__(self):
        super().__init__(title="Astra  /  Settings")
        self.set_default_size(570, -1)
        self.set_position(Gtk.WindowPosition.CENTER)
        self.set_border_width(14)
        self.add_button("Cancel", Gtk.ResponseType.CANCEL)
        self.add_button(
            "Save settings", Gtk.ResponseType.OK
        ).get_style_context().add_class("suggested-action")
        box = self.get_content_area()
        box.set_spacing(12)
        chess_row = Gtk.Box(spacing=12)
        chess_row.add(Gtk.Label(label="Chess coach", xalign=0))
        self.source = Gtk.ComboBoxText(hexpand=True)
        self.source.append("screen", "Screen recording")
        self.source.append("camera", "Camera")
        self.source.set_active_id(chess_options()["source"])
        chess_row.add(self.source)
        launch = Gtk.Button(label="Open chess")
        launch.connect("clicked", lambda *_: self.response(3))
        chess_row.add(launch)
        box.add(chess_row)
        box.add(Gtk.Separator())
        heading = Gtk.Label(xalign=0)
        heading.set_markup('<span size="x-large" weight="bold">Pinch shortcuts</span>')
        box.add(heading)
        box.add(
            Gtk.Label(
                label="Touch your thumb to a finger on either hand to run its action.",
                xalign=0,
            )
        )
        try:
            bindings = load_settings()
        except (OSError, ValueError):
            bindings = DEFAULTS.copy()
            box.add(
                Gtk.Label(
                    label="Could not load previous shortcuts. Showing defaults.",
                    xalign=0,
                )
            )

        grid = Gtk.Grid(column_spacing=12, row_spacing=12, margin_top=8)
        box.add(grid)
        self.choices = {}
        apps = sorted(
            (a.get_display_name(), a.get_id())
            for a in Gio.AppInfo.get_all()
            if a.should_show() and a.get_id()
        )
        for row, (finger, action) in enumerate(bindings.items()):
            grid.attach(Gtk.Label(label="Thumb + " + finger, xalign=0), 0, row, 1, 1)
            combo = Gtk.ComboBoxText()
            combo.set_hexpand(True)
            for key, label in ACTIONS.items():
                combo.append(key, label)
            for name, desktop_id in apps:
                combo.append("desktop:" + desktop_id, "Open  ·  " + name)
            if not combo.set_active_id(action):
                combo.append(action, "Open  ·  " + Path(action.partition(":")[2]).name)
                combo.set_active_id(action)
            self.choices[finger] = combo
            grid.attach(combo, 1, row, 1, 1)
            browse = Gtk.Button(label="Browse…")
            browse.set_tooltip_text("Choose an executable, including an AppImage")
            browse.connect("clicked", self.browse, combo)
            grid.attach(browse, 2, row, 1, 1)
        box.add(
            Gtk.Label(
                label="Select an installed app in the list or browse for an executable.",
                xalign=0,
            )
        )
        restore = Gtk.Button(label="Restore defaults", halign=Gtk.Align.START)
        restore.connect("clicked", self.reset)
        box.add(restore)
        self.show_all()

    def reset(self, button):
        for finger, combo in self.choices.items():
            combo.set_active_id(DEFAULTS[finger])

    def browse(self, button, combo):
        chooser = Gtk.FileChooserDialog(
            title="Choose an application",
            transient_for=self,
            action=Gtk.FileChooserAction.OPEN,
        )
        chooser.add_buttons(
            "Cancel", Gtk.ResponseType.CANCEL, "Choose", Gtk.ResponseType.OK
        )
        if chooser.run() == Gtk.ResponseType.OK:
            path = Path(chooser.get_filename())
            action = "file:" + str(path)
            combo.append(action, "Open  ·  " + path.name)
            combo.set_active_id(action)
        chooser.destroy()

    def commit(self):
        save_settings(
            {name: combo.get_active_id() for name, combo in self.choices.items()}
        )
        save_chess_options(dict(chess_options(), source=self.source.get_active_id()))


def main():
    dialog = Settings()
    try:
        while (response := dialog.run()) in (Gtk.ResponseType.OK, 3):
            try:
                if response == 3:
                    save_chess_options(
                        dict(chess_options(), source=dialog.source.get_active_id())
                    )
                    return 3
                dialog.commit()
                return 0
            except (ValueError, OSError) as error:
                message = Gtk.MessageDialog(
                    transient_for=dialog,
                    message_type=Gtk.MessageType.ERROR,
                    buttons=Gtk.ButtonsType.CLOSE,
                    text=str(error),
                )
                message.run()
                message.destroy()
        return 2
    finally:
        dialog.destroy()


if __name__ == "__main__":
    sys.exit(main())
