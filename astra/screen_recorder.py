"""Linux screen recording worker. The desktop portal grants one chosen stream."""

import sys
import tempfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gio, GLib, Gst

DESKTOP = "org.freedesktop.portal.Desktop"
ROOT = "/org/freedesktop/portal/desktop"
SCREENCAST = "org.freedesktop.portal.ScreenCast"
SESSION = "org.freedesktop.portal.Session"
OUTPUT = Path(__file__).resolve().parent / "screen_recordings"


class Cancelled(Exception):
    pass


def request(bus, method, signature, args, options):
    """Subscribe before calling the portal so fast responses cannot be missed."""
    token = "astra_" + uuid4().hex
    sender = bus.get_unique_name()[1:].replace(".", "_")
    path = f"{ROOT}/request/{sender}/{token}"
    loop = GLib.MainLoop()
    response = []

    def received(connection, sender, path, interface, signal, parameters):
        response.extend(parameters.unpack())
        loop.quit()

    subscription = bus.signal_subscribe(
        DESKTOP,
        "org.freedesktop.portal.Request",
        "Response",
        path,
        None,
        Gio.DBusSignalFlags.NONE,
        received,
    )
    try:
        options["handle_token"] = GLib.Variant("s", token)
        result = bus.call_sync(
            DESKTOP,
            ROOT,
            SCREENCAST,
            method,
            GLib.Variant(signature, (*args, options)),
            GLib.VariantType.new("(o)"),
            Gio.DBusCallFlags.NONE,
            10000,
            None,
        )
        if result.unpack()[0] != path:
            raise RuntimeError("Incompatible desktop portal request handle")

        # Closing Astra or cancelling from its toolbar closes the control pipe.
        # This must also work while the desktop chooser is awaiting a response.
        def cancel(*args):
            loop.quit()
            return True

        watcher = GLib.io_add_watch(
            sys.stdin, GLib.PRIORITY_DEFAULT, GLib.IO_HUP | GLib.IO_ERR, cancel
        )
        try:
            loop.run()
        finally:
            GLib.source_remove(watcher)
    finally:
        bus.signal_unsubscribe(subscription)
    if not response or response[0] == 1:
        raise Cancelled
    if response[0] != 0:
        raise RuntimeError(f"The desktop declined {method}")
    return response[1]


def record(source, bus=None, session=None, *, chess_feed=False):
    """Encode the selected source until the app closes stdin or sharing ends."""
    OUTPUT.mkdir(exist_ok=True)
    prefix = datetime.now().strftime("screen_%Y%m%d_%H%M%S_")
    raw = (
        source + " ! queue max-size-buffers=4 leaky=downstream ! videoconvert "
        "! video/x-raw,format=I420"
    )
    video = (
        " ! vp8enc deadline=1 cpu-used=8 threads=4 "
        "target-bitrate=6000000 keyframe-max-dist=60 ! webmmux ! filesink name=output"
    )
    if chess_feed:
        # PipeWire can go silent as soon as an animation finishes. Rate-limit
        # the preview consumer, keeping the newest frame queued. A videorate
        # drop filter can discard the final frame until the next mouse event.
        raw += (
            " ! tee name=split split. ! queue leaky=downstream max-size-buffers=1 "
            "! identity sleep-time=80000 "
            "! jpegenc quality=92 ! appsink name=analysis sync=false "
            "max-buffers=1 drop=true wait-on-eos=false split. ! queue"
        )
    pipeline = Gst.parse_launch(raw + video)
    with tempfile.NamedTemporaryFile(
        dir=OUTPUT, prefix=prefix, suffix=".webm", delete=False
    ) as f:
        path = Path(f.name)
    pipeline.get_by_name("output").set_property("location", str(path))
    loop = GLib.MainLoop()
    started = False
    complete = False
    stopping = False

    def stop(*args):
        nonlocal stopping
        if not stopping:
            stopping = True
            if not started or not pipeline.send_event(Gst.Event.new_eos()):
                loop.quit()
            else:
                GLib.timeout_add_seconds(4, loop.quit)
        return False

    def message(bus, msg):
        nonlocal started, complete
        if msg.type == Gst.MessageType.ERROR:
            print(msg.parse_error()[0], file=sys.stderr)
            loop.quit()
        elif msg.type == Gst.MessageType.EOS:
            complete = True
            loop.quit()
        elif (
            msg.type == Gst.MessageType.STATE_CHANGED
            and msg.src == pipeline
            and msg.parse_state_changed()[1] == Gst.State.PLAYING
            and not started
        ):
            started = True
            if not chess_feed:
                print("recording", flush=True)

    def deliver():
        sample = sink.emit("try-pull-sample", 0)
        if sample is not None:
            buffer = sample.get_buffer()
            data = buffer.extract_dup(0, buffer.get_size())
            try:
                sys.stdout.buffer.write(len(data).to_bytes(4, "big") + data)
                sys.stdout.buffer.flush()
            except BrokenPipeError:
                return stop()
        return not stopping

    if chess_feed:
        sink = pipeline.get_by_name("analysis")
        GLib.timeout_add(90, deliver)

    messages = pipeline.get_bus()
    messages.add_signal_watch()
    messages.connect("message", message)
    GLib.io_add_watch(
        sys.stdin, GLib.PRIORITY_DEFAULT, GLib.IO_HUP | GLib.IO_IN | GLib.IO_ERR, stop
    )
    if bus:
        bus.signal_subscribe(
            DESKTOP, SESSION, "Closed", session, None, Gio.DBusSignalFlags.NONE, stop
        )
    try:
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Failed to start video encoder")
        loop.run()
    finally:
        pipeline.set_state(Gst.State.NULL)
        messages.remove_signal_watch()
        if not started or not path.stat().st_size:
            path.unlink(missing_ok=True)
    if stopping and not started:
        raise Cancelled
    if not complete or not path.exists():
        raise RuntimeError("Screen recording did not finish cleanly")


def main():
    Gst.init(None)
    chess_feed = "--chess" in sys.argv
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    created = request(
        bus,
        "CreateSession",
        "(a{sv})",
        (),
        {"session_handle_token": GLib.Variant("s", "astra_" + uuid4().hex)},
    )
    session = created["session_handle"]
    try:
        request(
            bus,
            "SelectSources",
            "(oa{sv})",
            (session,),
            {
                "types": GLib.Variant("u", 3),  # One monitor or window.
                # Keep the pointer out of captured chess piece outlines.
                "cursor_mode": GLib.Variant("u", 1 if chess_feed else 2),
            },
        )
        reply = request(bus, "Start", "(osa{sv})", (session, ""), {})
        node, properties = reply["streams"][0]
        handle, descriptors = bus.call_with_unix_fd_list_sync(
            DESKTOP,
            ROOT,
            SCREENCAST,
            "OpenPipeWireRemote",
            GLib.Variant("(oa{sv})", (session, {})),
            GLib.VariantType.new("(h)"),
            Gio.DBusCallFlags.NONE,
            10000,
            None,
            None,
        )
        fd = descriptors.get(handle.unpack()[0])
        target = f"path={int(node)}"
        if "pipewire-serial" in properties:
            target = f"target-object={int(properties['pipewire-serial'])}"
        record(
            f"pipewiresrc fd={fd} {target} do-timestamp=true",
            bus,
            session,
            chess_feed=chess_feed,
        )
    finally:
        try:
            bus.call_sync(
                DESKTOP,
                session,
                SESSION,
                "Close",
                None,
                None,
                Gio.DBusCallFlags.NONE,
                1000,
                None,
            )
        except GLib.Error:
            pass  # Sharing may have ended through the desktop controls.


if __name__ == "__main__":
    try:
        main()
    except Cancelled:
        sys.exit(2)
