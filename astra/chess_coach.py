"""Astra chess setup, four-corner calibration and non-modal advice window."""

import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import messagebox, simpledialog

import chess
import chess.engine
import cv2
import numpy as np
from PIL import Image, ImageTk

from chess_analysis import (
    CELL,
    SIZE,
    BoardReader,
    BoardTracker,
    board_transform,
    check_setup,
    correction,
    engine_path,
    find_screen_board,
    suggestion,
)
from chess_lessons import load_wins
from chess_source import FrameSource
from shortcuts import chess_options, save_chess_options

BG = "#10181e"
PANEL = "#203039"
TEXT = "#f0f5f6"
MUTED = "#afc1ca"
MINT = "#63e6be"
AMBER = "#ffca84"
FONT = "Helvetica"


def study_position(board, wins):
    with chess.engine.SimpleEngine.popen_uci(engine_path(), timeout=4) as engine:
        return suggestion(engine, board, wins=wins)


def label(parent, text, size=10, color=TEXT, bold=False, **kwargs):
    item = tk.Label(
        parent,
        text=text,
        font=(FONT, size, "bold" if bold else "normal"),
        fg=color,
        bg=BG,
        anchor="w",
        justify="left",
        **kwargs,
    )
    item.pack(fill="x")
    return item


def button(parent, text, callback, primary=False):
    return tk.Button(
        parent,
        text=text,
        command=callback,
        relief="flat",
        bd=0,
        font=(FONT, 10, "bold"),
        pady=8,
        padx=12,
        cursor="hand2",
        fg=BG if primary else TEXT,
        bg=MINT if primary else PANEL,
        activebackground="#9aebd3",
        activeforeground=BG,
    )


class Coach:
    def __init__(self, root, camera_index=0):
        self.root = root
        self.camera_index = camera_index
        root.title("Astra Chess")
        root.configure(bg=BG)
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", root.quit)
        self.source = self.engine = self.future = self.timer = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.setup()

    def page(self, width, popup=False):
        if self.timer:
            self.root.after_cancel(self.timer)
            self.timer = None
        for widget in self.root.winfo_children():
            widget.destroy()
        self.root.attributes("-topmost", popup)
        self.root.geometry("")
        self.box = tk.Frame(self.root, bg=BG, padx=20, pady=18)
        self.box.pack()
        tk.Frame(self.box, width=width, height=1, bg=BG).pack()
        label(self.box, "ASTRA   /   CHESS", 10, MINT, True)

    def center(self):
        self.root.update_idletasks()
        x = max(0, (self.root.winfo_screenwidth() - self.root.winfo_reqwidth()) // 2)
        y = max(0, (self.root.winfo_screenheight() - self.root.winfo_reqheight()) // 2)
        self.root.geometry(f"+{x}+{y}")

    def setup(self, notice=""):
        self.page(426)
        self.wins = load_wins()
        label(self.box, "Game settings", 21, TEXT, True, pady=8)
        options = chess_options()
        self.fields = {}
        for key, title, choices in (
            (
                "source",
                "Board source",
                (("Screen recording", "screen"), ("Camera", "camera")),
            ),
            ("side", "I play", (("White", "white"), ("Black", "black"))),
            (
                "bottom",
                "Closest to the bottom of the image",
                (("White", "white"), ("Black", "black")),
            ),
        ):
            label(self.box, title, 10, MUTED, pady=6)
            field = self.fields[key] = tk.StringVar(self.root, options[key])
            row = tk.Frame(self.box, bg=BG)
            row.pack(fill="x", pady=(0, 7))
            for i, (caption, value) in enumerate(choices):
                row.columnconfigure(i, weight=1, uniform="buttons")
                tk.Radiobutton(
                    row,
                    text=caption,
                    variable=field,
                    value=value,
                    indicatoron=False,
                    selectcolor="#226052",
                    fg=TEXT,
                    bg=PANEL,
                    font=(FONT, 10, "bold"),
                    bd=0,
                    relief="flat",
                    activebackground="#317060",
                    activeforeground=TEXT,
                    pady=9,
                    cursor="hand2",
                ).grid(row=0, column=i, sticky="ew", padx=(0, 3))
        label(
            self.box,
            "Moves (e4 c5) or FEN   ·   Blank for a new game",
            10,
            MUTED,
            pady=6,
        )
        self.position_text = tk.StringVar(self.root)
        self.fen = tk.Entry(
            self.box,
            textvariable=self.position_text,
            bg=PANEL,
            fg=TEXT,
            insertbackground=TEXT,
            relief="flat",
            font=("DejaVu Sans Mono", 10),
            width=40,
        )
        self.fen.pack(fill="x", ipady=7)
        self.info = label(
            self.box, notice, 10, AMBER if notice else MUTED, wraplength=415, pady=10
        )

        def explain(*args):
            msg = (
                "Choose the game window in the system picker. The video is saved in screen_recordings/."
                if self.fields["source"].get() == "screen"
                else "Point a steady camera straight down at the board. Camera frames stay in memory."
            )
            self.info.configure(text=msg, fg=MUTED)

        self.fields["source"].trace_add("write", explain)
        self.position_text.trace_add("write", explain)
        if not notice:
            explain()
        row = tk.Frame(self.box, bg=BG)
        row.pack(fill="x", pady=4)
        self.study_button = button(row, "Suggest move", self.study)
        self.study_button.pack(side="left", expand=True, fill="x", padx=(0, 6))
        self.start_button = button(row, "Set up board", self.start, True)
        self.start_button.pack(side="right", expand=True, fill="x")
        label(
            self.box, "For practice and games that allow engine help.", 9, MUTED, pady=6
        )
        self.center()

    def study(self):
        """Preview advice for the side to move without opening a capture source."""
        try:
            board = correction(chess.Board(), self.fen.get())
        except ValueError as error:
            self.info.configure(text=str(error), fg=AMBER)
            return
        side = "White" if board.turn else "Black"
        self.info.configure(text=f"Analysing for {side}...", fg=MUTED)
        for widget in (self.study_button, self.start_button, self.fen):
            widget.configure(state="disabled")
        future = self.executor.submit(study_position, board, self.wins)

        def show():
            if not future.done():
                self.timer = self.root.after(60, show)
                return
            self.timer = None
            for widget in (self.study_button, self.start_button, self.fen):
                widget.configure(state="normal")
            try:
                move, detail = future.result()
                title = move if board.is_game_over() else f"{side} to move   ·   {move}"
                self.info.configure(text=f"{title}\n{detail}", fg=MINT)
            except (
                chess.engine.EngineError,
                OSError,
                TimeoutError,
                ValueError,
            ) as error:
                self.info.configure(text=str(error), fg=AMBER)

        show()

    def start(self):
        options = {k: v.get() for k, v in self.fields.items()}
        try:
            self.board = correction(chess.Board(), self.fen.get())
            binary = engine_path()
            save_chess_options(options)
            self.engine = chess.engine.SimpleEngine.popen_uci(binary, timeout=4)
            self.source = FrameSource(options["source"], self.camera_index)
        except (ValueError, OSError, TimeoutError, chess.engine.EngineError) as error:
            self.stop()
            self.info.configure(text=str(error), fg=AMBER)
            return
        self.white_bottom = options["bottom"] == "white"
        self.player = options["side"] == "white"
        self.screen = options["source"] == "screen"
        self.page(420)
        label(
            self.box,
            "Choose the game window" if self.screen else "Opening camera...",
            16,
            TEXT,
            True,
            pady=12,
        )
        label(self.box, "Waiting for the first frame...", 10, MUTED)
        button(self.box, "Cancel", self.back).pack(fill="x", pady=12)
        self.center()
        self.wait_frame()

    def wait_frame(self):
        if self.source.error:
            self.back(self.source.error)
        elif self.source.frame is None:
            self.timer = self.root.after(80, self.wait_frame)
        else:
            self.refresh()

    def refresh(self):
        # Hide setup briefly so it cannot cover the board on a shared monitor.
        self.root.withdraw()
        self.timer = self.root.after(750, self.calibrate)

    def calibrate(self):
        self.root.deiconify()
        if self.source.error:
            self.back(self.source.error)
            return
        self.frozen = self.source.frame
        h, w = self.frozen.shape[:2]
        self.scale = min(
            (self.root.winfo_screenwidth() - 90) / w,
            (self.root.winfo_screenheight() - 245) / h,
            1050 / w,
            1.5,
        )
        width, height = round(self.scale * w), round(self.scale * h)
        self.page(max(460, width))
        self.points = []
        self.message = label(self.box, "", 11, TEXT, True, pady=8)
        self.image = ImageTk.PhotoImage(
            Image.fromarray(
                cv2.cvtColor(
                    cv2.resize(self.frozen, (width, height)), cv2.COLOR_BGR2RGB
                )
            )
        )
        self.surface = tk.Canvas(
            self.box,
            width=width,
            height=height,
            highlightthickness=0,
            cursor="crosshair",
        )
        self.surface.pack()
        self.surface.create_image(0, 0, image=self.image, anchor="nw")
        self.surface.bind("<Button-1>", self.corner)
        self.surface.bind("<Button-3>", lambda _: self.reset_corners())
        row = tk.Frame(self.box, bg=BG)
        row.pack(fill="x", pady=(12, 0))
        button(row, "Back", self.back).pack(side="left")
        button(row, "Refresh", self.refresh).pack(side="left", padx=6)
        button(row, "Reset corners", self.reset_corners).pack(side="left")
        self.go = button(row, "Start analysis", self.track, True)
        self.go.pack(side="right")
        self.reset_corners()
        if self.screen:
            for x, y in find_screen_board(self.frozen) or []:
                self.mark_corner(x * self.scale, y * self.scale)
        self.center()

    def reset_corners(self):
        self.points = []
        self.surface.delete("mark")
        self.message.configure(
            text="1 / 4    Click the top-left outer corner of the 8 × 8 grid.", fg=TEXT
        )
        self.go.configure(state="disabled")

    def corner(self, event):
        self.mark_corner(event.x, event.y)

    def mark_corner(self, x, y):
        if len(self.points) >= 4:
            return
        if self.points:
            a, b = self.points[-1]
            self.surface.create_line(
                a * self.scale, b * self.scale, x, y, fill=MINT, width=2, tags="mark"
            )
        self.points.append((x / self.scale, y / self.scale))
        self.surface.create_oval(
            x - 4, y - 4, x + 4, y + 4, outline=BG, fill=MINT, tags="mark"
        )
        n = len(self.points)
        if n < 4:
            self.message.configure(
                text=f"{n + 1} / 4    Click the {('top-right', 'bottom-right', 'bottom-left')[n - 1]} outer corner."
            )
            return
        try:
            self.transform = board_transform(self.points)
        except ValueError:
            self.reset_corners()
            self.message.configure(
                text="Try again from the top left, moving clockwise."
            )
            return
        a, b = self.points[0]
        self.surface.create_line(
            x, y, a * self.scale, b * self.scale, fill=MINT, width=2, tags="mark"
        )
        # Project the inner grid back onto the preview so calibration errors
        # are visible even when the camera looks down at a slight angle.
        lines = []
        for v in range(CELL, SIZE, CELL):
            lines.extend([[(v, 0), (v, SIZE)], [(0, v), (SIZE, v)]])
        grid = cv2.perspectiveTransform(
            np.float32(lines), np.linalg.inv(self.transform)
        )
        for line in grid * self.scale:
            self.surface.create_line(
                *line.flatten().tolist(), fill=MINT, dash=(3, 4), tags="mark"
            )
        self.message.configure(text="Check the grid. Start before the next move.")
        self.go.configure(state="normal")

    def features(self, frame):
        return self.reader.read(frame)

    def track(self):
        self.reader = BoardReader(
            self.transform, self.white_bottom, camera=not self.screen
        )
        reference = self.features(self.frozen)
        try:
            check_setup(self.board, reference)
        except ValueError as error:
            self.message.configure(text=str(error), fg=AMBER)
            return
        self.tracker = BoardTracker(self.board, reference, screen=self.screen)
        self.source_size = self.frozen.shape[:2]
        self.frozen = self.image = None
        self.page(296, popup=True)
        self.turn = label(self.box, "", 11, MUTED, pady=6)
        self.move = label(self.box, "", 27, MINT, True)
        self.detail = label(self.box, "", 11, TEXT, wraplength=294, pady=5)
        self.last = label(self.box, "", 10, MUTED, pady=5)
        self.status = label(self.box, "", 9, AMBER, wraplength=294)
        row = tk.Frame(self.box, bg=BG)
        row.pack(fill="x", pady=(12, 0))
        button(row, "Correct position", self.correct).pack(side="left")
        button(row, "Stop", self.back).pack(side="right")
        self.root.update_idletasks()
        right = max(0, self.root.winfo_screenwidth() - self.root.winfo_reqwidth() - 32)
        # Use the wider margin when sharing the entire desktop.
        board_on_right = self.points[0][0] + self.points[1][0] > self.source_size[1]
        self.root.geometry(f"+{32 if self.screen and board_on_right else right}+65")
        self.uncertain_since = None
        self.analyse()
        self.tick()

    def analyse(self):
        board = self.tracker.board
        self.advice = None
        self.last.configure(
            text=("Last move   " + board.peek().uci())
            if board.move_stack
            else "Starting position"
        )
        self.future = None
        self.turn.configure(text=("White" if board.turn else "Black") + " to move")
        if board.is_game_over():
            self.advice = ("Game over", board.result())
        elif board.turn == self.player:
            self.future = self.executor.submit(
                suggestion, self.engine, board.copy(), wins=self.wins
            )
        else:
            self.advice = ("Waiting", "Watching for the opponent's move")

    def tick(self):
        if self.source.error:
            self.back(self.source.error)
            return
        frame = self.source.frame
        if frame.shape[:2] != self.source_size:
            self.back("Source size changed. Mark the board again.")
            return
        now = time.monotonic()
        current = self.features(frame)
        observation = self.tracker.observe(current, now)
        if observation.state == "moved":
            self.analyse()
            self.last.configure(text="Last move   " + observation.move)
        if self.future and self.future.done():
            try:
                self.advice = self.future.result()
            except (chess.engine.EngineError, OSError, TimeoutError, ValueError) as exc:
                self.advice = ("Engine error", str(exc))
            self.future = None
        unclear = observation.state in ("uncertain", "checking")
        if not unclear:
            self.uncertain_since = None
        elif self.uncertain_since is None:
            self.uncertain_since = now
        warning = self.uncertain_since is not None and now - self.uncertain_since > 1.5
        if observation.state == "promotion":
            self.move.configure(text="Promotion")
            self.detail.configure(
                text="Use Correct position to enter the promotion, e.g. a7a8q."
            )
        elif warning:
            self.move.configure(text="Check board")
            self.detail.configure(
                text="Clear the board view. If a move was missed, enter it in Correct position."
            )
        elif unclear:
            self.move.configure(text="Checking...")
            self.detail.configure(text="Waiting for the pieces to settle.")
        else:
            move, detail = self.advice or (
                "Thinking...",
                "Stockfish is analysing the position",
            )
            self.move.configure(text=move)
            self.detail.configure(text=detail)
        status = "Recording screen" if self.screen else "Camera active"
        self.status.configure(text=status)
        self.timer = self.root.after(85, self.tick)

    def correct(self):
        if self.timer:
            self.root.after_cancel(self.timer)
        answer = simpledialog.askstring(
            "Correct position",
            "Match the board currently on screen. Enter missed moves\n"
            "(e4 e5 or e2e4), a FEN, 'undo', or 'sync' to keep the current\n"
            "position and refresh its image.\n\nCurrent FEN\n"
            + self.tracker.board.fen(),
            parent=self.root,
        )
        if answer and answer.strip():
            # On a shared monitor, let the correction dialog disappear from
            # the screen feed before taking a new reference image.
            self.timer = self.root.after(450 if self.screen else 0, self.resync, answer)
        else:
            self.tick()

    def resync(self, answer):
        if not self.source.error and self.source.frame.shape[:2] == self.source_size:
            try:
                board = correction(self.tracker.board, answer)
                reference = self.features(self.source.frame)
                check_setup(board, reference)
                self.tracker = BoardTracker(board, reference, screen=self.screen)
                self.analyse()
            except ValueError as exc:
                messagebox.showerror(
                    "Correction not applied", str(exc), parent=self.root
                )
        self.tick()

    def stop(self):
        if self.timer:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.source:
            self.source.close()
            self.last_source_code = (
                self.source.worker.returncode if self.source.worker else None
            )
            self.source = None
        if self.engine:
            try:
                self.engine.quit()
            except (chess.engine.EngineError, TimeoutError):
                self.engine.close()
            self.engine = None
        self.future = self.image = self.frozen = None
        self.reader = self.tracker = None

    def back(self, notice=""):
        saved = self.source and self.source.worker and self.source.frame is not None
        self.stop()
        if saved and not notice:
            notice = (
                "Recording saved in screen_recordings/."
                if self.last_source_code == 0
                else "Check the recording in screen_recordings/."
            )
        self.setup(notice)

    def quit(self):
        self.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main(camera_index=0):
    root = tk.Tk()
    coach = Coach(root, camera_index)
    try:
        root.mainloop()
    finally:
        coach.quit()


if __name__ == "__main__":
    main()
