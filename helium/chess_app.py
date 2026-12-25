"""Chess Move Analyzer Assistant — headless controller and always-on-top Tkinter popup.

Supports exactly two capture sources:
- ``"screen"``: Screen Recording (mss -> PIL.ImageGrab -> grim fallback)
- ``"camera"``: Captured by Camera (OpenCV webcam)

Uses Stockfish when installed, otherwise falls back cleanly to the built-in
alpha-beta engine in ``chess_engine.py``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chess

from chess_capture import FrameCaptureSource, select_region_interactive
from chess_engine import ChessAnalyzer, MoveSuggestion
from chess_settings import (
    DEFAULT_CHESS_SETTINGS_PATH,
    VALID_INPUT_SOURCES,
    VALID_PLAYER_COLORS,
    ChessSettings,
    load_chess_settings,
    parse_board_region,
    save_chess_settings,
)
from chess_vision import BoardMoveTracker, detect_board_quad, warp_board_to_square
from recorder import VideoRecorder

UNICODE_PIECES: dict[str, str] = {
    "K": "♔",
    "Q": "♕",
    "R": "♖",
    "B": "♗",
    "N": "♘",
    "P": "♙",
    "k": "♚",
    "q": "♛",
    "r": "♜",
    "b": "♝",
    "n": "♞",
    "p": "♟",
}


def _resolve_dir(raw_dir: str | Path, base_dir: Path) -> Path:
    path = Path(raw_dir)
    return path if path.is_absolute() else (base_dir / path)


def _format_move_san_after_push(board: chess.Board, move: chess.Move) -> str:
    """Compute SAN for the move that was just pushed onto ``board``."""
    try:
        popped = board.pop()
        try:
            return board.san(popped)
        finally:
            board.push(popped)
    except (IndexError, ValueError):
        return move.uci()


class ChessAssistantController:
    """Headless controller coordinating capture, board tracking, engine, and recording."""

    def __init__(
        self,
        settings: ChessSettings | None = None,
        *,
        capture: FrameCaptureSource | None = None,
        tracker: BoardMoveTracker | None = None,
        analyzer: ChessAnalyzer | None = None,
        recorder: VideoRecorder | None = None,
        settings_path: str | Path = DEFAULT_CHESS_SETTINGS_PATH,
        initial_fen: str | None = None,
    ) -> None:
        self.settings_path = Path(settings_path)
        self.settings: ChessSettings = settings if settings is not None else ChessSettings()
        self.capture: FrameCaptureSource = (
            capture
            if capture is not None
            else FrameCaptureSource(
                input_source=self.settings.input_source,
                camera_index=self.settings.camera_index,
                board_region=self.settings.board_region,
            )
        )
        fen = initial_fen.strip() if initial_fen else chess.STARTING_FEN
        self.tracker: BoardMoveTracker = (
            tracker
            if tracker is not None
            else BoardMoveTracker(fen=fen, perspective=self.settings.player_color)
        )
        if initial_fen and tracker is not None:
            self.tracker.set_fen(fen)
        self.analyzer: ChessAnalyzer = (
            analyzer
            if analyzer is not None
            else ChessAnalyzer(
                stockfish_path=self.settings.stockfish_path or None,
                default_depth=self.settings.search_depth,
                default_time_s=self.settings.engine_time_s,
            )
        )
        self.recorder: VideoRecorder | None = recorder if recorder is not None else VideoRecorder()
        self.paused: bool = False
        self.last_suggestion: MoveSuggestion | None = None
        self.last_error: str | None = None
        self.last_move_san: str | None = None
        self.last_frame: Any | None = None
        self.last_board_bgr: Any | None = None
        self.last_analyzed_fen: str | None = None
        self._closed: bool = False

    def is_player_turn(self) -> bool:
        """Return True when it is the configured player color's turn to move."""
        board_white = self.tracker.board.turn == chess.WHITE
        want_white = self.settings.player_color == "white"
        return board_white == want_white

    def _sync_recording(self, frame_bgr: Any) -> None:
        if self.recorder is None:
            return
        if self.settings.record_session and frame_bgr is not None:
            if not self.recorder.is_recording:
                h, w = frame_bgr.shape[:2]
                fps = max(1.0, 1.0 / max(0.1, self.settings.poll_interval_s))
                rec_dir = _resolve_dir(
                    self.settings.recordings_dir, self.settings_path.resolve().parent
                )
                self.recorder.start(w, h, fps=fps, output_dir=rec_dir)
            if self.recorder.is_recording:
                self.recorder.write(frame_bgr.copy())
        elif self.recorder.is_recording:
            self.recorder.stop()

    def analyze_now(self) -> MoveSuggestion | None:
        """Analyze the current tracked board position immediately."""
        suggestion = self.analyzer.analyze_board(
            self.tracker.board,
            time_limit_s=self.settings.engine_time_s,
            depth=self.settings.search_depth,
        )
        self.last_suggestion = suggestion
        self.last_analyzed_fen = self.tracker.board.fen()
        return suggestion

    def step(self) -> tuple[MoveSuggestion | None, str | None]:
        """Grab one frame, update board tracking, and auto-analyze when appropriate."""
        if self.paused or self._closed:
            return (self.last_suggestion, self.last_error)

        frame, err = self.capture.grab()
        if frame is None:
            self.last_error = err or "Unable to capture frame."
            return (self.last_suggestion, self.last_error)

        self.last_error = None
        self.last_frame = frame
        self._sync_recording(frame)

        if self.settings.board_region is not None:
            board_bgr = warp_board_to_square(frame, None)
        else:
            quad = detect_board_quad(frame)
            board_bgr = warp_board_to_square(frame, quad)
        self.last_board_bgr = board_bgr

        move = self.tracker.update(board_bgr)
        if move is not None:
            self.last_move_san = _format_move_san_after_push(self.tracker.board, move)

        current_fen = self.tracker.board.fen()
        if (
            self.settings.auto_analyze
            and self.is_player_turn()
            and current_fen != self.last_analyzed_fen
        ):
            self.analyze_now()

        return (self.last_suggestion, None)

    def set_fen(self, fen: str) -> tuple[bool, str]:
        """Replace tracked position with a validated FEN string."""
        cleaned = fen.strip()
        if not cleaned:
            return (False, "FEN cannot be empty.")
        try:
            chess.Board(cleaned)
        except ValueError as exc:
            return (False, f"Invalid FEN: {exc}")

        self.tracker.set_fen(cleaned)
        self.last_suggestion = None
        self.last_move_san = None
        self.last_analyzed_fen = None
        self.last_error = None
        if self.settings.auto_analyze and self.is_player_turn():
            self.analyze_now()
        return (True, "FEN applied.")

    def reset_game(self) -> None:
        """Reset tracked board back to the standard chess starting position."""
        self.tracker.set_fen(chess.STARTING_FEN)
        self.last_suggestion = None
        self.last_move_san = None
        self.last_analyzed_fen = None
        self.last_error = None

    def undo_move(self) -> str | None:
        """Undo the most recent tracked move and return its SAN (or None)."""
        if not self.tracker.board.move_stack:
            return None
        last = self.tracker.board.peek()
        popped = self.tracker.board.pop()
        try:
            san = self.tracker.board.san(popped)
        except ValueError:
            san = last.uci()
        self.tracker.board.push(popped)
        undone = self.tracker.undo()
        if undone is None:
            return None
        self.last_suggestion = None
        self.last_analyzed_fen = None
        self.last_move_san = None
        return san

    def apply_settings(
        self,
        new_settings: ChessSettings,
        save_path: str | Path | None = None,
    ) -> None:
        """Hot-reload capture source, color perspective, engine path, and recording."""
        old_stockfish = self.settings.stockfish_path
        self.capture.reconfigure(
            new_settings.input_source,
            camera_index=new_settings.camera_index,
            board_region=new_settings.board_region,
        )
        self.tracker.set_perspective(new_settings.player_color)
        if new_settings.stockfish_path != old_stockfish:
            old_analyzer = self.analyzer
            self.analyzer = ChessAnalyzer(
                stockfish_path=new_settings.stockfish_path or None,
                default_depth=new_settings.search_depth,
                default_time_s=new_settings.engine_time_s,
            )
            old_analyzer.close()

        if not new_settings.record_session and self.recorder is not None and self.recorder.is_recording:
            self.recorder.stop()

        self.settings = new_settings
        self.last_analyzed_fen = None
        self.last_error = None
        if save_path is not None:
            save_chess_settings(new_settings, save_path)

    def close(self) -> None:
        """Release recorder, capture source, and engine cleanly and idempotently."""
        if self._closed:
            return
        self._closed = True
        if self.recorder is not None and self.recorder.is_recording:
            self.recorder.stop()
        self.capture.close()
        self.analyzer.close()

    def __enter__(self) -> ChessAssistantController:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class ChessPopupApp:
    """Dark-theme always-on-top Tkinter popup window for live chess move suggestions."""

    _BG = "#14181f"
    _CARD = "#1e242e"
    _BORDER = "#2f3947"
    _FG = "#e8edf3"
    _MUTED = "#94a3b8"
    _ACCENT = "#38d9a9"
    _WARN = "#ff6b6b"
    _SQ_LIGHT = "#d8dee9"
    _SQ_DARK = "#526075"

    def __init__(self, controller: ChessAssistantController) -> None:
        import tkinter as tk

        self.tk = tk
        self.controller = controller
        self.root = tk.Tk()
        self.root.title("Chess Helper")
        self.root.configure(bg=self._BG)
        self.root.resizable(False, False)
        self.root.attributes("-topmost", bool(controller.settings.popup_always_on_top))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._poll_job: str | None = None
        self._build_ui()
        self._refresh_ui()
        self._schedule_poll(120)

    def _build_ui(self) -> None:
        tk = self.tk
        outer = tk.Frame(self.root, bg=self._BG, padx=12, pady=10)
        outer.pack(fill="both", expand=True)

        # Header row: title + source pill + engine badge.
        header = tk.Frame(outer, bg=self._BG)
        header.pack(fill="x", pady=(0, 8))
        tk.Label(
            header,
            text="CHESS HELPER",
            bg=self._BG,
            fg=self._ACCENT,
            font=("TkDefaultFont", 10, "bold"),
        ).pack(side="left")
        self.engine_badge = tk.Label(
            header,
            text=self.controller.analyzer.engine_name,
            bg="#253041",
            fg="#cbd5e1",
            font=("TkDefaultFont", 8),
            padx=6,
            pady=2,
        )
        self.engine_badge.pack(side="right", padx=(6, 0))
        self.source_badge = tk.Label(
            header,
            text=self.controller.settings.input_source.upper(),
            bg="#1d4039",
            fg=self._ACCENT,
            font=("TkDefaultFont", 8, "bold"),
            padx=6,
            pady=2,
        )
        self.source_badge.pack(side="right")

        # Move suggestion card.
        card = tk.Frame(
            outer,
            bg=self._CARD,
            highlightbackground=self._BORDER,
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        card.pack(fill="x", pady=(0, 8))

        top_row = tk.Frame(card, bg=self._CARD)
        top_row.pack(fill="x")
        self.move_label = tk.Label(
            top_row,
            text="--",
            bg=self._CARD,
            fg=self._FG,
            font=("TkDefaultFont", 24, "bold"),
        )
        self.move_label.pack(side="left")
        self.score_label = tk.Label(
            top_row,
            text="0.0",
            bg="#263344",
            fg=self._ACCENT,
            font=("TkDefaultFont", 11, "bold"),
            padx=8,
            pady=3,
        )
        self.score_label.pack(side="right", anchor="center")

        self.coords_label = tk.Label(
            card,
            text="Press Analyze or wait for your turn",
            bg=self._CARD,
            fg=self._MUTED,
            font=("TkDefaultFont", 10),
            anchor="w",
        )
        self.coords_label.pack(fill="x", pady=(2, 0))

        self.reason_label = tk.Label(
            card,
            text="",
            bg=self._CARD,
            fg="#cbd5e1",
            font=("TkDefaultFont", 9),
            anchor="w",
        )
        self.reason_label.pack(fill="x", pady=(2, 0))

        self.pv_label = tk.Label(
            card,
            text="",
            bg=self._CARD,
            fg=self._MUTED,
            font=("TkDefaultFont", 8),
            anchor="w",
            wraplength=250,
            justify="left",
        )
        self.pv_label.pack(fill="x", pady=(2, 0))

        # Mini 8x8 board diagram.
        self.board_canvas = tk.Canvas(
            outer,
            width=240,
            height=240,
            bg=self._BG,
            highlightthickness=1,
            highlightbackground=self._BORDER,
        )
        self.board_canvas.pack(pady=(0, 8))

        # Status line / error banner.
        self.status_label = tk.Label(
            outer,
            text="Ready",
            bg=self._BG,
            fg=self._MUTED,
            font=("TkDefaultFont", 8),
            anchor="w",
            wraplength=260,
            justify="left",
        )
        self.status_label.pack(fill="x", pady=(0, 8))

        # Action buttons.
        btns = tk.Frame(outer, bg=self._BG)
        btns.pack(fill="x")
        btn_cfg: dict[str, Any] = {
            "bg": "#26303d",
            "fg": self._FG,
            "activebackground": "#344254",
            "activeforeground": self._FG,
            "relief": "flat",
            "font": ("TkDefaultFont", 8, "bold"),
            "padx": 6,
            "pady": 5,
            "bd": 0,
        }
        tk.Button(btns, text="Analyze", command=self._on_analyze, **btn_cfg).pack(
            side="left", expand=True, fill="x", padx=(0, 2)
        )
        self.pause_btn = tk.Button(btns, text="Pause", command=self._on_toggle_pause, **btn_cfg)
        self.pause_btn.pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(btns, text="Undo", command=self._on_undo, **btn_cfg).pack(
            side="left", expand=True, fill="x", padx=2
        )
        tk.Button(btns, text="Reset", command=self._on_reset, **btn_cfg).pack(
            side="left", expand=True, fill="x", padx=2
        )
        tk.Button(
            btns,
            text="Settings",
            command=self._open_settings_dialog,
            bg="#1d4039",
            fg=self._ACCENT,
            activebackground="#27564d",
            activeforeground=self._ACCENT,
            relief="flat",
            font=("TkDefaultFont", 8, "bold"),
            padx=6,
            pady=5,
            bd=0,
        ).pack(side="left", expand=True, fill="x", padx=(2, 0))

    def _draw_board(self) -> None:
        if not self.controller.settings.show_board_diagram:
            self.board_canvas.pack_forget()
            return
        if not self.board_canvas.winfo_ismapped():
            self.board_canvas.pack(before=self.status_label, pady=(0, 8))

        c = self.board_canvas
        c.delete("all")
        sq = 30
        board = self.controller.tracker.board
        perspective_black = self.controller.settings.player_color == "black"

        def sq_to_xy(square: chess.Square) -> tuple[float, float]:
            file_i = chess.square_file(square)
            rank_i = chess.square_rank(square)
            col = 7 - file_i if perspective_black else file_i
            row = rank_i if perspective_black else 7 - rank_i
            return (col * sq + sq / 2, row * sq + sq / 2)

        for row in range(8):
            for col in range(8):
                file_i = 7 - col if perspective_black else col
                rank_i = row if perspective_black else 7 - row
                color = self._SQ_LIGHT if (file_i + rank_i) % 2 == 1 else self._SQ_DARK
                x1, y1 = col * sq, row * sq
                c.create_rectangle(x1, y1, x1 + sq, y1 + sq, fill=color, outline="")

                piece = board.piece_at(chess.square(file_i, rank_i))
                if piece is not None:
                    glyph = UNICODE_PIECES.get(piece.symbol(), piece.symbol())
                    cx, cy = x1 + sq / 2, y1 + sq / 2
                    is_dark_sq = (file_i + rank_i) % 2 == 0
                    if piece.color == chess.WHITE:
                        fg, shadow = "#f8fafc", "#0f172a"
                        c.create_text(
                            cx + 1, cy + 1, text=glyph, fill=shadow, font=("DejaVu Sans", 19)
                        )
                    else:
                        fg = "#0f172a"
                        if is_dark_sq:
                            c.create_text(
                                cx + 1, cy + 1, text=glyph, fill="#cbd5e1", font=("DejaVu Sans", 19)
                            )
                    c.create_text(cx, cy, text=glyph, fill=fg, font=("DejaVu Sans", 19))

        sug = self.controller.last_suggestion
        if sug is not None:
            try:
                src = chess.parse_square(sug.from_square)
                dst = chess.parse_square(sug.to_square)
                x1, y1 = sq_to_xy(src)
                x2, y2 = sq_to_xy(dst)
                c.create_line(
                    x1,
                    y1,
                    x2,
                    y2,
                    fill="#10b981",
                    width=5,
                    arrow="last",
                    arrowshape=(11, 13, 5),
                    capstyle="round",
                )
            except ValueError:
                pass

    def _refresh_ui(self) -> None:
        settings = self.controller.settings
        self.source_badge.configure(text=settings.input_source.upper())
        self.engine_badge.configure(text=self.controller.analyzer.engine_name)
        self.pause_btn.configure(text="Resume" if self.controller.paused else "Pause")

        sug = self.controller.last_suggestion
        if sug is not None:
            self.move_label.configure(text=sug.san)
            self.score_label.configure(text=sug.score_text)
            self.coords_label.configure(text=f"{sug.from_square} \u2192 {sug.to_square}")
            self.reason_label.configure(text=sug.reason)
            self.pv_label.configure(text=f"PV: {' '.join(sug.pv_san)}" if sug.pv_san else "")
        elif self.controller.tracker.board.is_game_over():
            self.move_label.configure(text="Done")
            self.score_label.configure(text=self.controller.tracker.board.result())
            self.coords_label.configure(text="Game over")
            self.reason_label.configure(text="")
            self.pv_label.configure(text="")
        else:
            self.move_label.configure(text="--")
            self.score_label.configure(text="0.0")
            turn_name = "White" if self.controller.tracker.board.turn == chess.WHITE else "Black"
            self.coords_label.configure(text=f"{turn_name} to move")
            self.reason_label.configure(text="")
            self.pv_label.configure(text="")

        if self.controller.last_error:
            self.status_label.configure(text=self.controller.last_error, fg=self._WARN)
        elif self.controller.paused:
            self.status_label.configure(text="Paused", fg=self._MUTED)
        else:
            src_name = "Screen" if settings.input_source == "screen" else "Camera"
            parts = [f"Watching ({src_name})"]
            if self.controller.last_move_san:
                parts.append(f"Last move: {self.controller.last_move_san}")
            if self.controller.recorder is not None and self.controller.recorder.is_recording:
                parts.append("REC")
            self.status_label.configure(text="  |  ".join(parts), fg=self._MUTED)

        self._draw_board()

    def _schedule_poll(self, delay_ms: int | None = None) -> None:
        ms = (
            int(max(100, self.controller.settings.poll_interval_s * 1000))
            if delay_ms is None
            else delay_ms
        )
        self._poll_job = self.root.after(ms, self._poll_once)

    def _poll_once(self) -> None:
        self._poll_job = None
        if not self.controller.paused:
            self.controller.step()
        self._refresh_ui()
        self._schedule_poll()

    def _on_analyze(self) -> None:
        self.controller.analyze_now()
        self._refresh_ui()

    def _on_toggle_pause(self) -> None:
        self.controller.paused = not self.controller.paused
        self._refresh_ui()

    def _on_undo(self) -> None:
        self.controller.undo_move()
        self._refresh_ui()

    def _on_reset(self) -> None:
        self.controller.reset_game()
        self._refresh_ui()

    def _open_settings_dialog(self) -> None:
        tk = self.tk
        s = self.controller.settings
        dlg = tk.Toplevel(self.root)
        dlg.title("Chess Helper Settings")
        dlg.configure(bg=self._BG, padx=14, pady=12)
        dlg.attributes("-topmost", True)
        dlg.grab_set()

        source_var = tk.StringVar(value=s.input_source)
        color_var = tk.StringVar(value=s.player_color)
        region_var = tk.StringVar(
            value=",".join(str(v) for v in s.board_region) if s.board_region else ""
        )
        cam_var = tk.StringVar(value=str(s.camera_index))
        stockfish_var = tk.StringVar(value=s.stockfish_path)
        poll_var = tk.StringVar(value=str(s.poll_interval_s))
        depth_var = tk.StringVar(value=str(s.search_depth))
        auto_var = tk.BooleanVar(value=s.auto_analyze)
        top_var = tk.BooleanVar(value=s.popup_always_on_top)
        rec_var = tk.BooleanVar(value=s.record_session)
        fen_var = tk.StringVar(value=self.controller.tracker.board.fen())

        def label(text: str, row: int) -> None:
            tk.Label(dlg, text=text, bg=self._BG, fg=self._FG, anchor="w").grid(
                row=row, column=0, sticky="w", pady=3, padx=(0, 8)
            )

        # Input source radio buttons (exact 2 options requested by user).
        label("Input Source:", 0)
        src_frame = tk.Frame(dlg, bg=self._BG)
        src_frame.grid(row=0, column=1, columnspan=2, sticky="w", pady=3)
        for text, val in (("Screen Recording", "screen"), ("Captured by Camera", "camera")):
            tk.Radiobutton(
                src_frame,
                text=text,
                variable=source_var,
                value=val,
                bg=self._BG,
                fg=self._FG,
                selectcolor=self._CARD,
                activebackground=self._BG,
                activeforeground=self._ACCENT,
            ).pack(side="left", padx=(0, 10))

        # Your color.
        label("Your Color:", 1)
        col_frame = tk.Frame(dlg, bg=self._BG)
        col_frame.grid(row=1, column=1, columnspan=2, sticky="w", pady=3)
        for text, val in (("White", "white"), ("Black", "black")):
            tk.Radiobutton(
                col_frame,
                text=text,
                variable=color_var,
                value=val,
                bg=self._BG,
                fg=self._FG,
                selectcolor=self._CARD,
                activebackground=self._BG,
                activeforeground=self._ACCENT,
            ).pack(side="left", padx=(0, 10))

        entry_kw: dict[str, Any] = {
            "bg": self._CARD,
            "fg": self._FG,
            "insertbackground": self._FG,
            "relief": "flat",
        }

        label("Board Region (x,y,w,h):", 2)
        tk.Entry(dlg, textvariable=region_var, width=22, **entry_kw).grid(
            row=2, column=1, sticky="we", pady=3
        )

        def _do_select_region() -> None:
            req_src = source_var.get()
            req_cam = int(cam_var.get() or 0) if cam_var.get().strip().isdigit() else 0
            cap_src = self.controller.capture
            old_src = cap_src.input_source
            old_cam = cap_src.camera_index
            old_region = cap_src.board_region
            try:
                cap_src.reconfigure(req_src, camera_index=req_cam, board_region=None)
                frame, err = cap_src.grab()
                if frame is None:
                    msg_label.configure(text=err or "Cannot grab frame", fg=self._WARN)
                    return
                roi = select_region_interactive(frame)
                if roi is not None:
                    region_var.set(",".join(str(v) for v in roi))
                    msg_label.configure(text=f"Region: {region_var.get()}", fg=self._ACCENT)
            finally:
                cap_src.reconfigure(old_src, camera_index=old_cam, board_region=old_region)

        tk.Button(
            dlg,
            text="Select Region",
            command=_do_select_region,
            bg="#26303d",
            fg=self._FG,
            relief="flat",
        ).grid(row=2, column=2, padx=(6, 0), pady=3)

        label("Camera Index:", 3)
        tk.Entry(dlg, textvariable=cam_var, width=8, **entry_kw).grid(
            row=3, column=1, sticky="w", pady=3
        )

        label("Stockfish Path:", 4)
        tk.Entry(dlg, textvariable=stockfish_var, width=28, **entry_kw).grid(
            row=4, column=1, columnspan=2, sticky="we", pady=3
        )

        label("Poll Interval (s):", 5)
        tk.Entry(dlg, textvariable=poll_var, width=8, **entry_kw).grid(
            row=5, column=1, sticky="w", pady=3
        )

        label("Search Depth:", 6)
        tk.Entry(dlg, textvariable=depth_var, width=8, **entry_kw).grid(
            row=6, column=1, sticky="w", pady=3
        )

        checks = tk.Frame(dlg, bg=self._BG)
        checks.grid(row=7, column=0, columnspan=3, sticky="w", pady=6)
        for text, var in (
            ("Auto-analyze", auto_var),
            ("Always on top", top_var),
            ("Record session video", rec_var),
        ):
            tk.Checkbutton(
                checks,
                text=text,
                variable=var,
                bg=self._BG,
                fg=self._FG,
                selectcolor=self._CARD,
                activebackground=self._BG,
                activeforeground=self._ACCENT,
            ).pack(side="left", padx=(0, 10))

        label("Set FEN:", 8)
        tk.Entry(dlg, textvariable=fen_var, width=32, **entry_kw).grid(
            row=8, column=1, sticky="we", pady=3
        )

        msg_label = tk.Label(dlg, text="", bg=self._BG, fg=self._MUTED, anchor="w")
        msg_label.grid(row=9, column=0, columnspan=3, sticky="we", pady=(4, 4))

        def _do_apply_fen() -> None:
            ok, msg = self.controller.set_fen(fen_var.get())
            msg_label.configure(text=msg, fg=self._ACCENT if ok else self._WARN)
            self._refresh_ui()

        tk.Button(
            dlg,
            text="Apply FEN",
            command=_do_apply_fen,
            bg="#26303d",
            fg=self._FG,
            relief="flat",
        ).grid(row=8, column=2, padx=(6, 0), pady=3)

        def _do_save() -> None:
            try:
                cam_idx = max(0, int(cam_var.get().strip() or "0"))
                poll_s = max(0.1, float(poll_var.get().strip() or "0.6"))
                depth = max(1, min(8, int(depth_var.get().strip() or "3")))
            except ValueError:
                msg_label.configure(text="Enter valid numeric settings.", fg=self._WARN)
                return

            new_s = ChessSettings(
                input_source=source_var.get()
                if source_var.get() in VALID_INPUT_SOURCES
                else "screen",
                player_color=color_var.get()
                if color_var.get() in VALID_PLAYER_COLORS
                else "white",
                board_region=parse_board_region(region_var.get()),
                camera_index=cam_idx,
                stockfish_path=stockfish_var.get().strip(),
                search_depth=depth,
                engine_time_s=s.engine_time_s,
                poll_interval_s=poll_s,
                auto_analyze=bool(auto_var.get()),
                popup_always_on_top=bool(top_var.get()),
                show_board_diagram=s.show_board_diagram,
                record_session=bool(rec_var.get()),
                recordings_dir=s.recordings_dir,
            )
            self.controller.apply_settings(new_s, save_path=self.controller.settings_path)
            self.root.attributes("-topmost", bool(new_s.popup_always_on_top))
            self._refresh_ui()
            dlg.destroy()

        btn_row = tk.Frame(dlg, bg=self._BG)
        btn_row.grid(row=10, column=0, columnspan=3, sticky="e", pady=(6, 0))
        tk.Button(
            btn_row,
            text="Cancel",
            command=dlg.destroy,
            bg="#26303d",
            fg=self._FG,
            relief="flat",
            padx=10,
            pady=4,
        ).pack(side="right", padx=(6, 0))
        tk.Button(
            btn_row,
            text="Save & Apply",
            command=_do_save,
            bg="#1d4039",
            fg=self._ACCENT,
            relief="flat",
            font=("TkDefaultFont", 9, "bold"),
            padx=12,
            pady=4,
        ).pack(side="right")

    def _on_close(self) -> None:
        if self._poll_job is not None:
            try:
                self.root.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        self.controller.close()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chess Move Analyzer Assistant popup.")
    parser.add_argument(
        "--source",
        choices=VALID_INPUT_SOURCES,
        default=None,
        help="Input source override: screen or camera.",
    )
    parser.add_argument(
        "--color",
        choices=VALID_PLAYER_COLORS,
        default=None,
        help="Player color override: white or black.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Webcam index override (camera source).",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        default=DEFAULT_CHESS_SETTINGS_PATH,
        help=f"Path to chess settings JSON (default: {DEFAULT_CHESS_SETTINGS_PATH}).",
    )
    parser.add_argument(
        "--fen",
        type=str,
        default=None,
        help="Optional starting FEN position.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    settings = load_chess_settings(args.settings)
    if args.source is not None:
        settings.input_source = args.source
    if args.color is not None:
        settings.player_color = args.color
    if args.camera is not None:
        settings.camera_index = args.camera

    controller = ChessAssistantController(
        settings=settings,
        settings_path=args.settings,
        initial_fen=args.fen,
    )
    try:
        popup = ChessPopupApp(controller)
        popup.run()
    finally:
        controller.close()


if __name__ == "__main__":
    main()
