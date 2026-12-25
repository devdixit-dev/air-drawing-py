"""Thread-safe HTTP backend for the Android background chess analyzer.

Uses only the Python standard library (``http.server.ThreadingHTTPServer``)
plus the existing ``chess_engine`` and ``chess_vision`` modules.
"""

from __future__ import annotations

import argparse
import base64
import binascii
from dataclasses import asdict
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
from typing import Any
from urllib.parse import urlparse

import chess
import cv2
import numpy as np

from chess_engine import ChessAnalyzer, MoveSuggestion
from chess_vision import BoardMoveTracker, detect_board_quad, warp_board_to_square

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8765
DEFAULT_MAX_BODY_BYTES: int = 8 * 1024 * 1024
_VALID_COLORS: tuple[str, str] = ("white", "black")


def suggestion_to_dict(suggestion: MoveSuggestion | None) -> dict[str, Any] | None:
    """Serialize ``MoveSuggestion`` into the exact JSON schema shared with Android."""
    if suggestion is None:
        return None
    data = asdict(suggestion)
    data["pv_san"] = list(suggestion.pv_san)
    return data


def _normalize_color(value: str | None, field_name: str = "player_color") -> str | None:
    if value is None:
        return None
    norm = str(value).strip().lower()
    if norm not in _VALID_COLORS:
        raise ValueError(f"{field_name} must be 'white' or 'black', got {value!r}")
    return norm


def _parse_crop_region(raw: Any) -> tuple[int, int, int, int] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("board_region must be a 4-element [x, y, w, h] array")
    x, y, w, h = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    if w <= 0 or h <= 0:
        raise ValueError("board_region width and height must be positive")
    return (x, y, w, h)


def _crop_frame(frame_bgr: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    rx, ry, rw, rh = region
    x0 = max(0, min(w - 1, rx))
    y0 = max(0, min(h - 1, ry))
    x1 = max(x0 + 1, min(w, rx + rw))
    y1 = max(y0 + 1, min(h, ry + rh))
    return frame_bgr[y0:y1, x0:x1]


def _turn_name(board: chess.Board) -> str:
    return "white" if board.turn == chess.WHITE else "black"


class ChessServerState:
    """Thread-safe shared state backing the chess analysis HTTP endpoints."""

    def __init__(
        self,
        *,
        tracker: BoardMoveTracker | None = None,
        analyzer: ChessAnalyzer | None = None,
        stockfish_path: str | None = None,
        depth: int = 3,
        time_limit_s: float = 0.4,
        player_color: str = "white",
        auto_analyze: bool = True,
        auth_token: str | None = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        norm_color = _normalize_color(player_color, "player_color") or "white"
        self.lock = threading.Lock()
        self.tracker = tracker or BoardMoveTracker(perspective=norm_color)
        self.analyzer = analyzer or ChessAnalyzer(
            stockfish_path=stockfish_path,
            default_depth=depth,
            default_time_s=time_limit_s,
        )
        self.last_suggestion: MoveSuggestion | None = None
        self.last_move_san: str | None = None
        self.player_color: str = norm_color
        self.auto_analyze: bool = bool(auto_analyze)
        self.auth_token: str | None = auth_token if auth_token else None
        self.max_body_bytes: int = max(1024, int(max_body_bytes))

    def _state_snapshot_locked(self) -> dict[str, Any]:
        return {
            "ok": True,
            "engine_name": self.analyzer.engine_name,
            "fen": self.tracker.board.fen(),
            "turn": _turn_name(self.tracker.board),
            "player_color": self.player_color,
            "last_move_san": self.last_move_san,
            "suggestion": suggestion_to_dict(self.last_suggestion),
        }

    def health_payload(self, *, include_state: bool = True) -> dict[str, Any]:
        """Return health response, withholding FEN/game state when unauthorized."""
        if not include_state:
            return {"ok": True, "auth_required": True}
        with self.lock:
            return self._state_snapshot_locked()

    def analyze_fen(
        self,
        fen: str,
        *,
        depth: int | None = None,
        time_limit_s: float | None = None,
    ) -> dict[str, Any]:
        """Analyze an explicit FEN string without mutating tracked board state."""
        if not isinstance(fen, str) or not fen.strip():
            raise ValueError("fen must be a non-empty string")
        board = chess.Board(fen.strip())
        with self.lock:
            suggestion = self.analyzer.analyze_board(
                board,
                time_limit_s=time_limit_s,
                depth=depth,
            )
            return {
                "ok": True,
                "fen": board.fen(),
                "turn": _turn_name(board),
                "engine_name": self.analyzer.engine_name,
                "suggestion": suggestion_to_dict(suggestion),
            }

    def process_frame_bytes(
        self,
        image_bytes: bytes,
        *,
        perspective: str | None = None,
        player_color: str | None = None,
        crop_region: tuple[int, int, int, int] | None = None,
        auto_analyze: bool | None = None,
    ) -> dict[str, Any]:
        """Decode an image frame, track board changes, and optionally analyze."""
        if not image_bytes:
            raise ValueError("Empty image payload")

        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Invalid or corrupt image data")

        work = _crop_frame(frame_bgr, crop_region) if crop_region is not None else frame_bgr
        quad = None if crop_region is not None else detect_board_quad(work)
        warped = warp_board_to_square(work, quad=quad, size=512)

        norm_persp = _normalize_color(perspective, "perspective")
        norm_color = _normalize_color(player_color, "player_color")

        with self.lock:
            if norm_color is not None:
                self.player_color = norm_color
            if norm_persp is not None:
                self.tracker.set_perspective(norm_persp)

            pre_fen = self.tracker.board.fen()
            move = self.tracker.update(warped)
            move_detected = move is not None
            if move_detected:
                temp = chess.Board(pre_fen)
                self.last_move_san = temp.san(move)

            # Invalidate stale recommendation if position changed.
            if (
                self.last_suggestion is not None
                and self.last_suggestion.fen != self.tracker.board.fen()
            ):
                self.last_suggestion = None

            should_auto = self.auto_analyze if auto_analyze is None else bool(auto_analyze)
            turn_color = _turn_name(self.tracker.board)
            is_player_turn = turn_color == self.player_color

            if should_auto and is_player_turn and (move_detected or self.last_suggestion is None):
                self.last_suggestion = self.analyzer.analyze_board(self.tracker.board)

            return {
                "ok": True,
                "move_detected": move_detected,
                "last_move_san": self.last_move_san,
                "fen": self.tracker.board.fen(),
                "turn": turn_color,
                "engine_name": self.analyzer.engine_name,
                "suggestion": suggestion_to_dict(self.last_suggestion),
                "error": None,
            }

    def reset(
        self,
        *,
        fen: str | None = None,
        perspective: str | None = None,
        player_color: str | None = None,
    ) -> dict[str, Any]:
        """Reset board tracker to starting position or ``fen``."""
        norm_persp = _normalize_color(perspective, "perspective")
        norm_color = _normalize_color(player_color, "player_color")
        with self.lock:
            if norm_color is not None:
                self.player_color = norm_color
            if norm_persp is not None:
                self.tracker.set_perspective(norm_persp)
            if fen is not None and str(fen).strip():
                self.tracker.set_fen(str(fen).strip())
            else:
                self.tracker.reset()
            self.last_move_san = None
            self.last_suggestion = None
            return self._state_snapshot_locked()

    def undo(self) -> dict[str, Any]:
        """Undo the last tracked move and return the updated state."""
        with self.lock:
            popped = self.tracker.undo()
            self.last_suggestion = None
            if self.tracker.last_move is not None:
                parent = self.tracker.board.copy(stack=True)
                last_m = parent.pop()
                self.last_move_san = parent.san(last_m)
            else:
                self.last_move_san = None
            payload = self._state_snapshot_locked()
            payload["undone_uci"] = popped.uci() if popped is not None else None
            return payload

    def close(self) -> None:
        """Close the underlying chess analyzer cleanly."""
        with self.lock:
            self.analyzer.close()


class _ChessHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer subclass carrying typed ``chess_state``."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        chess_state: ChessServerState,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.chess_state = chess_state


class _ChessRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler implementing health, frame, FEN, reset, and undo routes."""

    server: _ChessHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _is_authorized(self) -> bool:
        expected = self.server.chess_state.auth_token
        if not expected:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return False
        provided = header[7:].strip()
        return hmac.compare_digest(provided, expected)

    def _read_body(self) -> tuple[bytes | None, int | None]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b"", None
        try:
            length = int(raw_len)
        except ValueError:
            return None, 400
        if length < 0:
            return None, 400
        if length > self.server.chess_state.max_body_bytes:
            return None, 413
        if length == 0:
            return b"", None
        return self.rfile.read(length), None

    def _parse_json_object(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/health":
            include_state = self._is_authorized()
            self._send_json(200, self.server.chess_state.health_payload(include_state=include_state))
            return
        self._send_json(404, {"ok": False, "error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in ("/analyze_fen", "/frame", "/reset", "/undo"):
            self._send_json(404, {"ok": False, "error": "Not found"})
            return

        if not self._is_authorized():
            self._send_json(401, {"ok": False, "error": "Unauthorized"})
            return

        body, err_status = self._read_body()
        if err_status == 413:
            self._send_json(413, {"ok": False, "error": "Payload too large"})
            return
        if err_status is not None or body is None:
            self._send_json(400, {"ok": False, "error": "Invalid Content-Length header"})
            return

        try:
            if path == "/analyze_fen":
                data = self._parse_json_object(body)
                depth_raw = data.get("depth")
                time_raw = data.get("time_limit_s")
                depth = int(depth_raw) if depth_raw is not None else None
                time_limit_s = float(time_raw) if time_raw is not None else None
                result = self.server.chess_state.analyze_fen(
                    data.get("fen", ""),
                    depth=depth,
                    time_limit_s=time_limit_s,
                )
                self._send_json(200, result)
                return

            if path == "/frame":
                content_type = (self.headers.get("Content-Type") or "").lower()
                if content_type.startswith("image/"):
                    image_bytes = body
                    perspective = None
                    player_color = None
                    crop_region = None
                    auto_analyze = None
                else:
                    data = self._parse_json_object(body)
                    b64_raw = data.get("image_base64")
                    if not isinstance(b64_raw, str) or not b64_raw.strip():
                        raise ValueError("image_base64 is required for JSON /frame requests")
                    b64_clean = b64_raw.strip()
                    if b64_clean.startswith("data:") and "," in b64_clean:
                        b64_clean = b64_clean.split(",", 1)[1]
                    image_bytes = base64.b64decode(b64_clean, validate=True)
                    perspective = data.get("perspective")
                    player_color = data.get("player_color")
                    crop_region = _parse_crop_region(data.get("board_region"))
                    auto_analyze = data.get("auto_analyze")

                result = self.server.chess_state.process_frame_bytes(
                    image_bytes,
                    perspective=perspective,
                    player_color=player_color,
                    crop_region=crop_region,
                    auto_analyze=auto_analyze,
                )
                self._send_json(200, result)
                return

            if path == "/reset":
                data = self._parse_json_object(body)
                result = self.server.chess_state.reset(
                    fen=data.get("fen"),
                    perspective=data.get("perspective"),
                    player_color=data.get("player_color"),
                )
                self._send_json(200, result)
                return

            if path == "/undo":
                _ = self._parse_json_object(body)
                result = self.server.chess_state.undo()
                self._send_json(200, result)
                return
        except (ValueError, binascii.Error, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    state: ChessServerState | None = None,
    stockfish_path: str | None = None,
    depth: int = 3,
    time_limit_s: float = 0.4,
    player_color: str = "white",
    auth_token: str | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
) -> _ChessHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` for chess move analysis."""
    resolved_state = state or ChessServerState(
        stockfish_path=stockfish_path,
        depth=depth,
        time_limit_s=time_limit_s,
        player_color=player_color,
        auth_token=auth_token,
        max_body_bytes=max_body_bytes,
    )
    return _ChessHTTPServer((host, int(port)), _ChessRequestHandler, resolved_state)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chess Move Analyzer HTTP Backend")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 8765)")
    parser.add_argument("--stockfish", default=None, help="Optional path to Stockfish binary")
    parser.add_argument("--depth", type=int, default=3, help="Default search depth (default: 3)")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=0.4,
        help="Default engine time budget in seconds (default: 0.4)",
    )
    parser.add_argument(
        "--color",
        choices=_VALID_COLORS,
        default="white",
        help="Initial player color (default: white)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("CHESS_SERVER_TOKEN"),
        help="Optional bearer auth token (or set CHESS_SERVER_TOKEN)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Start the HTTP chess analyzer server until interrupted."""
    args = _parse_args(argv)
    server = create_server(
        host=args.host,
        port=args.port,
        stockfish_path=args.stockfish,
        depth=args.depth,
        time_limit_s=args.time_limit,
        player_color=args.color,
        auth_token=args.token,
    )
    bound_host, bound_port = server.server_address[:2]
    print(
        f"Chess server listening on http://{bound_host}:{bound_port} "
        f"(engine: {server.chess_state.analyzer.engine_name}, "
        f"auth: {'bearer' if server.chess_state.auth_token else 'off'})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.chess_state.close()


if __name__ == "__main__":
    main()
