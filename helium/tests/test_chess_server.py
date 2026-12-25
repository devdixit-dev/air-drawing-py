"""HTTP backend tests for helium/chess_server.py using ephemeral localhost ports."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import urllib.error
import urllib.request

import chess
import cv2
import numpy as np

from chess_engine import MoveSuggestion
from chess_server import create_server, suggestion_to_dict
from chess_vision import square_name_for_cell


def _render_board(board: chess.Board, *, size: int = 256, perspective: str = "white") -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    sq = size // 8
    for row in range(8):
        for col in range(8):
            y1, y2 = row * sq, (row + 1) * sq
            x1, x2 = col * sq, (col + 1) * sq
            img[y1:y2, x1:x2] = (210, 220, 230) if (row + col) % 2 == 0 else (90, 120, 95)
            sq_name = square_name_for_cell(row, col, perspective=perspective)
            piece = board.piece_at(chess.parse_square(sq_name))
            if piece is not None:
                color = (250, 250, 250) if piece.color == chess.WHITE else (25, 25, 25)
                cv2.circle(img, (x1 + sq // 2, y1 + sq // 2), sq // 3, color, -1)
    return img


def _encode(img: np.ndarray, ext: str = ".png") -> bytes:
    ok, buf = cv2.imencode(ext, img)
    assert ok and buf is not None
    return buf.tobytes()


def _http_request(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _serve(
    *,
    auth_token: str | None = None,
    max_body_bytes: int = 8 * 1024 * 1024,
):
    server = create_server(
        host="127.0.0.1",
        port=0,
        stockfish_path="/nonexistent/stockfish",
        depth=2,
        time_limit_s=0.5,
        auth_token=auth_token,
        max_body_bytes=max_body_bytes,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}"


def _shutdown(server, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=2.0)


def test_suggestion_to_dict_schema_and_none() -> None:
    """suggestion_to_dict matches the exact 10-field Android client JSON contract."""
    assert suggestion_to_dict(None) is None
    sug = MoveSuggestion(
        fen=chess.STARTING_FEN,
        uci="e2e4",
        san="e4",
        from_square="e2",
        to_square="e4",
        score_text="+0.5",
        score_cp=50,
        pv_san=("e4", "e5"),
        engine_name="Built-in AlphaBeta",
        reason="Center control",
    )
    payload = suggestion_to_dict(sug)
    assert payload == {
        "fen": chess.STARTING_FEN,
        "uci": "e2e4",
        "san": "e4",
        "from_square": "e2",
        "to_square": "e4",
        "score_text": "+0.5",
        "score_cp": 50,
        "pv_san": ["e4", "e5"],
        "engine_name": "Built-in AlphaBeta",
        "reason": "Center control",
    }


def test_chess_server_health_analyze_fen_reset_undo() -> None:
    """Verify /health, /analyze_fen (Mate in 1 + 400 invalid), /reset, /undo, and 404."""
    server, thread, base_url = _serve()
    try:
        status, health = _http_request(f"{base_url}/health")
        assert status == 200
        assert health["ok"] is True
        assert health["engine_name"] == "Built-in AlphaBeta"
        assert health["fen"] == chess.STARTING_FEN
        assert health["turn"] == "white"

        mate_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
        status, res = _http_request(
            f"{base_url}/analyze_fen",
            method="POST",
            data=json.dumps({"fen": mate_fen, "depth": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status == 200 and res["ok"] is True
        assert res["suggestion"]["san"] == "Qxf7#"
        assert res["suggestion"]["score_text"] == "M1"
        assert isinstance(res["suggestion"]["pv_san"], list)

        status_bad, bad = _http_request(
            f"{base_url}/analyze_fen",
            method="POST",
            data=json.dumps({"fen": "not-a-fen"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status_bad == 400 and bad["ok"] is False

        status_reset, reset_res = _http_request(
            f"{base_url}/reset",
            method="POST",
            data=json.dumps({"fen": mate_fen, "player_color": "black"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert status_reset == 200 and reset_res["fen"] == mate_fen
        assert reset_res["player_color"] == "black"

        status_undo, undo_res = _http_request(
            f"{base_url}/undo",
            method="POST",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        assert status_undo == 200 and undo_res["undone_uci"] is None

        status_404, err_404 = _http_request(f"{base_url}/unknown")
        assert status_404 == 404 and err_404["ok"] is False
    finally:
        _shutdown(server, thread)


def test_chess_server_frame_json_base64_and_raw_jpeg_move_detection() -> None:
    """Verify POST /frame accepts JSON base64 (with data URI) and raw JPEG bytes cleanly."""
    server, thread, base_url = _serve()
    try:
        b0 = chess.Board()
        b1 = b0.copy()
        b1.push_san("e4")
        png0 = _encode(_render_board(b0), ".png")
        jpg1 = _encode(_render_board(b1), ".jpg")

        # Frame 1: JSON base64 with data URI prefix sets baseline.
        b64_uri = "data:image/png;base64," + base64.b64encode(png0).decode("ascii")
        st1, r1 = _http_request(
            f"{base_url}/frame",
            method="POST",
            data=json.dumps({"image_base64": b64_uri, "perspective": "white"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st1 == 200 and r1["ok"] is True
        assert r1["suggestion"] is not None

        # Frame 2 & 3: raw image/jpeg bytes debounce and commit e4.
        st2, r2 = _http_request(
            f"{base_url}/frame",
            method="POST",
            data=jpg1,
            headers={"Content-Type": "image/jpeg"},
        )
        assert st2 == 200 and r2["move_detected"] is False
        st3, r3 = _http_request(
            f"{base_url}/frame",
            method="POST",
            data=jpg1,
            headers={"Content-Type": "image/jpeg"},
        )
        assert st3 == 200 and r3["move_detected"] is True
        assert r3["last_move_san"] == "e4"

        # Corrupt image returns 400.
        st_bad, r_bad = _http_request(
            f"{base_url}/frame",
            method="POST",
            data=b"not an image",
            headers={"Content-Type": "image/jpeg"},
        )
        assert st_bad == 400 and r_bad["ok"] is False
    finally:
        _shutdown(server, thread)


def test_chess_server_bearer_auth_and_payload_limit() -> None:
    """Verify optional Bearer token auth and 413 payload size guard."""
    server, thread, base_url = _serve(auth_token="secret-xyz", max_body_bytes=1024)
    try:
        # Unauthenticated /health hides FEN.
        st_h, h = _http_request(f"{base_url}/health")
        assert st_h == 200 and h == {"ok": True, "auth_required": True}

        # Authenticated /health includes state.
        auth_headers = {"Authorization": "Bearer secret-xyz", "Content-Type": "application/json"}
        st_h2, h2 = _http_request(f"{base_url}/health", headers=auth_headers)
        assert st_h2 == 200 and h2["fen"] == chess.STARTING_FEN

        # Unauthenticated POST returns 401.
        st_401, r_401 = _http_request(
            f"{base_url}/undo",
            method="POST",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        assert st_401 == 401 and r_401["ok"] is False

        # Oversized body returns 413.
        st_413, r_413 = _http_request(
            f"{base_url}/frame",
            method="POST",
            data=b"x" * 2048,
            headers={"Authorization": "Bearer secret-xyz", "Content-Type": "image/jpeg"},
        )
        assert st_413 == 413 and r_413["ok"] is False
    finally:
        _shutdown(server, thread)


def test_chess_server_concurrent_requests_thread_safe() -> None:
    """Verify concurrent /health and /analyze_fen requests succeed cleanly under lock."""
    server, thread, base_url = _serve()
    try:
        def _hit(i: int) -> int:
            if i % 2 == 0:
                status, _ = _http_request(f"{base_url}/health")
                return status
            status, _ = _http_request(
                f"{base_url}/analyze_fen",
                method="POST",
                data=json.dumps({"fen": chess.STARTING_FEN, "depth": 1}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            return status

        with ThreadPoolExecutor(max_workers=6) as pool:
            statuses = list(pool.map(_hit, range(12)))
        assert all(code == 200 for code in statuses)
    finally:
        _shutdown(server, thread)
