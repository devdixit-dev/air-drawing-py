"""Unit and headless integration tests for the helium Chess Move Analyzer Assistant."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import chess
import cv2
import numpy as np
import pytest

from chess_app import ChessAssistantController
from chess_capture import FrameCaptureSource, crop_to_region
from chess_engine import (
    AlphaBetaEngine,
    ChessAnalyzer,
    find_stockfish_binary,
)
from chess_settings import (
    ChessSettings,
    VALID_INPUT_SOURCES,
    load_chess_settings,
    parse_board_region,
    save_chess_settings,
)
from chess_vision import (
    BoardMoveTracker,
    detect_board_quad,
    diff_score_matrix,
    infer_move_from_diff,
    predicted_changed_squares,
    split_squares,
    square_name_for_cell,
    square_signatures,
    warp_board_to_square,
)


def _render_synthetic_board(
    board: chess.Board,
    *,
    size: int = 256,
    perspective: str = "white",
) -> np.ndarray:
    """Render a crisp synthetic 8x8 chessboard with distinct dark/light piece markers."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    sq = size // 8
    for row in range(8):
        for col in range(8):
            y1, y2 = row * sq, (row + 1) * sq
            x1, x2 = col * sq, (col + 1) * sq
            is_light = (row + col) % 2 == 0
            img[y1:y2, x1:x2] = (210, 220, 230) if is_light else (90, 120, 95)

            sq_name = square_name_for_cell(row, col, perspective=perspective)
            piece = board.piece_at(chess.parse_square(sq_name))
            if piece is not None:
                cx = x1 + sq // 2
                cy = y1 + sq // 2
                color = (250, 250, 250) if piece.color == chess.WHITE else (25, 25, 25)
                cv2.circle(img, (cx, cy), sq // 3, color, -1)
    return img


def test_chess_engine_mate_in_one_capture_and_game_over() -> None:
    """Engine finds mate-in-1, hanging queen capture, handles game-over, and checks Stockfish."""
    # Scholar's mate: Qxf7# is checkmate in 1.
    mate_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    engine = AlphaBetaEngine()
    mate_suggestion = engine.analyze(chess.Board(mate_fen), depth=2, time_limit_s=1.0)
    assert mate_suggestion.san == "Qxf7#"
    assert mate_suggestion.from_square == "h5"
    assert mate_suggestion.to_square == "f7"
    assert mate_suggestion.score_text == "M1"
    assert "Checkmate" in mate_suggestion.reason
    assert mate_suggestion.engine_name == "Built-in AlphaBeta"

    # Hanging black queen on d5 capturable by white knight on c3 (keep white pawn so it isn't K+N vs K draw).
    cap_fen = "4k3/8/8/3q4/8/2N5/4P3/4K3 w - - 0 1"
    with ChessAnalyzer(stockfish_path=str(Path("/nonexistent/stockfish"))) as analyzer:
        assert find_stockfish_binary("/nonexistent/stockfish") is None
        assert analyzer.engine_name == "Built-in AlphaBeta"
        cap_suggestion = analyzer.analyze_fen(cap_fen, depth=2, time_limit_s=1.0)
        assert cap_suggestion is not None
        assert cap_suggestion.san == "Nxd5"
        assert "Q" in cap_suggestion.reason
        assert cap_suggestion.score_cp is not None and cap_suggestion.score_cp > 300

        # Game over position (after Qxf7#) returns None cleanly.
        over_board = chess.Board(mate_fen)
        over_board.push_san("Qxf7#")
        assert analyzer.analyze_board(over_board) is None


def test_chess_vision_perspective_and_quad_warp() -> None:
    """Square mapping handles both perspectives; quad detection & warp produce 8x8 cells."""
    assert square_name_for_cell(0, 0, "white") == "a8"
    assert square_name_for_cell(7, 7, "white") == "h1"
    assert square_name_for_cell(0, 0, "black") == "h1"
    assert square_name_for_cell(7, 7, "black") == "a8"

    # Place a bright square chessboard centered on a dark canvas.
    canvas = np.full((480, 640, 3), 15, dtype=np.uint8)
    board_img = _render_synthetic_board(chess.Board(), size=320, perspective="white")
    canvas[80:400, 160:480] = board_img

    quad = detect_board_quad(canvas)
    assert quad is not None
    assert quad.shape == (4, 2)

    warped = warp_board_to_square(canvas, quad, size=512)
    assert warped.shape == (512, 512, 3)

    cells = split_squares(warped)
    assert cells.shape == (8, 8, 64, 64, 3)


def test_chess_vision_predicted_squares_and_move_tracker_debounce() -> None:
    """predicted_changed_squares handles normal/EP/castling; tracker debounces moves."""
    # Normal move: 2 squares.
    start = chess.Board()
    assert len(predicted_changed_squares(chess.Move.from_uci("e2e4"), start)) == 2

    # Castling: 4 squares.
    castle_board = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
    assert len(predicted_changed_squares(chess.Move.from_uci("e1g1"), castle_board)) == 4

    # En passant: 3 squares.
    ep_board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    assert len(predicted_changed_squares(chess.Move.from_uci("e5d6"), ep_board)) == 3

    # Infer move from synthetic diff for both white and black perspectives.
    for perspective in ("white", "black"):
        b0 = chess.Board()
        img0 = _render_synthetic_board(b0, perspective=perspective)
        b1 = b0.copy()
        b1.push_san("e4")
        img1 = _render_synthetic_board(b1, perspective=perspective)

        diff = diff_score_matrix(square_signatures(img0), square_signatures(img1))
        inferred = infer_move_from_diff(b0, diff, perspective=perspective)
        assert inferred == chess.Move.from_uci("e2e4")

        # Unchanged board yields None.
        zero_diff = diff_score_matrix(square_signatures(img0), square_signatures(img0))
        assert infer_move_from_diff(b0, zero_diff, perspective=perspective) is None

    # BoardMoveTracker debounces across stable_frames=2.
    tracker = BoardMoveTracker(perspective="white", stable_frames=2)
    b0 = chess.Board()
    b1 = b0.copy()
    b1.push_san("e4")
    img0 = _render_synthetic_board(b0)
    img1 = _render_synthetic_board(b1)

    assert tracker.update(img0) is None  # baseline frame
    assert tracker.update(img1) is None  # 1st matching changed frame (debouncing)
    detected = tracker.update(img1)      # 2nd matching changed frame (commits)
    assert detected == chess.Move.from_uci("e2e4")
    assert tracker.board.move_stack == [chess.Move.from_uci("e2e4")]

    assert tracker.undo() == chess.Move.from_uci("e2e4")
    assert tracker.board.fen() == chess.STARTING_FEN
    tracker.reset()
    assert tracker.baseline_sig is None


def test_chess_settings_load_save_and_validation(tmp_path: Path) -> None:
    """ChessSettings roundtrips cleanly and handles corrupt/missing JSON gracefully."""
    assert VALID_INPUT_SOURCES == ("screen", "camera")
    assert parse_board_region("10, 20, 300, 400") == (10, 20, 300, 400)
    assert parse_board_region("invalid") is None
    assert parse_board_region((0, 0, -5, 100)) is None

    missing = load_chess_settings(tmp_path / "missing.json")
    assert missing.input_source == "screen"

    bad = tmp_path / "bad.json"
    bad.write_text("{bad json", encoding="utf-8")
    assert load_chess_settings(bad).input_source == "screen"

    cfg_path = tmp_path / "chess_settings.json"
    custom = ChessSettings(
        input_source="camera",
        player_color="black",
        board_region=(100, 50, 400, 400),
        camera_index=1,
        search_depth=2,
        poll_interval_s=0.5,
        auto_analyze=False,
        record_session=False,
    )
    save_chess_settings(custom, cfg_path)
    loaded = load_chess_settings(cfg_path)
    assert loaded.input_source == "camera"
    assert loaded.player_color == "black"
    assert loaded.board_region == (100, 50, 400, 400)
    assert loaded.camera_index == 1
    assert loaded.search_depth == 2
    assert loaded.auto_analyze is False


def test_frame_capture_source_screen_and_camera_di() -> None:
    """FrameCaptureSource supports screen & camera sources with safe cropping and errors."""
    full = np.zeros((200, 300, 3), dtype=np.uint8)
    full[50:150, 60:260] = (10, 200, 30)
    cropped = crop_to_region(full, (60, 50, 200, 100))
    assert cropped.shape == (100, 200, 3)
    assert tuple(cropped[10, 10]) == (10, 200, 30)

    # Out-of-bounds region clamps cleanly.
    clamped = crop_to_region(full, (-50, -50, 500, 500))
    assert clamped.shape == full.shape

    # Screen grabber DI receives board_region directly (matching mss / PIL.ImageGrab).
    seen_regions: list[tuple[int, int, int, int] | None] = []
    screen = FrameCaptureSource(
        input_source="screen",
        board_region=(60, 50, 200, 100),
        screen_grabber=lambda region: (seen_regions.append(region), (crop_to_region(full, region), None))[1],
    )
    frame, err = screen.grab()
    assert err is None and frame is not None
    assert seen_regions == [(60, 50, 200, 100)]
    assert frame.shape == (100, 200, 3)

    # Screen error propagates cleanly without crashing.
    failing_screen = FrameCaptureSource(
        input_source="screen",
        screen_grabber=lambda _region: (None, "Wayland capture denied"),
    )
    bad_frame, bad_err = failing_screen.grab()
    assert bad_frame is None and bad_err == "Wayland capture denied"

    # Reconfigure to camera with DI factory and verify clean release on close.
    released: list[bool] = []

    class _FakeCap:
        def isOpened(self) -> bool:
            return True

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return (True, full)

        def release(self) -> None:
            released.append(True)

    screen.reconfigure("camera", camera_index=0, board_region=(0, 0, 100, 100))
    screen._camera_factory = lambda _idx: _FakeCap()  # type: ignore[attr-defined]
    cam_frame, cam_err = screen.grab()
    assert cam_err is None and cam_frame is not None
    assert cam_frame.shape == (100, 100, 3)
    screen.close()
    assert released == [True]


def test_chess_assistant_controller_headless_flow(tmp_path: Path) -> None:
    """Controller steps headlessly, tracks moves, auto-analyzes, handles FEN/settings/errors."""
    b0 = chess.Board()
    b1 = b0.copy()
    b1.push_san("e4")
    img0 = _render_synthetic_board(b0, size=256)
    img1 = _render_synthetic_board(b1, size=256)
    seq = [img0, img1, img1]

    def grabber(_region):
        return (seq.pop(0) if seq else img1, None)

    settings = ChessSettings(
        input_source="screen",
        player_color="white",
        board_region=(0, 0, 256, 256),
        search_depth=2,
        engine_time_s=0.5,
        auto_analyze=True,
    )
    capture = FrameCaptureSource(
        input_source="screen",
        board_region=settings.board_region,
        screen_grabber=grabber,
    )
    analyzer = ChessAnalyzer(stockfish_path=str(Path("/nonexistent/stockfish")), default_depth=2)
    tracker = BoardMoveTracker(perspective="white", stable_frames=2)

    with ChessAssistantController(
        settings=settings,
        capture=capture,
        tracker=tracker,
        analyzer=analyzer,
        settings_path=tmp_path / "chess_settings.json",
    ) as controller:
        # Step 1: baseline sync + auto-analyze initial white move.
        sug1, err1 = controller.step()
        assert err1 is None and sug1 is not None
        assert sug1.engine_name == "Built-in AlphaBeta"

        # Step 2 (debounce frame 1) & Step 3 (commits e4).
        controller.step()
        controller.step()
        assert controller.last_move_san == "e4"

        # set_fen handles valid and invalid FEN cleanly.
        ok_bad, _msg_bad = controller.set_fen("not a fen")
        assert ok_bad is False
        mate_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
        ok_good, _msg_good = controller.set_fen(mate_fen)
        assert ok_good is True
        sug_mate = controller.analyze_now()
        assert sug_mate is not None and sug_mate.san == "Qxf7#"

        # apply_settings saves and updates perspective/color live.
        new_settings = ChessSettings(
            input_source="screen",
            player_color="black",
            board_region=(0, 0, 256, 256),
            search_depth=2,
            auto_analyze=True,
        )
        cfg_file = tmp_path / "chess_settings.json"
        controller.apply_settings(new_settings, save_path=cfg_file)
        assert cfg_file.is_file()
        assert controller.tracker.perspective == "black"

        # reset_game clears board state.
        controller.reset_game()
        assert controller.tracker.board.fen() == chess.STARTING_FEN
