from io import BytesIO
from unittest.mock import Mock

import chess
import chess.engine
import cv2
import numpy as np
import pytest

import chess_source
import shortcuts
from chess_analysis import (
    BoardReader,
    BoardTracker,
    board_transform,
    engine_path,
    parse_position,
    suggestion,
)

CORNERS = [(0, 0), (512, 0), (512, 512), (0, 512)]


def render(board, white_bottom=True):
    """High-contrast stand-in for a chess display, including square highlights."""
    frame = np.zeros((512, 512, 3), np.uint8)
    for i in chess.SQUARES:
        x, y = chess.square_file(i), 7 - chess.square_rank(i)
        shade = 105 if (x + y) % 2 else 190
        if board.move_stack and i in (board.peek().from_square, board.peek().to_square):
            shade += 25
        cell = frame[64 * y : 64 * (y + 1), 64 * x : 64 * (x + 1)]
        cell[:] = shade
        p = board.piece_at(i)
        if p:
            color = (241,) * 3 if p.color else (12,) * 3
            cv2.circle(cell, (32, 32), 18, color, -1)
            cv2.putText(
                cell,
                p.symbol().upper(),
                (23, 39),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (120,) * 3,
                2,
            )
    return frame if white_bottom else cv2.rotate(frame, cv2.ROTATE_180)


@pytest.mark.parametrize("white_bottom", [True, False])
def test_live_sequence_with_captures_and_castling(white_bottom):
    reader = BoardReader(board_transform(CORNERS), white_bottom)
    board = chess.Board()
    tracker = BoardTracker(board, reader.read(render(board, white_bottom)))
    for i, san in enumerate(
        ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O"]
    ):
        board.push_san(san)
        new = reader.read(render(board, white_bottom))
        assert tracker.observe(new, i).state == "uncertain"
        assert tracker.observe(new, i + 0.1).state == "checking"
        assert tracker.observe(new, i + 0.35).move == san
        assert tracker.observe(new, i + 0.55).state == "steady"
        assert tracker.board.fen() == board.fen()


def test_camera_perspective_and_noise():
    corners = np.float32([(130, 50), (596, 80), (630, 590), (78, 550)])
    warp = cv2.getPerspectiveTransform(np.float32(CORNERS), corners)
    reader = BoardReader(board_transform(corners), True, camera=True)
    rng = np.random.default_rng(54)
    board = chess.Board()

    def sample(offset):
        frame = cv2.warpPerspective(render(board), warp, (720, 640))
        frame = np.roll(frame, offset, axis=1)
        return reader.read(
            np.clip(frame + rng.normal(0, 2, frame.shape), 0, 255).astype(np.uint8)
        )

    tracker = BoardTracker(board, sample(0))
    assert tracker.observe(sample(1), 0).state == "steady"
    board.push_san("d4")
    for i in range(6):
        tracker.observe(sample(i % 2), i * 0.125)
    assert tracker.board.fen() == board.fen()


def test_partial_move_and_obstruction_never_advance():
    board = chess.Board()
    reader = BoardReader(board_transform(CORNERS), True)
    tracker = BoardTracker(board, reader.read(render(board)))
    partial = board.copy()
    partial.remove_piece_at(chess.E2)
    covered = render(board)
    covered[120:410, 190:320] = (35, 120, 220)
    for frame in [render(partial), covered]:
        for i in range(8):
            tracker.observe(reader.read(frame), i * 0.15)
        assert not tracker.board.move_stack


def test_en_passant():
    board = chess.Board()
    for san in ["e4", "a6", "e5", "d5"]:
        board.push_san(san)
    reader = BoardReader(board_transform(CORNERS), True)
    tracker = BoardTracker(board, reader.read(render(board)))
    board.push_san("exd6")
    for i in range(5):
        tracker.observe(reader.read(render(board)), i * 0.15)
    assert board.fen() == tracker.board.fen()


def test_promotion_requires_piece_choice():
    board = parse_position("7k/P7/8/8/8/8/8/7K w - - 0 1")
    reader = BoardReader(board_transform(CORNERS), True)
    tracker = BoardTracker(board, reader.read(render(board)))
    board.push_san("a8=N")
    current = reader.read(render(board))
    for i in range(4):
        result = tracker.observe(current, i * 0.15)
    assert result.state == "promotion"
    assert not tracker.board.move_stack
    tracker.apply(chess.Move.from_uci("a7a8n"), current)
    assert tracker.board.fen() == board.fen()


def test_real_stockfish_converts_forced_mate_to_named_move():
    board = parse_position("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    with chess.engine.SimpleEngine.popen_uci(engine_path()) as engine:
        move, detail = suggestion(engine, board, 0.12)
        assert "Mate in 1" in detail
        board.push_san(move)
        assert board.is_checkmate()
        assert suggestion(engine, board) == ("Game over", "1-0")


def test_invalid_board_setup():
    with pytest.raises(ValueError):
        parse_position("8/8/8/8/8/8/8/8 w - - 0 1")
    with pytest.raises(ValueError):
        board_transform([(0, 0), (200, 200), (0, 200), (200, 0)])


def test_binary_frame_transport_and_truncation():
    data = cv2.imencode(".jpg", render(chess.Board()))[1].tobytes()
    wire = len(data).to_bytes(4, "big") + data
    assert chess_source.read_frame(BytesIO(wire)).shape == (512, 512, 3)
    assert chess_source.read_frame(BytesIO()) is None
    with pytest.raises(ValueError):
        chess_source.read_frame(BytesIO(wire[:-5]))


def test_camera_source_releases_device(monkeypatch):
    cam = Mock()
    cam.read.side_effect = [(True, render(chess.Board())), (False, None)]
    factory = Mock(return_value=cam)
    monkeypatch.setattr(chess_source.cv2, "VideoCapture", factory)
    source = chess_source.FrameSource("camera", 2)
    source.reader.join(timeout=2)
    assert source.frame.shape == (512, 512, 3)
    assert source.error
    source.close()
    factory.assert_called_once_with(2)
    cam.release.assert_called_once()


def test_chess_settings_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(shortcuts, "CHESS_CONFIG", tmp_path / "source.json")
    settings = shortcuts.chess_options()
    assert settings["source"] == "screen"
    settings.update(source="camera", side="black")
    shortcuts.save_chess_options(settings)
    assert shortcuts.chess_options() == settings


def test_blank_calibration_and_manual_resync():
    from chess_analysis import check_setup, correction

    reader = BoardReader(board_transform(CORNERS), True)
    b = chess.Board()
    check_setup(b, reader.read(render(b)))
    with pytest.raises(ValueError):
        check_setup(b, reader.read(np.zeros((512, 512, 3), np.uint8)))
    restored = correction(b, "e4 e5 Nf3")
    assert b.fen() == chess.STARTING_FEN
    assert correction(restored, "undo").fen() == correction(b, "e2e4 e7e5").fen()
    with pytest.raises(ValueError):
        correction(b, "e4 e5 e4")
    assert not b.move_stack


def test_chess_launch_keeps_webcam_closed_until_selected(monkeypatch):
    import app
    import chess_coach

    launch = Mock()
    webcam = Mock()
    monkeypatch.setattr(app.cv2, "VideoCapture", webcam)
    monkeypatch.setattr(chess_coach, "main", launch)
    monkeypatch.setattr(app.sys, "argv", ["app.py", "--chess", "--camera", "2"])
    assert app.main() == 0
    launch.assert_called_once_with(2)
    webcam.assert_not_called()


def test_open_chess_from_settings_waits_for_air_recording_to_stop():
    from controls import Controls

    controls = Controls()
    controls.phase = "Recording"
    controls.dialog = Mock()
    controls.dialog.poll.return_value = 3
    controls.poll()
    assert not controls.chess_requested
    assert controls.notice == "Stop recording first"
    controls.phase = ""
    controls.dialog = Mock()
    controls.dialog.poll.return_value = 3
    controls.poll()
    assert controls.chess_requested


def test_auto_detect_offset_board_in_screen():
    from chess_analysis import find_screen_board

    desktop = np.full((768, 1234, 3), 33, np.uint8)
    assert find_screen_board(desktop) is None
    desktop[129:641, 199:711] = render(chess.Board())
    assert find_screen_board(desktop) == [
        (199, 129),
        (711, 129),
        (711, 641),
        (199, 641),
    ]


def test_auto_detect_rejects_non_chess_grid():
    from chess_analysis import find_screen_board

    grid = np.full((700, 720, 3), 225, np.uint8)
    for n in range(9):
        grid[50 + n * 64, :] = 0
        grid[:, 50 + n * 64] = 0
    assert find_screen_board(grid) is None


def test_highlight_removal_on_black_knight_does_not_mask_e5():
    # As in the live game, the dark knight loses its bright background
    # when White advances the e-pawn. Raw pixel differences see three changes.
    reader = BoardReader(board_transform(CORNERS), True)
    board = chess.Board()
    board.push_san("e4")
    board.push_san("Nf6")
    ref = reader.read(render(board))
    ref[chess.F6] *= 1.9
    tracker = BoardTracker(board, ref)
    board.push_san("e5")
    frame = reader.read(render(board))
    for i in range(5):
        tracker.observe(frame, i * 0.12)
    assert tracker.board.fen() == board.fen()


def test_recoloring_a_captured_piece_still_counts():
    from chess_analysis import changes

    reader = BoardReader(board_transform(CORNERS), True)
    one = chess.Board()
    two = one.copy()
    two.set_piece_at(chess.E7, chess.Piece(chess.PAWN, chess.WHITE))
    assert changes(reader.read(render(one)), reader.read(render(two)))[chess.E7] > 10


def test_live_bot_game_replay_and_checkmate_badges():
    from pathlib import Path

    import chess.pgn

    path = (
        Path(__file__).resolve().parents[1] / "chess_results" / "martin-checkmate.pgn"
    )
    with path.open() as file:
        game = chess.pgn.read_game(file)
    assert not game.errors
    board = game.board()
    reader = BoardReader(board_transform(CORNERS), True)
    tracker = BoardTracker(board, reader.read(render(board)))
    for n, move in enumerate(game.mainline_moves()):
        board.push(move)
        current = reader.read(render(board))
        if board.is_checkmate():
            current[chess.H8] = 0
            current[chess.F1] = 0
        for i in range(5):
            tracker.observe(current, n + i * 0.12)
        assert tracker.board.fen() == board.fen(), move
    assert tracker.board.ply() == 33 and tracker.board.is_checkmate()
    assert tracker.board.result() == game.headers["Result"] == "1-0"
    assert tracker.observe(np.zeros_like(current), 40).state == "steady"


def test_king_badges_cannot_excuse_unrelated_disturbance():
    reader = BoardReader(board_transform(CORNERS), True)
    board = chess.Board()
    tracker = BoardTracker(board, reader.read(render(board)))
    board.push_san("e4")
    frame = reader.read(render(board))
    frame[chess.E8] = 0
    frame[chess.E1] = 0
    for i in range(6):
        tracker.observe(frame, i * 0.15)
    assert not tracker.board.move_stack


@pytest.mark.parametrize("white_bottom", [True, False])
@pytest.mark.parametrize("fps", [8, 12])
def test_screen_drag_castle_recapture_and_b4(white_bottom, fps):
    """A drag can last longer than the stability timer in the reported game."""
    reader = BoardReader(board_transform(CORNERS), white_bottom)
    board = chess.Board()
    tracker = BoardTracker(board, reader.read(render(board, white_bottom)), screen=True)
    moves = "e4 g6 d4 Bg7 Nc3 d6 Be3 a6 Nf3 b5 h4 Nf6 e5 Ng4 Ng5 O-O Qf3 Nxe3 Qxe3 h6 O-O-O hxg5 hxg5 b4"
    for ply, san in enumerate(moves.split(), start=1):
        board.push_san(san)
        current = reader.read(render(board, white_bottom))
        if ply in (21, 23):
            # The king has arrived but the rook is sliding, or the pawn is
            # being held above g5. The changed squares alone look legal.
            held = current.copy()
            square = chess.D1 if ply == 21 else chess.G5
            held[square] = np.roll(held[square], 7, axis=1)
            for i in range(fps):
                tracker.observe(held, ply * 2 + i / fps)
            assert tracker.board.ply() == ply - 1
        accepted = []
        for i in range(fps):
            obs = tracker.observe(current, ply * 2 + 1 + i / fps)
            if obs.state == "moved":
                accepted.append(obs.move)
        assert accepted == [san]
        assert board.fen() == tracker.board.fen()
    assert tracker.board.turn == chess.WHITE
    assert tracker.observe(current, 50).state == "steady"


def test_screen_cancelled_queen_drag_then_real_move():
    from chess_analysis import correction

    board = correction(chess.Board(), "e4 b6")
    reader = BoardReader(board_transform(CORNERS), True)
    start = reader.read(render(board))
    tracker = BoardTracker(board, start, screen=True)
    board.push_san("Qg4")
    played = reader.read(render(board))
    held = played.copy()
    held[chess.G4] = np.roll(held[chess.G4], -8, axis=0)
    for i in range(12):
        tracker.observe(held, i / 10)
    assert tracker.observe(start, 2).state == "steady"
    assert tracker.board.ply() == 2
    for i in range(6):
        tracker.observe(played, 3 + i / 10)
    assert tracker.board.fen() == board.fen()


def test_settled_fill_with_shifted_edges_is_still_the_same_screen_piece():
    from chess_analysis import changes

    reader = BoardReader(board_transform(CORNERS), True)
    b = chess.Board()
    before = reader.read(render(b))
    after = before.copy()
    piece = after[chess.B7]
    piece[:] = np.roll(piece, 2, axis=1)
    assert changes(before, after)[chess.B7] > 7
    assert changes(before, after, screen=True)[chess.B7] == 0
    # A same-type capture must remain visible even with identical geometry.
    after[chess.B7, :, :, 1] *= -1
    assert changes(before, after, screen=True)[chess.B7] > 7


def test_screen_shape_check_does_not_apply_to_physical_pieces():
    reader = BoardReader(board_transform(CORNERS), True)
    b = chess.Board()
    tracker = BoardTracker(b, reader.read(render(b)), screen=False)
    b.push_san("e4")
    frame = reader.read(render(b))
    frame[chess.E4] = np.roll(frame[chess.E4], 6, axis=0)
    for i in range(6):
        tracker.observe(frame, i * 0.1)
    assert tracker.board.fen() == b.fen()
