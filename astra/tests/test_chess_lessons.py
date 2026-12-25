from unittest.mock import Mock

import chess
import chess.engine
import chess.pgn
import pytest

from chess_analysis import correction, engine_path, suggestion
from chess_lessons import (
    RESULTS,
    choose_line,
    explain_move,
    history_note,
    load_wins,
    position_key,
)


def line(board, san, score):
    return {
        "pv": [board.parse_san(san)],
        "score": chess.engine.PovScore(score, board.turn),
    }


def test_index_replays_all_three_games():
    wins = load_wins()
    board = chess.Board()
    first = wins[position_key(board)]
    assert {"Martin", "Vishy", "Maximum"}.issubset(first[board.parse_san("e4")])
    board.push_san("e4")
    board.push_san("c5")
    assert {"Vishy", "Maximum"}.issubset(
        wins[position_key(board)][board.parse_san("Nf3")]
    )
    for opponent in ("martin", "vishy", "maximum"):
        with (RESULTS / f"{opponent}-checkmate.pgn").open() as file:
            game = chess.pgn.read_game(file)
        board = game.board()
        for move in game.mainline_moves():
            if board.turn == chess.WHITE:
                assert game.headers["Black"] in wins[position_key(board)][move]
            board.push(move)
        assert board.is_checkmate()


def test_empty_history_does_not_change_suggestion(tmp_path):
    board = chess.Board()
    engine = Mock()
    engine.analyse.return_value = line(board, "d4", chess.engine.Cp(20))
    move, detail = suggestion(engine, board, wins=load_wins(tmp_path))
    assert move == "d4" and "win against" not in detail
    assert "multipv" not in engine.analyse.call_args.kwargs


def test_black_winner_only_and_duplicate_games(tmp_path):
    game = '[White "Opponent"]\n[Black "Coach"]\n[Result "0-1"]\n\n1. f3 e5 2. g4 Qh4# 0-1\n\n'
    (tmp_path / "games.pgn").write_text(game + game)
    book = load_wins(tmp_path)
    b = correction(chess.Board(), "f3")
    assert position_key(chess.Board()) not in book
    assert book[position_key(b)][b.parse_san("e5")] == ["Opponent"]


def test_incomplete_and_contradictory_games_skipped(tmp_path):
    (tmp_path / "draw.pgn").write_text('[Result "1/2-1/2"]\n\n1. e4 e5 1/2-1/2\n')
    (tmp_path / "unfinished.pgn").write_text("1. e4 c5 *\n")
    (tmp_path / "wrong.pgn").write_text('[Result "1-0"]\n\n1. f3 e5 2. g4 Qh4# 1-0\n')
    (tmp_path / "broken.pgn").write_bytes(b"\xff\xff")
    assert not load_wins(tmp_path)


def test_position_includes_legality_but_allows_transpositions():
    a = correction(chess.Board(), "Nf3 Nf6 g3 g6")
    b = correction(chess.Board(), "g3 g6 Nf3 Nf6")
    assert position_key(a) == position_key(b)
    b.castling_rights = 0
    assert position_key(a) != position_key(b)
    c = correction(chess.Board(), "e4 a6 e5 d5")
    d = c.copy()
    d.ep_square = None
    assert position_key(c) != position_key(d)
    d = c.copy()
    d.turn = not c.turn
    assert position_key(c) != position_key(d)


@pytest.mark.parametrize(
    "top,other,expected", [(30, 24, "e4"), (35, 10, "d4"), (2, -1, "d4")]
)
def test_preference_limit_and_no_negative_alternative(top, other, expected):
    b = chess.Board()
    lines = [line(b, "d4", chess.engine.Cp(top)), line(b, "e4", chess.engine.Cp(other))]
    selected = choose_line(b, lines, {b.parse_san("e4"): ["Vishy"]})
    assert b.san(selected["pv"][0]) == expected
    assert b.fen() == chess.STARTING_FEN


def test_black_preference_uses_black_score():
    b = correction(chess.Board(), "e4")
    lines = [line(b, "c5", chess.engine.Cp(26)), line(b, "e5", chess.engine.Cp(20))]
    assert choose_line(b, lines, {b.parse_san("e5"): ["Opponent"]}) is lines[1]


def test_repetition_not_preferred():
    b = correction(chess.Board(), "Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1")
    lines = [line(b, "d5", chess.engine.Cp(5)), line(b, "Ng8", chess.engine.Cp(0))]
    assert choose_line(b, lines, {b.parse_san("Ng8"): ["Martin"]}) is lines[0]


def test_never_substitute_for_faster_mate():
    b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    lines = [
        line(b, "Qg7#", chess.engine.Mate(1)),
        line(b, "Qf6+", chess.engine.Mate(2)),
    ]
    assert choose_line(b, lines, {b.parse_san("Qf6+"): ["Martin"]}) is lines[0]


def test_history_is_separate_from_current_move():
    b = chess.Board()
    note = history_note(b, b.parse_san("d4"), {b.parse_san("e4"): ["Vishy"]})
    assert "Vishy" in note and "e4" in note and "prefers d4" in note


def test_en_passant_and_threat_explanations():
    b = correction(chess.Board(), "e4 Nf6")
    assert "knight on f6" in explain_move(b, b.parse_san("e5"))
    b = correction(chess.Board(), "e4 a6 e5 d5")
    assert "en passant" in explain_move(b, b.parse_san("exd6"))


def test_engine_checks_each_recorded_finish():
    book = load_wins()
    with chess.engine.SimpleEngine.popen_uci(engine_path()) as stockfish:
        for name in ("maximum", "vishy", "martin"):
            with (RESULTS / f"{name}-checkmate.pgn").open() as file:
                game = chess.pgn.read_game(file)
            board = game.end().parent.board()
            san, detail = suggestion(stockfish, board, 0.12, wins=book)
            assert "Mate in 1" in detail and game.headers["Black"] in detail
            board.push_san(san)
            assert board.is_checkmate()


def test_vishy_discovered_attack_and_maximum_mate_support():
    with (RESULTS / "vishy-checkmate.pgn").open() as stream:
        game = chess.pgn.read_game(stream)
    board = game.board()
    for move in game.mainline_moves():
        if board.ply() == 58:
            assert board.san(move) == "Nh6+"
            assert "bishop attack on the rook on c8" in explain_move(board, move)
            break
        board.push(move)
    with (RESULTS / "maximum-checkmate.pgn").open() as stream:
        finish = chess.pgn.read_game(stream).end()
    assert "bishop on f6 guards e7" in explain_move(finish.parent.board(), finish.move)
