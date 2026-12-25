"""Chess move analysis engine with Stockfish auto-detect and built-in Alpha-Beta fallback."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import time
from typing import Any

import chess
import chess.engine

MATE_SCORE_CP: int = 100_000
_MATE_THRESHOLD_CP: int = MATE_SCORE_CP - 1_000
_INFINITY: int = 1_000_000

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20_000,
}

_PIECE_SHORT: dict[chess.PieceType, str] = {
    chess.PAWN: "P",
    chess.KNIGHT: "N",
    chess.BISHOP: "B",
    chess.ROOK: "R",
    chess.QUEEN: "Q",
    chess.KING: "K",
}

_CENTER_SQUARES: frozenset[chess.Square] = frozenset(
    (chess.D4, chess.E4, chess.D5, chess.E5)
)

# Classic piece-square tables written from White's perspective, top rank (a8..h8) first.
_PST_PAWN: tuple[int, ...] = (
    0,  0,  0,  0,  0,  0,  0,  0,
   50, 50, 50, 50, 50, 50, 50, 50,
   10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 25, 25, 10,  5,  5,
    0,  0,  0, 20, 20,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-20,-20, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0,
)

_PST_KNIGHT: tuple[int, ...] = (
  -50,-40,-30,-30,-30,-30,-40,-50,
  -40,-20,  0,  0,  0,  0,-20,-40,
  -30,  0, 10, 15, 15, 10,  0,-30,
  -30,  5, 15, 20, 20, 15,  5,-30,
  -30,  0, 15, 20, 20, 15,  0,-30,
  -30,  5, 10, 15, 15, 10,  5,-30,
  -40,-20,  0,  5,  5,  0,-20,-40,
  -50,-40,-30,-30,-30,-30,-40,-50,
)

_PST_BISHOP: tuple[int, ...] = (
  -20,-10,-10,-10,-10,-10,-10,-20,
  -10,  0,  0,  0,  0,  0,  0,-10,
  -10,  0,  5, 10, 10,  5,  0,-10,
  -10,  5,  5, 10, 10,  5,  5,-10,
  -10,  0, 10, 10, 10, 10,  0,-10,
  -10, 10, 10, 10, 10, 10, 10,-10,
  -10,  5,  0,  0,  0,  0,  5,-10,
  -20,-10,-10,-10,-10,-10,-10,-20,
)

_PST_ROOK: tuple[int, ...] = (
    0,  0,  0,  0,  0,  0,  0,  0,
    5, 10, 10, 10, 10, 10, 10,  5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
    0,  0,  0,  5,  5,  0,  0,  0,
)

_PST_QUEEN: tuple[int, ...] = (
  -20,-10,-10, -5, -5,-10,-10,-20,
  -10,  0,  0,  0,  0,  0,  0,-10,
  -10,  0,  5,  5,  5,  5,  0,-10,
   -5,  0,  5,  5,  5,  5,  0, -5,
    0,  0,  5,  5,  5,  5,  0, -5,
  -10,  5,  5,  5,  5,  5,  0,-10,
  -10,  0,  5,  0,  0,  0,  0,-10,
  -20,-10,-10, -5, -5,-10,-10,-20,
)

_PST_KING_MG: tuple[int, ...] = (
  -30,-40,-40,-50,-50,-40,-40,-30,
  -30,-40,-40,-50,-50,-40,-40,-30,
  -30,-40,-40,-50,-50,-40,-40,-30,
  -30,-40,-40,-50,-50,-40,-40,-30,
  -20,-30,-30,-40,-40,-30,-30,-20,
  -10,-20,-20,-20,-20,-20,-20,-10,
   20, 20,  0,  0,  0,  0, 20, 20,
   20, 30, 10,  0,  0, 10, 30, 20,
)

_PST_KING_EG: tuple[int, ...] = (
  -50,-40,-30,-20,-20,-30,-40,-50,
  -30,-20,-10,  0,  0,-10,-20,-30,
  -30,-10, 20, 30, 30, 20,-10,-30,
  -30,-10, 30, 40, 40, 30,-10,-30,
  -30,-10, 30, 40, 40, 30,-10,-30,
  -30,-10, 20, 30, 30, 20,-10,-30,
  -30,-30,  0,  0,  0,  0,-30,-30,
  -50,-30,-30,-30,-30,-30,-30,-50,
)

_PST_TABLES: dict[chess.PieceType, tuple[int, ...]] = {
    chess.PAWN: _PST_PAWN,
    chess.KNIGHT: _PST_KNIGHT,
    chess.BISHOP: _PST_BISHOP,
    chess.ROOK: _PST_ROOK,
    chess.QUEEN: _PST_QUEEN,
}

_FALLBACK_STOCKFISH_PATHS: tuple[str, ...] = (
    "/usr/games/stockfish",
    "/usr/local/bin/stockfish",
)


@dataclass(frozen=True)
class MoveSuggestion:
    """Engine move recommendation with score expressed from the side-to-move POV.

    Positive ``score_cp`` / ``score_text`` favors the player to move.
    """

    fen: str
    uci: str
    san: str
    from_square: str
    to_square: str
    score_text: str
    score_cp: int | None
    pv_san: tuple[str, ...]
    engine_name: str
    reason: str


class _SearchTimeout(Exception):
    """Internal control-flow exception raised when the search deadline expires."""


def find_stockfish_binary(explicit_path: str | None = None) -> str | None:
    """Locate an executable Stockfish binary, or return ``None`` if unavailable."""
    if explicit_path:
        candidate = Path(explicit_path).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        found = shutil.which(explicit_path)
        if found:
            return found

    which_sf = shutil.which("stockfish")
    if which_sf:
        return which_sf

    for fallback in _FALLBACK_STOCKFISH_PATHS:
        p = Path(fallback)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def _format_score(score_cp: int | None, mate_in: int | None = None) -> str:
    """Format centipawn or mate score into a compact human string."""
    if mate_in is not None:
        if mate_in > 0:
            return f"M{mate_in}"
        if mate_in < 0:
            return f"-M{abs(mate_in)}"
        return "M0"
    if score_cp is None:
        return "0.0"
    if abs(score_cp) >= _MATE_THRESHOLD_CP:
        plies = max(0, MATE_SCORE_CP - abs(score_cp))
        moves = max(1, (plies + 1) // 2)
        return f"M{moves}" if score_cp > 0 else f"-M{moves}"
    pawns = score_cp / 100.0
    if abs(pawns) < 0.05:
        return "0.0"
    return f"{pawns:+.1f}"


def _mate_plies_to_moves(score_cp: int | None) -> int | None:
    """Convert an internal mate centipawn score to full-move distance, if mate."""
    if score_cp is None or abs(score_cp) < _MATE_THRESHOLD_CP:
        return None
    plies = max(0, MATE_SCORE_CP - abs(score_cp))
    moves = max(1, (plies + 1) // 2)
    return moves if score_cp > 0 else -moves


def _explain_move(
    board: chess.Board,
    move: chess.Move,
    *,
    mate_in: int | None = None,
) -> str:
    """Generate a concise human-readable reason for a recommended move."""
    mover = board.piece_at(move.from_square)
    is_en_passant = board.is_en_passant(move)
    is_capture = board.is_capture(move)
    is_castling = board.is_castling(move)
    captured = board.piece_at(move.to_square) if is_capture and not is_en_passant else None

    board.push(move)
    try:
        is_mate = board.is_checkmate()
        is_check = board.is_check()
    finally:
        board.pop()

    if is_mate:
        return "Checkmate in 1"
    if mate_in is not None and mate_in > 0:
        return f"Forces mate in {mate_in}"
    if move.promotion is not None:
        label = _PIECE_SHORT.get(move.promotion, "Q")
        return f"Promotes to {label} with check" if is_check else f"Promotes to {label}"
    if is_en_passant:
        return "En passant capture"
    if captured is not None:
        label = _PIECE_SHORT.get(captured.piece_type, "piece")
        return f"Captures {label} with check" if is_check else f"Captures {label}"
    if is_castling:
        return "Castles"
    if is_check:
        return "Gives check"
    if mover is not None and mover.piece_type in (chess.KNIGHT, chess.BISHOP):
        home_rank = 0 if mover.color == chess.WHITE else 7
        if chess.square_rank(move.from_square) == home_rank and chess.square_rank(move.to_square) != home_rank:
            return "Develops piece"
    if move.to_square in _CENTER_SQUARES:
        return "Center control"
    return "Improves position"


def _pv_moves_to_san(board: chess.Board, pv_moves: list[chess.Move]) -> tuple[str, ...]:
    """Convert a sequence of UCI moves into SAN strings safely on a board copy."""
    temp = board.copy(stack=False)
    san_list: list[str] = []
    for move in pv_moves:
        if move not in temp.legal_moves:
            break
        san_list.append(temp.san(move))
        temp.push(move)
    return tuple(san_list)


def _evaluate_board(board: chess.Board) -> int:
    """Static evaluation in centipawns from the side-to-move POV."""
    score_white = 0
    white_bishops = 0
    black_bishops = 0
    non_pawn_material = 0

    for sq, piece in board.piece_map().items():
        pt = piece.piece_type
        val = PIECE_VALUES[pt]
        if pt != chess.KING and pt != chess.PAWN:
            non_pawn_material += val
        if pt == chess.BISHOP:
            if piece.color == chess.WHITE:
                white_bishops += 1
            else:
                black_bishops += 1
        if piece.color == chess.WHITE:
            score_white += val
        else:
            score_white -= val

    is_endgame = non_pawn_material <= 2_600
    king_table = _PST_KING_EG if is_endgame else _PST_KING_MG

    for sq, piece in board.piece_map().items():
        pt = piece.piece_type
        table = king_table if pt == chess.KING else _PST_TABLES[pt]
        idx = chess.square_mirror(sq) if piece.color == chess.WHITE else sq
        pst_val = table[idx]
        if piece.color == chess.WHITE:
            score_white += pst_val
        else:
            score_white -= pst_val

    if white_bishops >= 2:
        score_white += 30
    if black_bishops >= 2:
        score_white -= 30

    return score_white if board.turn == chess.WHITE else -score_white


def _order_moves(
    board: chess.Board,
    moves: list[chess.Move],
    tt_move: chess.Move | None = None,
) -> list[chess.Move]:
    """Order moves for fast alpha-beta cutoffs (PV, promotions, MVV-LVA, castling)."""

    def _key(move: chess.Move) -> int:
        if tt_move is not None and move == tt_move:
            return 1_000_000
        score = 0
        if move.promotion is not None:
            score += 90_000 + PIECE_VALUES.get(move.promotion, 0)
        if board.is_capture(move):
            if board.is_en_passant(move):
                victim_val = PIECE_VALUES[chess.PAWN]
            else:
                victim = board.piece_at(move.to_square)
                victim_val = PIECE_VALUES[victim.piece_type] if victim is not None else 0
            attacker = board.piece_at(move.from_square)
            attacker_val = PIECE_VALUES[attacker.piece_type] if attacker is not None else 0
            score += 10_000 + victim_val * 10 - attacker_val
        elif board.is_castling(move):
            score += 1_000
        elif move.to_square in _CENTER_SQUARES:
            score += 200
        return score

    return sorted(moves, key=_key, reverse=True)


class AlphaBetaEngine:
    """Pure-Python negamax alpha-beta engine with quiescence search and PST evaluation."""

    ENGINE_NAME: str = "Built-in AlphaBeta"

    def __init__(self) -> None:
        self._deadline: float = float("inf")
        self._nodes: int = 0

    def _check_time(self) -> None:
        self._nodes += 1
        if (self._nodes & 127) == 0 and time.monotonic() >= self._deadline:
            raise _SearchTimeout

    def _quiescence(
        self,
        board: chess.Board,
        alpha: int,
        beta: int,
        ply: int,
        q_depth: int,
    ) -> int:
        self._check_time()
        if board.is_checkmate():
            return -(MATE_SCORE_CP - ply)
        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        stand_pat = _evaluate_board(board)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat
        if q_depth <= 0:
            return alpha

        tactical = [
            m for m in board.legal_moves if board.is_capture(m) or m.promotion is not None
        ]
        for move in _order_moves(board, tactical):
            board.push(move)
            try:
                score = -self._quiescence(board, -beta, -alpha, ply + 1, q_depth - 1)
            finally:
                board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        tt_move: chess.Move | None = None,
    ) -> tuple[int, list[chess.Move]]:
        self._check_time()
        if board.is_checkmate():
            return -(MATE_SCORE_CP - ply), []
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_fifty_moves()
            or board.is_repetition(2)
        ):
            return 0, []
        if depth <= 0:
            return self._quiescence(board, alpha, beta, ply, 3), []

        moves = _order_moves(board, list(board.legal_moves), tt_move=tt_move)
        best_score = -_INFINITY
        best_pv: list[chess.Move] = []
        for move in moves:
            board.push(move)
            try:
                score, child_pv = self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
                score = -score
            finally:
                board.pop()

            if score > best_score:
                best_score = score
                best_pv = [move, *child_pv]
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        return best_score, best_pv

    def analyze(
        self,
        board: chess.Board,
        *,
        depth: int = 3,
        time_limit_s: float = 0.8,
    ) -> MoveSuggestion:
        """Analyze ``board`` using iterative deepening and return the best move."""
        legal_moves = list(board.legal_moves)
        if not legal_moves or board.is_game_over():
            raise ValueError("Cannot analyze a finished chess position")

        search_board = board.copy(stack=False)
        max_depth = max(1, int(depth))
        budget_s = max(0.02, float(time_limit_s))
        self._deadline = time.monotonic() + budget_s
        self._nodes = 0

        # Seed fallback with first ordered move (immediately detects mate-in-1).
        ordered_root = _order_moves(search_board, legal_moves)
        best_move = ordered_root[0]
        best_score: int | None = None
        best_pv: list[chess.Move] = [best_move]

        for m in ordered_root:
            search_board.push(m)
            is_mate = search_board.is_checkmate()
            search_board.pop()
            if is_mate:
                best_move = m
                best_score = MATE_SCORE_CP - 1
                best_pv = [m]
                break

        if best_score is None:
            for d in range(1, max_depth + 1):
                if time.monotonic() >= self._deadline and d > 1:
                    break
                try:
                    score, pv = self._negamax(
                        search_board,
                        d,
                        -_INFINITY,
                        _INFINITY,
                        0,
                        tt_move=best_move,
                    )
                except _SearchTimeout:
                    break
                if pv:
                    best_move = pv[0]
                    best_score = score
                    best_pv = pv
                    if abs(score) >= _MATE_THRESHOLD_CP:
                        break

        mate_in = _mate_plies_to_moves(best_score)
        san = board.san(best_move)
        pv_san = _pv_moves_to_san(board, best_pv)
        reason = _explain_move(board, best_move, mate_in=mate_in)
        return MoveSuggestion(
            fen=board.fen(),
            uci=best_move.uci(),
            san=san,
            from_square=chess.square_name(best_move.from_square),
            to_square=chess.square_name(best_move.to_square),
            score_text=_format_score(best_score, mate_in=mate_in),
            score_cp=best_score,
            pv_san=pv_san,
            engine_name=self.ENGINE_NAME,
            reason=reason,
        )


class ChessAnalyzer:
    """High-level chess analyzer using Stockfish when available or Alpha-Beta fallback."""

    def __init__(
        self,
        stockfish_path: str | None = None,
        *,
        default_depth: int = 3,
        default_time_s: float = 0.4,
    ) -> None:
        self.default_depth = max(1, int(default_depth))
        self.default_time_s = max(0.02, float(default_time_s))
        self._fallback = AlphaBetaEngine()
        self._sf_engine: Any | None = None
        self._stockfish_path = find_stockfish_binary(stockfish_path)
        if self._stockfish_path is not None:
            try:
                self._sf_engine = chess.engine.SimpleEngine.popen_uci(self._stockfish_path)
            except (OSError, chess.engine.EngineError):
                self._sf_engine = None

    @property
    def engine_name(self) -> str:
        """Return ``'Stockfish'`` when UCI engine is active, else ``'Built-in AlphaBeta'``."""
        return "Stockfish" if self._sf_engine is not None else AlphaBetaEngine.ENGINE_NAME

    def _analyze_with_stockfish(
        self,
        board: chess.Board,
        time_limit_s: float,
        depth: int | None,
    ) -> MoveSuggestion | None:
        limit = chess.engine.Limit(time=time_limit_s, depth=depth)
        info = self._sf_engine.analyse(board, limit)
        pv = list(info.get("pv") or [])
        if not pv:
            return None
        best_move = pv[0]
        if best_move not in board.legal_moves:
            return None

        raw_score = info.get("score")
        score_cp: int | None = None
        mate_in: int | None = None
        if raw_score is not None:
            pov = raw_score.pov(board.turn)
            mate_in = pov.mate()
            score_cp = pov.score(mate_score=MATE_SCORE_CP)

        return MoveSuggestion(
            fen=board.fen(),
            uci=best_move.uci(),
            san=board.san(best_move),
            from_square=chess.square_name(best_move.from_square),
            to_square=chess.square_name(best_move.to_square),
            score_text=_format_score(score_cp, mate_in=mate_in),
            score_cp=score_cp,
            pv_san=_pv_moves_to_san(board, pv),
            engine_name="Stockfish",
            reason=_explain_move(board, best_move, mate_in=mate_in),
        )

    def analyze_board(
        self,
        board: chess.Board,
        *,
        time_limit_s: float | None = None,
        depth: int | None = None,
    ) -> MoveSuggestion | None:
        """Analyze ``board`` and return a ``MoveSuggestion``, or ``None`` if game over."""
        if board.is_game_over() or not any(board.legal_moves):
            return None

        limit_s = self.default_time_s if time_limit_s is None else max(0.02, float(time_limit_s))
        target_depth = self.default_depth if depth is None else max(1, int(depth))

        if self._sf_engine is not None:
            try:
                suggestion = self._analyze_with_stockfish(board, limit_s, depth)
                if suggestion is not None:
                    return suggestion
            except (OSError, chess.engine.EngineError, TimeoutError):
                self.close()

        return self._fallback.analyze(board, depth=target_depth, time_limit_s=limit_s)

    def analyze_fen(
        self,
        fen: str,
        *,
        time_limit_s: float | None = None,
        depth: int | None = None,
    ) -> MoveSuggestion | None:
        """Parse ``fen`` and analyze the resulting board position."""
        board = chess.Board(fen)
        return self.analyze_board(board, time_limit_s=time_limit_s, depth=depth)

    def close(self) -> None:
        """Release the underlying Stockfish process if running (idempotent)."""
        if self._sf_engine is not None:
            engine = self._sf_engine
            self._sf_engine = None
            try:
                engine.quit()
            except (OSError, chess.engine.EngineError):
                pass

    def __enter__(self) -> ChessAnalyzer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
