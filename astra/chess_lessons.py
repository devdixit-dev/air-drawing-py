"""Local examples from completed PGNs and move explanations for the coach."""

from pathlib import Path

import chess
import chess.pgn

RESULTS = Path(__file__).resolve().parent / "chess_results"


def position_key(board):
    # Move numbers can differ after transpositions. The side to play, castling
    # rights and legal en passant captures still have to agree.
    return tuple(board.fen().split()[:4])


def load_wins(folder=RESULTS):
    """Index the winning side's moves once per game and position."""
    book = {}
    seen = set()
    for path in sorted(folder.glob("*.pgn")):
        try:
            with path.open(encoding="utf-8-sig") as stream:
                while (game := chess.pgn.read_game(stream)) is not None:
                    result = game.headers.get("Result")
                    if game.errors or result not in ("1-0", "0-1"):
                        continue
                    board = game.board()
                    if (
                        type(board) is not chess.Board
                        or board.chess960
                        or not board.is_valid()
                    ):
                        continue
                    moves = tuple(game.mainline_moves())
                    signature = (position_key(board), moves)
                    if not moves or signature in seen:
                        continue
                    winner = result == "1-0"
                    opponent = game.headers.get("Black" if winner else "White", "?")
                    examples = {}
                    for move in moves:
                        if board.is_game_over() or move not in board.legal_moves:
                            break
                        if board.turn == winner:
                            examples[position_key(board)] = move
                        board.push(move)
                    else:
                        if board.result() not in ("*", result):
                            continue
                        seen.add(signature)
                        for key, move in examples.items():
                            book.setdefault(key, {}).setdefault(move, []).append(
                                opponent
                            )
        except (OSError, ValueError, IndexError):
            # An unreadable file must not disable suggestions from Stockfish.
            continue
    return book


def choose_line(board, lines, examples):
    """Prefer a familiar line only when fresh analysis rates it nearly equal."""
    best = lines[0]
    move = best["pv"][0]
    if len(lines) < 2 or move in examples:
        return best
    other = lines[1]
    alternative = other["pv"][0]
    if alternative not in examples or alternative not in board.legal_moves:
        return best
    top = best["score"].pov(board.turn)
    score = other["score"].pov(board.turn)
    if top.is_mate() or score.is_mate():
        return other if top == score and top.mate() > 0 else best
    if score.score() < 0 or top.score() - score.score() > 10:
        return best
    after = board.copy()
    after.push(alternative)
    if after.is_game_over() or after.can_claim_draw():
        return best
    return other


def history_note(board, move, examples):
    if not examples:
        return ""
    past = move if move in examples else max(examples, key=lambda m: len(examples[m]))
    names = examples[past]
    opponents = list(dict.fromkeys(name[:22] for name in names))
    if len(opponents) > 3:
        opponents = opponents[:3] + ["others"]
    opponents = " and ".join(filter(None, [", ".join(opponents[:-1]), opponents[-1]]))
    if past == move:
        if len(names) == 1:
            return f"Played in the win against {opponents}."
        return f"Played in {len(names)} wins against {opponents}."
    return f"Earlier win against {names[0][:22]} with {board.san(past)}. Stockfish now prefers {board.san(move)}."


def explain_move(board, move):
    """Describe a verifiable effect, without guessing the engine's intent."""
    after = board.copy()
    after.push(move)
    dest = move.to_square
    target = chess.square_name(dest)
    piece = after.piece_type_at(dest)
    if after.is_checkmate():
        defenders = after.attackers(board.turn, dest)
        if defenders and dest in after.checkers():
            support = next(iter(defenders))
            return f"Checkmate. The {chess.piece_name(after.piece_type_at(support))} on {chess.square_name(support)} guards {target}."
        return "Checkmate. The king has no legal escape."
    if after.is_game_over():
        return "This move ends the game in a draw."
    if board.is_castling(move):
        rook = "f" if board.is_kingside_castling(move) else "d"
        return f"Castles and brings the rook to {rook}{target[1]}."
    if move.promotion:
        return f"Promotes the pawn to a {chess.piece_name(move.promotion)}."
    if board.is_capture(move):
        victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(dest)
        action = "Captures the " + chess.piece_name(victim)
        if board.is_en_passant(move):
            action += " en passant"
        return action + (" with check." if after.is_check() else ".")
    if after.is_check():
        # A move with check can clear a line for a second attacker.
        for kind in (chess.QUEEN, chess.ROOK):
            for victim in after.pieces(kind, after.turn):
                opened = after.attackers(board.turn, victim) - board.attackers(
                    board.turn, victim
                )
                opened.discard(dest)
                if opened:
                    attacker = next(iter(opened))
                    return f"Checks and uncovers a {chess.piece_name(after.piece_type_at(attacker))} attack on the {chess.piece_name(kind)} on {chess.square_name(victim)}."
        return "Gives check. The opponent must answer it."
    if board.is_check():
        return (
            "Moves the king out of check."
            if piece == chess.KING
            else "Blocks the check."
        )
    attacks = after.attacks(dest)
    for kind in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
        victims = attacks & after.pieces(kind, after.turn)
        if victims:
            return f"Attacks the {chess.piece_name(kind)} on {chess.square_name(next(iter(victims)))}."
    center = [
        chess.square_name(sq)
        for sq in attacks
        if sq in (chess.D4, chess.E4, chess.D5, chess.E5)
    ]
    if center:
        return "Controls " + " and ".join(center) + " in the center."
    if piece == chess.PAWN:
        return f"Advances the {target[0]}-pawn to {target}."
    if piece in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(
        move.from_square
    ) in (0, 7):
        return f"Develops the {chess.piece_name(piece)} from the back rank."
    return ""
