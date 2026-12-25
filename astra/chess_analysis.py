"""Follow a calibrated board by matching stable square changes to legal moves."""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
import cv2
import numpy as np

from chess_lessons import choose_line, explain_move, history_note, position_key

ROOT = Path(__file__).resolve().parent
CELL = 40
SIZE = 8 * CELL


def engine_path():
    for candidate in (
        os.getenv("ASTRA_STOCKFISH"),
        ROOT / ".venv/stockfish/usr/games/stockfish",
        shutil.which("stockfish"),
        "/usr/games/stockfish",
    ):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise FileNotFoundError("Stockfish missing. Set ASTRA_STOCKFISH to its executable.")


def parse_position(fen):
    board = chess.Board(fen.strip() or chess.STARTING_FEN)
    if not board.is_valid():
        raise ValueError("Invalid chess position. Check the FEN and side to move.")
    return board


def suggestion(engine, board, seconds=0.65, *, wins=None):
    """Return a legal move in algebraic notation and explicit source/destination."""
    if board.is_game_over():
        return "Game over", board.result()
    examples = wins.get(position_key(board), {}) if wins else {}
    limit = chess.engine.Limit(time=seconds)
    if examples:
        lines = engine.analyse(board, limit, multipv=2)
        info = choose_line(board, lines, examples)
    else:
        info = engine.analyse(board, limit)
    move = info["pv"][0]
    if move not in board.legal_moves:
        raise ValueError("Engine returned an illegal move")
    piece = chess.piece_name(board.piece_type_at(move.from_square)).capitalize()
    detail = f"{piece}   {chess.square_name(move.from_square)} to {chess.square_name(move.to_square)}"
    if move.promotion:
        detail += " = " + chess.piece_name(move.promotion)
    score = info["score"].pov(board.turn)
    if score.is_mate() and score.mate() > 0:
        detail += f"  ·  Mate in {score.mate()}"
    notes = [detail, explain_move(board, move)]
    pv = info["pv"]
    if len(pv) > 1:
        notes.append("Possible line   " + board.variation_san(pv[:3]))
    notes.append(history_note(board, move, examples))
    return board.san(move), "\n".join(note for note in notes if note)


def find_screen_board(frame):
    """Find a straight 8x8 grid using long edges and alternating tile colors."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def grids(image):
        edges = np.abs(np.diff(image.astype(np.int16), axis=1)) > 16
        scores = edges.sum(axis=0).astype(np.float32)
        peaks = cv2.dilate(scores, np.ones((9, 1), np.uint8)).ravel()
        ids = np.where((scores == peaks) & (scores >= 72))[0]
        ids = np.sort(ids[np.argsort(-scores[ids])[:40]])
        for i, start in enumerate(ids):
            for end in ids[i + 1 :]:
                span = end - start
                if span < 160 or span > min(gray.shape):
                    continue
                grid = np.rint(np.linspace(start, end, 9)).astype(int)
                if np.count_nonzero(peaks[grid] > span * 0.42) >= 8:
                    yield int(start + 1), int(span)

    rows = list(grids(gray.T))
    best = None
    for left, width in grids(gray):
        for top, height in rows:
            if abs(width - height) > 4:
                continue
            # Sample near the inside edges to avoid pieces and coordinates.
            x = left + ((np.arange(8) + 0.1) * width / 8).astype(int)
            y = top + ((np.arange(8) + 0.45) * height / 8).astype(int)
            tiles = gray[np.ix_(y, x)].astype(float)
            parity = np.indices((8, 8)).sum(axis=0) % 2
            colors = np.array([np.median(tiles[parity == i]) for i in (0, 1)])
            if abs(colors[0] - colors[1]) < 22:
                continue
            if (np.abs(tiles - colors[parity]) < 20).sum() >= 49 and (
                not best or width > best[0]
            ):
                best = width, left, top, height
    if best:
        width, x, y, height = best
        return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]


def board_transform(points):
    """Corners are given clockwise from the visible top left."""
    corners = np.asarray(points, dtype=np.float32)
    if (
        corners.shape != (4, 2)
        or not cv2.isContourConvex(corners)
        or cv2.contourArea(corners, oriented=True) < 128**2
        or np.min(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)) < 96
    ):
        raise ValueError("Mark a larger board clockwise from the top left.")
    dst = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
    return cv2.getPerspectiveTransform(corners, dst)


class BoardReader:
    """Rectify the board and compensate for small camera vibrations."""

    def __init__(self, transform, white_bottom, camera=False):
        self.transform = transform
        self.white_bottom = white_bottom
        self.camera = camera
        self.anchor = None

    def read(self, frame):
        image = cv2.warpPerspective(frame, self.transform, (SIZE, SIZE))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if not self.white_bottom:
            gray = cv2.rotate(gray, cv2.ROTATE_180)
        if self.camera:
            if self.anchor is None:
                self.anchor = gray
            else:
                offset = np.eye(2, 3, dtype=np.float32)
                try:
                    quality, offset = cv2.findTransformECC(
                        self.anchor,
                        gray,
                        offset,
                        cv2.MOTION_TRANSLATION,
                        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 8, 0.001),
                    )
                except cv2.error:
                    quality = 0
                if quality > 0.6 and np.abs(offset[:, 2]).max() < CELL / 5:
                    gray = cv2.warpAffine(
                        gray,
                        offset,
                        (SIZE, SIZE),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    )
        return square_features(gray)


def square_features(gray):
    """Return one descriptor per chess square in a1 through h8 order."""
    gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    edges = cv2.magnitude(dx, dy).clip(0, 220)

    def tiles(channel):
        return (
            channel.reshape(8, CELL, 8, CELL)[::-1]
            .transpose(0, 2, 1, 3)
            .reshape(64, CELL, CELL)
        )

    # Square highlights tend to change the background uniformly. Compare
    # edge structure and local contrast, excluding grid lines and coordinates.
    squares = tiles(gray)
    rim = np.concatenate((squares[:, 3:6], squares[:, -6:-3]), axis=1)
    background = np.median(rim, axis=(1, 2))[:, None, None]
    contrast = np.clip(squares - background, -90, 90)
    return np.stack((tiles(edges), contrast), axis=-1)[:, 5:-5, 5:-5]


def changes(before, after, *, screen=False):
    diff = np.abs(before - after).mean(axis=(1, 2, 3))
    # Removing the last-move highlight changes the apparent contrast of a
    # stationary piece. Match its edge shape AND signed foreground contrast
    # so an opposite-colored capture on the same square still counts.
    indices = np.flatnonzero(diff > 3)
    if len(indices):
        old, new = before[indices], after[indices]

        def dot(a, b):
            return np.einsum("ijkl,ijkl->il", a, b)

        similarity = dot(old, new) / np.sqrt(dot(old, old) * dot(new, new) + 1)
        unchanged = (similarity[:, 0] > 0.91) & (similarity[:, 1] > 0.65)
        if screen:
            # A sprite can move a pixel on its final animation frame. The
            # signed fill stays almost identical even when its edges shift.
            unchanged |= (similarity[:, 0] > 0.74) & (similarity[:, 1] > 0.91)
        diff[indices[unchanged]] = 0
    return diff


def check_setup(board, features):
    """Reject blank views and obvious mismatches with the chosen position."""
    occupied = np.array([bool(board.piece_at(sq)) for sq in chess.SQUARES])
    strength = features[:, :, :, 0].mean(axis=(1, 2))
    if np.median(strength[occupied]) < max(5, np.median(strength[~occupied]) + 3):
        raise ValueError("Check corners, board orientation and starting position.")


def correction(board, text):
    """Apply a manual repair atomically, keeping the last valid move history."""
    value = text.strip()
    if "/" in value:
        return parse_position(value)
    result = board.copy()
    if value.lower() == "undo":
        if not result.move_stack:
            raise ValueError("There is no move to undo.")
        result.pop()
    elif value.lower() != "sync":
        for token in value.split():
            move = result.parse_san(token)
            if move not in result.legal_moves:
                raise ValueError("Enter a legal move.")
            result.push(move)
    return result


def piece_transfers(board, move):
    yield move.from_square, move.to_square
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        src, dst = (7, 5) if board.is_kingside_castling(move) else (0, 3)
        yield chess.square(src, rank), chess.square(dst, rank)


def affected_squares(board, move):
    squares = {sq for pair in piece_transfers(board, move) for sq in pair}
    if board.is_en_passant(move):
        squares.add(move.to_square - 8 if board.turn else move.to_square + 8)
    return frozenset(squares)


def pieces_landed(board, move, before, after):
    """Wait for the outline of each moving piece to match its source."""
    if move.promotion:
        return True  # Promotions change shape and require manual confirmation.
    for src, dst in piece_transfers(board, move):
        # Only compare outlines. The destination background can be either
        # square color, and can also carry a last-move highlight.
        a, b = before[src, :, :, 0], after[dst, :, :, 0]
        similarity = np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1)
        if similarity < 0.74:
            return False
    return True


def _matching_footprints(board, difference, threshold):
    ranked = np.argsort(-difference)
    if difference[ranked[1]] < threshold:
        return []
    candidates = []
    for move in board.legal_moves:
        squares = affected_squares(board, move)
        n = len(squares)
        if squares != frozenset(ranked[:n]):
            continue
        weakest = difference[ranked[n - 1]]
        if weakest >= threshold and difference[ranked[n]] < max(
            threshold, weakest * 0.72
        ):
            candidates.append(move)
    return candidates


def match_moves(board, difference):
    """Reject noisy or ambiguous transitions instead of guessing a new board."""
    threshold = max(4.0, 3.0 * float(np.median(difference)))
    candidates = _matching_footprints(board, difference, threshold)
    if candidates:
        # Promotions have identical footprints and need a choice of piece.
        if len({(m.from_square, m.to_square) for m in candidates}) == 1:
            return candidates
        return []

    # Some boards animate both kings as soon as mate is delivered. Ignore
    # those decorations only if a unique legal move proves checkmate.
    if not 3 <= np.count_nonzero(difference >= threshold) <= 4:
        return []
    masked = difference.copy()
    masked[list(chess.scan_forward(board.kings))] = 0
    if np.array_equal(masked, difference):
        return []
    matches = _matching_footprints(board, masked, threshold)
    if len(matches) == 1:
        result = board.copy(stack=False)
        result.push(matches[0])
        if result.is_checkmate():
            return matches
    return []


@dataclass
class Observation:
    state: str
    move: str = ""


class BoardTracker:
    def __init__(self, board, reference, *, screen=False):
        self.board = board.copy()
        self.screen = screen
        self.reset(reference)

    def reset(self, frame):
        self.reference = self.previous = frame
        self.pending = ()
        self.since = 0
        self.promotions = []

    def apply(self, move, frame):
        if move not in self.board.legal_moves:
            raise ValueError("Illegal move for the current position")
        san = self.board.san(move)
        self.board.push(move)
        self.reset(frame)
        return Observation("moved", san)

    def observe(self, current, now):
        # The result dialog can cover the entire board after the last move.
        if self.board.is_game_over():
            return Observation("steady")
        diff = changes(self.reference, current, screen=self.screen)
        moving = float(changes(self.previous, current, screen=self.screen).max())
        self.previous = current
        self.promotions = []
        # Small focus and illumination changes show up most on occupied
        # squares. A move should stand out from this common variation.
        jitter = np.percentile(diff, 80)
        if jitter < 14 and diff.max() < max(7.0, jitter * 2.6):
            self.pending = ()
            return Observation("steady")
        moves = tuple(match_moves(self.board, diff))
        if not moves or moving > max(7.0, diff.max() * 0.28):
            self.pending = ()
            return Observation("uncertain")
        # A picked-up piece, cursor highlight or occluding hand is not
        # sufficient. The origin should clear and the destination gain detail.
        move = moves[0]
        src, dst = move.from_square, move.to_square
        if (
            current[src, :, :, 0].mean()
            > self.reference[src, :, :, 0].mean() * 0.75 + 4
            or current[dst, :, :, 0].mean() < 4
            or (
                self.screen
                and not pieces_landed(self.board, move, self.reference, current)
            )
        ):
            self.pending = ()
            return Observation("uncertain")
        if moves != self.pending:
            self.pending = moves
            self.since = now
        if now - self.since < 0.18:
            return Observation("checking")
        if len(moves) > 1:
            self.promotions = moves
            return Observation("promotion")
        return self.apply(moves[0], current)
