"""Pure computer-vision chessboard localization and move inference helpers.

No screen/camera capture or Tkinter dependencies so all routines can be tested
directly with synthetic chessboard frames.
"""

from __future__ import annotations

import chess
import cv2
import numpy as np

_PROMOTION_PRIORITY: dict[chess.PieceType | None, int] = {
    chess.QUEEN: 4,
    chess.ROOK: 3,
    chess.BISHOP: 2,
    chess.KNIGHT: 1,
    None: 0,
}

_CASTLING_ROOK_SQUARES: dict[tuple[chess.Square, chess.Square], tuple[chess.Square, chess.Square]] = {
    (chess.E1, chess.G1): (chess.H1, chess.F1),
    (chess.E1, chess.C1): (chess.A1, chess.D1),
    (chess.E8, chess.G8): (chess.H8, chess.F8),
    (chess.E8, chess.C8): (chess.A8, chess.D8),
}


def square_name_for_cell(row: int, col: int, perspective: str = "white") -> str:
    """Convert top-left grid cell ``(row, col)`` in ``0..7`` to algebraic square name."""
    if not (0 <= row < 8 and 0 <= col < 8):
        raise ValueError(f"Grid cell out of bounds: ({row}, {col})")
    norm_persp = perspective.lower().strip()
    if norm_persp == "white":
        file_idx = col
        rank_idx = 7 - row
    elif norm_persp == "black":
        file_idx = 7 - col
        rank_idx = row
    else:
        raise ValueError(f"perspective must be 'white' or 'black', got {perspective!r}")
    return chess.square_name(chess.square(file_idx, rank_idx))


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates as ``[top-left, top-right, bottom-right, bottom-left]``."""
    arr = pts.reshape(4, 2).astype(np.float32)
    s = arr.sum(axis=1)
    diff = np.diff(arr, axis=1).reshape(4)
    tl = arr[int(np.argmin(s))]
    br = arr[int(np.argmax(s))]
    tr = arr[int(np.argmin(diff))]
    bl = arr[int(np.argmax(diff))]
    return np.stack([tl, tr, br, bl], axis=0).astype(np.float32)


def _is_valid_board_quad(quad: np.ndarray, frame_w: int, frame_h: int) -> bool:
    """Validate convexity, minimum area, and roughly-square aspect ratio."""
    area = float(cv2.contourArea(quad))
    frame_area = float(frame_w * frame_h)
    if area < 0.08 * frame_area:
        return False
    if not cv2.isContourConvex(quad.astype(np.int32)):
        return False
    ordered = _order_quad_points(quad)
    top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
    bot_w = float(np.linalg.norm(ordered[2] - ordered[3]))
    left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
    right_h = float(np.linalg.norm(ordered[2] - ordered[1]))
    min_side = min(top_w, bot_w, left_h, right_h)
    if min_side < 32.0:
        return False
    avg_w = 0.5 * (top_w + bot_w)
    avg_h = 0.5 * (left_h + right_h)
    aspect = avg_w / max(1e-6, avg_h)
    return 0.55 <= aspect <= 1.80


def detect_board_quad(frame_bgr: np.ndarray) -> np.ndarray | None:
    """Find the largest roughly-square 4-corner chessboard contour or return ``None``."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return None
    frame_h, frame_w = frame_bgr.shape[:2]
    if frame_h < 64 or frame_w < 64:
        return None

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        4,
    )

    best_quad: np.ndarray | None = None
    best_area = 0.0
    for mask in (edges, adaptive):
        dilated = cv2.dilate(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            peri = cv2.arcLength(contour, True)
            if peri <= 0.0:
                continue
            for eps in (0.02, 0.04):
                approx = cv2.approxPolyDP(contour, eps * peri, True)
                if len(approx) != 4:
                    continue
                if not _is_valid_board_quad(approx, frame_w, frame_h):
                    continue
                area = float(cv2.contourArea(approx))
                if area > best_area:
                    best_area = area
                    best_quad = _order_quad_points(approx)
                break
    return best_quad


def warp_board_to_square(
    frame_bgr: np.ndarray,
    quad: np.ndarray | None = None,
    size: int = 512,
) -> np.ndarray:
    """Perspective-warp ``quad`` (or resize full frame) into a ``(size, size, 3)`` board."""
    if size < 8:
        raise ValueError(f"size must be >= 8, got {size}")
    if quad is None:
        h, w = frame_bgr.shape[:2]
        interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
        return cv2.resize(frame_bgr, (size, size), interpolation=interp)

    src = _order_quad_points(quad)
    dst = np.array(
        [[0.0, 0.0], [size - 1.0, 0.0], [size - 1.0, size - 1.0], [0.0, size - 1.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame_bgr, matrix, (size, size))


def split_squares(board_bgr: np.ndarray) -> np.ndarray:
    """Split a square board image into an ``(8, 8, sq_h, sq_w, 3)`` array."""
    if board_bgr is None or board_bgr.size == 0 or board_bgr.ndim != 3:
        raise ValueError("board_bgr must be a non-empty 3D BGR array")
    h, w, c = board_bgr.shape
    sq_h = max(1, h // 8)
    sq_w = max(1, w // 8)
    target_h = sq_h * 8
    target_w = sq_w * 8
    work = board_bgr
    if h != target_h or w != target_w:
        work = cv2.resize(board_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return work.reshape(8, sq_h, 8, sq_w, c).transpose(0, 2, 1, 3, 4).copy()


def square_signatures(
    board_bgr: np.ndarray,
    *,
    margin_ratio: float = 0.14,
) -> np.ndarray:
    """Compute robust per-square inner-patch feature vectors of shape ``(8, 8, 9)``."""
    margin = float(np.clip(margin_ratio, 0.0, 0.4))
    squares = split_squares(board_bgr)
    sq_h, sq_w = squares.shape[2], squares.shape[3]
    pad_y = min(sq_h // 2 - 1 if sq_h >= 4 else 0, int(round(sq_h * margin)))
    pad_x = min(sq_w // 2 - 1 if sq_w >= 4 else 0, int(round(sq_w * margin)))

    sigs = np.empty((8, 8, 9), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            cell = squares[r, c]
            patch = cell[pad_y : sq_h - pad_y or sq_h, pad_x : sq_w - pad_x or sq_w]
            if patch.size == 0:
                patch = cell
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gray_mean = float(gray.mean())
            gray_std = float(gray.std())
            bgr_f = patch.astype(np.float32)
            bgr_mean = bgr_f.mean(axis=(0, 1))
            bgr_std = bgr_f.std(axis=(0, 1))
            if gray.shape[0] >= 3 and gray.shape[1] >= 3:
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                edge_energy = float(np.mean(cv2.magnitude(gx, gy))) * 0.25
            else:
                edge_energy = 0.0

            sigs[r, c, 0] = gray_mean
            sigs[r, c, 1] = gray_std
            sigs[r, c, 2:5] = bgr_mean
            sigs[r, c, 5:8] = bgr_std
            sigs[r, c, 8] = edge_energy
    return sigs


def diff_score_matrix(sig_a: np.ndarray, sig_b: np.ndarray) -> np.ndarray:
    """Return an ``(8, 8)`` float32 change magnitude matrix between two signatures."""
    if sig_a.shape != sig_b.shape:
        raise ValueError(f"Signature shapes must match, got {sig_a.shape} vs {sig_b.shape}")
    delta = np.abs(sig_a.astype(np.float32) - sig_b.astype(np.float32))
    # Weighted mean across luminance, std, RGB mean/std, and edge energy.
    weights = np.array([1.2, 1.4, 0.8, 0.8, 0.8, 0.9, 0.9, 0.9, 1.8], dtype=np.float32)
    if delta.shape[-1] == len(weights):
        return (delta * weights).sum(axis=-1) / float(weights.sum()) * 2.5
    return delta.mean(axis=-1)


def predicted_changed_squares(
    move: chess.Move,
    board: chess.Board | None = None,
) -> set[int]:
    """Return the exact set of ``chess.Square`` indices changed by ``move``."""
    changed: set[int] = {move.from_square, move.to_square}
    if board is not None:
        if board.is_en_passant(move):
            cap_sq = chess.square(
                chess.square_file(move.to_square),
                chess.square_rank(move.from_square),
            )
            changed.add(cap_sq)
        if board.is_castling(move):
            rook_pair = _CASTLING_ROOK_SQUARES.get((move.from_square, move.to_square))
            if rook_pair is not None:
                changed.update(rook_pair)
    else:
        rook_pair = _CASTLING_ROOK_SQUARES.get((move.from_square, move.to_square))
        if rook_pair is not None:
            changed.update(rook_pair)
    return changed


def infer_move_from_diff(
    board: chess.Board,
    diff_matrix: np.ndarray,
    *,
    perspective: str = "white",
    min_square_diff: float = 12.0,
    min_margin: float = 1.5,
) -> chess.Move | None:
    """Infer the best matching legal move from an ``(8, 8)`` square diff matrix."""
    if diff_matrix.shape != (8, 8):
        raise ValueError(f"diff_matrix must be (8, 8), got {diff_matrix.shape}")

    sq_diff = np.zeros(64, dtype=np.float32)
    for r in range(8):
        for c in range(8):
            sq_name = square_name_for_cell(r, c, perspective=perspective)
            sq_diff[chess.parse_square(sq_name)] = float(diff_matrix[r, c])

    active_count = int(np.sum(sq_diff >= min_square_diff))
    if active_count < 2 or active_count > 8:
        return None

    total_excess = float(np.sum(np.maximum(0.0, sq_diff - min_square_diff * 0.75)))
    candidates: list[tuple[float, int, frozenset[int], chess.Move]] = []
    for move in board.legal_moves:
        changed = frozenset(predicted_changed_squares(move, board=board))
        if min(float(sq_diff[sq]) for sq in changed) < min_square_diff * 0.5:
            continue
        on_score = sum(float(sq_diff[sq]) - min_square_diff * 0.5 for sq in changed)
        explained_excess = sum(max(0.0, float(sq_diff[sq]) - min_square_diff * 0.75) for sq in changed)
        off_penalty = max(0.0, total_excess - explained_excess)
        score = on_score - 1.25 * off_penalty
        promo_rank = _PROMOTION_PRIORITY.get(move.promotion, 0)
        candidates.append((score, promo_rank, changed, move))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_score, _, best_changed, best_move = candidates[0]
    if best_score < min_square_diff:
        return None

    runner_up_score: float | None = None
    for score, _, changed, _ in candidates[1:]:
        if changed != best_changed:
            runner_up_score = score
            break
    if runner_up_score is not None and (best_score - runner_up_score) < min_margin:
        return None

    return best_move


class BoardMoveTracker:
    """Debounced frame-to-frame move detector synchronized with a ``chess.Board``."""

    def __init__(
        self,
        fen: str = chess.STARTING_FEN,
        *,
        perspective: str = "white",
        stable_frames: int = 2,
        min_square_diff: float = 12.0,
        min_margin: float = 1.5,
        sig_match_threshold: float = 4.0,
    ) -> None:
        if stable_frames < 1:
            raise ValueError(f"stable_frames must be >= 1, got {stable_frames}")
        self.board = chess.Board(fen)
        self.perspective = "white"
        self.set_perspective(perspective)
        self.stable_frames = int(stable_frames)
        self.min_square_diff = float(min_square_diff)
        self.min_margin = float(min_margin)
        self.sig_match_threshold = float(sig_match_threshold)

        self.baseline_sig: np.ndarray | None = None
        self.pending_sig: np.ndarray | None = None
        self.stable_count: int = 0
        self.last_move: chess.Move | None = None

    def _clear_signatures(self) -> None:
        self.baseline_sig = None
        self.pending_sig = None
        self.stable_count = 0

    def set_fen(self, fen: str) -> None:
        """Reset board state to ``fen`` and re-sync baseline on the next frame."""
        self.board = chess.Board(fen)
        self.last_move = None
        self._clear_signatures()

    def reset(self) -> None:
        """Reset game back to starting position and clear cached signatures."""
        self.set_fen(chess.STARTING_FEN)

    def undo(self) -> chess.Move | None:
        """Pop the last move if available and clear baseline for clean re-sync."""
        if not self.board.move_stack:
            return None
        popped = self.board.pop()
        self.last_move = self.board.move_stack[-1] if self.board.move_stack else None
        self._clear_signatures()
        return popped

    def set_perspective(self, perspective: str) -> None:
        """Set board orientation (``'white'`` or ``'black'``) and clear baseline."""
        norm = perspective.lower().strip()
        if norm not in ("white", "black"):
            raise ValueError(f"perspective must be 'white' or 'black', got {perspective!r}")
        if norm != self.perspective:
            self.perspective = norm
            self._clear_signatures()

    def update(self, board_bgr: np.ndarray) -> chess.Move | None:
        """Feed one cropped/warped board frame; return newly detected legal move or ``None``."""
        sig = square_signatures(board_bgr)
        if self.baseline_sig is None:
            self.baseline_sig = sig
            self.pending_sig = None
            self.stable_count = 0
            return None

        diff_base = diff_score_matrix(self.baseline_sig, sig)
        if float(np.max(diff_base)) < self.min_square_diff:
            self.pending_sig = None
            self.stable_count = 0
            return None

        if (
            self.pending_sig is None
            or float(np.max(diff_score_matrix(self.pending_sig, sig))) > self.sig_match_threshold
        ):
            self.pending_sig = sig
            self.stable_count = 1
        else:
            self.stable_count += 1

        if self.stable_count < self.stable_frames:
            return None

        move = infer_move_from_diff(
            self.board,
            diff_base,
            perspective=self.perspective,
            min_square_diff=self.min_square_diff,
            min_margin=self.min_margin,
        )
        if move is None:
            return None

        self.board.push(move)
        self.last_move = move
        self.baseline_sig = sig
        self.pending_sig = None
        self.stable_count = 0
        return move
