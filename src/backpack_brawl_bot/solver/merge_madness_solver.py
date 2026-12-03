"""Expectimax + snake-corner 2048 AI solver and visual tile classifier for Merge Madness."""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np

Direction = Literal["up", "down", "left", "right"]
_DIRECTIONS: tuple[Direction, ...] = ("up", "left", "right", "down")

# Snake-monotonic weight matrix favoring top-left corner anchor.
_SNAKE_WEIGHTS: tuple[tuple[float, ...], ...] = (
    (65536.0, 32768.0, 16384.0, 8192.0),
    (512.0, 1024.0, 2048.0, 4096.0),
    (256.0, 128.0, 64.0, 32.0),
    (2.0, 4.0, 8.0, 16.0),
)


def _slide_row_left(row: list[int]) -> tuple[list[int], int]:
    """Slide & merge one 4-tile row left; returns `(new_row, score_gained)`."""
    nonzero = [v for v in row if v > 0]
    out: list[int] = []
    score = 0
    i = 0
    while i < len(nonzero):
        if i + 1 < len(nonzero) and nonzero[i] == nonzero[i + 1]:
            merged = nonzero[i] + 1  # Store tier index (1, 2, 3, ...); score = 2^(tier+1)
            out.append(merged)
            score += 1 << (merged + 1)
            i += 2
        else:
            out.append(nonzero[i])
            i += 1
    out.extend([0] * (4 - len(out)))
    return out, score


def apply_move(board: list[list[int]], direction: Direction) -> tuple[list[list[int]], int, bool]:
    """Apply a 2048 swipe on a 4x4 tier-index grid (`0` = empty, `1..N` = tile tier)."""
    grid = [list(r) for r in board]
    total_score = 0

    if direction == "left":
        new_grid = []
        for r in grid:
            nr, sc = _slide_row_left(r)
            new_grid.append(nr)
            total_score += sc
    elif direction == "right":
        new_grid = []
        for r in grid:
            nr, sc = _slide_row_left(list(reversed(r)))
            new_grid.append(list(reversed(nr)))
            total_score += sc
    elif direction == "up":
        cols = [[grid[r][c] for r in range(4)] for c in range(4)]
        new_cols = []
        for col in cols:
            nc, sc = _slide_row_left(col)
            new_cols.append(nc)
            total_score += sc
        new_grid = [[new_cols[c][r] for c in range(4)] for r in range(4)]
    else:  # down
        cols = [[grid[r][c] for r in range(4)] for c in range(4)]
        new_cols = []
        for col in cols:
            nc, sc = _slide_row_left(list(reversed(col)))
            new_cols.append(list(reversed(nc)))
            total_score += sc
        new_grid = [[new_cols[c][r] for c in range(4)] for r in range(4)]

    changed = new_grid != grid
    return new_grid, total_score, changed


def evaluate_board(board: list[list[int]]) -> float:
    """Heuristic score combining snake monotonicity, empty cells, and merge smoothness."""
    empty = 0
    snake = 0.0
    smooth_pen = 0.0
    merges = 0
    for r in range(4):
        for c in range(4):
            v = board[r][c]
            if v == 0:
                empty += 1
                continue
            val = float(1 << v)
            snake += val * _SNAKE_WEIGHTS[r][c]
            if c + 1 < 4 and board[r][c + 1] > 0:
                if board[r][c + 1] == v:
                    merges += 1
                else:
                    smooth_pen += abs(v - board[r][c + 1]) * (1 << min(v, board[r][c + 1]))
            if r + 1 < 4 and board[r + 1][c] > 0:
                if board[r + 1][c] == v:
                    merges += 1
                else:
                    smooth_pen += abs(v - board[r + 1][c]) * (1 << min(v, board[r + 1][c]))
    return snake + empty * 2200.0 + merges * 900.0 - smooth_pen * 35.0


def _expectimax(board: list[list[int]], depth: int, is_player: bool) -> float:
    if depth <= 0:
        return evaluate_board(board)
    if is_player:
        best = -math.inf
        any_move = False
        for d in _DIRECTIONS:
            nb, sc, changed = apply_move(board, d)
            if not changed:
                continue
            any_move = True
            val = sc * 12.0 + _expectimax(nb, depth - 1, False)
            best = max(best, val)
        return best if any_move else -1e9

    empties = [(r, c) for r in range(4) for c in range(4) if board[r][c] == 0]
    if not empties:
        return evaluate_board(board)
    # Sample up to 6 empty cells for fast real-time mobile solve (<15ms per move).
    sample = empties if len(empties) <= 6 else empties[:6]
    acc = 0.0
    for r, c in sample:
        board[r][c] = 1
        v1 = _expectimax(board, depth - 1, True)
        board[r][c] = 2
        v2 = _expectimax(board, depth - 1, True)
        board[r][c] = 0
        acc += 0.9 * v1 + 0.1 * v2
    return acc / len(sample)


def choose_best_swipe(board: list[list[int]], *, depth: int = 3) -> Direction | None:
    """Return the optimal 2048 swipe direction for `board`, or `None` if no legal moves exist."""
    best_dir: Direction | None = None
    best_val = -math.inf
    for d in _DIRECTIONS:
        nb, sc, changed = apply_move(board, d)
        if not changed:
            continue
        val = sc * 12.0 + _expectimax(nb, max(1, depth - 1), False)
        if val > best_val:
            best_val = val
            best_dir = d
    return best_dir


class MergeMadnessBoardReader:
    """Theme-agnostic visual 4x4 grid reader for Merge Madness using HSV histogram clustering.

    Verified board bounds from training imagery (`Events[6]-[7]`):
    `x in [0.095, 0.905]`, `y in [0.338, 0.722]` (4x4 square tiles).
    """

    def __init__(self, *, board_roi: tuple[float, float, float, float] = (0.095, 0.338, 0.905, 0.722)) -> None:
        self._roi = board_roi
        self._tier_hists: list[np.ndarray] = []

    def _cell_hist(self, patch: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten()

    def _is_empty_cell(self, patch: np.ndarray) -> bool:
        # Empty dark-brown wood slots have >70% dark pixels (gray < 75), even if floating "+8" text overlaps.
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        return float((gray > 75).mean()) < 0.28

    def read_board(self, frame: np.ndarray) -> list[list[int]]:
        """Read the 4x4 grid into integer tier IDs (`0` = empty, `1..N` = distinct tile species)."""
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        x0, y0, x1, y1 = self._roi
        bx0, by0 = int(fw * x0), int(fh * y0)
        bx1, by1 = int(fw * x1), int(fh * y1)
        cw = max(1, (bx1 - bx0) // 4)
        ch = max(1, (by1 - by0) // 4)

        board: list[list[int]] = [[0] * 4 for _ in range(4)]
        pad_x = max(4, cw // 6)
        pad_y = max(4, ch // 6)

        for r in range(4):
            for c in range(4):
                px0 = bx0 + c * cw + pad_x
                py0 = by0 + r * ch + pad_y
                px1 = min(fw, bx0 + (c + 1) * cw - pad_x)
                py1 = min(fh, by0 + (r + 1) * ch - pad_y)
                patch = frame[py0:py1, px0:px1]
                if patch.size == 0 or self._is_empty_cell(patch):
                    board[r][c] = 0
                    continue
                hist = self._cell_hist(patch)
                best_tier = 0
                best_corr = -1.0
                for idx, ref in enumerate(self._tier_hists, start=1):
                    corr = float(cv2.compareHist(hist, ref, cv2.HISTCMP_CORREL))
                    if corr > best_corr:
                        best_corr = corr
                        best_tier = idx
                if best_corr >= 0.86 and best_tier > 0:
                    board[r][c] = best_tier
                else:
                    self._tier_hists.append(hist)
                    board[r][c] = len(self._tier_hists)
        return board
