"""Grandmaster 64-bit Expectimax 2048 AI solver and exact tier-tracking board reader for Merge Madness."""

from __future__ import annotations

import json
import math
import queue
import subprocess
import threading
from pathlib import Path
from typing import Literal, Self

import cv2
import numpy as np

Direction = Literal["up", "down", "left", "right"]
_DIRECTIONS: tuple[Direction, ...] = ("up", "left", "right", "down")

# Precomputed 16-bit row lookup tables (65,536 entries) for ultra-fast bitboard Expectimax.
_TABLES_READY = False
_ROW_LEFT: list[int] = [0] * 65536
_ROW_RIGHT: list[int] = [0] * 65536
_ROW_SCORE: list[int] = [0] * 65536
_ROW_HEUR: list[float] = [0.0] * 65536

# nneonneo-inspired 2048 heuristic constants tuned for maximum score + high-tile survival.
_SCORE_LOST_PENALTY = 200000.0
_SCORE_MONOTONICITY_POWER = 4.0
_SCORE_MONOTONICITY_WEIGHT = 47.0
_SCORE_SUM_POWER = 3.5
_SCORE_SUM_WEIGHT = 11.0
_SCORE_MERGES_WEIGHT = 700.0
_SCORE_EMPTY_WEIGHT = 270.0


def _init_tables() -> None:
    global _TABLES_READY
    if _TABLES_READY:
        return
    for row in range(65536):
        line = [
            row & 0xF,
            (row >> 4) & 0xF,
            (row >> 8) & 0xF,
            (row >> 12) & 0xF,
        ]
        # Heuristic evaluation for this 4-cell row/column
        sum_val = 0.0
        empty = 0
        merges = 0
        prev = 0
        counter = 0
        for rank in line:
            sum_val += rank**_SCORE_SUM_POWER
            if rank == 0:
                empty += 1
            else:
                if prev == rank:
                    counter += 1
                elif counter > 0:
                    merges += 1 + counter
                    counter = 0
                prev = rank
        if counter > 0:
            merges += 1 + counter

        mono_left = 0.0
        mono_right = 0.0
        for i in range(1, 4):
            a = line[i - 1] ** _SCORE_MONOTONICITY_POWER
            b = line[i] ** _SCORE_MONOTONICITY_POWER
            if a > b:
                mono_left += a - b
            else:
                mono_right += b - a

        _ROW_HEUR[row] = (
            _SCORE_LOST_PENALTY
            + _SCORE_EMPTY_WEIGHT * empty
            + _SCORE_MERGES_WEIGHT * merges
            - _SCORE_MONOTONICITY_WEIGHT * min(mono_left, mono_right)
            - _SCORE_SUM_WEIGHT * sum_val
        )

        # Left slide & merge
        nz = [v for v in line if v != 0]
        out: list[int] = []
        sc = 0
        i = 0
        while i < len(nz):
            if i + 1 < len(nz) and nz[i] == nz[i + 1]:
                m = min(15, nz[i] + 1)
                out.append(m)
                sc += 1 << (m + 1)
                i += 2
            else:
                out.append(nz[i])
                i += 1
        while len(out) < 4:
            out.append(0)
        left_val = out[0] | (out[1] << 4) | (out[2] << 8) | (out[3] << 12)
        _ROW_LEFT[row] = left_val
        _ROW_SCORE[row] = sc

        # Right slide is reverse(left(reverse(row)))
        rev_in = [line[3], line[2], line[1], line[0]]
        nz_r = [v for v in rev_in if v != 0]
        out_r: list[int] = []
        i = 0
        while i < len(nz_r):
            if i + 1 < len(nz_r) and nz_r[i] == nz_r[i + 1]:
                out_r.append(min(15, nz_r[i] + 1))
                i += 2
            else:
                out_r.append(nz_r[i])
                i += 1
        while len(out_r) < 4:
            out_r.append(0)
        _ROW_RIGHT[row] = out_r[3] | (out_r[2] << 4) | (out_r[1] << 8) | (out_r[0] << 12)

    _TABLES_READY = True


def board_to_bits(board: list[list[int]]) -> int:
    """Pack a 4x4 tier-index grid (`0..15`) into a 64-bit integer."""
    bits = 0
    for r in range(4):
        for c in range(4):
            bits |= (min(15, max(0, int(board[r][c]))) & 0xF) << ((r * 4 + c) * 4)
    return bits


def bits_to_board(bits: int) -> list[list[int]]:
    """Unpack a 64-bit integer into a 4x4 tier-index grid."""
    return [[(bits >> ((r * 4 + c) * 4)) & 0xF for c in range(4)] for r in range(4)]


def _transpose(bits: int) -> int:
    a1 = bits & 0xF0F00F0FF0F00F0F
    a2 = bits & 0x0000F0F00000F0F0
    a3 = bits & 0x0F0F00000F0F0000
    a = a1 | (a2 << 12) | (a3 >> 12)
    b1 = a & 0xFF00FF0000FF00FF
    b2 = a & 0x00FF00FF00000000
    b3 = a & 0x00000000FF00FF00
    return b1 | (b2 >> 24) | (b3 << 24)


def _move_bits(bits: int, direction: Direction) -> tuple[int, int]:
    """Execute one move on a 64-bit board, returning `(new_bits, score_gained)`."""
    if direction == "left":
        r0 = bits & 0xFFFF
        r1 = (bits >> 16) & 0xFFFF
        r2 = (bits >> 32) & 0xFFFF
        r3 = (bits >> 48) & 0xFFFF
        nb = (
            _ROW_LEFT[r0]
            | (_ROW_LEFT[r1] << 16)
            | (_ROW_LEFT[r2] << 32)
            | (_ROW_LEFT[r3] << 48)
        )
        return nb, _ROW_SCORE[r0] + _ROW_SCORE[r1] + _ROW_SCORE[r2] + _ROW_SCORE[r3]
    if direction == "right":
        r0 = bits & 0xFFFF
        r1 = (bits >> 16) & 0xFFFF
        r2 = (bits >> 32) & 0xFFFF
        r3 = (bits >> 48) & 0xFFFF
        nb = (
            _ROW_RIGHT[r0]
            | (_ROW_RIGHT[r1] << 16)
            | (_ROW_RIGHT[r2] << 32)
            | (_ROW_RIGHT[r3] << 48)
        )
        return nb, _ROW_SCORE[r0] + _ROW_SCORE[r1] + _ROW_SCORE[r2] + _ROW_SCORE[r3]
    t = _transpose(bits)
    c0 = t & 0xFFFF
    c1 = (t >> 16) & 0xFFFF
    c2 = (t >> 32) & 0xFFFF
    c3 = (t >> 48) & 0xFFFF
    tbl = _ROW_LEFT if direction == "up" else _ROW_RIGHT
    nt = tbl[c0] | (tbl[c1] << 16) | (tbl[c2] << 32) | (tbl[c3] << 48)
    return _transpose(nt), _ROW_SCORE[c0] + _ROW_SCORE[c1] + _ROW_SCORE[c2] + _ROW_SCORE[c3]


def _eval_bits(bits: int) -> float:
    t = _transpose(bits)
    return (
        _ROW_HEUR[bits & 0xFFFF]
        + _ROW_HEUR[(bits >> 16) & 0xFFFF]
        + _ROW_HEUR[(bits >> 32) & 0xFFFF]
        + _ROW_HEUR[(bits >> 48) & 0xFFFF]
        + _ROW_HEUR[t & 0xFFFF]
        + _ROW_HEUR[(t >> 16) & 0xFFFF]
        + _ROW_HEUR[(t >> 32) & 0xFFFF]
        + _ROW_HEUR[(t >> 48) & 0xFFFF]
    )


def _slide_row_unbounded(line: list[int], *, reverse: bool = False) -> tuple[list[int], int]:
    """Slide and merge a 4-cell row supporting arbitrary tiers (0..17+, including 65536 & 131072)."""
    vals = list(reversed(line)) if reverse else list(line)
    nz = [int(v) for v in vals if int(v) > 0]
    out: list[int] = []
    sc = 0
    i = 0
    while i < len(nz):
        if i + 1 < len(nz) and nz[i] == nz[i + 1]:
            m = nz[i] + 1
            out.append(m)
            sc += 1 << (m + 1)
            i += 2
        else:
            out.append(nz[i])
            i += 1
    while len(out) < 4:
        out.append(0)
    if reverse:
        out.reverse()
    return out, sc


def apply_move(board: list[list[int]], direction: Direction) -> tuple[list[list[int]], int, bool]:
    """Apply a 2048 swipe on a 4x4 tier-index grid (`0` = empty, `1..17+` = tile tier)."""
    max_t = max(max(int(v) for v in row) for row in board)
    if max_t < 15:
        _init_tables()
        bits = board_to_bits(board)
        nb, sc = _move_bits(bits, direction)
        return bits_to_board(nb), sc, (nb != bits)
    # Tier >= 15 (32768 / 65536 / 131072): exact unbounded integer merge without 4-bit nibble clamping.
    out = [[0] * 4 for _ in range(4)]
    total_sc = 0
    if direction in ("left", "right"):
        rev = direction == "right"
        for r in range(4):
            row_out, sc = _slide_row_unbounded(board[r], reverse=rev)
            out[r] = row_out
            total_sc += sc
    else:
        rev = direction == "down"
        for c in range(4):
            col = [board[r][c] for r in range(4)]
            col_out, sc = _slide_row_unbounded(col, reverse=rev)
            for r in range(4):
                out[r][c] = col_out[r]
            total_sc += sc
    changed = any(out[r][c] != int(board[r][c]) for r in range(4) for c in range(4))
    return out, total_sc, changed


def evaluate_board(board: list[list[int]]) -> float:
    """Evaluate a 4x4 board using the precomputed nneonneo row/column monotonicity + merge heuristic."""
    _init_tables()
    return _eval_bits(board_to_bits(board))


def _count_distinct_tiles(bits: int) -> int:
    seen = 0
    tmp = bits
    for _ in range(16):
        v = tmp & 0xF
        if v:
            seen |= 1 << v
        tmp >>= 4
    return seen.bit_count()


def _expectimax_chance(
    bits: int,
    depth: int,
    cprob: float,
    trans_table: dict[int, tuple[int, float]],
) -> float:
    if depth <= 0 or cprob < 0.008:
        return _eval_bits(bits)
    cached = trans_table.get(bits)
    if cached is not None and cached[0] >= depth:
        return cached[1]

    empties: list[int] = []
    for shift in range(0, 64, 4):
        if ((bits >> shift) & 0xF) == 0:
            empties.append(shift)
    n_empty = len(empties)
    if n_empty == 0:
        return _eval_bits(bits)

    cprob_next = cprob / n_empty
    total = 0.0
    for shift in empties:
        total += 0.9 * _expectimax_player(bits | (1 << shift), depth - 1, cprob_next * 0.9, trans_table)
        total += 0.1 * _expectimax_player(bits | (2 << shift), depth - 1, cprob_next * 0.1, trans_table)
    res = total / n_empty
    if len(trans_table) < 40000:
        trans_table[bits] = (depth, res)
    return res


def _expectimax_player(
    bits: int,
    depth: int,
    cprob: float,
    trans_table: dict[int, tuple[int, float]],
) -> float:
    best = 0.0
    for d in _DIRECTIONS:
        nb, _ = _move_bits(bits, d)
        if nb == bits:
            continue
        val = _expectimax_chance(nb, depth, cprob, trans_table)
        best = max(best, val)
    return best


def choose_best_swipe(board: list[list[int]], *, depth: int | None = None) -> Direction | None:
    """Return the optimal Grandmaster 2048 swipe direction for `board`, or `None` if game over."""
    _init_tables()
    bits = board_to_bits(board)
    if depth is None:
        # Adaptive Expectimax depth: deeper lookahead when board tightens (still <40ms/move vs ~1.2s ADB latency).
        n_empty = sum(1 for s in range(0, 64, 4) if ((bits >> s) & 0xF) == 0)
        if n_empty <= 2:
            eff_depth = 4
        elif n_empty <= 5:
            eff_depth = 3
        else:
            eff_depth = 2
    else:
        eff_depth = max(1, depth)

    trans_table: dict[int, tuple[int, float]] = {}
    best_dir: Direction | None = None
    best_val = -math.inf
    for d in _DIRECTIONS:
        nb, _ = _move_bits(bits, d)
        if nb == bits:
            continue
        val = _expectimax_chance(nb, eff_depth, 1.0, trans_table)
        if val > best_val:
            best_val = val
            best_dir = d
    return best_dir


def resolve_mm_board_roi(fw: int, fh: int) -> tuple[float, float, float, float]:
    """Return calibrated 4x4 Merge Madness board ROI for tablet (10:16) vs phone/emulator (9:20)."""
    aspect = float(fw) / max(1.0, float(fh))
    if aspect >= 0.54:
        # Verified Galaxy Tab S8+ native 1752x2800 (px 321,842..1433,1954; pitch 278x278).
        return (0.1832, 0.3007, 0.8179, 0.6979)
    # Verified 1080x2400 emulator 9:20 layout.
    return (0.068, 0.305, 0.932, 0.692)


class Sota2048Engine:
    """Persistent subprocess bridge to native 2048EndgameTablebase (80% 32k / 99.9% 16k).

    Falls back transparently to built-in pure-Python Expectimax (`choose_best_swipe`) if the
    local `.local_egtb` runtime is absent, times out, crashes, or returns an illegal move.
    """

    def __init__(
        self,
        *,
        egtb_root: Path | None = None,
        time_ratio: float = 0.5,
        spawn_rate4: float = 0.1,
        move_timeout_s: float = 45.0,
    ) -> None:
        if egtb_root is None:
            repo_root = Path(__file__).resolve().parents[3]
            egtb_root = repo_root / ".local_egtb"
        self._egtb_root = Path(egtb_root)
        self._time_ratio = float(time_ratio)
        self._spawn_rate4 = float(spawn_rate4)
        self._move_timeout_s = float(move_timeout_s)
        self._proc: subprocess.Popen[str] | None = None
        self._out_q: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._available = False
        self._started = False
        self.engine_name = "expectimax"

    @property
    def is_available(self) -> bool:
        if not self._started:
            self._start()
        return self._available

    def _python_exe(self) -> Path:
        return self._egtb_root / ".venv312" / "Scripts" / "python.exe"

    def _start(self) -> None:
        self._started = True
        py_exe = self._python_exe()
        native_dir = self._egtb_root / "native_core"
        worker_py = Path(__file__).resolve().with_name("egtb_2048_worker.py")
        if not py_exe.is_file() or not native_dir.is_dir() or not worker_py.is_file():
            self._available = False
            self.engine_name = "expectimax"
            return
        try:
            self._proc = subprocess.Popen(
                [str(py_exe), "-u", str(worker_py), str(self._egtb_root)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            self._out_q = queue.Queue()

            def _pump() -> None:
                assert self._proc is not None and self._proc.stdout is not None
                for ln in self._proc.stdout:
                    self._out_q.put(ln)
                self._out_q.put(None)

            self._reader_thread = threading.Thread(target=_pump, daemon=True)
            self._reader_thread.start()
            ready_line = self._out_q.get(timeout=15.0)
            if ready_line and json.loads(ready_line).get("ready"):
                self._available = True
                self.engine_name = "2048EndgameTablebase"
                return
        except (OSError, ValueError, queue.Empty, json.JSONDecodeError):
            pass
        self.close()

    def _rpc(self, payload: dict[str, object], *, timeout_s: float) -> dict[str, object] | None:
        if not self._started:
            self._start()
        if not self._available or self._proc is None or self._proc.stdin is None:
            return None
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            line = self._out_q.get(timeout=timeout_s)
            if not line:
                self.close()
                return None
            data = json.loads(line)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError, queue.Empty, json.JSONDecodeError):
            self.close()
            return None

    def reset(self) -> None:
        """Reset per-game search state between Merge Madness runs."""
        if self._available:
            self._rpc({"cmd": "reset"}, timeout_s=3.0)

    def choose_move(
        self,
        board: list[list[int]],
        *,
        time_ratio: float | None = None,
    ) -> tuple[Direction | None, str]:
        """Return `(direction, source)` using SOTA 2048EndgameTablebase, or fallback Expectimax."""
        resp = self._rpc(
            {
                "cmd": "move",
                "board": board,
                "time_ratio": self._time_ratio if time_ratio is None else float(time_ratio),
                "spawn_rate4": self._spawn_rate4,
            },
            timeout_s=self._move_timeout_s,
        )
        if resp is not None:
            d = resp.get("direction")
            if d in ("up", "down", "left", "right"):
                _, _, legal = apply_move(board, d)  # type: ignore[arg-type]
                if legal:
                    return d, str(resp.get("source") or "egtb")  # type: ignore[return-value]
        return choose_best_swipe(board), "fallback_expectimax"

    def close(self) -> None:
        self._available = False
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
            except OSError:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    self._proc.kill()
                except OSError:
                    pass
            self._proc = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class MergeMadnessBoardReader:
    """Theme-agnostic 4x4 grid reader with foreground-masked signatures and exact move-transition tier learning.

    Verified board bounds:
    - Phone (1440x3120, `Events[6]-[7]`): `(0.095, 0.338, 0.905, 0.722)`
    - Emulator (1080x2400, `live_rev_events_exit.png` & `mm_undimmed_end.png`): `(0.068, 0.305, 0.932, 0.692)`
    """

    def __init__(
        self,
        *,
        board_roi: tuple[float, float, float, float] = (0.095, 0.338, 0.905, 0.722),
        templates_dir: Path | None = None,
    ) -> None:
        self._roi = board_roi
        self._templates_dir = templates_dir
        # Map true tier (1..15) -> list of observed (foreground HSV hist, zero-mean 24x24 BGR template).
        self._tier_sigs: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        self._next_unknown_tier: int = 1
        self.last_was_exact: bool = True
        if templates_dir is not None and templates_dir.exists():
            for p in sorted(templates_dir.glob("tier_*.png")):
                try:
                    t = int(p.stem.split("_")[1])
                except (IndexError, ValueError):
                    continue
                img = cv2.imread(str(p))
                if img is not None and img.size > 0:
                    self.register_tier_patch(t, img, save=False)

    def _cell_patches(self, frame: np.ndarray) -> list[list[np.ndarray]]:
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        x0, y0, x1, y1 = self._roi
        bx0, by0 = int(fw * x0), int(fh * y0)
        bx1, by1 = int(fw * x1), int(fh * y1)
        cw = max(1, (bx1 - bx0) // 4)
        ch = max(1, (by1 - by0) // 4)
        # Tighter bottom crop (0.24) excludes floating '+8'/'+50' merge score popups at the bottom edge of cells.
        pad_x = max(5, int(cw * 0.16))
        pad_top = max(5, int(ch * 0.15))
        pad_bot = max(6, int(ch * 0.24))
        patches: list[list[np.ndarray]] = []
        for r in range(4):
            row_p: list[np.ndarray] = []
            for c in range(4):
                px0 = bx0 + c * cw + pad_x
                py0 = by0 + r * ch + pad_top
                px1 = min(fw, bx0 + (c + 1) * cw - pad_x)
                py1 = min(fh, by0 + (r + 1) * ch - pad_bot)
                row_p.append(frame[py0:py1, px0:px1])
            patches.append(row_p)
        return patches

    def _cell_sig(self, patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Brightness-normalize V so the silvery tile background sits at V=115 regardless of screen dimming,
        # then mask out the low-saturation background so different sprites stay sharply separated.
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
        p75 = float(np.percentile(hsv[:, :, 2], 75))
        if p75 > 10.0:
            scale = min(3.0, 115.0 / p75)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * scale, 0.0, 255.0)
        hsv_u8 = hsv.astype(np.uint8)
        fg = ((hsv_u8[:, :, 1] >= 48) | (hsv_u8[:, :, 2] < 72)).astype(np.uint8) * 255
        if int(fg.sum()) < 255 * 12:
            fg = None
        hist = cv2.calcHist([hsv_u8], [0, 1], fg, [18, 8], [0, 180, 40, 256])
        cv2.normalize(hist, hist)
        tpl = cv2.resize(patch, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        tpl = (tpl - float(tpl.mean())) / (float(tpl.std()) + 1e-6)
        return hist.flatten(), tpl

    @staticmethod
    def _sig_similarity(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
        h_corr = float(cv2.compareHist(a[0], b[0], cv2.HISTCMP_CORREL))
        ncc = float(np.mean(a[1] * b[1]))
        return 0.45 * h_corr + 0.55 * ncc

    def _is_empty_cell(self, patch: np.ndarray) -> bool:
        if patch.size == 0:
            return True
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if float((gray > 75).mean()) >= 0.28:
            return False
        # Screen-dim robust: dimmed occupied tiles still fill >=50% of the patch above gray 38
        # with sprite contrast (std >= 10), while empty cells (even with floating '+8' text) stay dark.
        return not (float((gray > 38).mean()) >= 0.50 and float(gray.std()) >= 10.0)

    def register_tier_patch(
        self,
        tier: int,
        patch: np.ndarray,
        *,
        save: bool = True,
        replace: bool = False,
    ) -> None:
        """Bind a verified cell crop to its true Merge Madness tier (1..17) and optionally persist to disk."""
        if tier <= 0 or patch.size == 0 or self._is_empty_cell(patch):
            return
        sig = self._cell_sig(patch)
        if replace:
            self._tier_sigs[tier] = [sig]
            is_first = True
        else:
            bucket = self._tier_sigs.setdefault(tier, [])
            is_first = len(bucket) == 0
            if len(bucket) < 3 and (is_first or max(self._sig_similarity(sig, ref) for ref in bucket) < 0.985):
                bucket.append(sig)
        if save and (is_first or replace) and self._templates_dir is not None:
            self._templates_dir.mkdir(parents=True, exist_ok=True)
            out_path = self._templates_dir / f"tier_{tier:02d}.png"
            if replace or not out_path.exists():
                cv2.imwrite(str(out_path), patch)
        self._next_unknown_tier = max(self._next_unknown_tier, tier + 1)

    def _match_tier(self, sig: tuple[np.ndarray, np.ndarray], *, allowed_tiers: list[int] | None = None) -> tuple[int, float]:
        best_tier = 0
        best_sim = -1.0
        tiers = allowed_tiers if allowed_tiers is not None else sorted(self._tier_sigs.keys())
        for t in tiers:
            for ref in self._tier_sigs.get(t, ()):
                sim = self._sig_similarity(sig, ref)
                if sim > best_sim:
                    best_sim = sim
                    best_tier = t
        return best_tier, best_sim

    def read_board(self, frame: np.ndarray, *, allow_mint_unknown: bool = True) -> list[list[int]]:
        """Read a 4x4 grid purely visually using foreground-masked tier signatures."""
        patches = self._cell_patches(frame)
        board: list[list[int]] = [[0] * 4 for _ in range(4)]
        for r in range(4):
            for c in range(4):
                patch = patches[r][c]
                if self._is_empty_cell(patch):
                    board[r][c] = 0
                    continue
                sig = self._cell_sig(patch)
                best_tier, best_sim = self._match_tier(sig)
                if best_tier > 0 and best_sim >= 0.78:
                    board[r][c] = best_tier
                elif best_tier > 0 and (
                    (not allow_mint_unknown) or (best_sim >= 0.52 and len(self._tier_sigs) >= 6)
                ):
                    # Snap transiently occluded/blurry tiles to closest known tier instead of
                    # minting bogus inflated tier IDs (new tiers are registered on verified merges).
                    board[r][c] = best_tier
                else:
                    new_t = self._next_unknown_tier
                    self._next_unknown_tier += 1
                    self._tier_sigs.setdefault(new_t, []).append(sig)
                    board[r][c] = new_t
        return board

    def update_after_swipe(
        self,
        prev_board: list[list[int]],
        direction: Direction,
        new_frame: np.ndarray,
    ) -> tuple[list[list[int]], bool]:
        """Use exact 2048 move physics + template verification to track tiles without drift.

        Returns `(updated_board, board_changed_visually)`.
        """
        expected, _, legal = apply_move(prev_board, direction)
        patches = self._cell_patches(new_frame)
        occ_now = [[not self._is_empty_cell(patches[r][c]) for c in range(4)] for r in range(4)]

        # 1. Verify occupancy AND check that every known expected tile visually matches its learned template.
        expected_ok = legal
        spawn_cells: list[tuple[int, int]] = []
        sigs: list[list[tuple[np.ndarray, np.ndarray] | None]] = [[None] * 4 for _ in range(4)]
        for r in range(4):
            for c in range(4):
                if occ_now[r][c]:
                    sigs[r][c] = self._cell_sig(patches[r][c])
                if expected[r][c] > 0 and not occ_now[r][c]:
                    expected_ok = False
                elif expected[r][c] == 0 and occ_now[r][c]:
                    spawn_cells.append((r, c))

        if expected_ok and len(spawn_cells) <= 2:
            # Cross-verify known tiers so any animation glitch or prior spawn misread is caught immediately.
            visual_mismatch = False
            for r in range(4):
                for c in range(4):
                    t_exp = expected[r][c]
                    sig = sigs[r][c]
                    if t_exp > 0 and sig is not None and t_exp in self._tier_sigs:
                        _, sim_exp = self._match_tier(sig, allowed_tiers=[t_exp])
                        if sim_exp < 0.68:
                            visual_mismatch = True
                            break
                if visual_mismatch:
                    break

            if not visual_mismatch:
                out = [list(row) for row in expected]
                # Register deterministic moved/merged tiles (new higher tiers learn exact true tier here!).
                for r in range(4):
                    for c in range(4):
                        t_exp = expected[r][c]
                        sig = sigs[r][c]
                        if t_exp > 0 and sig is not None:
                            if t_exp not in self._tier_sigs:
                                # Guard: only reject a newly merged tier if it is virtually identical (>=0.94)
                                # to an already-known lower tier (prevents rejecting legitimate Tier 13/14/15).
                                matched_t, matched_sim = self._match_tier(sig)
                                if matched_t > 0 and matched_sim >= 0.94:
                                    out[r][c] = matched_t
                                else:
                                    self.register_tier_patch(t_exp, patches[r][c])
                            else:
                                self.register_tier_patch(t_exp, patches[r][c])
                # Classify newly spawned tile(s) (Tier 1 ~90% or Tier 2 ~10%).
                for sr, sc in spawn_cells:
                    sig = sigs[sr][sc]
                    if sig is None:
                        continue
                    best_t, best_sim = self._match_tier(sig, allowed_tiers=[1, 2])
                    if best_t > 0 and best_sim >= 0.78:
                        out[sr][sc] = best_t
                    else:
                        if 1 in self._tier_sigs and 2 not in self._tier_sigs:
                            out[sr][sc] = 2
                            self.register_tier_patch(2, patches[sr][sc])
                        else:
                            # Check against all known tiers before defaulting to Tier 1.
                            any_t, any_sim = self._match_tier(sig)
                            if any_t > 0 and any_sim >= 0.78:
                                out[sr][sc] = any_t
                            else:
                                out[sr][sc] = 1
                                self.register_tier_patch(1, patches[sr][sc])
                self.last_was_exact = True
                return out, True

        # New-high-tier birth guard: if a verified move creates a brand-new highest tier (e.g. Tier 14/15/16)
        # even when a neighbor cell had transient animation/popup noise, register the new highest tier cleanly.
        max_known = max(self._tier_sigs.keys(), default=0)
        max_exp = max(max(row) for row in expected)
        if legal and max_exp > max_known:
            for r in range(4):
                for c in range(4):
                    if expected[r][c] == max_exp and occ_now[r][c] and sigs[r][c] is not None:
                        matched_t, matched_sim = self._match_tier(sigs[r][c])  # type: ignore[arg-type]
                        if matched_t == 0 or matched_sim < 0.86:
                            self.register_tier_patch(max_exp, patches[r][c])

        # Fallback: full visual read using sharp foreground-masked templates (preserves learned tier IDs!).
        self.last_was_exact = False
        vis = self.read_board(new_frame, allow_mint_unknown=(len(self._tier_sigs) < 2))
        return vis, (vis != prev_board)
