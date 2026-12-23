"""Persistent Python 3.12 worker wrapping game-difficulty/2048EndgameTablebase (GPL-3.0).

Reads JSON-line requests from stdin and writes JSON-line move decisions to stdout.
Launched by `Sota2048Engine` using `.local_egtb/.venv312/Scripts/python.exe`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _encode_msb_board(grid: list[list[int]]) -> int:
    """Pack a 4x4 tier grid into 2048EndgameTablebase's MSB-first uint64 layout (tiers >=15 map to 0xF wall)."""
    bits = 0
    for r in range(4):
        for c in range(4):
            tier = min(15, max(0, int(grid[r][c])))
            bits |= tier << (4 * (15 - (r * 4 + c)))
    return bits


def _grid_to_tile_array(grid: list[list[int]], np_mod: Any) -> Any:
    arr = np_mod.zeros((4, 4), dtype=np_mod.int32)
    for r in range(4):
        for c in range(4):
            tier = min(15, max(0, int(grid[r][c])))
            arr[r, c] = 0 if tier == 0 else (1 << tier)
    return arr


def _adaptive_time_ratio(grid: list[list[int]], base_ratio: float) -> float:
    """Scale search budget up to official ai_batch.py 2.1x default (3.0x in Tier 14+ endgames)."""
    max_t = max(max(int(v) for v in row) for row in grid)
    if max_t >= 14:
        return max(base_ratio, 3.0)
    if max_t >= 12:
        return max(base_ratio, 2.1)
    if max_t >= 11:
        return max(base_ratio, 1.2)
    return min(base_ratio, 0.6)


def _clear_line_tier_pair(grid: list[list[int]], target_tier: int) -> str | None:
    """If two tiles of `target_tier` (>=15) share a clear row/col, return merge direction immediately."""
    pos = [(r, c) for r in range(4) for c in range(4) if int(grid[r][c]) == target_tier]
    if len(pos) != 2:
        return None
    (r1, c1), (r2, c2) = pos
    if r1 == r2:
        lo, hi = sorted((c1, c2))
        if all(int(grid[r1][c]) == 0 for c in range(lo + 1, hi)):
            return "left" if lo == 0 else "right"
    if c1 == c2:
        lo, hi = sorted((r1, r2))
        if all(int(grid[r][c1]) == 0 for r in range(lo + 1, hi)):
            return "up" if lo == 0 else "down"
    return None


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: egtb_2048_worker.py <egtb_root>\n")
        return 2

    egtb_root = Path(sys.argv[1]).resolve()
    native_dir = egtb_root / "native_core"
    if not native_dir.is_dir():
        sys.stderr.write(f"Missing native_core directory: {native_dir}\n")
        return 3

    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(native_dir))
    sys.path.insert(0, str(egtb_root))

    import numpy as np
    from backend.ai_batch import BatchAIRuntime

    threads = max(2, min(12, max(2, (os.cpu_count() or 4) - 4)))
    rt: BatchAIRuntime | None = None
    cur_spawn = 0.1

    # Signal ready to parent process.
    sys.stdout.write(json.dumps({"ready": True, "threads": threads}) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.stdout.write(json.dumps({"error": f"bad_json: {exc}"}) + "\n")
            sys.stdout.flush()
            continue

        cmd = req.get("cmd", "move")
        if cmd == "quit":
            break
        if cmd == "reset":
            rt = None
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
            continue

        grid = req.get("board")
        if not isinstance(grid, list) or len(grid) != 4:
            sys.stdout.write(json.dumps({"error": "invalid_board"}) + "\n")
            sys.stdout.flush()
            continue

        spawn_rate4 = float(req.get("spawn_rate4", 0.1))
        base_ratio = float(req.get("time_ratio", 2.1))
        time_ratio = _adaptive_time_ratio(grid, base_ratio)
        t0 = time.perf_counter()

        # Immediate 32768+32768 -> 65536 (or 65536+65536 -> 131072) clear-line merge (matches ai_batch.py).
        for hi_tier in (16, 15):
            hi_dir = _clear_line_tier_pair(grid, hi_tier)
            if hi_dir is not None:
                sys.stdout.write(
                    json.dumps(
                        {
                            "direction": hi_dir,
                            "source": f"merge_t{hi_tier}_to_t{hi_tier + 1}",
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
                continue_req = True
                break
        else:
            continue_req = False
        if continue_req:
            continue

        board_bits = _encode_msb_board(grid)
        arr = _grid_to_tile_array(grid, np)

        # Only enable 32768-double resolution when there are actually two true Tier 15 tiles
        # (not a Tier 16/65536 wall sitting beside a single Tier 15/32768 tile).
        t15_count = sum(1 for row in grid for v in row if int(v) == 15)
        t16_plus = sum(1 for row in grid for v in row if int(v) >= 16)
        allow_32k_merge = (t15_count >= 2) or (t16_plus == 0)

        if rt is None or abs(spawn_rate4 - cur_spawn) > 1e-6:
            cur_spawn = spawn_rate4
            rt = BatchAIRuntime(
                board_bits,
                arr,
                threads_per_game=threads,
                spawn_rate4=spawn_rate4,
                time_ratio=time_ratio,
            )
        else:
            rt.time_ratio = time_ratio
        dec = rt.choose(board_bits, arr, allow_resolve_32768=allow_32k_merge)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sys.stdout.write(
            json.dumps(
                {
                    "direction": dec.direction,
                    "source": dec.source,
                    "elapsed_ms": round(elapsed_ms, 2),
                }
            )
            + "\n"
        )
        sys.stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
