"""Unit tests for scripts/auto_improve.py closed-loop calibration and regression gating."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Allow importing standalone script module cleanly without modifying package layout.
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import auto_improve


def _write_strategy(path: Path, hero: str, rank: str, win_rate: float) -> None:
    payload = {
        "strategies": {
            hero: {
                rank: {
                    "optimized_metrics": {"match_win_rate": win_rate},
                    "best_config": {"hero": hero},
                }
            }
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_should_promote_strategy_blocks_regression_and_accepts_improvement(tmp_path: Path) -> None:
    cur = tmp_path / "current.json"
    cand = tmp_path / "candidate.json"
    _write_strategy(cur, "ronan", "gold", 0.65)
    _write_strategy(cand, "ronan", "gold", 0.50)

    promote, prev_wr, cand_wr = auto_improve.should_promote_strategy(cur, cand, hero="ronan", rank="gold")
    assert promote is False
    assert prev_wr == 0.65
    assert cand_wr == 0.50

    _write_strategy(cand, "ronan", "gold", 0.72)
    promote_ok, _, cand_wr2 = auto_improve.should_promote_strategy(cur, cand, hero="ronan", rank="gold")
    assert promote_ok is True
    assert cand_wr2 == 0.72


def test_list_completed_runs_skips_active_jsonl_logs(tmp_path: Path) -> None:
    old_log = tmp_path / "run_old.jsonl"
    active_log = tmp_path / "run_active.jsonl"
    old_log.write_text('{"screen": "SHOP"}\n', encoding="utf-8")
    active_log.write_text('{"screen": "SHOP"}\n', encoding="utf-8")

    old_ts = time.time() - 120.0
    os.utime(old_log, (old_ts, old_ts))

    completed = auto_improve.list_completed_runs(tmp_path, min_age_s=15.0)
    assert completed == [old_log]


def test_build_trend_digest_filters_short_runs_and_orders_chronologically(tmp_path: Path) -> None:
    short_log = tmp_path / "run_short.jsonl"
    good_log = tmp_path / "run_good.jsonl"
    short_log.write_text('{"screen": "SHOP", "turn": 1, "gold": 3, "storage_blobs": 0}\n', encoding="utf-8")
    good_lines = [
        json.dumps({"screen": "SHOP", "turn": r, "gold": 5, "storage_blobs": 1})
        for r in range(1, 7)
    ]
    good_log.write_text("\n".join(good_lines) + "\n", encoding="utf-8")

    old_ts = time.time() - 120.0
    os.utime(short_log, (old_ts, old_ts))
    os.utime(good_log, (old_ts + 10, old_ts + 10))

    digest = auto_improve.build_trend_digest(tmp_path, last_n=5, min_turns=5, min_age_s=15.0)
    assert digest["runs_included"] == 1
    assert digest["trend"][0]["log"] == "run_good.jsonl"
    assert digest["trend"][0]["turns"] == 6
    assert digest["trend"][0]["avg_storage"] == 1.0
