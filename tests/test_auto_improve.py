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
                    "best_metrics": {"match_win_rate": win_rate},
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


def _make_old_run(path: Path, size_bytes: int, age_s: float = 120.0) -> None:
    line = '{"screen": "SHOP", "turn": 1, "gold": 5, "storage_blobs": 0}\n'
    reps = max(1, (size_bytes // len(line)) + 1)
    content = (line * reps)[:size_bytes]
    path.write_text(content, encoding="utf-8")
    ts = time.time() - age_s
    os.utime(path, (ts, ts))


def test_compute_runs_fingerprint_ignores_821_byte_stub(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    _make_old_run(runs_dir / "run_1.jsonl", 2000)
    fp1 = auto_improve.compute_runs_fingerprint(runs_dir)

    # Adding an 821-byte empty/aborted stub must not change the fingerprint.
    _make_old_run(runs_dir / "run_stub.jsonl", 821)
    fp2 = auto_improve.compute_runs_fingerprint(runs_dir)
    assert fp2 == fp1

    # Adding a substantial (>= 1500 byte) log changes the fingerprint.
    _make_old_run(runs_dir / "run_2.jsonl", 1600)
    fp3 = auto_improve.compute_runs_fingerprint(runs_dir)
    assert fp3 != fp1


def test_run_pipeline_skips_when_unchanged_and_reruns_on_new_log_or_force(
    tmp_path: Path, monkeypatch
) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    _make_old_run(runs_dir / "run_1.jsonl", 2000)

    steps_called: list[list[str]] = []
    monkeypatch.setattr(auto_improve, "_run_step", lambda cmd, cwd, timeout_s=1800: steps_called.append(cmd))

    class _FakeAudit:
        healthy = True
        verified_shape_count = 1
        total_items = 1
        missing_shape_count = 0
        tooltip_cache_corrupt_count = 0
        blocking_issues: tuple[str, ...] = ()
        review_model = "test"
        implementation_model = "test"

    import backpack_brawl_bot.automation.architecture_audit as audit_mod

    monkeypatch.setattr(audit_mod, "run_architecture_and_data_audit", lambda root: _FakeAudit())
    monkeypatch.setattr(
        audit_mod,
        "save_architecture_audit",
        lambda rep, out_dir: (out_dir / "a.json", out_dir / "a.md"),
    )

    # First run executes steps and saves fingerprint.
    res1 = auto_improve.run_pipeline(repo_root=tmp_path, skip_sweep=True)
    assert "skipped" not in res1
    assert len(steps_called) == 1
    assert "live_calibration" in res1
    assert "ev_calibration" in res1
    assert (tmp_path / "data" / "ev_weights_calibrated.json").is_file()

    # Second run with no new substantial runs short-circuits.
    steps_called.clear()
    res2 = auto_improve.run_pipeline(repo_root=tmp_path, skip_sweep=True)
    assert res2["skipped"] is True
    assert res2["reason"] == "no_new_substantial_runs"
    assert steps_called == []

    # Force bypasses short-circuit.
    res_force = auto_improve.run_pipeline(repo_root=tmp_path, skip_sweep=True, force=True)
    assert "skipped" not in res_force
    assert len(steps_called) == 1

    # New substantial log triggers re-run without force.
    steps_called.clear()
    _make_old_run(runs_dir / "run_2.jsonl", 2000, age_s=60.0)
    res3 = auto_improve.run_pipeline(repo_root=tmp_path, skip_sweep=True)
    assert "skipped" not in res3
    assert len(steps_called) == 1


def test_atomic_strategy_promotion_replaces_without_leftover_tmp(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    strat_path = data_dir / "optimized_strategies.json"
    _write_strategy(strat_path, "ronan", "gold", 0.50)

    def _fake_run_step(cmd: list[str], cwd: Path, timeout_s: int = 1800) -> None:
        out_idx = cmd.index("--output") + 1
        _write_strategy(Path(cmd[out_idx]), "ronan", "gold", 0.75)

    monkeypatch.setattr(auto_improve, "_run_step", _fake_run_step)

    res = auto_improve._run_gated_sweep(tmp_path, hero="ronan", rank="gold", n_matches=4)
    assert res["promoted"] is True
    assert res["cand_win_rate"] == 0.75
    assert auto_improve._strategy_win_rate(strat_path, "ronan", "gold") == 0.75
    assert not strat_path.with_suffix(".json.tmp").exists()

    # Promoting a second hero merges cleanly and preserves ronan/gold.
    def _fake_skara_step(cmd: list[str], cwd: Path, timeout_s: int = 1800) -> None:
        out_idx = cmd.index("--output") + 1
        _write_strategy(Path(cmd[out_idx]), "skara", "gold", 0.65)

    monkeypatch.setattr(auto_improve, "_run_step", _fake_skara_step)
    res_s = auto_improve._run_gated_sweep(tmp_path, hero="skara", rank="gold", n_matches=4)
    assert res_s["promoted"] is True
    assert auto_improve._strategy_win_rate(strat_path, "ronan", "gold") == 0.75
    assert auto_improve._strategy_win_rate(strat_path, "skara", "gold") == 0.65
