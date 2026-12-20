"""Closed-loop post-run automation: mine logs -> calibrate sim -> regression-gated sweep -> trend digest.

Safe to run while `bbb.exe` is active: skips any `run_*.jsonl` modified within `min_age_s`
and never touches ADB or emulator processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from backpack_brawl_bot.automation.reassessment import build_reassessment_report

REPO_ROOT = Path(__file__).resolve().parents[1]


def list_completed_runs(runs_dir: Path, *, min_age_s: float = 15.0) -> list[Path]:
    """Return completed `run_*.jsonl` files older than `min_age_s`, newest last."""
    if not runs_dir.is_dir():
        return []
    now = time.time()
    done = [
        p
        for p in runs_dir.glob("run_*.jsonl")
        if p.is_file() and (now - p.stat().st_mtime) >= min_age_s
    ]
    return sorted(done, key=lambda p: p.stat().st_mtime)


def build_trend_digest(
    runs_dir: Path,
    *,
    last_n: int = 5,
    min_turns: int = 5,
    min_age_s: float = 15.0,
) -> dict[str, Any]:
    """Summarize the last `last_n` substantial completed runs into a trend digest."""
    entries: list[dict[str, Any]] = []
    for log_path in reversed(list_completed_runs(runs_dir, min_age_s=min_age_s)):
        rep = build_reassessment_report(log_path, stop_reason="auto_improve")
        if rep.turns_executed < min_turns:
            continue
        entries.append(
            {
                "log": log_path.name,
                "turns": rep.turns_executed,
                "matches": rep.matches_completed,
                "wins": rep.wins,
                "max_trophies": rep.max_trophies,
                "avg_storage": round(rep.avg_storage_left, 2),
                "wasted_storage": rep.wasted_storage_turns,
                "avg_end_gold": round(rep.avg_end_gold, 1),
                "avg_dps_delta": round(rep.avg_loss_dps_delta, 1),
                "zero_block_pct": round(rep.zero_block_loss_pct, 1),
                "top_fixes": rep.recommended_fixes[:3],
            }
        )
        if len(entries) >= last_n:
            break
    entries.reverse()
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs_included": len(entries),
        "trend": entries,
    }


def _strategy_win_rate(path: Path, hero: str, rank: str) -> float | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = data["strategies"][hero][rank]
        metrics = entry.get("best_metrics") or entry.get("optimized_metrics") or {}
        return float(metrics["match_win_rate"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def should_promote_strategy(
    current_path: Path,
    candidate_path: Path,
    *,
    hero: str,
    rank: str,
) -> tuple[bool, float | None, float | None]:
    """Return `(promote, prev_wr, cand_wr)` enforcing a strict non-regression gate."""
    prev_wr = _strategy_win_rate(current_path, hero, rank)
    cand_wr = _strategy_win_rate(candidate_path, hero, rank)
    if cand_wr is None:
        return False, prev_wr, None
    if prev_wr is None:
        return True, None, cand_wr
    return cand_wr >= prev_wr, prev_wr, cand_wr


def compute_runs_fingerprint(
    runs_dir: Path,
    *,
    min_age_s: float = 15.0,
    min_bytes: int = 1500,
    strat_path: Path | None = None,
) -> str:
    """Return SHA-256 over sorted (name, size, mtime_ns) of substantial completed runs and strat_path."""
    h = hashlib.sha256()
    records: list[tuple[str, int, int]] = []
    for p in list_completed_runs(runs_dir, min_age_s=min_age_s):
        st = p.stat()
        if st.st_size < min_bytes:
            continue
        records.append((p.name, st.st_size, st.st_mtime_ns))
    records.sort(key=lambda r: r[0])
    for name, size, mtime_ns in records:
        h.update(f"{name}:{size}:{mtime_ns}\n".encode())
    if strat_path is not None and strat_path.is_file():
        st = strat_path.stat()
        h.update(f"strat:{st.st_size}:{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def _load_last_fingerprint(fp_path: Path) -> dict[str, Any] | None:
    if not fp_path.is_file():
        return None
    try:
        data = json.loads(fp_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _save_last_fingerprint(fp_path: Path, *, fingerprint: str, hero: str, rank: str) -> None:
    fp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = fp_path.with_suffix(".json.tmp")
    payload = {"fingerprint": fingerprint, "hero": hero, "rank": rank}
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, fp_path)


def _run_step(cmd: list[str], cwd: Path, *, timeout_s: int = 1800) -> None:
    subprocess.run(cmd, cwd=cwd, check=True, timeout=timeout_s)


def _merge_promoted_strategy(
    current_path: Path,
    candidate_path: Path,
    *,
    hero: str,
    rank: str,
) -> None:
    """Atomically merge `strategies[hero][rank]` from `candidate_path` into `current_path`."""
    cand_data = json.loads(candidate_path.read_text(encoding="utf-8"))
    cand_entry = cand_data["strategies"][hero][rank]
    existing: dict[str, Any] = {}
    if current_path.is_file():
        try:
            loaded = json.loads(current_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    strategies = existing.get("strategies")
    if not isinstance(strategies, dict):
        strategies = {}
    hero_map = strategies.get(hero)
    if not isinstance(hero_map, dict):
        hero_map = {}
    hero_map[rank] = cand_entry
    strategies[hero] = hero_map
    existing["strategies"] = strategies
    meta = existing.get("metadata") if isinstance(existing.get("metadata"), dict) else {}
    cand_meta = cand_data.get("metadata") if isinstance(cand_data.get("metadata"), dict) else {}
    meta["updated_at"] = cand_meta.get("generated_at") or time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
    )
    meta["last_promoted"] = {"hero": hero, "rank": rank}
    existing["metadata"] = meta

    current_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = current_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, current_path)


def _run_gated_sweep(
    repo_root: Path,
    *,
    hero: str,
    rank: str,
    n_matches: int,
    workers: int | None = None,
) -> dict[str, Any]:
    """Run offline strategy sweep to a temp file and merge-promote only if win rate does not regress."""
    strat_path = repo_root / "data" / "optimized_strategies.json"
    with tempfile.TemporaryDirectory() as tmp:
        cand_path = Path(tmp) / "candidate_strategies.json"
        cmd = [
            sys.executable,
            str(repo_root / "scripts" / "run_offline_sweep.py"),
            "--heroes",
            hero,
            "--ranks",
            rank,
            "--n-matches",
            str(n_matches),
            "--output",
            str(cand_path),
        ]
        if workers:
            cmd += ["--workers", str(workers)]
        _run_step(cmd, cwd=repo_root)
        promote, prev_wr, cand_wr = should_promote_strategy(
            strat_path, cand_path, hero=hero, rank=rank
        )
        if promote:
            _merge_promoted_strategy(strat_path, cand_path, hero=hero, rank=rank)
    return {"promoted": promote, "prev_win_rate": prev_wr, "cand_win_rate": cand_wr}


def run_pipeline(
    *,
    repo_root: Path = REPO_ROOT,
    hero: str = "auto",
    rank: str = "gold",
    n_matches: int = 24,
    dry_run: bool = False,
    skip_sweep: bool = False,
    workers: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Execute the closed-loop calibration pipeline and return the trend digest."""
    py = sys.executable
    runs_dir = repo_root / "runs"
    strat_path = repo_root / "data" / "optimized_strategies.json"
    fp_path = runs_dir / "auto_improve" / "last_fingerprint.json"
    hero_arg = (hero or "auto").strip().lower()

    if not dry_run and not force:
        fp = compute_runs_fingerprint(runs_dir, strat_path=strat_path)
        prev = _load_last_fingerprint(fp_path)
        if (
            prev is not None
            and prev.get("fingerprint") == fp
            and prev.get("hero") == hero_arg
            and prev.get("rank") == rank
        ):
            return {
                "skipped": True,
                "reason": "no_new_substantial_runs",
                "fingerprint": fp,
                "hero": hero_arg,
                "rank": rank,
            }

    digest = build_trend_digest(runs_dir)
    if dry_run:
        return digest

    # 1. Refresh data/mined_ghosts.json from all completed live logs.
    _run_step(
        [py, str(repo_root / "scripts" / "mine_live_runs.py"), "--runs-dir", str(runs_dir)],
        cwd=repo_root,
    )

    # 2. Refresh data/live_calibration_feedback.json across all active heroes (round-normalized v0.9.19+).
    from backpack_brawl_bot.sim.telemetry import (
        calibrate_all_heroes_from_live_runs,
        discover_heroes_from_runs,
    )

    if hero_arg in ("auto", "all"):
        target_heroes = discover_heroes_from_runs(runs_dir, min_bot_version="0.9.19") or ["ronan"]
    else:
        target_heroes = [hero_arg]

    fb_all = calibrate_all_heroes_from_live_runs(
        runs_dir=runs_dir,
        output_path=repo_root / "data" / "live_calibration_feedback.json",
        heroes=target_heroes if hero_arg not in ("auto", "all") else None,
        min_bot_version="0.9.19",
    )
    digest["live_calibration"] = {
        "heroes": sorted((fb_all.get("by_hero") or {}).keys()),
        "runs_analyzed": fb_all.get("runs_analyzed", 0),
        "battles_observed": fb_all.get("battles_observed", 0),
        "item_deltas": len(fb_all.get("item_score_deltas") or {}),
    }

    # 2b. Periodic architecture & data-integrity audit (Carbon Medium review / Neon High fixes).
    from backpack_brawl_bot.automation.architecture_audit import (
        run_architecture_and_data_audit,
        save_architecture_audit,
    )

    audit_rep = run_architecture_and_data_audit(repo_root)
    audit_json, audit_md = save_architecture_audit(audit_rep, runs_dir / "audits")
    digest["architecture_audit"] = {
        "healthy": audit_rep.healthy,
        "verified_shapes": f"{audit_rep.verified_shape_count}/{audit_rep.total_items}",
        "missing_shape_count": audit_rep.missing_shape_count,
        "tooltip_cache_corrupt_count": audit_rep.tooltip_cache_corrupt_count,
        "blocking_issues": audit_rep.blocking_issues,
        "review_model": audit_rep.review_model,
        "implementation_model": audit_rep.implementation_model,
        "json_path": str(audit_json),
        "md_path": str(audit_md),
    }

    # 2c. Empirical per-hero Board-EV weight calibration (ev_calibration.py -> data/ev_weights_calibrated.json).
    from backpack_brawl_bot.models import load_full_catalog
    from backpack_brawl_bot.solver.ev_calibration import (
        DEFAULT_EV_WEIGHTS_PATH,
        calibrate_ev_weights_from_ghosts,
        save_calibrated_ev_weights,
    )

    catalog = load_full_catalog()
    ev_reports = {
        h: calibrate_ev_weights_from_ghosts(
            catalog,
            ghosts_path=repo_root / "data" / "mined_ghosts.json",
            hero=h,
            runs_dir=runs_dir,
        )
        for h in target_heroes
    }
    ev_out = repo_root / DEFAULT_EV_WEIGHTS_PATH
    save_calibrated_ev_weights(ev_reports, ev_out)
    digest["ev_calibration"] = {
        "path": str(ev_out),
        "heroes": {
            h: {
                "late_samples": rep.late_sample_count,
                "early_samples": rep.early_sample_count,
                "ev_separation": round(rep.ev_separation, 3),
                "star_weight": rep.recommended_weights.star_weight,
                "mechanic_weight": rep.recommended_weights.mechanic_weight,
            }
            for h, rep in ev_reports.items()
        },
    }

    # 3. Regression-gated offline strategy sweep per hero (merge-promoting into optimized_strategies.json).
    if not skip_sweep:
        if len(target_heroes) == 1:
            digest["strategy_gate"] = _run_gated_sweep(
                repo_root, hero=target_heroes[0], rank=rank, n_matches=n_matches, workers=workers
            )
        else:
            digest["strategy_gate"] = {
                h: _run_gated_sweep(
                    repo_root, hero=h, rank=rank, n_matches=n_matches, workers=workers
                )
                for h in target_heroes
            }

    # ponytail: flat JSON artifact instead of a DB — upgrade path: SQLite if >1k runs need querying.
    digest_path = runs_dir / "latest_digest.json"
    digest_path.write_text(json.dumps(digest, indent=2) + "\n", encoding="utf-8")
    _save_last_fingerprint(
        fp_path,
        fingerprint=compute_runs_fingerprint(runs_dir, strat_path=strat_path),
        hero=hero_arg,
        rank=rank,
    )
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop post-run calibration and trend digest.")
    parser.add_argument("--hero", default="auto", help="Hero key, or 'auto'/'all' for all heroes with live runs.")
    parser.add_argument("--rank", default="gold")
    parser.add_argument("--n-matches", type=int, default=24)
    parser.add_argument("--dry-run", action="store_true", help="Compute trend digest without writing data/.")
    parser.add_argument("--skip-sweep", action="store_true", help="Skip offline strategy sweep.")
    parser.add_argument("--workers", type=int, default=None, help="Sweep worker processes (default: all cores).")
    parser.add_argument("--force", action="store_true", help="Bypass fingerprint short-circuit and run full pipeline.")
    args = parser.parse_args()

    digest = run_pipeline(
        hero=args.hero,
        rank=args.rank,
        n_matches=args.n_matches,
        dry_run=args.dry_run,
        skip_sweep=args.skip_sweep,
        workers=args.workers,
        force=args.force,
    )
    print(json.dumps(digest, indent=2))


if __name__ == "__main__":
    main()
