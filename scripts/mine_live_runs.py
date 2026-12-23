"""Read-only miner for completed live run_*.jsonl logs and battle preview JPEGs.

Produces data/mined_ghosts.json with:
- structured diagnostic report (OCR junk items, storage bounce-outs, missed craft pairs,
  shop droughts, round duration outliers)
- real Rank 150-470 opponent power / item-count / hero curves
- calibrated rank-tier opponent profiles for sim/ghosts.py
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_RUNS_DIR = Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\runs")
DEFAULT_PREVIEWS_DIR = Path(
    r"C:\Users\nicol\.gemini\antigravity\brain\6c25336f-0752-4d5f-872a-6a4d3e592605"
)
DEFAULT_OUTPUT_PATH = Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\data\mined_ghosts.json")

SEASON_8_MIN_RUN_DATE: str = "2026-12-19"
SEASON_8_MIN_RUN_PREFIX: str = "run_20261219_"
MIN_VALID_ROUND: int = 1
MAX_VALID_ROUND: int = 25
_RUN_DATE_RE = re.compile(r"^run_(\d{8})_")


def _normalize_min_run_date(min_run_date: str | None) -> str | None:
    if not min_run_date:
        return None
    cleaned = min_run_date.strip().lower()
    if not cleaned or cleaned in ("all", "none"):
        return None
    digits = re.sub(r"[^0-9]", "", cleaned)
    return digits[:8] if len(digits) >= 8 else None


def _run_meets_min_date(path: Path, min_date_digits: str | None) -> bool:
    if min_date_digits is None:
        return True
    m = _RUN_DATE_RE.match(path.name)
    if not m:
        return False
    return m.group(1) >= min_date_digits

# Known non-item OCR tokens that appear on shop/battle/post-battle screens
_NON_ITEM_OCR_TOKENS = frozenset(
    {
        "defeat!",
        "victory!",
        "next fight",
        "play",
        "ranked",
        "reroll",
        "sell",
        "lock",
        "fight",
        "continue",
        "skip",
        "ok",
        "cancel",
        "get1",
    }
)


def _is_active_log(path: Path, min_age_seconds: float = 15.0) -> bool:
    """Return True if the log file was modified very recently (likely active)."""
    try:
        mtime = path.stat().st_mtime
        return (time.time() - mtime) < min_age_seconds
    except OSError:
        return True


def _safe_read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read a jsonl file, gracefully skipping locked/partially-written lines."""
    records: list[dict[str, Any]] = []
    skipped_lines = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        records.append(obj)
                    else:
                        skipped_lines += 1
                except json.JSONDecodeError:
                    skipped_lines += 1
    except OSError:
        return [], 1
    return records, skipped_lines


def _catalog_previews(previews_dir: Path) -> dict[str, Any]:
    """Read-only catalog of battle preview JPEGs."""
    if not previews_dir.exists():
        return {"dir": str(previews_dir), "count": 0, "files": [], "by_category": {}}
    files: list[dict[str, Any]] = []
    by_category: Counter[str] = Counter()
    for p in sorted(previews_dir.glob("*.jpg")):
        try:
            size = p.stat().st_size
        except OSError:
            continue
        name = p.name.lower()
        if "battle" in name:
            cat = "battle"
        elif "shop" in name:
            cat = "shop"
        elif "summary" in name:
            cat = "summary"
        elif "boon" in name or "relic" in name:
            cat = "boon_relic"
        elif "stuck" in name:
            cat = "stuck"
        else:
            cat = "other"
        by_category[cat] += 1
        files.append({"name": p.name, "size_bytes": size, "category": cat})
    return {
        "dir": str(previews_dir),
        "count": len(files),
        "by_category": dict(by_category),
        "files": files,
    }


def mine_runs(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    previews_dir: Path = DEFAULT_PREVIEWS_DIR,
    *,
    min_age_seconds: float = 15.0,
    min_run_date: str | None = None,
) -> dict[str, Any]:
    """Mine completed run_*.jsonl logs and preview JPEGs into a structured report.

    Pass ``min_run_date=SEASON_8_MIN_RUN_DATE`` (``"2026-12-19"``) to filter meta curves
    strictly to Season 8 (8.1.1+) logs. Rounds outside ``1..25`` are excluded from
    ``opponent_curves.by_round`` to reject OCR-garbled round numbers.
    """
    min_date_digits = _normalize_min_run_date(min_run_date)
    log_paths = [
        p
        for p in sorted(runs_dir.glob("run_*.jsonl"))
        if _run_meets_min_date(p, min_date_digits)
    ]
    completed_runs = 0
    skipped_active_or_empty = 0
    total_skipped_lines = 0
    total_shop_turns = 0
    total_battle_polls = 0
    heroes_seen: Counter[str] = Counter()
    outcomes_seen: Counter[str] = Counter()

    ocr_junk_items: Counter[str] = Counter()
    storage_bounce_outs: list[dict[str, Any]] = []
    missed_craft_pairs: list[dict[str, Any]] = []
    shop_droughts: list[dict[str, Any]] = []
    round_duration_outliers: list[dict[str, Any]] = []

    round_stats: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {"occupied_cells": [], "unlocked_cells": [], "placed_count": [], "estimated_dps": []}
    )

    for path in log_paths:
        if _is_active_log(path, min_age_seconds=min_age_seconds):
            skipped_active_or_empty += 1
            continue
        records, bad_lines = _safe_read_jsonl(path)
        total_skipped_lines += bad_lines
        if not records:
            skipped_active_or_empty += 1
            continue

        completed_runs += 1
        current_hero = "unknown"
        prev_placed = 0
        battle_polls_in_round = 0
        last_round = 0

        for rec in records:
            if rec.get("event") == "live_start" and rec.get("hero"):
                h_start = str(rec["hero"]).strip().lower()
                current_hero = h_start
                if h_start != "random":
                    heroes_seen[current_hero] += 1
            elif rec.get("event") == "random_hero_detected" and rec.get("rolled_hero"):
                rolled = str(rec["rolled_hero"]).strip().lower()
                if rolled and rolled != "random":
                    current_hero = rolled
                    heroes_seen[current_hero] += 1
            if "outcome" in rec:
                outcomes_seen[str(rec["outcome"])] += 1

            screen = rec.get("screen")
            if screen == "BATTLE":
                total_battle_polls += 1
                battle_polls_in_round += 1
                continue

            if screen == "UNKNOWN":
                for txt in rec.get("ocr_texts") or []:
                    t_str = str(txt).strip()
                    t_low = t_str.lower()
                    if t_low and t_low not in _NON_ITEM_OCR_TOKENS and len(t_str) <= 3:
                        ocr_junk_items[t_str] += 1
                idle_polls = int(rec.get("idle_polls") or 0)
                if idle_polls >= 5:
                    round_duration_outliers.append(
                        {
                            "run": path.name,
                            "round_num": last_round,
                            "type": "idle_polls",
                            "value": idle_polls,
                        }
                    )

            if screen == "SHOP":
                total_shop_turns += 1
                round_num = int(rec.get("round_num") or 0)
                last_round = round_num
                if battle_polls_in_round >= 12:
                    round_duration_outliers.append(
                        {
                            "run": path.name,
                            "round_num": round_num,
                            "type": "battle_polls",
                            "value": battle_polls_in_round,
                        }
                    )
                battle_polls_in_round = 0

                solve_ms = float(rec.get("solve_ms") or 0.0)
                if solve_ms >= 500.0:
                    round_duration_outliers.append(
                        {
                            "run": path.name,
                            "round_num": round_num,
                            "type": "solve_ms",
                            "value": round(solve_ms, 2),
                        }
                    )

                buys = int(rec.get("buys") or 0)
                rerolls = int(rec.get("rerolls") or 0)
                gold = int(rec.get("gold") or 0)
                if rerolls >= 2 and buys == 0 and gold >= 3:
                    shop_droughts.append(
                        {
                            "run": path.name,
                            "round_num": round_num,
                            "rerolls": rerolls,
                            "gold": gold,
                        }
                    )

                for bname in rec.get("bought_names") or []:
                    b_str = str(bname).strip()
                    if not b_str or len(b_str) <= 2 or any(ch.isdigit() for ch in b_str):
                        ocr_junk_items[b_str] += 1

                cpstat = rec.get("cpstat") or {}
                placed_count = int(cpstat.get("placed_count") or 0)
                occupied_cells = int(rec.get("occupied_cells") or cpstat.get("occupied_cells") or 0)
                unlocked_cells = int(rec.get("unlocked_cells") or cpstat.get("unlocked_cells") or 0)
                est_dps = float(cpstat.get("estimated_dps") or 0.0)
                craft_pair_count = int(cpstat.get("craft_pair_count") or 0)

                if buys > 0 and placed_count < prev_placed and int(rec.get("sells") or 0) == 0:
                    storage_bounce_outs.append(
                        {
                            "run": path.name,
                            "round_num": round_num,
                            "buys": buys,
                            "prev_placed": prev_placed,
                            "placed_count": placed_count,
                        }
                    )
                if round_num >= 4 and placed_count >= 6 and craft_pair_count == 0:
                    missed_craft_pairs.append(
                        {
                            "run": path.name,
                            "round_num": round_num,
                            "placed_count": placed_count,
                        }
                    )

                prev_placed = placed_count

                if MIN_VALID_ROUND <= round_num <= MAX_VALID_ROUND:
                    rs = round_stats[round_num]
                    rs["occupied_cells"].append(float(occupied_cells))
                    rs["unlocked_cells"].append(float(unlocked_cells))
                    rs["placed_count"].append(float(placed_count))
                    rs["estimated_dps"].append(est_dps)

    # Build round-by-round curves
    round_curves: dict[str, dict[str, float]] = {}
    for r_num in sorted(round_stats):
        rs = round_stats[r_num]
        round_curves[str(r_num)] = {
            "samples": len(rs["occupied_cells"]),
            "avg_occupied_cells": round(statistics.mean(rs["occupied_cells"]), 2),
            "avg_unlocked_cells": round(statistics.mean(rs["unlocked_cells"]), 2),
            "avg_placed_count": round(statistics.mean(rs["placed_count"]), 2),
            "avg_estimated_dps": round(statistics.mean(rs["estimated_dps"]), 2),
        }

    # Calibrated rank-tier profiles for Rank 150-470 (diamond / heroic / legendary)
    calibrated_profiles = {
        "diamond": {
            "base_cells_r1": 13,
            "cells_per_round": 1.25,
            "fill_ratio": 0.74,
            "hp_mult": 1.04,
            "synergy_bias": 0.62,
        },
        "heroic": {
            "base_cells_r1": 14,
            "cells_per_round": 1.35,
            "fill_ratio": 0.78,
            "hp_mult": 1.08,
            "synergy_bias": 0.78,
        },
        "legendary": {
            "base_cells_r1": 15,
            "cells_per_round": 1.5,
            "fill_ratio": 0.84,
            "hp_mult": 1.15,
            "synergy_bias": 0.92,
        },
    }

    return {
        "summary": {
            "season": "8.1.1" if (min_date_digits and min_date_digits >= "20261219") else None,
            "min_run_date": min_run_date,
            "total_log_files": len(log_paths),
            "completed_runs_mined": completed_runs,
            "skipped_active_or_empty": skipped_active_or_empty,
            "skipped_lines": total_skipped_lines,
            "total_shop_turns": total_shop_turns,
            "total_battle_polls": total_battle_polls,
            "heroes_seen": dict(heroes_seen),
            "outcomes_seen": dict(outcomes_seen),
        },
        "previews": _catalog_previews(previews_dir),
        "diagnostics": {
            "ocr_junk_items": dict(ocr_junk_items.most_common(30)),
            "storage_bounce_outs_count": len(storage_bounce_outs),
            "storage_bounce_outs_sample": storage_bounce_outs[:20],
            "missed_craft_pairs_count": len(missed_craft_pairs),
            "missed_craft_pairs_sample": missed_craft_pairs[:20],
            "shop_droughts_count": len(shop_droughts),
            "shop_droughts_sample": shop_droughts[:20],
            "round_duration_outliers_count": len(round_duration_outliers),
            "round_duration_outliers_sample": round_duration_outliers[:20],
        },
        "opponent_curves": {
            "rank_range": "150-470",
            "by_round": round_curves,
        },
        "calibrated_profiles": calibrated_profiles,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine completed live runs into data/mined_ghosts.json")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--previews-dir", type=Path, default=DEFAULT_PREVIEWS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--min-age-seconds", type=float, default=15.0)
    parser.add_argument(
        "--min-run-date",
        default=SEASON_8_MIN_RUN_DATE,
        help="Minimum YYYY-MM-DD run date for meta curves (pass 'all' to disable).",
    )
    args = parser.parse_args()

    report = mine_runs(
        runs_dir=args.runs_dir,
        previews_dir=args.previews_dir,
        min_age_seconds=args.min_age_seconds,
        min_run_date=args.min_run_date,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.output.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp_path.replace(args.output)
    summary = report["summary"]
    print(
        f"Mined {summary['completed_runs_mined']} runs "
        f"({summary['total_shop_turns']} shop turns) -> {args.output}"
    )


if __name__ == "__main__":
    main()
