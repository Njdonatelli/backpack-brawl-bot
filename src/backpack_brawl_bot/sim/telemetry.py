"""Closed-loop live-to-sim telemetry analyzer and strategy calibration feedback."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backpack_brawl_bot.models.guide_rules import DEFAULT_LIVE_FEEDBACK_PATH
from backpack_brawl_bot.sim.engine import BatchReport, StrategyConfig, VirtualMatchEngine

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(name: str) -> str:
    return _SLUG_RE.sub("_", name.lower()).strip("_")


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return rows


def _parse_semver(ver: str | None) -> tuple[int, int, int] | None:
    if not ver:
        return None
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", str(ver))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def calibrate_from_live_runs(
    runs_dir: Path = Path("runs"),
    *,
    output_path: Path | None = DEFAULT_LIVE_FEEDBACK_PATH,
    hero: str = "ronan",
    min_item_samples: int = 4,
    include_active: bool = False,
    min_bot_version: str | None = None,
) -> dict[str, Any]:
    """Mine live `run_*.jsonl` logs into placement noise and round-normalized item win-rate lift.

    Using within-round excess win rate (`WR(item, r) - baseline_WR(r)`) avoids Simpson's
    paradox where late-game carries were penalized solely for appearing in harder late rounds.
    """
    hero_low = hero.strip().lower()
    min_ver_tuple = _parse_semver(min_bot_version)
    now = time.time()
    from backpack_brawl_bot.models import load_full_catalog

    catalog = load_full_catalog()
    valid_item_ids = frozenset(
        item_id for item_id, item in catalog.items.items() if not item.is_bag
    )

    total_runs = 0
    total_shop_turns = 0
    total_battles = 0
    total_battle_wins = 0
    bounce_events = 0
    drought_events = 0
    planned_craft_turns = 0
    cell_utils: list[float] = []
    stamina_utils: list[float] = []
    log_player_dps: list[float] = []
    log_opp_dps: list[float] = []
    log_oos: list[int] = []
    log_val_deltas: list[int] = []
    log_miss_rates: list[float] = []
    bottleneck_counts: dict[str, int] = defaultdict(int)
    extra_hearts_used = 0

    round_wins: dict[int, int] = defaultdict(int)
    round_total: dict[int, int] = defaultdict(int)
    # List of (round_num, won) observations per item slug for round-normalized lift.
    item_round_obs: dict[str, list[tuple[int, bool]]] = defaultdict(list)

    for path in sorted(runs_dir.glob("run_*.jsonl")):
        try:
            if not include_active and (now - path.stat().st_mtime) < 10.0:
                continue
        except OSError:
            continue
        rows = _read_jsonl_safe(path)
        if not rows:
            continue

        run_hero = ""
        run_ver: tuple[int, int, int] | None = None
        for rec in rows:
            if rec.get("event") == "live_start":
                if rec.get("hero"):
                    run_hero = str(rec["hero"]).strip().lower()
                run_ver = _parse_semver(rec.get("bot_version"))
                break
        if hero_low != "all" and run_hero and run_hero != hero_low:
            continue
        if min_ver_tuple is not None and (run_ver is None or run_ver < min_ver_tuple):
            continue

        total_runs += 1
        prev_occ = 0
        match_round = 0
        match_bought: set[str] = set()
        pending_battle_outcome = False

        for rec in rows:
            ev = rec.get("event")
            if ev == "match_summary":
                match_bought.clear()
                prev_occ = 0
                match_round = 0
                pending_battle_outcome = False
                continue
            if ev == "extra_heart_used":
                extra_hearts_used += 1
                continue
            if ev == "battle_log_assessment":
                if not rec.get("stats_scraped", True):
                    continue
                pb = rec.get("primary_bottleneck")
                if isinstance(pb, str) and pb:
                    bottleneck_counts[pb] += 1
                p_obj = rec.get("player")
                if isinstance(p_obj, dict):
                    if p_obj.get("dps") is not None:
                        log_player_dps.append(float(p_obj["dps"]))
                    if p_obj.get("out_of_stamina") is not None:
                        log_oos.append(int(p_obj["out_of_stamina"]))
                    if p_obj.get("items_value_delta") is not None:
                        log_val_deltas.append(int(p_obj["items_value_delta"]))
                    if p_obj.get("miss_rate") is not None:
                        log_miss_rates.append(float(p_obj["miss_rate"]))
                o_obj = rec.get("opponent")
                if isinstance(o_obj, dict) and o_obj.get("dps") is not None:
                    log_opp_dps.append(float(o_obj["dps"]))
                continue

            screen = rec.get("screen")
            if screen == "SHOP":
                total_shop_turns += 1
                match_round = int(rec.get("round_num") or (match_round + 1))
                pending_battle_outcome = True
                occ = int(rec.get("occupied_cells") or 0)
                unl = max(1, int(rec.get("unlocked_cells") or 1))
                cell_utils.append(min(1.0, occ / unl))
                cpstat = rec.get("cpstat")
                if isinstance(cpstat, dict) and cpstat.get("stamina_utilization") is not None:
                    stamina_utils.append(float(cpstat["stamina_utilization"]))
                if rec.get("craft_pairs"):
                    planned_craft_turns += 1

                # Detect likely Storage bounce-out (occupied cells dropped mid-match).
                if prev_occ >= 8 and occ < prev_occ - 2:
                    bounce_events += 1
                prev_occ = occ

                # Detect shop drought (unspent >=8g with 0 buys).
                if int(rec.get("buys") or 0) == 0 and int(rec.get("gold") or 0) >= 8:
                    drought_events += 1

                for raw_name in rec.get("bought_names") or []:
                    slug = _slugify(str(raw_name))
                    if slug and slug in valid_item_ids:
                        match_bought.add(slug)

            elif screen == "UNKNOWN" and pending_battle_outcome:
                txts = " ".join(str(t).lower() for t in (rec.get("ocr_texts") or []))
                if "victory!" in txts or "defeat!" in txts:
                    won = "victory!" in txts and "defeat!" not in txts
                    total_battles += 1
                    r_key = max(1, match_round)
                    round_total[r_key] += 1
                    if won:
                        total_battle_wins += 1
                        round_wins[r_key] += 1
                    for slug in match_bought:
                        item_round_obs[slug].append((r_key, won))
                    pending_battle_outcome = False

    baseline_wr = (total_battle_wins / total_battles) if total_battles > 0 else 0.5
    round_baseline_wr: dict[int, float] = {
        r: (round_wins[r] / n) if n > 0 else baseline_wr
        for r, n in round_total.items()
    }
    placement_failure_rate = (
        round(min(0.45, bounce_events / max(1, total_shop_turns)), 4)
        if total_shop_turns > 0
        else 0.0
    )
    drought_rate = (
        round(drought_events / max(1, total_shop_turns), 4) if total_shop_turns > 0 else 0.0
    )

    item_score_deltas: dict[str, float] = {}
    item_stats: dict[str, dict[str, Any]] = {}
    for slug, obs in sorted(item_round_obs.items()):
        n = len(obs)
        wins = sum(1 for _, w in obs if w)
        wr = wins / n
        avg_lift = sum(((1.0 if w else 0.0) - round_baseline_wr.get(r, baseline_wr)) for r, w in obs) / n
        item_stats[slug] = {
            "samples": n,
            "win_rate": round(wr, 4),
            "round_norm_lift": round(avg_lift, 4),
        }
        if n >= min_item_samples:
            # Empirical Bayes shrinkage toward 0 for small sample counts, clamped to [-4, +4].
            shrink = min(1.0, n / 12.0)
            delta = avg_lift * 8.0 * shrink
            delta = max(-4.0, min(4.0, round(delta, 2)))
            if abs(delta) >= 0.5:
                item_score_deltas[slug] = delta

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "hero": hero_low,
        "round_normalized": True,
        "min_bot_version": min_bot_version,
        "runs_analyzed": total_runs,
        "shop_turns": total_shop_turns,
        "battles_observed": total_battles,
        "live_round_win_rate": round(baseline_wr, 4),
        "round_baseline_win_rates": {str(r): round(v, 4) for r, v in sorted(round_baseline_wr.items())},
        "avg_cell_utilization": (
            round(sum(cell_utils) / len(cell_utils), 4) if cell_utils else 0.0
        ),
        "avg_stamina_utilization": (
            round(sum(stamina_utils) / len(stamina_utils), 4) if stamina_utils else 0.0
        ),
        "live_placement_failure_rate": placement_failure_rate,
        "shop_drought_rate": drought_rate,
        "planned_craft_turn_rate": (
            round(planned_craft_turns / max(1, total_shop_turns), 4) if total_shop_turns else 0.0
        ),
        "item_score_deltas": item_score_deltas,
        "item_stats": item_stats,
        "extra_hearts_used": extra_hearts_used,
        "battle_log_telemetry": {
            "battle_logs_assessed": len(log_player_dps),
            "avg_player_dps": (
                round(sum(log_player_dps) / len(log_player_dps), 2) if log_player_dps else 0.0
            ),
            "avg_opponent_dps": (
                round(sum(log_opp_dps) / len(log_opp_dps), 2) if log_opp_dps else 0.0
            ),
            "avg_out_of_stamina": (
                round(sum(log_oos) / len(log_oos), 2) if log_oos else 0.0
            ),
            "avg_items_value_delta": (
                round(sum(log_val_deltas) / len(log_val_deltas), 1) if log_val_deltas else 0.0
            ),
            "avg_miss_rate": (
                round(sum(log_miss_rates) / len(log_miss_rates), 3) if log_miss_rates else 0.0
            ),
            "bottleneck_counts": dict(sorted(bottleneck_counts.items())),
        },
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(output_path)
    return payload


def discover_heroes_from_runs(
    runs_dir: Path = Path("runs"),
    *,
    min_bytes: int = 1500,
    min_bot_version: str | None = None,
) -> list[str]:
    """Return sorted distinct hero keys seen in substantial `run_*.jsonl` logs."""
    if not runs_dir.is_dir():
        return []
    min_ver_tuple = _parse_semver(min_bot_version)
    heroes: set[str] = set()
    for path in sorted(runs_dir.glob("run_*.jsonl")):
        try:
            if path.stat().st_size < min_bytes:
                continue
        except OSError:
            continue
        for rec in _read_jsonl_safe(path):
            if rec.get("event") == "live_start":
                ver = _parse_semver(rec.get("bot_version"))
                if min_ver_tuple is not None and (ver is None or ver < min_ver_tuple):
                    break
                h = str(rec.get("hero") or "").strip().lower()
                if h:
                    heroes.add(h)
                break
    return sorted(heroes)


def calibrate_all_heroes_from_live_runs(
    *,
    runs_dir: Path = Path("runs"),
    output_path: Path | None = DEFAULT_LIVE_FEEDBACK_PATH,
    heroes: list[str] | None = None,
    min_item_samples: int = 4,
    include_active: bool = False,
    min_bot_version: str | None = "0.9.19",
) -> dict[str, Any]:
    """Build combined + per-hero round-normalized live calibration feedback atomically."""
    agg = calibrate_from_live_runs(
        runs_dir=runs_dir,
        output_path=None,
        hero="all",
        min_item_samples=min_item_samples,
        include_active=include_active,
        min_bot_version=min_bot_version,
    )
    target_heroes = heroes if heroes is not None else discover_heroes_from_runs(
        runs_dir, min_bot_version=min_bot_version
    )
    by_hero: dict[str, Any] = {}
    for h in target_heroes:
        fb_h = calibrate_from_live_runs(
            runs_dir=runs_dir,
            output_path=None,
            hero=h,
            min_item_samples=min_item_samples,
            include_active=include_active,
            min_bot_version=min_bot_version,
        )
        if int(fb_h.get("battles_observed", 0)) > 0 or int(fb_h.get("shop_turns", 0)) > 0:
            by_hero[h] = fb_h
    agg["by_hero"] = by_hero
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
        tmp_path.replace(output_path)
    return agg


def run_closed_loop_calibration(
    *,
    runs_dir: Path = Path("runs"),
    feedback_path: Path = DEFAULT_LIVE_FEEDBACK_PATH,
    hero: str = "ronan",
    rank: str = "emerald",
    n_matches: int = 12,
    base_seed: int = 42,
    include_active: bool = False,
    min_bot_version: str | None = None,
) -> dict[str, Any]:
    """Mine live telemetry into feedback JSON and validate strategy under observed live noise."""
    feedback = calibrate_from_live_runs(
        runs_dir=runs_dir,
        output_path=feedback_path,
        hero=hero,
        include_active=include_active,
        min_bot_version=min_bot_version,
    )
    engine = VirtualMatchEngine()
    clean_cfg = StrategyConfig(name=f"{hero}_{rank}_clean", use_cpsat=True)
    noisy_cfg = StrategyConfig(
        name=f"{hero}_{rank}_live_calibrated",
        use_cpsat=True,
        live_placement_failure_rate=float(feedback.get("live_placement_failure_rate", 0.0)),
    )
    clean_rep: BatchReport = engine.run_batch(
        hero=hero, n_matches=n_matches, rank=rank, base_seed=base_seed, strategy=clean_cfg
    )
    noisy_rep: BatchReport = engine.run_batch(
        hero=hero, n_matches=n_matches, rank=rank, base_seed=base_seed, strategy=noisy_cfg
    )
    return {
        "feedback": feedback,
        "sim_clean": {
            "match_win_rate": clean_rep.match_win_rate,
            "avg_trophies": clean_rep.avg_trophies,
            "avg_round_win_rate": clean_rep.avg_round_win_rate,
        },
        "sim_live_noise": {
            "live_placement_failure_rate": noisy_cfg.live_placement_failure_rate,
            "match_win_rate": noisy_rep.match_win_rate,
            "avg_trophies": noisy_rep.avg_trophies,
            "avg_round_win_rate": noisy_rep.avg_round_win_rate,
        },
    }
