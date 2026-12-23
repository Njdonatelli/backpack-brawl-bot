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
_RUN_DATE_RE = re.compile(r"^run_(\d{8})_")
SEASON_8_MIN_RUN_DATE: str = "2026-12-19"
SEASON_8_MIN_RUN_PREFIX: str = "run_20261219_"
MIN_VALID_ROUND: int = 1
MAX_VALID_ROUND: int = 25


def _slugify(name: str) -> str:
    return _SLUG_RE.sub("_", name.lower()).strip("_")


def _normalize_min_run_date(min_run_date: str | None) -> str | None:
    """Normalize a YYYY-MM-DD / YYYYMMDD / run_YYYYMMDD_ cutoff into YYYYMMDD digits."""
    if not min_run_date:
        return None
    cleaned = min_run_date.strip().lower()
    if not cleaned or cleaned in ("all", "none"):
        return None
    digits = re.sub(r"[^0-9]", "", cleaned)
    return digits[:8] if len(digits) >= 8 else None


def _run_meets_min_date(path: Path, min_date_digits: str | None) -> bool:
    """Return True if `path` satisfies the optional YYYYMMDD minimum run-date boundary."""
    if min_date_digits is None:
        return True
    m = _RUN_DATE_RE.match(path.name)
    if not m:
        return False
    return m.group(1) >= min_date_digits


def _detect_run_hero_and_version(
    rows: list[dict[str, Any]],
) -> tuple[str, tuple[int, int, int] | None]:
    """Extract initial hero and bot_version, resolving `random` via `random_hero_detected`."""
    run_hero = ""
    run_ver: tuple[int, int, int] | None = None
    for rec in rows:
        ev = rec.get("event")
        if ev == "live_start":
            if rec.get("hero"):
                run_hero = str(rec["hero"]).strip().lower()
            run_ver = _parse_semver(rec.get("bot_version"))
            if run_hero and run_hero != "random":
                break
        elif ev == "random_hero_detected" and (not run_hero or run_hero == "random"):
            rolled = str(rec.get("rolled_hero") or "").strip().lower()
            if rolled and rolled != "random":
                run_hero = rolled
                break
    return run_hero, run_ver


def _protected_negative_delta_items(catalog: Any, hero_low: str) -> frozenset[str]:
    """Return item IDs protected from negative empirical deltas (tier_s, Relics, Mythics/Uniques).

    In unscoped global (`hero == "all"`) mode, hero-exclusive items are also protected from
    negative deltas so weaker-hero baseline WR never penalizes another hero's core items.
    """
    from backpack_brawl_bot.solver.hero_policy import (
        DEFAULT_POLICY,
        ENOCH_POLICY,
        RONAN_POLICY,
        get_hero_policy,
    )
    from backpack_brawl_bot.solver.hero_strategy import HERO_PROFILES

    protected: set[str] = set()
    if hero_low == "all":
        for prof in HERO_PROFILES.values():
            protected.update(prof.tier_s)
        for pol in (RONAN_POLICY, ENOCH_POLICY, DEFAULT_POLICY):
            protected.update(pol.tier_s)
    else:
        prof = HERO_PROFILES.get(hero_low)
        if prof is not None:
            protected.update(prof.tier_s)
        protected.update(get_hero_policy(hero_low).tier_s)

    for item_id, item in catalog.items.items():
        rar = str(item.rarity or "").strip().lower()
        tags = {str(t).strip().lower() for t in item.tags}
        if rar in ("relic", "unique", "mythic") or "relic" in tags or "unique" in tags:
            protected.add(item_id)
        if hero_low == "all":
            item_hero = str(item.hero or "shared").strip().lower()
            if item_hero not in ("", "shared", "neutral"):
                protected.add(item_id)
    return frozenset(protected)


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
    min_run_date: str | None = None,
) -> dict[str, Any]:
    """Mine live `run_*.jsonl` logs into placement noise and round-normalized item win-rate lift.

    Using within-round excess win rate (`WR(item, r) - baseline_WR(r)`) avoids Simpson's
    paradox where late-game carries were penalized solely for appearing in harder late rounds.
    Pass `min_run_date=SEASON_8_MIN_RUN_DATE` (`"2026-12-19"`) to restrict meta calibration to
    Season 8 (8.1.1+) runs while leaving prior-season game-mechanics rules untouched.
    """
    hero_low = hero.strip().lower()
    min_ver_tuple = _parse_semver(min_bot_version)
    min_date_digits = _normalize_min_run_date(min_run_date)
    now = time.time()
    from backpack_brawl_bot.models import load_full_catalog

    catalog = load_full_catalog()
    valid_item_ids = frozenset(
        item_id for item_id, item in catalog.items.items() if not item.is_bag
    )
    protected_neg_items = _protected_negative_delta_items(catalog, hero_low)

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
        if not _run_meets_min_date(path, min_date_digits):
            continue
        try:
            if not include_active and (now - path.stat().st_mtime) < 10.0:
                continue
        except OSError:
            continue
        rows = _read_jsonl_safe(path)
        if not rows:
            continue

        run_hero, run_ver = _detect_run_hero_and_version(rows)
        if min_ver_tuple is not None and (run_ver is None or run_ver < min_ver_tuple):
            continue
        if hero_low != "all":
            # Check if any match in the file matches target hero (handles random_hero_detected).
            rolled_heroes = {
                str(r.get("rolled_hero") or "").strip().lower()
                for r in rows
                if r.get("event") == "random_hero_detected" and r.get("rolled_hero")
            }
            if run_hero and run_hero != hero_low and hero_low not in rolled_heroes:
                continue

        total_runs += 1
        active_hero = run_hero
        prev_occ = 0
        match_round = 0
        match_bought: set[str] = set()
        pending_battle_outcome = False

        for rec in rows:
            ev = rec.get("event")
            if ev == "random_hero_detected":
                rolled = str(rec.get("rolled_hero") or "").strip().lower()
                if rolled and rolled != "random":
                    active_hero = rolled
                continue
            if ev == "match_summary":
                match_bought.clear()
                prev_occ = 0
                match_round = 0
                pending_battle_outcome = False
                continue
            if hero_low != "all" and active_hero and active_hero != hero_low:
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
                raw_round = rec.get("round_num")
                if raw_round is not None:
                    parsed_r = int(raw_round)
                    if MIN_VALID_ROUND <= parsed_r <= MAX_VALID_ROUND:
                        match_round = parsed_r
                    else:
                        match_round = min(MAX_VALID_ROUND, max(MIN_VALID_ROUND, match_round + 1))
                else:
                    match_round = min(MAX_VALID_ROUND, match_round + 1)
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
                    r_key = max(MIN_VALID_ROUND, min(MAX_VALID_ROUND, match_round))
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
            # Never penalize tier_s, Relics, Mythics/Uniques, or unscoped global hero-exclusives.
            if delta < 0.0 and slug in protected_neg_items:
                delta = 0.0
            if abs(delta) >= 0.5:
                item_score_deltas[slug] = delta

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "season": "8.1.1" if (min_date_digits and min_date_digits >= "20261219") else None,
        "min_run_date": min_run_date,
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
    min_run_date: str | None = None,
) -> list[str]:
    """Return sorted distinct real hero keys seen in substantial `run_*.jsonl` logs."""
    if not runs_dir.is_dir():
        return []
    min_ver_tuple = _parse_semver(min_bot_version)
    min_date_digits = _normalize_min_run_date(min_run_date)
    heroes: set[str] = set()
    for path in sorted(runs_dir.glob("run_*.jsonl")):
        if not _run_meets_min_date(path, min_date_digits):
            continue
        try:
            if path.stat().st_size < min_bytes:
                continue
        except OSError:
            continue
        ver_ok = min_ver_tuple is None
        rows = _read_jsonl_safe(path)
        for rec in rows:
            ev = rec.get("event")
            if ev == "live_start":
                ver = _parse_semver(rec.get("bot_version"))
                if min_ver_tuple is not None and (ver is None or ver < min_ver_tuple):
                    ver_ok = False
                    break
                ver_ok = True
                h = str(rec.get("hero") or "").strip().lower()
                if h and h != "random":
                    heroes.add(h)
            elif ev == "random_hero_detected" and ver_ok:
                rolled = str(rec.get("rolled_hero") or "").strip().lower()
                if rolled and rolled != "random":
                    heroes.add(rolled)
    return sorted(heroes)


def calibrate_all_heroes_from_live_runs(
    *,
    runs_dir: Path = Path("runs"),
    output_path: Path | None = DEFAULT_LIVE_FEEDBACK_PATH,
    heroes: list[str] | None = None,
    min_item_samples: int = 4,
    min_samples: int = 8,
    include_active: bool = False,
    min_bot_version: str | None = "0.9.19",
    min_run_date: str | None = SEASON_8_MIN_RUN_DATE,
) -> dict[str, Any]:
    """Build combined + per-hero round-normalized Season 8 live calibration feedback atomically."""
    agg = calibrate_from_live_runs(
        runs_dir=runs_dir,
        output_path=None,
        hero="all",
        min_item_samples=min_item_samples,
        include_active=include_active,
        min_bot_version=min_bot_version,
        min_run_date=min_run_date,
    )
    target_heroes = (
        heroes
        if heroes is not None
        else discover_heroes_from_runs(
            runs_dir,
            min_bot_version=min_bot_version,
            min_run_date=min_run_date,
        )
    )
    by_hero: dict[str, Any] = {}
    for h in target_heroes:
        h_low = h.strip().lower()
        if not h_low or h_low == "random":
            continue
        fb_h = calibrate_from_live_runs(
            runs_dir=runs_dir,
            output_path=None,
            hero=h_low,
            min_item_samples=min_item_samples,
            include_active=include_active,
            min_bot_version=min_bot_version,
            min_run_date=min_run_date,
        )
        if int(fb_h.get("battles_observed", 0)) >= min_samples:
            by_hero[h_low] = fb_h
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
