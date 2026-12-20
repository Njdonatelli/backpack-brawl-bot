"""Periodic run reassessment: summarize errors, economy, and combat bottlenecks from JSONL logs."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backpack_brawl_bot import __version__


@dataclass
class ReassessmentReport:
    """Structured diagnostic summary produced at periodic reassessment checkpoints."""

    log_path: str
    bot_version: str = __version__
    matches_completed: int = 0
    turns_executed: int = 0
    wins: int = 0
    max_trophies: int = 0
    trophies_by_match: dict[str, int] = field(default_factory=dict)
    battles_assessed: int = 0
    battle_wins: int = 0
    battle_losses: int = 0
    top_loss_bottlenecks: list[tuple[str, int]] = field(default_factory=list)
    avg_loss_value_delta: float = 0.0
    avg_loss_dps_delta: float = 0.0
    avg_loss_oos: float = 0.0
    zero_block_loss_pct: float = 0.0
    avg_loss_armor: float = 0.0
    avg_loss_heal: float = 0.0
    avg_loss_miss_pct: float = 0.0
    avg_loss_buff_delta: float = 0.0
    avg_loss_debuff_delta: float = 0.0
    post_game_matches: list[dict[str, Any]] = field(default_factory=list)
    avg_end_gold: float = 0.0
    high_gold_turns_pct: float = 0.0
    zero_buy_rich_turns: int = 0
    avg_board_fill_pct: float = 0.0
    avg_storage_left: float = 0.0
    wasted_storage_turns: int = 0
    error_counts: dict[str, int] = field(default_factory=dict)
    stop_reason: str = ""
    recommended_fixes: list[str] = field(default_factory=list)
    user_feedback: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to JSON-compatible dict."""
        return asdict(self)

    def format_summary(self) -> str:
        """Render a concise multi-line diagnostic report for stdout / agent inspection."""
        bn_str = ", ".join(f"{k}={v}" for k, v in self.top_loss_bottlenecks[:4]) or "none"
        err_str = ", ".join(f"{k}={v}" for k, v in sorted(self.error_counts.items())) or "none"
        lines = [
            (
                f"[REASSESSMENT] version={self.bot_version} | reason={self.stop_reason or 'manual'} | "
                f"matches={self.matches_completed} | turns={self.turns_executed} | "
                f"wins={self.wins} | max_trophies={self.max_trophies}"
            ),
            (
                f"  Combat ({self.battle_wins}W-{self.battle_losses}L): "
                f"loss_bottlenecks=[{bn_str}] | avg_val_delta={self.avg_loss_value_delta:+.1f}g | "
                f"avg_dps_delta={self.avg_loss_dps_delta:+.1f} | avg_OoS={self.avg_loss_oos:.1f} | "
                f"0-block={self.zero_block_loss_pct:.0f}% | avg_armor={self.avg_loss_armor:.0f} | "
                f"avg_heal={self.avg_loss_heal:.0f} | miss={self.avg_loss_miss_pct:.0f}% | "
                f"buff_d={self.avg_loss_buff_delta:+.0f} | debuff_d={self.avg_loss_debuff_delta:+.0f}"
            ),
            (
                f"  Shop: avg_end_gold={self.avg_end_gold:.1f}g | >=10g_left={self.high_gold_turns_pct:.0f}% | "
                f"zero_buy_rich(>=$8)={self.zero_buy_rich_turns} | board_fill={self.avg_board_fill_pct:.0f}% | "
                f"avg_storage={self.avg_storage_left:.1f} (wasted={self.wasted_storage_turns})"
            ),
            f"  Errors/Recoveries: {err_str}",
        ]
        if self.post_game_matches:
            lines.append("  Post-game stats (final round via Fight Statistics button):")
            for pm in self.post_game_matches[:6]:
                lines.append(
                    f"    - M{pm['match_idx']} ({pm['trophies']}T, R{pm['round_num']} {pm['outcome']}): "
                    f"DPS {pm['dps']:.1f}v{pm['opp_dps']:.1f} | Val {pm['items_value']}({pm['items_value_delta']:+d}g) | "
                    f"Def {pm['armor']}A/{pm['blocked']}B/{pm['health_healed']}H | "
                    f"Buff {pm['buffs_gained']}v{pm['opp_buffs']} Debuff {pm['debuffs_inflicted']}v{pm['opp_debuffs']} | "
                    f"OoS {pm['out_of_stamina']} | {pm['primary_bottleneck']}"
                )
        if self.user_feedback:
            lines.append("  Nick's input (Game Boy app TEACH, act on these first):")
            for fb in self.user_feedback[:12]:
                lines.append(f"    - {fb}")
        if self.recommended_fixes:
            lines.append("  Recommended fixes:")
            for fix in self.recommended_fixes[:5]:
                lines.append(f"    - {fix}")
        return "\n".join(lines)


def build_reassessment_report(
    log_path: Path,
    *,
    stop_reason: str = "",
) -> ReassessmentReport:
    """Parse a live run JSONL log and build a prioritized error & strategy reassessment report."""
    report = ReassessmentReport(log_path=str(log_path), stop_reason=stop_reason)
    if not log_path.exists():
        return report

    bottlenecks: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    loss_val_deltas: list[float] = []
    loss_dps_deltas: list[float] = []
    loss_oos: list[float] = []
    loss_blocks: list[float] = []
    loss_armors: list[float] = []
    loss_heals: list[float] = []
    loss_misses: list[float] = []
    loss_buff_deltas: list[float] = []
    loss_debuff_deltas: list[float] = []
    shop_golds: list[int] = []
    shop_fill_ratios: list[float] = []
    storage_counts: list[int] = []
    trophies_by_match: dict[str, int] = {}
    wins_by_match: Counter[int] = Counter()
    last_battle_by_match: dict[int, dict[str, Any]] = {}

    with log_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                errors["corrupt_jsonl_line"] += 1
                continue

            ev = rec.get("event")
            if ev == "live_start":
                ver = rec.get("bot_version")
                if isinstance(ver, str) and ver.strip():
                    report.bot_version = ver.strip()
            elif ev == "match_summary":
                report.matches_completed = max(
                    report.matches_completed, int(rec.get("matches_completed", 0))
                )
                report.wins = max(report.wins, int(rec.get("wins", 0)))
            elif ev == "round_prefight_sms":
                m_key = f"m{rec.get('match_idx', 1)}"
                tr = rec.get("trophies")
                if isinstance(tr, int):
                    trophies_by_match[m_key] = max(trophies_by_match.get(m_key, 0), tr)
                    report.max_trophies = max(report.max_trophies, tr)
                if not rec.get("sms_ok", True):
                    err = str(rec.get("error", ""))
                    if "cooldown" in err:
                        errors["gmail_cooldown_skipped"] += 1
                    elif "429" in err or "rateLimit" in err:
                        errors["gmail_429"] += 1
                    else:
                        errors["alert_send_failed"] += 1
            elif ev == "trophy_milestone":
                ms = rec.get("milestone")
                if isinstance(ms, int):
                    report.max_trophies = max(report.max_trophies, ms)
                if not rec.get("sms_ok", True):
                    errors["milestone_sms_failed"] += 1
            elif ev == "battle_log_assessment":
                report.battles_assessed += 1
                m_idx = int(rec.get("match_idx") or 1)
                outcome = str(rec.get("outcome", "")).upper()
                player = rec.get("player") or {}
                opp = rec.get("opponent") or {}
                if outcome == "WIN":
                    report.battle_wins += 1
                    wins_by_match[m_idx] += 1
                elif outcome == "LOSS":
                    report.battle_losses += 1
                    if rec.get("stats_scraped", True):
                        bn = str(rec.get("primary_bottleneck") or "unknown")
                        bottlenecks[bn] += 1
                        loss_val_deltas.append(float(player.get("items_value_delta") or 0.0))
                        loss_dps_deltas.append(
                            float(player.get("dps") or 0.0) - float(opp.get("dps") or 0.0)
                        )
                        loss_oos.append(float(player.get("out_of_stamina") or 0.0))
                        loss_blocks.append(float(player.get("blocked") or 0.0))
                        loss_armors.append(float(player.get("armor") or 0.0))
                        loss_heals.append(float(player.get("health_healed") or 0.0))
                        loss_misses.append(float(player.get("miss_rate") or 0.0) * 100.0)
                        loss_buff_deltas.append(
                            float(player.get("buffs_gained") or 0.0)
                            - float(opp.get("buffs_gained") or 0.0)
                        )
                        loss_debuff_deltas.append(
                            float(player.get("debuffs_inflicted") or 0.0)
                            - float(opp.get("debuffs_inflicted") or 0.0)
                        )
                if not rec.get("stats_scraped", True):
                    continue
                val_delta = player.get("items_value_delta")
                if val_delta is None and player.get("items_value") and opp.get("items_value"):
                    val_delta = int(player.get("items_value", 0)) - int(opp.get("items_value", 0))
                last_battle_by_match[m_idx] = {
                    "match_idx": m_idx,
                    "round_num": int(rec.get("round_num") or 0),
                    "outcome": outcome,
                    "is_match_end": bool(rec.get("is_match_end", False)),
                    "duration_s": float(rec.get("duration_s") or player.get("duration_s") or 0.0),
                    "dps": float(player.get("dps") or 0.0),
                    "opp_dps": float(opp.get("dps") or 0.0),
                    "damage_dealt": int(player.get("damage_dealt") or 0),
                    "items_value": int(player.get("items_value") or 0),
                    "items_value_delta": int(val_delta or 0),
                    "armor": int(player.get("armor") or 0),
                    "blocked": int(player.get("blocked") or 0),
                    "health_healed": int(player.get("health_healed") or 0),
                    "buffs_gained": int(player.get("buffs_gained") or 0),
                    "opp_buffs": int(opp.get("buffs_gained") or 0),
                    "debuffs_inflicted": int(player.get("debuffs_inflicted") or 0),
                    "opp_debuffs": int(opp.get("debuffs_inflicted") or 0),
                    "out_of_stamina": int(player.get("out_of_stamina") or 0),
                    "miss_rate": float(player.get("miss_rate") or 0.0),
                    "primary_bottleneck": str(rec.get("primary_bottleneck") or "unknown"),
                }
            elif ev in ("round_watchdog_triggered", "extra_heart_used", "calibration_refresh_error"):
                errors[str(ev)] += 1
            elif rec.get("screen") == "SHOP" and "turn" in rec:
                report.turns_executed += 1
                gold = int(rec.get("gold") or 0)
                buys = int(rec.get("buys") or 0)
                occ = int(rec.get("occupied_cells") or 0)
                unlk = int(rec.get("unlocked_cells") or 0)
                shop_golds.append(gold)
                if gold >= 8 and buys == 0:
                    report.zero_buy_rich_turns += 1
                if unlk > 0:
                    shop_fill_ratios.append(min(1.0, occ / unlk))
                if "storage_blobs" in rec:
                    sb = int(rec.get("storage_blobs") or 0)
                    storage_counts.append(sb)
                    if sb >= 2 and (unlk - occ) >= 3:
                        report.wasted_storage_turns += 1
            elif rec.get("screen") == "UNKNOWN":
                act = str(rec.get("action") or "")
                if act in ("dismiss_sidekick", "relaunch_app"):
                    errors[act] += 1

    for m_idx, win_cnt in wins_by_match.items():
        m_key = f"m{m_idx}"
        trophies_by_match[m_key] = max(trophies_by_match.get(m_key, 0), int(win_cnt))
        report.max_trophies = max(report.max_trophies, trophies_by_match[m_key])

    report.trophies_by_match = trophies_by_match
    report.top_loss_bottlenecks = bottlenecks.most_common()
    report.error_counts = dict(errors)
    report.post_game_matches = [
        {**last_battle_by_match[m_idx], "trophies": trophies_by_match.get(f"m{m_idx}", wins_by_match[m_idx])}
        for m_idx in sorted(last_battle_by_match)
    ]

    if loss_val_deltas:
        n_l = len(loss_val_deltas)
        report.avg_loss_value_delta = round(sum(loss_val_deltas) / n_l, 1)
        report.avg_loss_dps_delta = round(sum(loss_dps_deltas) / n_l, 1)
        report.avg_loss_oos = round(sum(loss_oos) / n_l, 1)
        report.zero_block_loss_pct = round(
            100.0 * sum(1 for blk in loss_blocks if blk <= 0.0) / n_l, 1
        )
        report.avg_loss_armor = round(sum(loss_armors) / n_l, 1)
        report.avg_loss_heal = round(sum(loss_heals) / n_l, 1)
        report.avg_loss_miss_pct = round(sum(loss_misses) / n_l, 1)
        report.avg_loss_buff_delta = round(sum(loss_buff_deltas) / n_l, 1)
        report.avg_loss_debuff_delta = round(sum(loss_debuff_deltas) / n_l, 1)

    if shop_golds:
        n_s = len(shop_golds)
        report.avg_end_gold = round(sum(shop_golds) / n_s, 1)
        report.high_gold_turns_pct = round(
            100.0 * sum(1 for g in shop_golds if g >= 10) / n_s, 1
        )
    if shop_fill_ratios:
        report.avg_board_fill_pct = round(
            100.0 * sum(shop_fill_ratios) / len(shop_fill_ratios), 1
        )
    if storage_counts:
        report.avg_storage_left = round(sum(storage_counts) / len(storage_counts), 1)

    fixes: list[str] = []
    if report.wasted_storage_turns >= 2:
        fixes.append(
            f"Storage rescue leak: {report.wasted_storage_turns} turns entered Fight with >=2 Storage items "
            f"and >=3 empty board cells (avg_storage={report.avg_storage_left:.1f})."
        )
    if errors.get("round_watchdog_triggered", 0) > 0:
        fixes.append("Inspect watchdog_*.jpg for root cause before resuming.")
    if report.zero_buy_rich_turns >= 2 or report.high_gold_turns_pct >= 25.0:
        fixes.append(
            f"Shop spending stall: {report.zero_buy_rich_turns} rich 0-buy turns "
            f"({report.high_gold_turns_pct:.0f}% >=10g unspent) — check fit targets, sell_weak, and tooltip dismissal."
        )
    if report.battle_losses >= 2 and report.avg_loss_value_delta <= -25.0:
        fixes.append(
            f"Severe board-value deficit ({report.avg_loss_value_delta:+.1f}g) — "
            "rescue high-tier Storage items first and sell early filler when crowded."
        )
    if report.battle_losses >= 2 and report.avg_loss_dps_delta <= -6.0:
        fixes.append(
            f"DPS deficit ({report.avg_loss_dps_delta:+.1f}) — prioritize Tier-2/3 weapon upgrades "
            "and keep main weapons seated on board."
        )
    if report.battle_losses >= 2 and report.avg_loss_oos >= 5.0:
        fixes.append(
            f"Stamina starvation (avg {report.avg_loss_oos:.1f} OoS) — cap stamina weapons and add Banana/Apple."
        )
    if report.battle_losses >= 2 and report.zero_block_loss_pct >= 45.0:
        fixes.append(
            f"Low Shield coverage ({report.zero_block_loss_pct:.0f}% losses with 0 block) — "
            "keep Spiked Shield / Heater Shield / Knight's Aegis seated."
        )
    if errors.get("alert_send_failed", 0) > 0 or errors.get("milestone_sms_failed", 0) > 0:
        fixes.append("Alert delivery errors detected — verify Gmail CLI and rate-limit cooldown.")
    report.user_feedback = _recent_user_feedback(log_path)
    if report.user_feedback:
        fixes.insert(0, f"Review {len(report.user_feedback)} Game Boy TEACH note(s) from Nick before tuning.")
    report.recommended_fixes = fixes
    return report


def _recent_user_feedback(log_path: Path) -> list[str]:
    """Feedback sent since the previous run started (covers notes typed between runs)."""
    from backpack_brawl_bot.automation.user_feedback import (
        DEFAULT_FEEDBACK_PATH,
        summarize_feedback_for_report,
    )

    try:
        runs = sorted(log_path.parent.glob("run_*.jsonl"), key=lambda p: p.stat().st_ctime)
        idx = next((i for i, p in enumerate(runs) if p.resolve() == log_path.resolve()), None)
        since = runs[idx - 1].stat().st_ctime if idx is not None and idx > 0 else log_path.stat().st_ctime
    except OSError:
        since = None
    feedback_path = log_path.parent / DEFAULT_FEEDBACK_PATH.name
    return summarize_feedback_for_report(feedback_path, since_ts=since)


def save_reassessment_report(report: ReassessmentReport, out_path: Path) -> Path:
    """Persist a ReassessmentReport to JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path
