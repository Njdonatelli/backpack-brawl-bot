"""Unit tests for periodic stop & reassessment reporting."""

from __future__ import annotations

import json
from pathlib import Path

from backpack_brawl_bot.automation.reassessment import (
    build_reassessment_report,
    save_reassessment_report,
)


def test_build_reassessment_report_flags_rich_zero_buy_and_combat_deficits(tmp_path: Path) -> None:
    log_path = tmp_path / "run_sample.jsonl"
    records = [
        {"event": "live_start", "hero": "ronan"},
        {
            "turn": 1,
            "screen": "SHOP",
            "round_num": 1,
            "gold": 12,
            "buys": 0,
            "occupied_cells": 10,
            "unlocked_cells": 20,
        },
        {
            "turn": 2,
            "screen": "SHOP",
            "round_num": 2,
            "gold": 15,
            "buys": 0,
            "occupied_cells": 12,
            "unlocked_cells": 20,
        },
        {
            "event": "round_prefight_sms",
            "match_idx": 1,
            "round_num": 2,
            "trophies": 9,
            "sms_ok": True,
            "error": "",
        },
        {
            "event": "battle_log_assessment",
            "match_idx": 1,
            "round_num": 1,
            "outcome": "LOSS",
            "primary_bottleneck": "economy_deficit",
            "player": {
                "items_value_delta": -45,
                "dps": 10.0,
                "out_of_stamina": 8,
                "blocked": 0,
                "armor": 60,
            },
            "opponent": {"dps": 22.0},
        },
        {
            "event": "battle_log_assessment",
            "match_idx": 1,
            "round_num": 2,
            "outcome": "LOSS",
            "primary_bottleneck": "economy_deficit",
            "player": {
                "items_value_delta": -35,
                "dps": 12.0,
                "out_of_stamina": 6,
                "blocked": 0,
                "armor": 80,
            },
            "opponent": {"dps": 20.0},
        },
        {
            "event": "match_summary",
            "match_idx": 1,
            "outcome": "LOSS",
            "matches_completed": 1,
            "wins": 0,
        },
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    report = build_reassessment_report(log_path, stop_reason="periodic_reassessment_matches(1/1)")
    assert report.matches_completed == 1
    assert report.turns_executed == 2
    assert report.max_trophies == 9
    assert report.zero_buy_rich_turns == 2
    assert report.avg_loss_value_delta == -40.0
    assert report.avg_loss_dps_delta == -10.0
    assert report.avg_loss_oos == 7.0
    assert report.zero_block_loss_pct == 100.0
    assert report.top_loss_bottlenecks == [("economy_deficit", 2)]
    assert any("Shop spending stall" in f for f in report.recommended_fixes)
    assert any("board-value deficit" in f for f in report.recommended_fixes)
    assert any("Stamina starvation" in f for f in report.recommended_fixes)
    assert any("Low Shield coverage" in f for f in report.recommended_fixes)

    summary = report.format_summary()
    assert "[REASSESSMENT]" in summary
    assert "max_trophies=9" in summary

    saved = save_reassessment_report(report, tmp_path / "out" / "reassessment_report.json")
    assert saved.exists()
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["zero_buy_rich_turns"] == 2


def test_reassessment_extracts_post_game_stats_and_win_trophies_without_round_emails(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "run_post_game.jsonl"
    records = [
        {"event": "live_start", "hero": "ronan", "bot_version": "0.9.2"},
        {
            "event": "battle_log_assessment",
            "match_idx": 1,
            "round_num": 1,
            "outcome": "WIN",
            "primary_bottleneck": "dominant_win",
            "player": {"dps": 18.0, "armor": 120, "blocked": 90, "health_healed": 40},
            "opponent": {"dps": 11.0},
        },
        {
            "event": "battle_log_assessment",
            "match_idx": 1,
            "round_num": 15,
            "outcome": "LOSS",
            "is_match_end": True,
            "primary_bottleneck": "buff_debuff_gap",
            "player": {
                "dps": 24.4,
                "damage_dealt": 1136,
                "items_value": 188,
                "items_value_delta": -11,
                "armor": 635,
                "blocked": 638,
                "health_healed": 241,
                "buffs_gained": 78,
                "debuffs_inflicted": 47,
                "out_of_stamina": 0,
                "miss_rate": 0.08,
            },
            "opponent": {
                "dps": 36.8,
                "items_value": 199,
                "buffs_gained": 140,
                "debuffs_inflicted": 95,
            },
        },
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    report = build_reassessment_report(log_path, stop_reason="test")
    assert report.bot_version == "0.9.2"
    assert report.max_trophies == 1
    assert report.trophies_by_match == {"m1": 1}
    assert report.avg_loss_heal == 241.0
    assert report.avg_loss_buff_delta == -62.0
    assert report.avg_loss_debuff_delta == -48.0
    assert len(report.post_game_matches) == 1
    pm = report.post_game_matches[0]
    assert pm["is_match_end"] is True
    assert pm["trophies"] == 1
    assert pm["armor"] == 635
    assert "Post-game stats (final round via Fight Statistics button):" in report.format_summary()
