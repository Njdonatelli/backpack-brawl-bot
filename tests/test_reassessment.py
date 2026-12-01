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
