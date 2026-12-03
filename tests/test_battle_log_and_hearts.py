"""Unit tests for post-battle Fight Statistics assessment and Get 1 Heart automation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.runner import _handle_unknown_screen
from backpack_brawl_bot.models import load_catalog
from backpack_brawl_bot.sim.telemetry import calibrate_from_live_runs
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    CombatSideStats,
    OcrBox,
    TemplateLibrary,
    assess_battle_log,
    capture_and_assess_battle_log,
    detect_extra_heart_offer,
    load_calibration,
    parse_fight_statistics_boxes,
)


def _box(text: str, cx: int, cy: int, score: float = 0.99) -> OcrBox:
    return OcrBox(text=text, score=score, x=cx - 20, y=cy - 10, w=40, h=20)


def _sample_player_log_boxes() -> list[OcrBox]:
    """Exact OCR boxes captured live from Fight Statistics on emulator-5554 (720x1600)."""
    return [
        _box("Fight statistics", 360, 71),
        _box("[DG] Kergimity Schm...", 179, 192),
        _box("iAmTheRealDeeD...", 562, 190),
        _box("Damage dealt: 161", 163, 302),
        _box("Total hits: 22", 463, 299),
        _box("Biggest hit: 8", 134, 339),
        _box("Total critical hits: 2", 495, 336),
        _box("Buffs gained: 42", 149, 375),
        _box("Total missed hits: 10", 483, 373),
        _box("Debuffs inflicted: 19", 169, 411),
        _box("Total out of stamina: 6", 494, 411),
        _box("Items value: 109", 152, 449),
        _box("(-64)", 294, 450),
        _box("Damage", 153, 680),
        _box("161", 489, 678),
        _box("Blocked", 153, 742),
        _box("33", 489, 742),
        _box("Armor", 143, 807),
        _box("69", 489, 806),
        _box("Health", 144, 869),
        _box("76", 489, 869),
        _box("Overheal", 158, 932),
        _box("7", 489, 932),
        _box("Hits", 125, 1060),
        _box("22", 489, 1060),
        _box("Critical Hits", 179, 1124),
        _box("2", 489, 1123),
        _box("Missed", 146, 1186),
        _box("10", 489, 1188),
        _box("Out of Stamina", 199, 1314),
        _box("6", 490, 1315),
        _box("20.0s", 633, 1536),
    ]


def _sample_opponent_log_boxes() -> list[OcrBox]:
    return [
        _box("Fight statistics", 360, 71),
        _box("[DG] Kergimity Schm...", 179, 192),
        _box("iAmTheRealDeeD...", 563, 190),
        _box("Damage dealt: 649", 162, 302),
        _box("Total hits: 29", 463, 299),
        _box("Biggest hit: 65", 140, 339),
        _box("Total critical hits: 5", 494, 336),
        _box("Buffs gained: 85", 149, 375),
        _box("Total missed hits: 8", 477, 375),
        _box("Debuffs inflicted: 58", 169, 411),
        _box("Total out of stamina: 5", 494, 411),
        _box("Items value: 173", 153, 449),
        _box("(+64)", 297, 450),
        _box("Blocked", 153, 742),
        _box("48", 489, 741),
        _box("Armor", 143, 807),
        _box("91", 489, 806),
        _box("Overheal", 158, 932),
        _box("129", 489, 932),
        _box("20.0s", 633, 1536),
    ]


def test_parse_fight_statistics_and_assess_loss() -> None:
    player = parse_fight_statistics_boxes(_sample_player_log_boxes(), side="player")
    opp = parse_fight_statistics_boxes(_sample_opponent_log_boxes(), side="opponent")

    assert player.player_name.startswith("[DG]")
    assert opp.player_name.startswith("iAmTheRealDeeD")
    assert player.damage_dealt == 161
    assert player.total_hits == 22
    assert player.biggest_hit == 8
    assert player.critical_hits == 2
    assert player.buffs_gained == 42
    assert player.missed_hits == 10
    assert player.debuffs_inflicted == 19
    assert player.out_of_stamina == 6
    assert player.items_value == 109
    assert player.items_value_delta == -64
    assert player.blocked == 33
    assert player.armor == 69
    assert player.health_healed == 76
    assert player.overheal == 7
    assert player.duration_s == 20.0
    assert player.dps == 8.05
    assert opp.damage_dealt == 649
    assert opp.items_value == 173
    assert opp.items_value_delta == 64

    assessment = assess_battle_log("LOSS", player, opp)
    assert assessment.outcome == "LOSS"
    assert assessment.primary_bottleneck in ("low_dps", "economy_deficit", "stamina_starvation")
    joined_flags = " ".join(assessment.severity_flags)
    assert "stamina_starved" in joined_flags
    assert "economy_gap(-64g)" in joined_flags
    assert "high_miss_rate" in joined_flags
    assert "dps_deficit" in joined_flags
    assert "LOSS 20.0s" in assessment.summary_line


def test_assess_dominant_win_and_pure_stamina_starvation() -> None:
    p_win = CombatSideStats(
        damage_dealt=420, total_hits=28, items_value=140, items_value_delta=20, armor=80, duration_s=15.0
    )
    o_win = CombatSideStats(damage_dealt=210, total_hits=16, items_value=120, duration_s=15.0)
    win_res = assess_battle_log("WIN", p_win, o_win)
    assert win_res.primary_bottleneck == "dominant_win"

    p_stam = CombatSideStats(
        damage_dealt=280, total_hits=18, out_of_stamina=10, items_value=130, items_value_delta=0, armor=100, duration_s=18.0
    )
    o_stam = CombatSideStats(damage_dealt=310, total_hits=24, items_value=130, duration_s=18.0)
    stam_res = assess_battle_log("LOSS", p_stam, o_stam)
    assert stam_res.primary_bottleneck == "stamina_starvation"


def test_capture_and_assess_battle_log_click_sequence() -> None:
    cal = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    ctrl = DryRunController(frames=[frame, frame, frame], resolution=(720, 1600))

    class _SeqOcr:
        def __init__(self) -> None:
            self.calls = 0

        def detect_boxes(self, image: np.ndarray) -> list[OcrBox]:
            del image
            self.calls += 1
            if self.calls == 1:
                return _sample_player_log_boxes()
            return _sample_opponent_log_boxes()

        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_SeqOcr())
    assessment, gestures = capture_and_assess_battle_log(
        ctrl, rec, frame, cal, outcome="LOSS", capture_opponent=True, settle_delay_s=0.0
    )
    assert assessment is not None
    assert gestures == 3
    assert assessment.player.damage_dealt == 161
    assert assessment.opponent is not None and assessment.opponent.damage_dealt == 649
    clicks = [g for g in ctrl.gesture_log if g["op"] == "click"]
    assert len(clicks) == 3
    # Click 1: top-right bar chart, Click 2: right opponent tab, Click 3: top-left back arrow.
    assert clicks[0]["x"] > 600 and clicks[0]["y"] < 150
    assert clicks[1]["x"] > 400 and 120 < clicks[1]["y"] < 260
    assert clicks[2]["x"] < 120 and clicks[2]["y"] < 150


def test_extra_heart_button_revives_before_finish_and_stops_at_zero_uses() -> None:
    cal = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    def _run_boxes(boxes: list[OcrBox], allow_extra: bool = True) -> tuple[str, bool, list[dict]]:
        class _FixedOcr:
            def detect_boxes(self, image: np.ndarray) -> list[OcrBox]:
                del image
                return boxes

            def __call__(self, crop: np.ndarray) -> str:
                del crop
                return ""

        ctrl = DryRunController(frames=[frame], resolution=(720, 1600))
        rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_FixedOcr())
        act, is_end, _ = _handle_unknown_screen(
            frame, rec, ctrl, idle_polls=1, hero="ronan", allow_extra_heart=allow_extra
        )
        return act, is_end, ctrl.gesture_log

    # 1. Defeat! + Finish + Get1 (Uses: 2/2) -> MUST tap Get1 (NOT Finish!) and is_match_end=False.
    finish_with_hearts = [
        _box("Defeat!", 360, 370),
        _box("Get1", 186, 1353),
        _box("Uses: 2/2", 210, 1429),
        _box("Finish", 509, 1354),
    ]
    hb, uses = detect_extra_heart_offer(finish_with_hearts)
    assert hb is not None and uses == 2
    act1, end1, log1 = _run_boxes(finish_with_hearts, allow_extra=False)
    assert act1 == "extra_heart:uses_2"
    assert end1 is False
    assert log1[0]["x"] == 186 and log1[0]["y"] == 1353

    # 2. Defeat! + Next fight + Get1 (Uses: 1/2) -> taps Get1 when allow_extra=True, else Next fight.
    next_with_heart = [
        _box("Defeat!", 360, 370),
        _box("Get1", 186, 1353),
        _box("Uses: 1/2", 210, 1429),
        _box("Next fight", 509, 1354),
    ]
    act2, end2, _ = _run_boxes(next_with_heart, allow_extra=True)
    assert act2 == "extra_heart:uses_1" and end2 is False
    act2b, end2b, log2b = _run_boxes(next_with_heart, allow_extra=False)
    assert act2b == "ocr_tap:Next fight" and end2b is False
    assert log2b[0]["x"] == 509

    # 3. Defeat! + Finish + Get1 (Uses: 0/2) -> exhausted! Taps Finish and is_match_end=True.
    finish_no_hearts = [
        _box("Defeat!", 360, 370),
        _box("Get1", 186, 1353),
        _box("Uses: 0/2", 210, 1429),
        _box("Finish", 509, 1354),
    ]
    act3, end3, log3 = _run_boxes(finish_no_hearts, allow_extra=True)
    assert act3 == "ocr_tap:Finish" and end3 is True
    assert log3[0]["x"] == 509

    # 4. Victory! + Next fight + Get1 (Uses: 1/2) -> also refills missing heart when offered!
    victory_with_heart = [
        _box("Victory!", 360, 370),
        _box("Get1", 186, 1353),
        _box("Uses: 1/2", 210, 1429),
        _box("Next fight", 509, 1354),
    ]
    act4, end4, log4 = _run_boxes(victory_with_heart, allow_extra=True)
    assert act4 == "extra_heart:uses_1" and end4 is False
    assert log4[0]["x"] == 186

    # 5. OCR glyph variants ('Get 1', 'Get1', 'Get l', 'Get I') and banner-less Finish screen
    for variant in ("Get 1", "Get1", "Get l", "Get I"):
        variant_boxes = [
            _box(variant, 186, 1353),
            _box("Uses: 2/2", 210, 1429),
            _box("Finish", 509, 1354),
        ]
        vhb, vuses = detect_extra_heart_offer(variant_boxes)
        assert vhb is not None and vuses == 2
        v_act, v_end, v_log = _run_boxes(variant_boxes, allow_extra=True)
        assert v_act == "extra_heart:uses_2" and v_end is False
        assert v_log[0]["x"] == 186 and v_log[0]["y"] == 1353


def test_runner_drains_both_free_hearts_on_match_end_and_unknown(tmp_path: Path) -> None:
    """BotRunner must drain BOTH free hearts (2/2 -> 1/2 -> 0/2) on MATCH_END and UNKNOWN."""
    from backpack_brawl_bot.automation.runner import BotRunner
    from backpack_brawl_bot.vision.recognizer import ScreenState

    cal = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    # Sequence on MATCH_END:
    # poll 1: MATCH_END with Defeat!, Get 1, Uses: 2/2, Finish -> opens stats (fails fast), then taps Get 1
    # poll 2: MATCH_END with Defeat!, Get 1, Uses: 1/2, Next fight -> taps Get 1 a 2nd time (same battle!)
    # poll 3: MATCH_END with Defeat!, Uses: 0/2, Finish -> now ends the match cleanly
    boxes_seq = [
        [_box("Defeat!", 360, 370), _box("Get 1", 186, 1353), _box("Uses: 2/2", 210, 1429), _box("Finish", 509, 1354)],
        # During battle-log capture attempt (not Fight statistics -> returns None without changing boxes)
        [_box("Defeat!", 360, 370), _box("Get 1", 186, 1353), _box("Uses: 2/2", 210, 1429), _box("Finish", 509, 1354)],
        [_box("Defeat!", 360, 370), _box("Get 1", 186, 1353), _box("Uses: 2/2", 210, 1429), _box("Finish", 509, 1354)],
        # Poll 2: 1/2 remaining on same screen
        [_box("Defeat!", 360, 370), _box("Get 1", 186, 1353), _box("Uses: 1/2", 210, 1429), _box("Next fight", 509, 1354)],
        # Poll 3: 0/2 remaining -> allowed to finish match
        [_box("Defeat!", 360, 370), _box("Get 1", 186, 1353), _box("Uses: 0/2", 210, 1429), _box("Finish", 509, 1354)],
    ]

    class _SeqMatchEndOcr:
        def __init__(self) -> None:
            self.idx = 0

        def detect_boxes(self, image: np.ndarray) -> list[OcrBox]:
            del image
            out = boxes_seq[min(self.idx, len(boxes_seq) - 1)]
            self.idx += 1
            return out

        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

    class _MatchEndRecognizer(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.MATCH_END, 0.99

    rec = _MatchEndRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_SeqMatchEndOcr())
    ctrl = DryRunController(frames=[frame] * 10, resolution=(720, 1600))
    runner = BotRunner(catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path)
    result = runner.run_live(
        controller=ctrl,
        max_matches=1,
        max_turns=10,
        poll_delay_s=0.0,
        hero="ronan",
        collect_rewards=False,
    )
    assert result.matches_completed == 1
    assert result.log_path is not None
    events = [json.loads(line) for line in result.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    heart_events = [e for e in events if e.get("event") == "extra_heart_used"]
    assert len(heart_events) == 2
    assert [e["uses_before"] for e in heart_events] == [2, 1]
    assert all(e["screen"] == "MATCH_END" for e in heart_events)
    heart_clicks = [g for g in ctrl.gesture_log if g["op"] == "click" and g["x"] == 186 and g["y"] == 1353]
    assert len(heart_clicks) == 2

    # Same-screen 2-heart drain on UNKNOWN (click-driven UI state):
    # Starts at Uses: 2/2 + Finish -> after 1st Get 1 click becomes Uses: 1/2 + Next fight ->
    # MUST still tap Get 1 a 2nd time -> becomes Uses: 0/2 + Next fight -> finally taps Next fight.
    class _StatefulHeartController(DryRunController):
        def __init__(self) -> None:
            super().__init__(frames=[frame] * 12, resolution=(720, 1600))
            self.uses_left = 2

        def click(self, x: int, y: int) -> None:
            super().click(x, y)
            if abs(x - 186) <= 10 and abs(y - 1353) <= 10 and self.uses_left > 0:
                self.uses_left -= 1

    ctrl_u = _StatefulHeartController()

    class _StatefulUnknownOcr:
        def detect_boxes(self, image: np.ndarray) -> list[OcrBox]:
            del image
            btn = "Finish" if ctrl_u.uses_left == 2 else "Next fight"
            return [
                _box("Defeat!", 360, 370),
                _box("Get 1", 186, 1353),
                _box(f"Uses: {ctrl_u.uses_left}/2", 210, 1429),
                _box(btn, 509, 1354),
            ]

        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

    class _UnknownRecognizer(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.UNKNOWN, 0.50

    rec_u = _UnknownRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_StatefulUnknownOcr())
    runner_u = BotRunner(catalog=catalog, calibration=cal, recognizer=rec_u, runs_dir=tmp_path)
    res_u = runner_u.run_live(
        controller=ctrl_u,
        max_matches=1,
        max_turns=10,
        max_idle_polls=1,
        poll_delay_s=0.0,
        hero="ronan",
        collect_rewards=False,
    )
    assert res_u.log_path is not None
    assert ctrl_u.uses_left == 0
    u_events = [json.loads(line) for line in res_u.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    u_hearts = [e for e in u_events if e.get("event") == "extra_heart_used"]
    assert len(u_hearts) == 2
    assert [e["action"] for e in u_hearts] == ["extra_heart:uses_2", "extra_heart:uses_1"]
    u_clicks = [g for g in ctrl_u.gesture_log if g["op"] == "click" and g["x"] == 186 and g["y"] == 1353]
    assert len(u_clicks) == 2
    next_clicks = [g for g in ctrl_u.gesture_log if g["op"] == "click" and g["x"] == 509 and g["y"] == 1354]
    assert len(next_clicks) == 1


def test_telemetry_aggregates_battle_log_assessments_and_extra_hearts(tmp_path: Path) -> None:
    run_file = tmp_path / "run_20261201_000001_000001.jsonl"
    player = parse_fight_statistics_boxes(_sample_player_log_boxes(), side="player")
    opp = parse_fight_statistics_boxes(_sample_opponent_log_boxes(), side="opponent")
    assessment = assess_battle_log("LOSS", player, opp)
    records = [
        {"event": "live_start", "hero": "ronan"},
        {"event": "battle_log_assessment", "match_idx": 1, "round_num": 6, **assessment.to_dict()},
        {"event": "extra_heart_used", "match_idx": 1, "round_num": 6, "action": "extra_heart:uses_2"},
    ]
    run_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    fb = calibrate_from_live_runs(runs_dir=tmp_path, output_path=None, hero="ronan", include_active=True)
    assert fb["extra_hearts_used"] == 1
    blt = fb["battle_log_telemetry"]
    assert blt["battle_logs_assessed"] == 1
    assert blt["avg_player_dps"] == 8.05
    assert blt["avg_opponent_dps"] == 32.45
    assert blt["avg_out_of_stamina"] == 6.0
    assert blt["avg_items_value_delta"] == -64.0
    assert blt["bottleneck_counts"][assessment.primary_bottleneck] == 1
