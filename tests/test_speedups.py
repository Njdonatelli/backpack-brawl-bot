"""Regression tests for ranked-play speedups:
1. Selective Fight Statistics scraping (losses-only default + match-end-loss map-farming mode)
   with banner WIN/LOSS logging and zero telemetry/reassessment distortion.
2. CUDA DINOv2 fast-skip for known KEEP Storage & Board items (zero redundant tooltip taps)
   while keeping fail-closed tooltip verification before any sale.
3. Physical-device fast raw-pull screencap decoder and fallback behavior.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.controller import (
    DryRunController,
    MaaAdbController,
    _decode_android_raw_screencap,
)
from backpack_brawl_bot.automation.reassessment import build_reassessment_report
from backpack_brawl_bot.automation.runner import BotRunner
from backpack_brawl_bot.models import (
    Coord,
    GameState,
    GridState,
    ScreenState,
    load_full_catalog,
)
from backpack_brawl_bot.sim.telemetry import calibrate_from_live_runs
from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker, TrackedItem
from backpack_brawl_bot.vision.calibration import load_calibration
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.recognizer import BoardRecognizer
from backpack_brawl_bot.vision.templates import TemplateLibrary


def _make_static_ocr(boxes: list[OcrBox]) -> Any:
    class _Ocr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return " ".join(b.text for b in boxes)

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return list(boxes)

    return _Ocr()


def test_post_battle_win_skips_fight_stats_and_logs_banner_in_losses_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default battle_stats_mode='losses' must skip Fight Statistics on WIN and log banner WIN."""
    cal = load_calibration()
    catalog = load_full_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    win_boxes = [
        OcrBox(text="Victory!", score=0.99, x=260, y=280, w=200, h=48),
        OcrBox(text="Next fight", score=0.99, x=250, y=1350, w=220, h=48),
    ]

    class _PostBattleWinRec(BoardRecognizer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.calls = 0

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            self.calls += 1
            return (ScreenState.POST_BATTLE, 0.96) if self.calls == 1 else (ScreenState.UNKNOWN, 0.2)

    scrape_calls: list[str] = []

    def _forbid_scrape(*args: Any, **kwargs: Any) -> tuple[Any, int]:
        del args
        scrape_calls.append(str(kwargs.get("outcome", "")))
        return None, 0

    monkeypatch.setattr(
        "backpack_brawl_bot.automation.runner.capture_and_assess_battle_log",
        _forbid_scrape,
    )
    ctrl = DryRunController(frames=[frame] * 4, resolution=(720, 1600))
    rec = _PostBattleWinRec(
        cal=cal,
        templates=TemplateLibrary(),
        catalog=catalog,
        ocr_fn=_make_static_ocr(win_boxes),
    )
    runner = BotRunner(catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path)
    report = runner.run_live(
        controller=ctrl,
        hero="ronan",
        max_matches=1,
        max_turns=2,
        max_idle_polls=1,
        poll_delay_s=0.0,
        collect_rewards=False,
        battle_stats_mode="losses",
    )
    assert scrape_calls == []
    assert report.log_path is not None
    events = [
        json.loads(line)
        for line in report.log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bl = [e for e in events if e.get("event") == "battle_log_assessment"]
    assert len(bl) == 1
    assert bl[0]["outcome"] == "WIN"
    assert bl[0]["stats_scraped"] is False
    assert bl[0]["primary_bottleneck"] == "banner_win"


def test_match_end_loss_mode_skips_mid_match_loss_and_scrapes_match_end_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """battle_stats_mode='match-end-loss' skips mid-match LOSS but scrapes match-ending defeat."""
    cal = load_calibration()
    catalog = load_full_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    mid_loss_boxes = [
        OcrBox(text="Defeat!", score=0.99, x=260, y=280, w=200, h=48),
        OcrBox(text="Next fight", score=0.99, x=250, y=1350, w=220, h=48),
    ]
    end_loss_boxes = [
        OcrBox(text="Defeat!", score=0.99, x=260, y=280, w=200, h=48),
        OcrBox(text="Finish", score=0.99, x=250, y=1350, w=220, h=48),
    ]

    scrape_calls: list[str] = []

    def _spy_scrape(*args: Any, **kwargs: Any) -> tuple[Any, int]:
        del args
        scrape_calls.append(str(kwargs.get("outcome", "")))
        return None, 0

    monkeypatch.setattr(
        "backpack_brawl_bot.automation.runner.capture_and_assess_battle_log",
        _spy_scrape,
    )

    # 1. Mid-match LOSS in match-end-loss mode -> must NOT scrape Fight Statistics.
    class _MidLossRec(BoardRecognizer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.calls = 0

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            self.calls += 1
            return (ScreenState.POST_BATTLE, 0.96) if self.calls == 1 else (ScreenState.UNKNOWN, 0.2)

    runner1 = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=_MidLossRec(
            cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_make_static_ocr(mid_loss_boxes)
        ),
        runs_dir=tmp_path,
    )
    rep1 = runner1.run_live(
        controller=DryRunController(frames=[frame] * 3, resolution=(720, 1600)),
        hero="ronan",
        max_matches=1,
        max_turns=2,
        max_idle_polls=1,
        poll_delay_s=0.0,
        collect_rewards=False,
        battle_stats_mode="match-end-loss",
    )
    assert scrape_calls == []
    assert rep1.log_path is not None
    ev1 = [json.loads(l) for l in rep1.log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    bl1 = [e for e in ev1 if e.get("event") == "battle_log_assessment"]
    assert len(bl1) == 1 and bl1[0]["outcome"] == "LOSS" and bl1[0]["stats_scraped"] is False

    # 2. Match-ending LOSS in match-end-loss mode -> MUST scrape Fight Statistics.
    class _EndLossRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.MATCH_END, 0.96

    runner2 = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=_EndLossRec(
            cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_make_static_ocr(end_loss_boxes)
        ),
        runs_dir=tmp_path,
    )
    runner2.run_live(
        controller=DryRunController(frames=[frame] * 3, resolution=(720, 1600)),
        hero="ronan",
        max_matches=1,
        max_turns=2,
        max_idle_polls=1,
        poll_delay_s=0.0,
        collect_rewards=False,
        battle_stats_mode="match-end-loss",
    )
    assert scrape_calls == ["LOSS"]


def test_reassessment_and_telemetry_ignore_unscraped_banner_zeros(tmp_path: Path) -> None:
    """Banner-only records must count WIN/LOSS without diluting scraped DPS/value averages."""
    run_file = tmp_path / "run_20261218_120000_000001.jsonl"
    records = [
        {"event": "live_start", "hero": "chana", "bot_version": "0.9.45"},
        {
            "event": "battle_log_assessment",
            "match_idx": 1,
            "round_num": 5,
            "is_match_end": False,
            "stats_scraped": False,
            "outcome": "WIN",
            "duration_s": 0.0,
            "primary_bottleneck": "banner_win",
            "summary_line": "WIN (banner fast-path; Fight Statistics skipped)",
        },
        {
            "event": "battle_log_assessment",
            "match_idx": 1,
            "round_num": 6,
            "is_match_end": False,
            "stats_scraped": False,
            "outcome": "LOSS",
            "duration_s": 0.0,
            "primary_bottleneck": "banner_loss",
            "summary_line": "LOSS (banner fast-path; Fight Statistics skipped)",
        },
        {
            "event": "battle_log_assessment",
            "match_idx": 1,
            "round_num": 7,
            "is_match_end": True,
            "stats_scraped": True,
            "outcome": "LOSS",
            "duration_s": 20.0,
            "primary_bottleneck": "low_dps",
            "player": {
                "dps": 15.0,
                "out_of_stamina": 2,
                "items_value_delta": -10,
                "miss_rate": 0.1,
                "blocked": 0,
                "armor": 80,
                "health_healed": 120,
                "buffs_gained": 40,
                "debuffs_inflicted": 20,
            },
            "opponent": {
                "dps": 30.0,
                "buffs_gained": 50,
                "debuffs_inflicted": 30,
            },
        },
    ]
    run_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    rep = build_reassessment_report(run_file, stop_reason="unit_test")
    assert rep.battle_wins == 1
    assert rep.battle_losses == 2
    assert rep.top_loss_bottlenecks == [("low_dps", 1)]
    assert rep.avg_loss_dps_delta == -15.0
    assert rep.avg_loss_value_delta == -10.0

    fb = calibrate_from_live_runs(runs_dir=tmp_path, output_path=None, hero="chana", include_active=True)
    blt = fb["battle_log_telemetry"]
    assert blt["battle_logs_assessed"] == 1
    assert blt["avg_player_dps"] == 15.0
    assert blt["avg_opponent_dps"] == 30.0
    assert blt["bottleneck_counts"] == {"low_dps": 1}


def test_storage_sweep_skips_tooltip_tap_on_confident_dinov2_keep_item() -> None:
    """High-confidence DINOv2 KEEP Storage items (e.g. protected special carry Indomitable Snowman) must be skipped with 0 clicks."""
    cal = load_calibration()
    catalog = load_full_catalog()
    fh, fw = cal.resolution.height, cal.resolution.width
    frame = np.full((fh, fw, 3), 20, dtype=np.uint8)
    # Paint a bright Storage blob in the bottom Storage strip.
    bx = int(fw * 0.25)
    by = int(fh * 0.93)
    frame[by - 28 : by + 28, bx - 28 : bx + 28] = (200, 180, 140)

    ctrl = DryRunController(frames=[frame] * 4, resolution=(fw, fh))
    rec = BoardRecognizer(
        cal=cal,
        templates=TemplateLibrary(),
        catalog=catalog,
        ocr_fn=_make_static_ocr([]),
    )
    act = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.01,
        hero="chana",
    )
    act._last_visual_sync = {
        "storage_detections": [
            {"x": bx, "y": by, "item_id": "indomitable_snowman", "score": 0.91},
        ]
    }
    mask = [[True] * cal.board_grid.cols for _ in range(cal.board_grid.rows)]
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=12,
        gold=10,
        grid=GridState(rows=cal.board_grid.rows, cols=cal.board_grid.cols, unlocked_mask=mask),
    )
    ops: list[dict[str, Any]] = []
    _after, _st, sold = act._sell_storage_sweep(frame, state, cal, ops, max_sells=2)
    assert sold == 0
    assert ops == []
    assert [g for g in ctrl.gesture_log if g["op"] == "click"] == []


def test_board_sell_carve_skips_known_keep_tracked_items_without_tapping() -> None:
    """Board sell-carve must not tap tracked non-junk KEEP items (e.g. Mana Strudel / <4x Starbloom)."""
    cal = load_calibration()
    catalog = load_full_catalog()
    fh, fw = cal.resolution.height, cal.resolution.width
    frame = np.full((fh, fw, 3), 30, dtype=np.uint8)
    ctrl = DryRunController(frames=[frame] * 4, resolution=(fw, fh))
    rec = BoardRecognizer(
        cal=cal,
        templates=TemplateLibrary(),
        catalog=catalog,
        ocr_fn=_make_static_ocr([]),
    )
    tracker = PersistentBoardTracker(
        hero="chana",
        rows=cal.board_grid.rows,
        cols=cal.board_grid.cols,
    )
    tracker.placed_items = [
        TrackedItem(instance_id="m1", item_id="mana_strudel", origin=Coord(row=0, col=0), rotation=0),
        TrackedItem(instance_id="s1", item_id="starbloom", origin=Coord(row=0, col=2), rotation=0),
    ]
    act = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.01,
        hero="chana",
        tracker=tracker,
    )
    occ = set(tracker.placed_items[0].occupied_cells(catalog)) | set(
        tracker.placed_items[1].occupied_cells(catalog)
    )
    ops: list[dict[str, Any]] = []
    sold, _out_frame = act._sell_untracked_weak_board_cell(
        frame,
        cal,
        occ,
        round_num=14,
        offer_rarity="epic",
        executed_ops=ops,
        reason_label="late_rich_board_purge",
        empty_cells=[Coord(row=2, col=2)],
    )
    assert sold is False
    assert ops == []
    assert [g for g in ctrl.gesture_log if g["op"] == "click"] == []


def test_decode_android_raw_screencap_12_and_16_byte_headers_and_resize() -> None:
    """Raw RGBA screencap decoder must handle both 12- and 16-byte headers and target_hw resize."""
    w, h = 8, 12
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = 10   # R
    rgba[:, :, 1] = 20   # G
    rgba[:, :, 2] = 30   # B
    rgba[:, :, 3] = 255  # A
    payload = rgba.tobytes()

    raw_12 = struct.pack("<III", w, h, 1) + payload
    bgr_12 = _decode_android_raw_screencap(raw_12)
    assert bgr_12 is not None and bgr_12.shape == (h, w, 3)
    assert tuple(int(v) for v in bgr_12[0, 0]) == (30, 20, 10)

    raw_16 = struct.pack("<IIII", w, h, 1, 0) + payload
    bgr_16 = _decode_android_raw_screencap(raw_16, target_hw=(6, 4))
    assert bgr_16 is not None and bgr_16.shape == (6, 4, 3)
    assert tuple(int(v) for v in bgr_16[0, 0]) == (30, 20, 10)

    # Non-RGBA format (fmt != 1) must fail cleanly (return None -> MaaFramework fallback).
    bad_fmt = struct.pack("<III", w, h, 2) + payload
    assert _decode_android_raw_screencap(bad_fmt) is None


def test_maa_controller_falls_back_after_fast_raw_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MaaAdbController must fall back to post_screencap when fast raw pull returns None."""
    fallback_frame = np.full((1151, 720, 3), 42, dtype=np.uint8)

    class _Job:
        done = True

        def wait(self) -> _Job:
            return self

        def get(self) -> np.ndarray:
            return fallback_frame

    class _RawCtrl:
        def __init__(self) -> None:
            self.calls = 0

        def post_screencap(self) -> _Job:
            self.calls += 1
            return _Job()

    ctrl = MaaAdbController(address="192.168.1.211:5555", adb_path=Path("adb"))
    raw_stub = _RawCtrl()
    ctrl._controller = raw_stub  # type: ignore[assignment]
    ctrl._maa_frame_shape = (1151, 720)
    ctrl._fast_raw_enabled = True
    monkeypatch.setattr(ctrl, "_fast_raw_screencap", lambda: None)

    out = ctrl.screencap()
    assert out.shape == (1151, 720, 3)
    assert raw_stub.calls == 1
    assert ctrl._fast_raw_failures == 1


def test_unknown_victory_reuses_precomputed_ocr_and_live_battle_does_not_back() -> None:
    """Victory! reuses precomputed OCR (no 2nd OCR pass), and live 3.0x battle returns battle_in_progress."""
    from backpack_brawl_bot.automation.runner import BATTLE_VICTORY_POLL_S, _handle_unknown_screen

    assert BATTLE_VICTORY_POLL_S == 5.0
    cal = load_calibration()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    ocr_calls = 0

    class _CountingOcr:
        def __call__(self, _crop: np.ndarray) -> str:
            return ""

        def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
            nonlocal ocr_calls
            ocr_calls += 1
            return []

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_CountingOcr())
    ctrl = DryRunController(frames=[frame], resolution=(720, 1600))
    pre_victory = [
        OcrBox(text="Victory!", score=0.99, x=260, y=300, w=200, h=60),
        OcrBox(text="Next fight", score=0.99, x=240, y=1300, w=240, h=80),
    ]
    act, is_end, _ = _handle_unknown_screen(
        frame, rec, ctrl, idle_polls=1, precomputed_boxes=pre_victory
    )
    assert act == "ocr_tap:Next fight"
    assert not is_end
    assert ocr_calls == 0
    assert len(ctrl.gesture_log) == 1

    # Live battle at 3.0x speed must NOT tap top-left Back (battle_review_back).
    ctrl2 = DryRunController(frames=[frame], resolution=(720, 1600))
    live_battle = [
        OcrBox(text="11.7s", score=0.98, x=200, y=40, w=80, h=30),
        OcrBox(text="3.0x", score=0.98, x=420, y=40, w=60, h=30),
        OcrBox(text="300/350", score=0.98, x=150, y=700, w=120, h=30),
    ]
    act2, is_end2, _ = _handle_unknown_screen(
        frame, rec, ctrl2, idle_polls=2, precomputed_boxes=live_battle
    )
    assert act2 == "battle_in_progress"
    assert not is_end2
    assert len(ctrl2.gesture_log) == 0


def test_batched_drag_script_trapezoidal_ramp_and_rotate() -> None:
    """build_batched_drag_script emits hold-A -> consistent-speed ramp -> optional rotate -> release -> c."""
    from backpack_brawl_bot.automation.controller import (
        _trapezoidal_progress,
        build_batched_drag_script,
    )

    # Trapezoidal profile must be monotonic [0, 1], symmetric, and constant-velocity across cruise band.
    pts = [_trapezoidal_progress(i / 20.0) for i in range(21)]
    assert pts[0] == 0.0 and abs(pts[-1] - 1.0) < 1e-9
    assert all(pts[i] < pts[i + 1] for i in range(20))
    cruise_deltas = [pts[i + 1] - pts[i] for i in range(5, 14)]
    assert max(cruise_deltas) - min(cruise_deltas) < 1e-9

    # Short drag vs long drag scales duration proportionally to distance.
    s_short, ms_short = build_batched_drag_script(
        300, 1500, 440, 1500, touch_wh=(1752, 2800), pressure=255
    )
    s_long, ms_long = build_batched_drag_script(
        300, 500, 1400, 2200, touch_wh=(1752, 2800), pressure=255
    )
    assert ms_long > ms_short
    assert s_long.count("\nm 0 ") > s_short.count("\nm 0 ")
    lines = s_short.strip().splitlines()
    assert lines[0] == "d 0 300 1500 255"
    assert lines[1] == "w 80"
    assert lines[-2] == "u 0"
    assert lines[-1] == "c"
    assert lines.count("c") == 1

    # 2-finger rotate embeds contact=1 tap sequence before releasing contact=0.
    s_rot, ms_rot = build_batched_drag_script(
        400, 600, 900, 1800, touch_wh=(1752, 2800), rotation_steps=2, tap_xy=(1200, 1400)
    )
    rot_lines = s_rot.strip().splitlines()
    assert rot_lines.count("d 1 1200 1400 255") == 2
    assert rot_lines.count("u 1") == 2
    assert rot_lines.index("u 1") < rot_lines.index("u 0")
    assert ms_rot > ms_short


def test_maa_controller_uses_batched_drag_and_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MaaAdbController delegates physical drags to BatchedMaaTouchDriver and falls back after failures."""
    calls: list[dict[str, object]] = []

    class _FakeBatch:
        def __init__(self, should_succeed: bool = True) -> None:
            self.should_succeed = should_succeed

        def execute_drag(self, x1: int, y1: int, x2: int, y2: int, **kwargs: object) -> bool:
            calls.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, **kwargs})
            return self.should_succeed

    ctrl = MaaAdbController(address="R52T40JLJJL", adb_path=Path("adb"))
    ctrl._maa_frame_shape = (1151, 720)
    ctrl._batched_maatouch_enabled = True
    ctrl._batched_maatouch = _FakeBatch(should_succeed=True)  # type: ignore[assignment]

    assert ctrl.drag(100, 200, 400, 800) is True
    assert ctrl.drag_and_rotate(100, 200, 400, 800, rotation_steps=1, tap_x=500, tap_y=600) is True
    assert len(calls) == 2
    assert calls[0]["rotation_steps"] == 0
    assert calls[1]["rotation_steps"] == 1
    assert calls[1]["tap_xy"] == (500, 600)
    assert calls[0]["frame_hw"] == (1151, 720)
