"""Regression tests for Phase 1 runner/vision/calibration fixes & Phase 3 coordinate audit."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.runner import (
    BotRunner,
    _detect_rolled_shop_hero,
    _handle_unknown_screen,
    _infer_shop_round_num,
    _play_area_xy,
    _read_shop_trophies,
)
from backpack_brawl_bot.automation.thought_feed import VALID_TAGS, ThoughtFeed
from backpack_brawl_bot.models import (
    Coord,
    PlacedItem,
    ScreenState,
    load_catalog,
    load_full_catalog,
)
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    OcrBox,
    TemplateLibrary,
    load_calibration,
)
from backpack_brawl_bot.vision.battle_log import (
    ItemCombatStat,
    _chevron_x_for_frame,
    _expand_collapsed_items_if_needed,
    _is_left_tab_confirmed,
    _is_right_tab_active,
)


def _box(text: str, cx: int, cy: int, w: int = 80, h: int = 40, score: float = 0.99) -> OcrBox:
    return OcrBox(text=text, score=score, x=cx - w // 2, y=cy - h // 2, w=w, h=h)


# ---------------------------------------------------------------------------
# 1. Calibration 1752x2800 HUD trophy ROI, _read_shop_trophies, R1 inference
# ---------------------------------------------------------------------------


def test_calibration_1752x2800_trophies_roi_widened() -> None:
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    roi = cal.hud_rois["trophies"]
    assert (roi.x, roi.y, roi.width, roi.height) == (730, 130, 125, 105)


def test_read_shop_trophies_uses_calibrated_roi_on_1752x2800_not_lives() -> None:
    cal_1752 = load_calibration(Path("config/calibration_1752x2800.yaml"))
    frame = np.zeros((2800, 1752, 3), dtype=np.uint8)
    # Paint a marker in the Lives region (old raw fw*0.389=681..725 overlapped Lives!)
    # and a distinct marker strictly inside cal.hud_rois["trophies"] (x=730..855, y=130..235).
    frame[135:230, 681:725] = (0, 0, 255)
    frame[130:235, 730:855] = (0, 255, 0)

    seen_shapes: list[tuple[int, int]] = []

    def _mock_ocr(crop: np.ndarray) -> str:
        seen_shapes.append((int(crop.shape[0]), int(crop.shape[1])))
        # If crop includes red Lives pixels, simulate the historical Lives=5 misread!
        if int(crop[:, :, 2].max()) > 200:
            return "5"
        if int(crop[:, :, 1].max()) > 200:
            return "0"
        return ""

    rec = BoardRecognizer(cal=cal_1752, templates=TemplateLibrary(), ocr_fn=_mock_ocr)
    assert _read_shop_trophies(frame, rec) == 0
    assert seen_shapes == [(105, 125)]

    # Verify clean scaling when frame resolution differs from cal reference (half-scale 876x1400).
    half_frame = np.zeros((1400, 876, 3), dtype=np.uint8)
    half_frame[65:118, 365:428] = (0, 255, 0)
    assert _read_shop_trophies(half_frame, rec) == 0
    assert seen_shapes[-1] == (52, 62)

    # Safe fallback when calibration lacks hud_rois["trophies"] still avoids Lives overlap via play-area.
    cal_no_trophies = cal_1752.model_copy(update={"hud_rois": {}})
    rec_fb = BoardRecognizer(cal=cal_no_trophies, templates=TemplateLibrary(), ocr_fn=_mock_ocr)
    assert _read_shop_trophies(frame, rec_fb) == 0


def test_infer_shop_round_num_keeps_fresh_r1_boards_at_round_1() -> None:
    # Fresh starting boards (shop_trophies is 0 or None, cur_shop_unlocked < 28) ALWAYS stay round 1.
    assert _infer_shop_round_num(1, cur_shop_unlocked=14, shop_trophies=0, poll_delay_s=2.0) == 1
    assert _infer_shop_round_num(1, cur_shop_unlocked=18, shop_trophies=None, poll_delay_s=2.0) == 1
    assert _infer_shop_round_num(1, cur_shop_unlocked=27, shop_trophies=0, poll_delay_s=2.0) == 1

    # Even if trophy OCR glitches on an unexpanded starting board (<20 cells), stay round 1.
    assert _infer_shop_round_num(1, cur_shop_unlocked=16, shop_trophies=5, poll_delay_s=2.0) == 1

    # Fresh match entered via HERO_SELECT stays round 1 unconditionally.
    assert (
        _infer_shop_round_num(
            1,
            cur_shop_unlocked=24,
            shop_trophies=5,
            poll_delay_s=2.0,
            fresh_match_started=True,
        )
        == 1
    )

    # Mid-run resume on expanded late-game board infers round properly.
    assert _infer_shop_round_num(1, cur_shop_unlocked=38, shop_trophies=None, poll_delay_s=2.0) == 10
    assert _infer_shop_round_num(1, cur_shop_unlocked=24, shop_trophies=5, poll_delay_s=2.0) == 6
    # Non-R1 turns are never mutated.
    assert _infer_shop_round_num(4, cur_shop_unlocked=38, shop_trophies=8, poll_delay_s=2.0) == 4


# ---------------------------------------------------------------------------
# 2. DINOv2 _detect_rolled_shop_hero signature, feed.hero, ThoughtFeed SWAP
# ---------------------------------------------------------------------------


def test_detect_rolled_shop_hero_passes_obb_detector_and_logs_type_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_full_catalog()
    frame = np.zeros((2800, 1752, 3), dtype=np.uint8)
    mask = [[False] * 9 for _ in range(6)]

    # Pick a real hero-exclusive item from the loaded catalog.
    hero_item_id, expected_hero = next(
        (iid, idef.hero.strip().lower())
        for iid, idef in catalog.items.items()
        if idef.hero and idef.hero.strip().lower() not in ("shared", "neutral")
    )

    received_args: list[tuple[Any, ...]] = []
    fake_obb = object()

    class _RealSigMatcher:
        def recognize_board_and_storage(
            self,
            img: np.ndarray,
            c: Any,
            unlocked_mask: list[list[bool]],
            obb_detector: Any,
        ) -> tuple[list[PlacedItem], list[str], dict[str, object]]:
            received_args.append((img, c, unlocked_mask, obb_detector))
            return (
                [
                    PlacedItem(
                        instance_id="p1",
                        item_id=hero_item_id,
                        origin=Coord(row=2, col=4),
                        rotation=0,
                    )
                ],
                [],
                {"board_count": 1, "storage_count": 0},
            )

    # Guard: when obb_detector is None, matcher must NOT be invoked.
    h_none, _src_none = _detect_rolled_shop_hero(
        frame, cal, catalog, dinov2_matcher=_RealSigMatcher(), unlocked_mask=mask, obb_detector=None
    )
    assert received_args == []
    assert h_none is None

    # Valid call: passes positional obb_detector cleanly and resolves hero.
    hero, src = _detect_rolled_shop_hero(
        frame,
        cal,
        catalog,
        dinov2_matcher=_RealSigMatcher(),
        unlocked_mask=mask,
        obb_detector=fake_obb,
    )
    assert hero == expected_hero
    assert src.startswith("dinov2_hero_item(votes=")
    assert len(received_args) == 1
    assert received_args[0][3] is fake_obb

    # Never swallow TypeError silently: must log a warning.
    class _TypeErrorMatcher:
        def recognize_board_and_storage(self, *_args: Any, **_kwargs: Any) -> Any:
            raise TypeError("unexpected signature mismatch")

    with caplog.at_level(logging.WARNING, logger="backpack_brawl_bot.automation.runner"):
        _detect_rolled_shop_hero(
            frame,
            cal,
            catalog,
            dinov2_matcher=_TypeErrorMatcher(),
            unlocked_mask=mask,
            obb_detector=fake_obb,
        )
    assert any("TypeError" in rec.message or "signature mismatch" in rec.message for rec in caplog.records)


def test_thought_feed_accepts_swap_tag_and_hero_attribute(tmp_path: Path) -> None:
    assert "SWAP" in VALID_TAGS
    feed_path = tmp_path / "thoughts.jsonl"
    feed = ThoughtFeed(path=feed_path, hero="ronan", bot_version="0.9.45")
    rec = feed.emit("SWAP", "Swapped Wooden Sword -> Spiked Shield (+8.4 EV)")
    assert rec is not None
    assert rec["tag"] == "SWAP"
    assert rec["hero"] == "ronan"

    # Confirm public attribute is `hero` (matching runner.py update).
    feed.hero = "chana"
    rec2 = feed.emit("SESSION", "Random Hero resolved -> Chana")
    assert rec2 is not None
    assert rec2["hero"] == "chana"


def test_random_hero_mode_updates_feed_hero_in_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_full_catalog()
    frame = np.zeros((2800, 1752, 3), dtype=np.uint8)

    hero_item_id, expected_hero = next(
        (iid, idef.hero.strip().lower())
        for iid, idef in catalog.items.items()
        if idef.hero and idef.hero.strip().lower() not in ("shared", "neutral", "ronan")
    )

    class _FakeMatcher:
        def recognize_board_and_storage(
            self,
            img: np.ndarray,
            c: Any,
            unlocked_mask: list[list[bool]],
            obb_detector: Any,
        ) -> tuple[list[PlacedItem], list[str], dict[str, object]]:
            del img, c, unlocked_mask
            assert obb_detector is not None
            return (
                [
                    PlacedItem(
                        instance_id="p1",
                        item_id=hero_item_id,
                        origin=Coord(row=2, col=4),
                        rotation=0,
                    )
                ],
                [],
                {},
            )

    class _FakeShopAction:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self._dinov2_matcher = _FakeMatcher()
            self._obb_detector = object()
            self.last_prefight_frame = None
            self.hero = "ronan"

        def set_hero(self, h: str) -> None:
            self.hero = h

        def set_tracker(self, tracker: Any) -> None:
            del tracker

        def execute_turn(self, state: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "screen": "SHOP",
                "round_num": state.round_num,
                "gold": 0,
                "buys": 0,
                "sells": 0,
                "rerolls": 0,
                "ops_count": 1,
                "unlocked_cells": 14,
                "occupied_cells": 4,
                "storage_blobs": 0,
                "bought_names": [],
            }

    class _ShopRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.SHOP, 0.99

    monkeypatch.setattr(
        "backpack_brawl_bot.automation.runner.BackpackShopTurnAction", _FakeShopAction
    )
    feed = ThoughtFeed(path=tmp_path / "live_thoughts.jsonl", enabled=True, hero="random")
    ctrl = DryRunController(frames=[frame] * 4, resolution=(1752, 2800))
    rec = _ShopRec(cal=cal, templates=TemplateLibrary(), catalog=catalog)
    runner = BotRunner(catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path)
    runner.run_live(
        controller=ctrl,
        hero="random",
        max_matches=1,
        max_turns=1,
        poll_delay_s=0.0,
        collect_rewards=False,
        thought_feed=feed,
    )
    assert feed.hero == expected_hero
    events = [
        json.loads(line)
        for line in (tmp_path / "live_thoughts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    resolved_ev = next(e for e in events if "Random Hero resolved" in e.get("msg", ""))
    assert resolved_ev["hero"] == expected_hero


# ---------------------------------------------------------------------------
# 3. HOME match-completion trigger honoring match_end_seen + home_txt logging
# ---------------------------------------------------------------------------


def test_home_match_completion_honors_match_end_seen_without_play_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_catalog()
    # Use distinct frame values so _recognize_game_state's extra classify_screen call never shifts state.
    shop_frame = np.full((2800, 1752, 3), 20, dtype=np.uint8)
    end_frame = np.full((2800, 1752, 3), 60, dtype=np.uint8)
    home_frame = np.full((2800, 1752, 3), 100, dtype=np.uint8)

    class _FrameRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            val = int(image[0, 0, 0])
            if val == 20:
                return ScreenState.SHOP, 0.99
            if val == 60:
                return ScreenState.UNKNOWN, 0.50
            return ScreenState.HOME, 0.99

    class _FrameOcr:
        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return "0"

        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del offset_xy
            val = int(image[0, 0, 0])
            if val == 20:
                return []
            if val == 60:
                return [
                    _box("Defeat!", 876, 500),
                    _box("Finish", 876, 2350),
                ]
            # HOME screen where OCR missed "Play".
            return [
                _box("Ranked", 876, 1750),
                _box("Chests", 350, 400),
                _box("Quests", 1400, 400),
            ]

    class _NoopShopAction:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.last_prefight_frame = None

        def set_hero(self, h: str) -> None:
            del h

        def set_tracker(self, tracker: Any) -> None:
            del tracker

        def record_battle_assessment(self, data: Any) -> None:
            del data

        def execute_turn(self, state: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "screen": "SHOP",
                "round_num": state.round_num,
                "gold": 0,
                "buys": 0,
                "sells": 0,
                "rerolls": 0,
                "ops_count": 1,
                "unlocked_cells": 14,
                "occupied_cells": 4,
                "storage_blobs": 0,
                "bought_names": [],
            }

    monkeypatch.setattr(
        "backpack_brawl_bot.automation.runner.BackpackShopTurnAction", _NoopShopAction
    )
    # end_frame appears 3x so capture_and_assess_battle_log open retries stay on end_frame before HOME.
    ctrl = DryRunController(
        frames=[shop_frame, end_frame, end_frame, end_frame, home_frame, home_frame],
        resolution=(1752, 2800),
    )
    rec = _FrameRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_FrameOcr())
    runner = BotRunner(catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path)
    report = runner.run_live(
        controller=ctrl,
        hero="ronan",
        max_matches=1,
        max_turns=10,
        poll_delay_s=0.0,
        collect_rewards=False,
        battle_stats_mode="match_end_loss",
    )

    assert report.matches_completed == 1
    assert report.stop_reason == "max_matches_reached(1)"

    records = [
        json.loads(line)
        for line in report.log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    home_checks = [r for r in records if r.get("event") == "home_match_check"]
    assert len(home_checks) == 1
    assert home_checks[0]["match_end_seen"] is True
    assert home_checks[0]["has_play_btn"] is False
    assert home_checks[0]["completed"] is True
    assert "ranked" in home_checks[0]["home_txt"]

    summaries = [r for r in records if r.get("event") == "match_summary"]
    assert len(summaries) == 1
    assert summaries[0]["matches_completed"] == 1

    # Must NOT have tapped play_ranked on HOME to start Match 2.
    play_ranked_logs = [r for r in records if r.get("screen") == "HOME" and r.get("action") == "play_ranked"]
    assert play_ranked_logs == []


def test_home_with_continue_and_no_match_end_seen_resumes_instead_of_ending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_catalog()
    frame = np.zeros((2800, 1752, 3), dtype=np.uint8)
    screens = [ScreenState.SHOP, ScreenState.HOME]

    class _SeqRec(BoardRecognizer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.idx = 0

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            sc = screens[min(self.idx, len(screens) - 1)]
            self.idx += 1
            return sc, 0.99

    class _ContinueOcr:
        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return "0"

        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            if rec.idx == 1:
                return []
            return [_box("Continue", 876, 1780), _box("Play", 876, 1950)]

    class _NoopShopAction:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.last_prefight_frame = None

        def execute_turn(self, state: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "screen": "SHOP",
                "round_num": state.round_num,
                "gold": 0,
                "buys": 0,
                "sells": 0,
                "rerolls": 0,
                "ops_count": 1,
                "unlocked_cells": 14,
                "occupied_cells": 4,
                "storage_blobs": 0,
                "bought_names": [],
            }

    monkeypatch.setattr(
        "backpack_brawl_bot.automation.runner.BackpackShopTurnAction", _NoopShopAction
    )
    ctrl = DryRunController(frames=[frame] * 5, resolution=(1752, 2800))
    rec = _SeqRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_ContinueOcr())
    runner = BotRunner(catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path)
    report = runner.run_live(
        controller=ctrl,
        hero="ronan",
        max_matches=1,
        max_turns=5,
        max_idle_polls=1,
        poll_delay_s=0.0,
        collect_rewards=False,
    )
    assert report.matches_completed == 0
    records = [
        json.loads(line)
        for line in report.log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    home_checks = [r for r in records if r.get("event") == "home_match_check"]
    assert len(home_checks) == 1
    assert home_checks[0]["completed"] is False
    assert home_checks[0]["has_continue"] is True
    assert "continue" in home_checks[0]["home_txt"]


# ---------------------------------------------------------------------------
# 4. battle_log.py Fight Statistics chevron & tab luminance on 1752x2800 & 9:20
# ---------------------------------------------------------------------------


def test_battle_log_chevron_and_tab_luminance_on_1752x2800_and_9_20(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.vision.battle_log.time.sleep", lambda _s: None)
    cal_1752 = load_calibration(Path("config/calibration_1752x2800.yaml"))
    cal_1080 = load_calibration(Path("config/calibration_1080x2400.yaml"))

    # 9:20 exact preservation.
    assert _chevron_x_for_frame(1080, 2400, cal_1080) == 945
    assert _chevron_x_for_frame(720, 1600, cal_1080.scale_to(1600, 720)) == 630

    # 1752x2800: must land strictly inside battle_log_opp_tab (899..1459), NOT wood border (1533).
    opp_tab = cal_1752.buttons["battle_log_opp_tab"]
    cx_1752 = _chevron_x_for_frame(1752, 2800, cal_1752)
    assert opp_tab.x < cx_1752 < opp_tab.x + opp_tab.width
    assert cx_1752 < 1459
    assert _chevron_x_for_frame(1752, 2800, None) == cx_1752

    # Tab luminance on 1752x2800 ignores bright outer wood borders (x < 231 and x > 1519).
    y0, y1 = int(2800 * 0.092), int(2800 * 0.112)
    opp_active_frame = np.full((2800, 1752, 3), 40, dtype=np.uint8)
    # Paint bright left wood border (would fool raw fw*0.05..0.45 if wood border were sampled!).
    opp_active_frame[y0:y1, 0:260] = 255
    # Paint Right (Opponent) tab brighter than Left (Player) tab.
    opp_active_frame[y0:y1, 899:1459] = 160
    opp_active_frame[y0:y1, 293:853] = 70
    assert _is_right_tab_active(opp_active_frame, cal=cal_1752) is True
    assert _is_left_tab_confirmed(opp_active_frame, cal=cal_1752) is False

    player_active_frame = np.full((2800, 1752, 3), 40, dtype=np.uint8)
    # Paint bright right wood border and bright Left (Player) tab.
    player_active_frame[y0:y1, 1490:1752] = 255
    player_active_frame[y0:y1, 293:853] = 160
    player_active_frame[y0:y1, 899:1459] = 70
    assert _is_left_tab_confirmed(player_active_frame, cal=cal_1752) is True
    assert _is_right_tab_active(player_active_frame, cal=cal_1752) is False

    # End-to-end _expand_collapsed_items_if_needed taps calibrated chevron X on 1752x2800.
    items_frame = np.zeros((2800, 1752, 3), dtype=np.uint8)
    collapsed_boxes = [
        _box("★ Items", 460, 1020),
        _box("Type", 420, 1140),
        _box("Amount", 1120, 1140),
        _box("Spiked Shield", 480, 1260),
    ]
    expanded_boxes = collapsed_boxes + [
        _box("Blocked", 460, 1340),
        _box("42", 1120, 1340),
    ]
    ctrl = DryRunController(frames=[items_frame, items_frame], resolution=(1752, 2800))
    parsed_before = [ItemCombatStat(name="Spiked Shield")]
    parsed_after, _out_f, gestures = _expand_collapsed_items_if_needed(
        ctrl,
        lambda _img: expanded_boxes,
        items_frame,
        collapsed_boxes,
        parsed_before,
        settle_delay_s=0.4,
        cal=cal_1752,
    )
    assert gestures == 1
    assert parsed_after and parsed_after[0].blocked == 42
    click = ctrl.gesture_log[0]
    assert click["op"] == "click"
    assert click["x"] == cx_1752
    assert opp_tab.x < click["x"] < opp_tab.x + opp_tab.width


# ---------------------------------------------------------------------------
# 5. Phase 3 runner.py coordinate audit & KI-01 cloud-sync guard preservation
# ---------------------------------------------------------------------------


def test_play_area_xy_maps_1752x2800_inside_play_area_and_preserves_9_20() -> None:
    cal_1752 = load_calibration(Path("config/calibration_1752x2800.yaml"))
    cal_1080 = load_calibration(Path("config/calibration_1080x2400.yaml"))
    cal_720 = cal_1080.scale_to(1600, 720)

    play_x0 = cal_1752.board_grid.x
    play_x1 = cal_1752.board_grid.x + cal_1752.board_grid.width

    for xf, yf in (
        (0.09, 0.955),
        (0.05, 0.22),
        (0.72, 0.58),
        (0.08, 0.08),
        (0.854, 0.538),
        (0.67, 0.465),
    ):
        px, py = _play_area_xy(1752, 2800, xf, yf, cal_1752)
        assert play_x0 <= px <= play_x1, f"({xf},{yf}) -> x={px} fell outside [{play_x0},{play_x1}]"
        assert py == round(2800 * yf)

        # 9:20 screens preserve full-width coordinates.
        p1080_x, p1080_y = _play_area_xy(1080, 2400, xf, yf, cal_1080)
        assert (p1080_x, p1080_y) == (round(1080 * xf), round(2400 * yf))
        p720_x, p720_y = _play_area_xy(720, 1600, xf, yf, cal_720)
        assert (p720_x, p720_y) == (round(720 * xf), round(1600 * yf))


def test_runner_popup_and_hero_select_taps_use_play_area_on_1752x2800(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal_1752 = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_catalog()
    frame = np.full((2800, 1752, 3), 90, dtype=np.uint8)
    play_x0 = cal_1752.board_grid.x
    play_x1 = cal_1752.board_grid.x + cal_1752.board_grid.width

    # Case A: POPUP "Gold unspent" + "Don't show" taps checkbox & Fight! inside 1752x2800 play area.
    class _PopupRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.POPUP, 0.99

    class _GoldUnspentOcr:
        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

        def detect_boxes(self, image: np.ndarray) -> list[OcrBox]:
            del image
            return [
                _box("Gold unspent!", 876, 1100),
                _box("Don't show again", 876, 1500),
            ]

    ctrl_p = DryRunController(frames=[frame] * 4, resolution=(1752, 2800))
    rec_p = _PopupRec(cal=cal_1752, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_GoldUnspentOcr())
    runner_p = BotRunner(catalog=catalog, calibration=cal_1752, recognizer=rec_p, runs_dir=tmp_path)
    runner_p.run_live(
        controller=ctrl_p,
        hero="ronan",
        max_matches=1,
        max_turns=2,
        max_idle_polls=1,
        poll_delay_s=0.01,
        collect_rewards=False,
    )
    clicks_p = [(g["x"], g["y"]) for g in ctrl_p.gesture_log if g["op"] == "click"]
    assert len(clicks_p) >= 2
    checkbox_xy, fight_xy = clicks_p[0], clicks_p[1]
    assert checkbox_xy == _play_area_xy(1752, 2800, 0.854, 0.538, cal_1752)
    assert checkbox_xy[0] < 1400  # NOT wood-shifted 1496!
    assert fight_xy == cal_1752.buttons["popup_fight"].center()

    # Case B: HERO_SELECT unowned hero Back tap lands inside play area (not wood border x=157).
    class _HeroSelectRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.HERO_SELECT, 0.99

    class _UnownedOcr:
        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

        def detect_boxes(self, image: np.ndarray) -> list[OcrBox]:
            del image
            return [
                _box("Ronan", 876, 400),
                _box("Not owned", 876, 1800),
                _box("Tink", 876, 2000),
            ]

    ctrl_h = DryRunController(frames=[frame] * 4, resolution=(1752, 2800))
    rec_h = _HeroSelectRec(cal=cal_1752, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_UnownedOcr())
    runner_h = BotRunner(catalog=catalog, calibration=cal_1752, recognizer=rec_h, runs_dir=tmp_path)
    rep_h = runner_h.run_live(
        controller=ctrl_h,
        hero="tink",
        max_matches=1,
        max_turns=2,
        max_idle_polls=3,
        poll_delay_s=0.01,
        collect_rewards=False,
    )
    assert rep_h.stop_reason == "hero_unowned:tink"
    clicks_h = [(g["x"], g["y"]) for g in ctrl_h.gesture_log if g["op"] == "click"]
    assert len(clicks_h) == 1
    assert play_x0 <= clicks_h[0][0] <= play_x1
    assert clicks_h[0] == _play_area_xy(1752, 2800, 0.09, 0.955, cal_1752)


def test_ki01_cloud_sync_fail_closed_preserved_on_1752x2800(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KI-01: Choose Progress with only Upload to Cloud must stop with ZERO taps on 1752x2800."""
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal_1752 = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_catalog()
    frame = np.full((2800, 1752, 3), 90, dtype=np.uint8)
    upload_box = _box("Upload to Cloud", 600, 1600, w=260, h=90)
    get_box = _box("Get from Cloud", 1150, 1600, w=260, h=90)

    class _UploadOnlyOcr:
        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

        def detect_boxes(self, image: np.ndarray) -> list[OcrBox]:
            del image
            return [_box("Choose Progress", 876, 600), upload_box]

    class _UnknownRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.UNKNOWN, 0.1

    ctrl_only = DryRunController(frames=[frame] * 6, resolution=(1752, 2800))
    rec_only = _UnknownRec(cal=cal_1752, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_UploadOnlyOcr())
    runner_only = BotRunner(catalog=catalog, calibration=cal_1752, recognizer=rec_only, runs_dir=tmp_path)
    report = runner_only.run_live(
        controller=ctrl_only,
        hero="ronan",
        max_matches=1,
        max_turns=5,
        max_idle_polls=15,
        poll_delay_s=0.01,
        collect_rewards=False,
    )
    assert report.stop_reason == "cloud_sync_needs_human"
    assert [g for g in ctrl_only.gesture_log if g["op"] == "click"] == []

    # When both buttons are visible, ONLY "Get from Cloud" is tapped.
    class _BothOcr(_UploadOnlyOcr):
        def detect_boxes(self, image: np.ndarray) -> list[OcrBox]:
            del image
            return [_box("Choose Progress", 876, 600), upload_box, get_box]

    ctrl_both = DryRunController(frames=[frame], resolution=(1752, 2800))
    rec_both = _UnknownRec(cal=cal_1752, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_BothOcr())
    act, is_end, _texts = _handle_unknown_screen(frame, rec_both, ctrl_both, idle_polls=1)
    assert act == "cloud_sync:Get from Cloud"
    assert is_end is False
    clicks = [g for g in ctrl_both.gesture_log if g["op"] == "click"]
    assert clicks == [{"op": "click", "x": get_box.cx, "y": get_box.cy}]
