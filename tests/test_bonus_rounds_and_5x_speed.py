"""Tests for 5.0x battle speed, Bonus Rounds ('Fight on!'), HERO_SELECT scroll, and Maximus policy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.runner import (
    BotRunner,
    _handle_unknown_screen,
    _read_shop_trophies,
)
from backpack_brawl_bot.models import ScreenState, load_catalog
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    OcrBox,
    TemplateLibrary,
    load_calibration,
)


def test_5x_battle_speed_recognized_and_3x_steps_up_when_targeted() -> None:
    cal = load_calibration()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=lambda _img: "")

    # 5.0x live battle must return battle_in_progress with 0 taps (never battle_review_back).
    ctrl_5x = DryRunController(frames=[frame], resolution=(720, 1600))
    boxes_5x = [
        OcrBox(text="8.4s", score=0.98, x=200, y=40, w=80, h=30),
        OcrBox(text="5.0x", score=0.98, x=420, y=40, w=60, h=30),
        OcrBox(text="240/300", score=0.98, x=150, y=700, w=120, h=30),
    ]
    act_5x, is_end_5x, _ = _handle_unknown_screen(
        frame, rec, ctrl_5x, idle_polls=3, precomputed_boxes=boxes_5x, target_battle_speed="5.0x"
    )
    assert act_5x == "battle_in_progress"
    assert not is_end_5x
    assert len(ctrl_5x.gesture_log) == 0

    # 3.0x live battle with target_battle_speed="5.0x" taps the speed button once.
    ctrl_3x = DryRunController(frames=[frame], resolution=(720, 1600))
    boxes_3x = [
        OcrBox(text="9.1s", score=0.98, x=200, y=40, w=80, h=30),
        OcrBox(text="3.0x", score=0.98, x=420, y=40, w=60, h=30),
        OcrBox(text="240/300", score=0.98, x=150, y=700, w=120, h=30),
    ]
    act_3x, is_end_3x, _ = _handle_unknown_screen(
        frame, rec, ctrl_3x, idle_polls=1, precomputed_boxes=boxes_3x, target_battle_speed="5.0x"
    )
    assert act_3x == "battle_speed_tap:3.0x"
    assert not is_end_3x
    assert len(ctrl_3x.gesture_log) == 1
    assert ctrl_3x.gesture_log[0]["op"] == "drag"
    assert ctrl_3x.gesture_log[0]["x1"] < ctrl_3x.gesture_log[0]["x2"] < 420
    assert ctrl_3x.gesture_log[0]["y1"] == ctrl_3x.gesture_log[0]["y2"] == 55


def test_bonus_rounds_taps_fight_on_when_enabled_and_finish_when_disabled() -> None:
    cal = load_calibration()
    frame = np.zeros((2800, 1752, 3), dtype=np.uint8)
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=lambda _img: "")

    bonus_boxes = [
        OcrBox(text="Victory!", score=0.99, x=600, y=320, w=500, h=90),
        OcrBox(text="Bonus Rounds", score=0.99, x=580, y=1850, w=520, h=70),
        OcrBox(text="3", score=0.99, x=840, y=1950, w=60, h=60),
        OcrBox(text="Finish", score=0.99, x=420, y=2300, w=320, h=110),
        OcrBox(text="Fight on!", score=0.99, x=980, y=2300, w=360, h=110),
    ]

    ctrl_on = DryRunController(frames=[frame], resolution=(1752, 2800))
    act_on, is_end_on, _ = _handle_unknown_screen(
        frame, rec, ctrl_on, idle_polls=1, precomputed_boxes=bonus_boxes, continue_bonus_rounds=True
    )
    assert act_on == "ocr_tap:Fight on!"
    assert not is_end_on
    assert len(ctrl_on.gesture_log) == 1
    assert ctrl_on.gesture_log[0]["x"] == 1160

    ctrl_off = DryRunController(frames=[frame], resolution=(1752, 2800))
    act_off, is_end_off, _ = _handle_unknown_screen(
        frame, rec, ctrl_off, idle_polls=1, precomputed_boxes=bonus_boxes, continue_bonus_rounds=False
    )
    assert act_off == "ocr_tap:Finish"
    assert is_end_off
    assert len(ctrl_off.gesture_log) == 1
    assert ctrl_off.gesture_log[0]["x"] == 580


def test_read_shop_trophies_supports_bonus_rounds_up_to_20() -> None:
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    frame = np.zeros((2800, 1752, 3), dtype=np.uint8)
    for txt, expected in (("15", 15), ("17", 17), ("20", 20), ("21", None)):
        rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=lambda _img, t=txt: t)
        assert _read_shop_trophies(frame, rec, cal=cal) == expected


def test_hero_select_scrolls_to_find_maximus_and_plays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_catalog()
    frame = np.zeros((2800, 1752, 3), dtype=np.uint8)

    class _HeroSelectRec(BoardRecognizer):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            self.classify_calls = 0

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            self.classify_calls += 1
            if self.classify_calls <= 2:
                return ScreenState.HERO_SELECT, 0.99
            return ScreenState.UNKNOWN, 0.2

    class _ScrollingMaximusOcr:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            self.calls += 1
            if self.calls == 1:
                # Top page: Maximus scrolled below fold, "Not owned" not yet visible.
                return [
                    OcrBox(text="Ronan", score=0.99, x=750, y=300, w=200, h=60),
                    OcrBox(text="Enoch", score=0.99, x=600, y=1200, w=200, h=50),
                    OcrBox(text="Play", score=0.99, x=780, y=2610, w=200, h=70),
                ]
            if self.calls == 2:
                # After 1 swipe down, Maximus tile is visible above "Not owned".
                return [
                    OcrBox(text="Ronan", score=0.99, x=750, y=300, w=200, h=60),
                    OcrBox(text="Maximus", score=0.99, x=900, y=1600, w=220, h=50),
                    OcrBox(text="Not owned", score=0.99, x=750, y=1900, w=260, h=50),
                    OcrBox(text="Play", score=0.99, x=780, y=2610, w=200, h=70),
                ]
            # After tapping Maximus tile, top banner confirms Maximus + Play button.
            return [
                OcrBox(text="Maximus", score=0.99, x=750, y=300, w=240, h=60),
                OcrBox(text="Play", score=0.99, x=780, y=2610, w=200, h=70),
            ]

    ctrl = DryRunController(frames=[frame] * 8, resolution=(1752, 2800))
    rec = _HeroSelectRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_ScrollingMaximusOcr())
    runner = BotRunner(catalog=catalog, calibration=cal, recognizer=rec, runs_dir=tmp_path)
    runner.run_live(
        controller=ctrl,
        hero="maximus",
        max_matches=1,
        max_turns=2,
        max_idle_polls=1,
        poll_delay_s=0.01,
        collect_rewards=False,
    )
    touch_ops = [g["op"] for g in ctrl.gesture_log if g["op"] in ("drag", "click")]
    assert touch_ops[:3] == ["drag", "click", "click"]
    # After swipe, clicked Maximus tile then clicked Play.
    clicks = [(g["x"], g["y"]) for g in ctrl.gesture_log if g["op"] == "click"]
    assert len(clicks) >= 2
    assert clicks[0][0] == 1010
    assert clicks[1][1] >= 2500


def test_maximus_policy_keeps_rat_and_boulder_craft_ingredients() -> None:
    pol = get_hero_policy("maximus")
    assert pol.hero == "maximus"
    assert not pol.is_junk_storage("Brown Rat")
    assert not pol.is_junk_storage("Boulder")
    assert not pol.is_junk_shop("Brown Rat")
    assert not pol.is_junk_shop("Boulder")
    assert pol.item_caps.get("brown_rat") == 2
    assert pol.item_caps.get("boulder") == 1
    assert pol.item_caps.get("spiked_mace") == 2


def test_trial_hero_modal_allows_play_only_when_opted_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_catalog()
    frame = np.zeros((2800, 1752, 3), dtype=np.uint8)

    class _PopupThenUnknownRec(BoardRecognizer):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            self.calls = 0

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            self.calls += 1
            return (ScreenState.POPUP, 0.90) if self.calls == 1 else (ScreenState.UNKNOWN, 0.2)

    class _TrialModalOcr:
        def __call__(self, img: np.ndarray) -> str:
            del img
            return ""

        def detect_boxes(self, img: np.ndarray) -> list[OcrBox]:
            del img
            return [
                OcrBox(text="Maximus", score=0.99, x=750, y=900, w=260, h=70),
                OcrBox(text="Buy hero", score=0.99, x=480, y=1680, w=320, h=90),
                OcrBox(text="Play", score=0.99, x=920, y=1680, w=320, h=90),
            ]

    # Default (allow_trial_hero=False) aborts cleanly without tapping Play or Buy hero.
    ctrl_def = DryRunController(frames=[frame] * 4, resolution=(1752, 2800))
    rec_def = _PopupThenUnknownRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_TrialModalOcr())
    rep_def = BotRunner(catalog=catalog, calibration=cal, recognizer=rec_def, runs_dir=tmp_path).run_live(
        controller=ctrl_def, hero="maximus", max_matches=1, max_turns=2, max_idle_polls=1, poll_delay_s=0.01, collect_rewards=False
    )
    assert rep_def.stop_reason == "hero_unowned_trial:maximus"

    # Opt-in (allow_trial_hero=True) taps ONLY the right-side 'Play' box (cx=1080), never 'Buy hero' (cx=640).
    ctrl_ok = DryRunController(frames=[frame] * 4, resolution=(1752, 2800))
    rec_ok = _PopupThenUnknownRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_TrialModalOcr())
    BotRunner(catalog=catalog, calibration=cal, recognizer=rec_ok, runs_dir=tmp_path).run_live(
        controller=ctrl_ok,
        hero="maximus",
        max_matches=1,
        max_turns=2,
        max_idle_polls=1,
        poll_delay_s=0.01,
        collect_rewards=False,
        allow_trial_hero=True,
    )
    clicks = [(g["x"], g["y"]) for g in ctrl_ok.gesture_log if g["op"] == "click"]
    assert clicks and clicks[0] == (1080, 1725)


def test_maximus_board_tracker_live_start_matches_real_r1_layout() -> None:
    from backpack_brawl_bot.models import load_full_catalog
    from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker

    cat = load_full_catalog()
    tracker = PersistentBoardTracker.for_hero("maximus", cat, live_start=True)
    unlocked = sum(sum(r) for r in tracker.unlocked_mask)
    assert unlocked == 10
    starter_ids = {it.item_id for it in tracker.placed_items}
    assert "spiked_mace" in starter_ids
    assert "lumen" in starter_ids


def test_maximus_strategy_boosts_shield_and_penalizes_late_food_and_lumen() -> None:
    from backpack_brawl_bot.models import load_full_catalog
    from backpack_brawl_bot.solver.hero_strategy import score_hero_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    cat = load_full_catalog()
    shield_tip = ItemTooltip(name="Heater Shield", rarity="rare", category="armor", is_bag=False, stamina_cost=0.0, has_craft=True)
    sc_sh, r_sh = score_hero_offer("maximus", shield_tip, "heater_shield", 6, False, 8, 36, 1, 10, catalog=cat)
    assert "maximus_shield_block_core" in r_sh
    assert "maximus_templar_core_chain" in r_sh

    cheese_tip = ItemTooltip(name="Cheese", rarity="common", category="food", is_bag=False, stamina_cost=0.0, has_craft=False)
    sc_ch, r_ch = score_hero_offer("maximus", cheese_tip, "cheese", 3, False, 10, 40, 1, 10, catalog=cat)
    assert "maximus_avoid_late_food_salad" in r_ch
    assert sc_sh > sc_ch + 20.0

    lumen_tip = ItemTooltip(name="Lumen", rarity="common", category="accessory", is_bag=False, stamina_cost=0.0, has_craft=True)
    sc_lu, r_lu = score_hero_offer("maximus", lumen_tip, "lumen", 2, False, 10, 40, 1, 10, catalog=cat)
    assert "maximus_free_lumen_from_bag" in r_lu
    assert sc_lu < 0.0


def test_classic_and_undergrowth_locked_stone_detection() -> None:
    # Classic tan-brown locked stone cell (flat, std < 10) vs occupied Classic cell (high std) vs brown bag.
    classic_flat = np.full((140, 140, 3), (53, 76, 110), dtype=np.uint8)
    assert BoardRecognizer._is_classic_locked_cell(classic_flat)
    classic_occupied = classic_flat.copy()
    classic_occupied[30:110, 30:110] = (20, 200, 250)
    assert not BoardRecognizer._is_classic_locked_cell(classic_occupied)
    empty_medium_bag = np.full((140, 140, 3), (24, 24, 52), dtype=np.uint8)
    assert not BoardRecognizer._is_classic_locked_cell(empty_medium_bag)
    # Undergrowth stone cell (3,2) with g-r=4.0 and b>=50, g>=50 must classify as locked, unlike dark Templar bag.
    assert BoardRecognizer._is_locked_stone_bgr(66.0, 70.0, 66.0)
    assert not BoardRecognizer._is_locked_stone_bgr(38.0, 37.0, 45.0)


def test_tooltip_parser_ignores_clipped_inventor_label() -> None:
    from backpack_brawl_bot.vision.tooltip import parse_tooltip_texts

    tip = parse_tooltip_texts(["Inventor", "Lumen", "Start of", "Common, Level 5"])
    assert tip.name == "Lumen"


def test_storage_hsv_bag_detector_rejects_grey_1x1_stone() -> None:
    import cv2

    from backpack_brawl_bot.automation.storage_vision import _detect_hsv_storage_bags

    # Build a 200x400 dark Storage ROI containing one 64x64 grey 1x1 block (Whetstone-like, s=0, v=72).
    roi_bgr = np.full((200, 400, 3), 18, dtype=np.uint8)
    roi_bgr[60:124, 160:224] = (72, 72, 72)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    blobs, _ = _detect_hsv_storage_bags(
        hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2], y0=900, cell_h=60.0, pill_y1=20, pill_x0=150, pill_x1=250
    )
    assert blobs == []




