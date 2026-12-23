"""Comprehensive tests for P0 #1 (Storage overflow), P0 #2 (anti-rebuy + Buyback), and P0 #3 (rescue thrash + 16:10 scaling)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.storage_ops import (
    _has_active_one_step_craft_partner,
    evaluate_storage_item_for_hero,
)
from backpack_brawl_bot.automation.storage_vision import _find_storage_item_blobs
from backpack_brawl_bot.models import (
    Catalog,
    Coord,
    GameState,
    GridState,
    ScreenState,
    ShopOffer,
)
from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker, TrackedItem
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    TemplateLibrary,
    load_calibration,
)
from backpack_brawl_bot.vision.obb_detector import storage_pill_bounds


@lru_cache(maxsize=1)
def _catalog() -> Catalog:
    cat = load_compiled_catalog()
    assert cat is not None
    return cat


def _full_mask() -> list[list[bool]]:
    return [[True] * 9 for _ in range(6)]


def _make_storage_frame(
    shape: tuple[int, int],
    blobs: list[tuple[int, int, int, int, tuple[int, int, int]]],
) -> np.ndarray:
    fh, fw = shape
    frame = np.full((fh, fw, 3), (24, 22, 20), dtype=np.uint8)
    for x1, y1, x2, y2, bgr in blobs:
        frame[y1:y2, x1:x2] = bgr
    return frame


# ---------------------------------------------------------------------------
# 1. Anti-rebuy `_turn_sold_ids` & single-slot Buyback `_last_sold_buyback`
# ---------------------------------------------------------------------------


def test_turn_sold_anti_rebuy_and_single_slot_buyback_overwrite_reset() -> None:
    """Selling records anti-rebuy ID and single-slot buyback with exact (cost+1)//2 refund; resets on turn/tracker."""
    cat = _catalog()
    cal = load_calibration()
    mask = _full_mask()
    tracker = PersistentBoardTracker(hero="chana", unlocked_mask=mask, gold=10, round_num=6)
    act = BackpackShopTurnAction(
        recognizer=BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=cat),
        catalog=cat,
        calibration=cal,
        controller=DryRunController(),
        tracker=tracker,
        hero="chana",
    )

    # First sell: Iron Bar (cost=3 -> refund=(3+1)//2 = 2g).
    iron_bar = cat.get_item("iron_bar")
    expected_ib_refund = (iron_bar.cost + 1) // 2
    rec1 = act._record_turn_sell("iron_bar", round_num=6)
    assert rec1 is not None
    assert "iron_bar" in act._turn_sold_ids
    assert act._last_sold_buyback == {
        "item_id": "iron_bar",
        "name": iron_bar.name,
        "refund_gold": expected_ib_refund,
        "round_num": 6,
    }

    # Second sell overwrites single-slot buyback memory, while keeping both IDs in _turn_sold_ids.
    whet = cat.get_item("whetstone")
    expected_wh_refund = (whet.cost + 1) // 2
    rec2 = act._record_turn_sell("whetstone", round_num=6)
    assert rec2 is not None
    assert {"iron_bar", "whetstone"} <= act._turn_sold_ids
    assert act._last_sold_buyback is not None
    assert act._last_sold_buyback["item_id"] == "whetstone"
    assert act._last_sold_buyback["refund_gold"] == expected_wh_refund

    # New match / tracker reset clears both.
    act.set_tracker(PersistentBoardTracker(hero="chana", unlocked_mask=mask, gold=10, round_num=1))
    assert act._turn_sold_ids == set()
    assert act._last_sold_buyback is None


def test_evaluate_buyback_after_reroll_detects_craft_and_stays_fail_closed() -> None:
    """Post-reroll buyback helper logs structured [BUYBACK] thought for 1-step crafts and never mis-drags."""
    cat = _catalog()
    cal = load_calibration()
    mask = _full_mask()
    tracker = PersistentBoardTracker(hero="ronan", unlocked_mask=mask, gold=10, round_num=5)
    tracker.placed_items = [
        TrackedItem(instance_id="b1", item_id="banana", origin=Coord(row=0, col=0)),
    ]
    ctrl = DryRunController()
    act = BackpackShopTurnAction(
        recognizer=BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=cat),
        catalog=cat,
        calibration=cal,
        controller=ctrl,
        tracker=tracker,
        hero="ronan",
    )
    thoughts: list[tuple[str, str, dict[str, Any] | None]] = []
    act._think = lambda tag, msg, level=None, meta=None: thoughts.append((tag, msg, meta))  # type: ignore[method-assign]

    # Sell Iron Bar (refund_gold = (cost+1)//2 = 2g).
    act._record_turn_sell("iron_bar", round_num=5)
    assert act._last_sold_buyback is not None

    # Reroll brings Leather Armor (cost=6g) -> Iron Bar + Leather Armor = Chainmail! Total 2+6=8g <= 10g.
    state_rr = GameState(
        screen=ScreenState.SHOP,
        hero="ronan",
        round_num=5,
        gold=10,
        grid=tracker.to_grid_state(),
        shop_offers=[
            ShopOffer(slot_index=0, item_id="leather_armor", cost=6, drag_xy=(220, 460)),
        ],
    )
    opp = act.evaluate_buyback_after_reroll(state_rr)
    assert opp is not None
    assert opp["item_id"] == "iron_bar"
    assert opp["partner_id"] == "leather_armor"
    assert opp["result_id"] == "chainmail"
    assert opp["partner_source"] == "shop_offer"
    assert opp["executed"] is False
    assert any(tag == "BUYBACK" for tag, _, _ in thoughts)
    # Fail-closed: zero live drags emitted.
    assert [g for g in ctrl.gesture_log if g["op"] == "drag"] == []

    # Unaffordable (only 7g total, needs 2g + 6g = 8g) -> returns None.
    assert act.evaluate_buyback_after_reroll(state_rr, gold=7) is None

    # Wrong round (stale buyback from round 5 on round 6) -> returns None.
    state_r6 = state_rr.model_copy(update={"round_num": 6})
    assert act.evaluate_buyback_after_reroll(state_r6) is None

    # Selling another item invalidates Iron Bar buyback slot.
    act._record_turn_sell("rock", round_num=5)
    assert act._last_sold_buyback["item_id"] == "rock"
    opp_rock = act.evaluate_buyback_after_reroll(state_rr, shop_offer_ids=[("apple", 3)], gold=10)
    assert opp_rock is None


def test_anti_rebuy_blocks_iron_bar_rebuy_loop_and_clears_buyback_at_turn_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once Iron Bar is sold in a turn, execute_turn skips rebuying Iron Bar and clears buyback on exit."""
    cat = _catalog()
    cal = load_calibration().scale_to(1600, 720)
    mask = _full_mask()
    tracker = PersistentBoardTracker(hero="chana", rows=6, cols=9, unlocked_mask=mask, gold=12, round_num=6)
    tracker.placed_items = [
        TrackedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=0, col=0)),
    ]
    tracker.storage_items = ["iron_bar"]

    frame = np.full((1600, 720, 3), (30, 28, 25), dtype=np.uint8)
    ctrl = DryRunController(frames=[frame] * 8, resolution=(720, 1600))
    state = GameState(
        screen=ScreenState.SHOP,
        hero="chana",
        round_num=6,
        gold=12,
        grid=tracker.to_grid_state(),
        shop_offers=[
            ShopOffer(slot_index=0, item_id="iron_bar", cost=3, drag_xy=(200, 420)),
        ],
    )

    class _Rec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat)

        def classify_screen(self, _img: np.ndarray) -> tuple[ScreenState, float]:
            return ScreenState.SHOP, 1.0

        def parse_hud(self, _img: np.ndarray, **_kw: Any) -> dict[str, Any]:
            return {"round": 6, "gold": 12, "lives": 5, "trophies": 2}

        def parse_grid(self, _img: np.ndarray, **_kw: Any) -> GridState:
            return tracker.to_grid_state()

        def parse_shop(self, _img: np.ndarray) -> list[ShopOffer]:
            return list(state.shop_offers)

        def detect_unlocked_mask(self, _img: np.ndarray) -> list[list[bool]]:
            return mask

        def detect_occupied_cells(self, _img: np.ndarray, _m: list[list[bool]]) -> set[Coord]:
            return {Coord(row=0, col=0), Coord(row=1, col=0)}

    act = BackpackShopTurnAction(
        recognizer=_Rec(),
        catalog=cat,
        calibration=cal,
        controller=ctrl,
        tracker=tracker,
        hero="chana",
        max_shop_steps=1,
    )
    thoughts: list[tuple[str, str]] = []
    act._think = lambda tag, msg, **_kw: thoughts.append((tag, msg))  # type: ignore[method-assign]

    # Simulate selling iron_bar at start of turn during pre-shop sweep.
    def _fake_rescue(last_f: Any, cur_s: GameState, *_a: Any, **_kw: Any) -> tuple[Any, GameState]:
        act._record_turn_sell("iron_bar", round_num=6)
        return last_f, cur_s

    monkeypatch.setattr(act, "_rescue_storage_sweep", _fake_rescue)
    monkeypatch.setattr(act, "_handle_preturn_relic_or_boon", lambda f, s, _c, w, _o, _r: (f, s, w))
    monkeypatch.setattr(act, "_try_use_crafting_hammer", lambda *_a, **_kw: (False, 0))
    monkeypatch.setattr(act, "_finalize_prefight_and_fight", lambda f, s, _c, _d, _o: (f, s, 0))

    summary = act.execute_turn(state, frame_shape=(1600, 720), initial_frame=frame)
    assert summary["buys"] == 0
    assert any("Anti-rebuy skip" in msg and "Iron Bar" in msg for tag, msg in thoughts if tag == "SKIP")
    # Store-sell-memory expires when shop turn ends.
    assert act._last_sold_buyback is None


def test_board_plus_storage_item_caps_and_storage_only_self_craft_suppression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Board+Storage copies count toward policy.item_caps, and Storage-only iron_bar does not trigger X+X craft bonuses."""
    cat = _catalog()
    cal = load_calibration().scale_to(1600, 720)
    mask = _full_mask()
    frame = np.full((1600, 720, 3), (30, 28, 25), dtype=np.uint8)

    # Case A: Ronan has item_caps["cactus"] == 2; 0 on board + 2 in Storage -> MUST cap shop Cactus!
    tr_cap = PersistentBoardTracker(hero="ronan", rows=6, cols=9, unlocked_mask=mask, gold=12, round_num=5)
    tr_cap.placed_items = [TrackedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=0, col=0))]
    tr_cap.storage_items = ["cactus", "cactus"]

    # Case B: Chana has Starbloom on board + 1 iron_bar stranded in Storage (0 iron_bar on board) ->
    # shop iron_bar MUST NOT get +18.6 craft_1step or +24 +completes_recipe!
    tr_ib = PersistentBoardTracker(hero="chana", rows=6, cols=9, unlocked_mask=mask, gold=12, round_num=6)
    tr_ib.placed_items = [TrackedItem(instance_id="sb1", item_id="starbloom", origin=Coord(row=0, col=0))]
    tr_ib.storage_items = ["iron_bar"]

    def _run_scan(
        hero: str, tracker: PersistentBoardTracker, offer: ShopOffer
    ) -> tuple[dict[str, Any], list[tuple[str, str]]]:
        state = GameState(
            screen=ScreenState.SHOP,
            hero=hero,
            round_num=tracker.round_num,
            gold=12,
            grid=tracker.to_grid_state(),
            shop_offers=[offer],
        )

        class _Rec(BoardRecognizer):
            def __init__(self) -> None:
                super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat)

            def classify_screen(self, _img: np.ndarray) -> tuple[ScreenState, float]:
                return ScreenState.SHOP, 1.0

            def parse_hud(self, _img: np.ndarray, **_kw: Any) -> dict[str, Any]:
                return {"round": tracker.round_num, "gold": 12, "lives": 5, "trophies": 2}

            def parse_grid(self, _img: np.ndarray, **_kw: Any) -> GridState:
                return tracker.to_grid_state()

            def parse_shop(self, _img: np.ndarray) -> list[ShopOffer]:
                return [offer]

            def detect_unlocked_mask(self, _img: np.ndarray) -> list[list[bool]]:
                return mask

            def detect_occupied_cells(self, _img: np.ndarray, _m: list[list[bool]]) -> set[Coord]:
                return {Coord(row=0, col=0), Coord(row=1, col=0)}

        ctrl = DryRunController(frames=[frame] * 6, resolution=(720, 1600))
        act = BackpackShopTurnAction(
            recognizer=_Rec(),
            catalog=cat,
            calibration=cal,
            controller=ctrl,
            tracker=tracker,
            hero=hero,
            max_shop_steps=1,
        )
        thoughts: list[tuple[str, str]] = []
        act._think = lambda tag, msg, **_kw: thoughts.append((tag, msg))  # type: ignore[method-assign]
        monkeypatch.setattr(act, "_rescue_storage_sweep", lambda f, s, *_a, **_kw: (f, s))
        monkeypatch.setattr(act, "_handle_preturn_relic_or_boon", lambda f, s, _c, w, _o, _r: (f, s, w))
        monkeypatch.setattr(act, "_try_use_crafting_hammer", lambda *_a, **_kw: (False, 0))
        monkeypatch.setattr(act, "_finalize_prefight_and_fight", lambda f, s, _c, _d, _o: (f, s, 0))
        summary = act.execute_turn(state, frame_shape=(1600, 720), initial_frame=frame)
        return summary, thoughts

    sum_cap, th_cap = _run_scan(
        "ronan",
        tr_cap,
        ShopOffer(slot_index=0, item_id="cactus", cost=3, drag_xy=(200, 420)),
    )
    assert sum_cap["buys"] == 0
    assert any("Capped slot #0" in msg and "2/2" in msg for tag, msg in th_cap if tag == "SKIP")

    _, th_ib = _run_scan(
        "chana",
        tr_ib,
        ShopOffer(slot_index=0, item_id="iron_bar", cost=3, drag_xy=(200, 420)),
    )
    offer_or_skip_msgs = [msg for tag, msg in th_ib if tag in ("OFFER", "SKIP")]
    assert offer_or_skip_msgs
    assert all("+completes_recipe(+24)" not in m for m in offer_or_skip_msgs)
    assert all("craft_1step(steel_bar" not in m for m in offer_or_skip_msgs)

    # Case C (verifier regression): Chana has iron_bar ON BOARD (no forge consumer) + shop iron_bar ->
    # MUST NOT bypass score_craft_path forge-bar guard via +completes_recipe(+24), MUST NOT trigger
    # false [BUYBACK], and MUST NOT lock <4-item Storage iron_bar as active 1-step craft partner!
    tr_chana_board_ib = PersistentBoardTracker(
        hero="chana", rows=6, cols=9, unlocked_mask=mask, gold=12, round_num=6
    )
    tr_chana_board_ib.placed_items = [
        TrackedItem(instance_id="ib1", item_id="iron_bar", origin=Coord(row=0, col=0)),
        TrackedItem(instance_id="sb1", item_id="starbloom", origin=Coord(row=0, col=2)),
    ]
    _, th_chana_ib = _run_scan(
        "chana",
        tr_chana_board_ib,
        ShopOffer(slot_index=0, item_id="iron_bar", cost=3, drag_xy=(200, 420)),
    )
    chana_ib_msgs = [msg for tag, msg in th_chana_ib if tag in ("OFFER", "SKIP")]
    assert chana_ib_msgs
    assert all("+completes_recipe(+24)" not in m for m in chana_ib_msgs)
    assert all("craft_1step(steel_bar" not in m for m in chana_ib_msgs)

    # No false [BUYBACK] alert on Chana for iron_bar + iron_bar -> steel_bar without a forge consumer.
    act_chana_bb = BackpackShopTurnAction(
        recognizer=BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=cat),
        catalog=cat,
        calibration=cal,
        controller=DryRunController(),
        tracker=tr_chana_board_ib,
        hero="chana",
    )
    act_chana_bb._record_turn_sell("iron_bar", round_num=6)
    chana_bb_state = GameState(
        screen=ScreenState.SHOP,
        hero="chana",
        round_num=6,
        gold=12,
        grid=tr_chana_board_ib.to_grid_state(),
        shop_offers=[ShopOffer(slot_index=0, item_id="iron_bar", cost=3, drag_xy=(200, 420))],
    )
    assert act_chana_bb.evaluate_buyback_after_reroll(chana_bb_state) is None

    # No <4-item Storage craft-partner lock on Chana for iron_bar + iron_bar -> steel_bar.
    assert (
        _has_active_one_step_craft_partner(
            "iron_bar",
            owned_other_ids=["iron_bar", "starbloom"],
            catalog=cat,
            hero="chana",
            board_ids=["iron_bar", "starbloom"],
            require_board_partner=False,
        )
        is False
    )


# ---------------------------------------------------------------------------
# 2. Overflow purge for all item-producing heroes & crowded craft-partner lock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hero", "item_id"),
    [
        ("chana", "starbloom"),
        ("nymphedora", "dragonleaf"),
        ("ronan", "cactus"),
        ("enoch", "harvest_pumpkin"),
        ("buzz", "caterpillar"),
        ("pepper", "potato"),
        ("pepper", "butter"),
        ("ronan", "water_potion"),
        ("mycella", "fly_agaric"),
        ("dorf", "iron_ore"),
        ("dorf", "rock"),
        ("dorf", "lumps_of_coal"),
    ],
)
def test_all_spawner_heroes_keep_at_cap_and_sell_surplus_above_cap(
    hero: str,
    item_id: str,
) -> None:
    """Every item-producing hero sells surplus copies above cap (default 3 or policy.item_caps)."""
    cat = _catalog()
    idef = cat.get_item(item_id)
    policy = get_hero_policy(hero)
    cap = policy.item_caps.get(item_id, 3)
    mask = _full_mask()

    # Owned = cap + 1 (cap copies on board + 1 in Storage) -> surplus -> should_sell=True!
    tr_over = PersistentBoardTracker(hero=hero, unlocked_mask=mask, gold=10, round_num=8)
    tr_over.placed_items = [
        TrackedItem(instance_id=f"p{i}", item_id=item_id, origin=Coord(row=0, col=i))
        for i in range(cap)
    ]
    tr_over.storage_items = [item_id]
    ev_over = evaluate_storage_item_for_hero(
        idef,
        hero=hero,
        policy=policy,
        current_state=tr_over.to_game_state(screen=ScreenState.SHOP),
        tracker=tr_over,
        catalog=cat,
    )
    assert ev_over.should_sell is True, f"Expected {hero} to sell surplus {item_id} above cap {cap}"
    assert ev_over.is_protected is False
    assert ev_over.sell_reason.startswith("surplus_cap(")


def test_crowded_storage_craft_partner_requires_board_partner() -> None:
    """When Storage has >=4 items, two Storage iron_bars do NOT mutually lock each other; a board partner still protects."""
    cat = _catalog()
    # Even on forge hero Ronan, two iron_bars in Storage (0 on board) with Storage >= 4 -> NOT protected!
    assert (
        _has_active_one_step_craft_partner(
            "iron_bar",
            owned_other_ids=["iron_bar", "cactus", "cactus", "rock"],
            catalog=cat,
            hero="ronan",
            board_ids=["banana"],
            require_board_partner=True,
        )
        is False
    )
    # On forge hero Ronan, when one iron_bar sits on the board -> still protected!
    assert (
        _has_active_one_step_craft_partner(
            "iron_bar",
            owned_other_ids=["iron_bar", "cactus", "cactus", "rock"],
            catalog=cat,
            hero="ronan",
            board_ids=["iron_bar"],
            require_board_partner=True,
        )
        is True
    )


def test_chana_8_starblooms_in_storage_drains_down_to_3_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chana with 8 overflowing Storage Starblooms sells excess down to 3 and stops cleanly."""
    monkeypatch.setattr("backpack_brawl_bot.automation.storage_ops.time.sleep", lambda _s: None)
    monkeypatch.setattr("backpack_brawl_bot.vision.tooltip.time.sleep", lambda _s: None)
    cat = _catalog()
    cal = load_calibration().scale_to(1600, 720)
    mask = _full_mask()

    # Build 6 distinct visible 1x1 blobs across Storage tray (no OCR needed; DINOv2 identifies all 6).
    coords = [(70, 1460), (170, 1460), (270, 1460), (470, 1460), (570, 1460), (650, 1460)]

    def _frame_for(count: int) -> np.ndarray:
        rects = [(cx - 28, cy - 28, cx + 28, cy + 28, (70, 190, 220)) for cx, cy in coords[:count]]
        return _make_storage_frame((1600, 720), rects)

    class _Ctrl:
        def __init__(self) -> None:
            self.remaining = 6
            self.gold = 10
            self.drags: list[tuple[int, int, int, int]] = []

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 260) -> None:
            del duration_ms
            self.drags.append((x1, y1, x2, y2))
            self.remaining = max(0, self.remaining - 1)
            self.gold += 1

        def screencap(self) -> np.ndarray:
            return _frame_for(self.remaining)

    ctrl = _Ctrl()

    class _Rec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat, ocr_fn=None)

        def parse_hud_int(self, _img: np.ndarray, field: str) -> int | None:
            return ctrl.gold if field == "gold" else None

    tracker = PersistentBoardTracker(hero="chana", unlocked_mask=mask, gold=10, round_num=9)
    tracker.placed_items = [TrackedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=0, col=0))]
    tracker.storage_items = ["starbloom"] * 6

    act = BackpackShopTurnAction(
        recognizer=_Rec(),
        catalog=cat,
        calibration=cal,
        controller=ctrl,  # type: ignore[arg-type]
        tracker=tracker,
        settle_delay_s=0.01,
        hero="chana",
    )
    act._last_visual_sync = {
        "storage_detections": [
            {"x": cx, "y": cy, "item_id": "starbloom", "score": 0.92} for cx, cy in coords
        ],
        "storage_ids": ["starbloom"] * 6,
    }
    state = tracker.to_game_state(screen=ScreenState.SHOP)
    ops: list[dict[str, Any]] = []
    _, _, sold = act._sell_storage_sweep(_frame_for(6), state, cal, ops, max_sells=6)
    # 6 Starblooms -> sells exactly 3 surplus, stops cleanly at cap=3!
    assert sold == 3
    assert len(tracker.storage_items) == 3
    assert "starbloom" in act._turn_sold_ids
    assert act._last_sold_buyback is not None and act._last_sold_buyback["item_id"] == "starbloom"


# ---------------------------------------------------------------------------
# 3. P0 #3: Crowded-pile / 1x1 rescue knockout thrash & 16:10 pill/scaling bugs
# ---------------------------------------------------------------------------


def test_rescue_1x1_crowded_pile_clean_seat_does_not_revert_when_occluded_blob_appears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clean +1 board seat of a 1x1 item in a crowded pile must NOT revert when after_st_cnt >= before_st_cnt."""
    monkeypatch.setattr("backpack_brawl_bot.automation.storage_ops.time.sleep", lambda _s: None)
    cat = _catalog()
    cal = load_calibration().scale_to(1600, 720)
    mask = [[False] * 9 for _ in range(6)]
    for r in (1, 2, 3):
        for c in (2, 3, 4, 5):
            mask[r][c] = True

    # 4 blobs in Storage before; after dragging 1x1 out, an occluded 5th blob is uncovered (4 -> 5)!
    blobs_before = [
        (70, 1435, 130, 1495, (70, 200, 220)),
        (170, 1435, 230, 1495, (70, 200, 220)),
        (480, 1435, 540, 1495, (70, 200, 220)),
        (580, 1435, 640, 1495, (70, 200, 220)),
    ]
    blobs_after_uncovered = blobs_before + [(260, 1510, 320, 1565, (70, 200, 220))]
    frame_before = _make_storage_frame((1600, 720), blobs_before)
    frame_after = _make_storage_frame((1600, 720), blobs_after_uncovered)

    before_occ = {Coord(row=2, col=3), Coord(row=2, col=4), Coord(row=2, col=5)}
    after_occ = before_occ | {Coord(row=1, col=2)}  # Clean +1 occupancy, 0 displaced!

    class _Rec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat)
            self.calls = 0

        def detect_occupied_cells(self, _img: np.ndarray, _m: list[list[bool]]) -> set[Coord]:
            self.calls += 1
            return set(before_occ) if self.calls == 1 else set(after_occ)

    ctrl = DryRunController(frames=[frame_after, frame_after], resolution=(720, 1600))
    act = BackpackShopTurnAction(
        recognizer=_Rec(),
        catalog=cat,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.01,
        hero="buzz",
    )
    state = GameState(
        screen=ScreenState.SHOP,
        hero="buzz",
        round_num=6,
        gold=8,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask),
    )
    ops: list[dict[str, Any]] = []
    act._rescue_storage_sweep(frame_before, state, cal, dy_off=160, executed_ops=ops, max_items=1)
    kinds = [op["kind"] for op in ops]
    assert "rescue_storage" in kinds
    assert "revert_storage_bag" not in kinds, f"Clean 1x1 seat falsely reverted: {ops}"


def test_storage_vision_uses_scaled_calibration_for_cell_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_find_storage_item_blobs` computes cell_w/cell_h from `calibration.scale_to(fh, fw)` not unscaled cal."""
    # Force pure HSV fallback so we directly test cell_w/cell_h scaling.
    monkeypatch.setattr(
        "backpack_brawl_bot.automation.storage_vision.get_default_obb_detector",
        lambda: SimpleNamespace(is_available=False),
    )
    # Pass UNSCALED 1080x2400 calibration with a 1600x720 frame:
    # Unscaled cell_w=120; scaled cell_w=80. A 115px-wide blob is 1.44x scaled cell_w (~2 cells),
    # whereas unscaled cell_w=120 would misclassify it as 1x1 (< 1.35 * 120 = 162)!
    unscaled_cal = load_calibration(Path("config/calibration_1080x2400.yaml"))
    frame = _make_storage_frame((1600, 720), [(70, 1430, 185, 1495, (70, 210, 230))])
    blobs = _find_storage_item_blobs(frame, unscaled_cal)
    assert len(blobs) == 1
    assert blobs[0]["est_width_cells"] == 2
    assert blobs[0]["est_height_cells"] == 1


def test_1752x2800_storage_pill_mask_preserves_storage_slots_and_uses_calibrated_roi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On native Tab S8+ 1752x2800, pill mask matches `storage_open` ROI and never blinds slots 1-3."""
    monkeypatch.setattr(
        "backpack_brawl_bot.automation.storage_vision.get_default_obb_detector",
        lambda: SimpleNamespace(is_available=False),
    )
    cal_tab = load_calibration(Path("config/calibration_1752x2800.yaml"))
    fh, fw = 2800, 1752
    px0, py0, px1, py1 = storage_pill_bounds(cal_tab, fh, fw)

    # Strictly narrower than the old hardcoded fw * 0.36..0.64 (630..1121 -> width 491px).
    assert (px1 - px0) < 360
    assert px0 > int(fw * 0.36)
    assert px1 < int(fw * 0.64)
    # Pill toggle center (875, 2417) is masked; Storage slot 2 top (y=2485) is strictly below pill_y1.
    assert px0 <= 875 <= px1
    assert py0 <= 2417 <= py1
    assert py1 < cal_tab.storage_slots[2].y

    # Fallback without `storage_open` button still anchors to playfield (`board_grid`) center, not full fw.
    cal_no_btn = cal_tab.model_copy(
        update={"buttons": {k: v for k, v in cal_tab.buttons.items() if k != "storage_open"}}
    )
    fx0, _fy0, fx1, _fy1 = storage_pill_bounds(cal_no_btn, fh, fw)
    assert fx0 > int(fw * 0.36) and fx1 < int(fw * 0.64)

    # Place bright 1x1 items in slots 1, 2, 3 AND a bright toggle pill in `storage_open` ->
    # HSV detector must detect all 3 slot items and 0 pill artifacts!
    slot_rects = []
    for idx in (1, 2, 3):
        s = cal_tab.storage_slots[idx]
        cx, cy = s.x + s.width // 2, s.y + s.height // 2
        slot_rects.append((cx - 55, cy - 55, cx + 55, cy + 55, (70, 210, 230)))
    pill_roi = cal_tab.buttons["storage_open"]
    pill_rect = (
        pill_roi.x + 10,
        pill_roi.y + 10,
        pill_roi.x + pill_roi.width - 10,
        pill_roi.y + pill_roi.height - 10,
        (90, 200, 240),
    )
    frame_tab = _make_storage_frame((fh, fw), [*slot_rects, pill_rect])
    detected = _find_storage_item_blobs(frame_tab, cal_tab)
    assert len(detected) == 3, f"Expected all 3 Storage slots (1-3) detected without pill noise, got {detected}"
    for blob in detected:
        assert blob["y"] >= cal_tab.storage_slots[2].y


def test_post_fight_popup_fails_closed_on_battle_frame_and_confirms_real_modal() -> None:
    """_handle_post_fight_popup never clicks opponent portrait on dark battle frames, but still confirms Fight! modals."""
    cat = _catalog()
    cal_tab = load_calibration(Path("config/calibration_1752x2800.yaml"))
    dark_battle_frame = np.full((1150, 720, 3), 45, dtype=np.uint8)

    class _FakeOcr:
        def __init__(self, boxes: list[Any]) -> None:
            self._boxes = boxes

        def __call__(self, crop: Any) -> str:
            del crop
            return ""

        def detect_boxes(self, image: Any, offset_xy: tuple[int, int] = (0, 0)) -> list[Any]:
            del image, offset_xy
            return list(self._boxes)

    # Case 1: Already on battle screen (dark Tab S8+ borders, no Fight!/Gold unspent text) -> zero clicks.
    battle_ocr = _FakeOcr(
        [
            SimpleNamespace(text="0.0s", cx=360, cy=40),
            SimpleNamespace(text="Wallzy", cx=480, cy=560),
        ]
    )
    ctrl_battle = DryRunController()
    act_battle = BackpackShopTurnAction(
        recognizer=BoardRecognizer(
            cal=cal_tab, templates=TemplateLibrary(), catalog=cat, ocr_fn=battle_ocr
        ),
        catalog=cat,
        calibration=cal_tab,
        controller=ctrl_battle,
        hero="maximus",
    )
    ops_battle: list[dict[str, Any]] = []
    act_battle._handle_post_fight_popup(dark_battle_frame, ops_battle, p_screen=ScreenState.UNKNOWN)
    assert ctrl_battle.gesture_log == []
    assert ops_battle == []

    # Case 2: ScreenState.BATTLE explicitly skips even without OCR.
    ctrl_b2 = DryRunController()
    act_b2 = BackpackShopTurnAction(
        recognizer=BoardRecognizer(cal=cal_tab, templates=TemplateLibrary(), catalog=cat),
        catalog=cat,
        calibration=cal_tab,
        controller=ctrl_b2,
        hero="maximus",
    )
    ops_b2: list[dict[str, Any]] = []
    act_b2._handle_post_fight_popup(dark_battle_frame, ops_b2, p_screen=ScreenState.BATTLE)
    assert ctrl_b2.gesture_log == []
    assert ops_b2 == []

    # Case 3: Real "Gold unspent" modal with Fight! button -> ticks Don't show again and clicks Fight!.
    modal_ocr = _FakeOcr(
        [
            SimpleNamespace(text="Gold unspent", cx=360, cy=420),
            SimpleNamespace(text="Don't show again", cx=360, cy=615),
            SimpleNamespace(text="Fight!", cx=450, cy=535),
        ]
    )
    ctrl_modal = DryRunController()
    act_modal = BackpackShopTurnAction(
        recognizer=BoardRecognizer(
            cal=cal_tab, templates=TemplateLibrary(), catalog=cat, ocr_fn=modal_ocr
        ),
        catalog=cat,
        calibration=cal_tab,
        controller=ctrl_modal,
        hero="maximus",
    )
    ops_modal: list[dict[str, Any]] = []
    act_modal._handle_post_fight_popup(dark_battle_frame, ops_modal, p_screen=ScreenState.POPUP)
    clicks = [(g["x"], g["y"]) for g in ctrl_modal.gesture_log if g["op"] == "click"]
    assert len(clicks) == 2
    assert clicks[1] == (450, 535)
    assert ops_modal == [{"kind": "popup_fight"}]
