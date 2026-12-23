"""Upgrade-swap decisions on the 2026-12-10 Skara tablet board (full board, good offers skipped)."""

from __future__ import annotations

import pytest

from backpack_brawl_bot.automation.upgrade_swap import (
    MIN_SWAP_DELTA_EV,
    STORAGE_KEEP_MAX_BLOBS,
    decide_victim_fate,
    plan_upgrade_swap,
)
from backpack_brawl_bot.models import Coord, load_full_catalog
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.state import TrackedItem

BOARD = [
    "watermelon", "ginseng_root", "dragon_scale", "watermelon", "lucky_clover", "cheese",
    "golden_egg", "golden_egg", "bloodsoaked_bandage", "succulent", "wooden_sword",
    "gambler_s_dice", "brown_rat", "aspirant_s_axe", "brown_rat", "leather_boots",
    "throwing_hatchet", "rudis", "traveler_s_hat",
]


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    return load_full_catalog()


def _placed(ids: list[str], *, round_bought: int = 1) -> list[TrackedItem]:
    # Origins only need to be distinct: the planner reads footprints through can_fit.
    return [
        TrackedItem(
            instance_id=f"{iid}#{i}",
            item_id=iid,
            origin=Coord(row=i // 9, col=i % 9),
            acquired_round=round_bought,
        )
        for i, iid in enumerate(ids)
    ]


def _plan(catalog: Catalog, placed: list[TrackedItem], offer: str, **kw: object):
    args: dict[str, object] = {
        "placed": placed,
        "storage_ids": [],
        "catalog": catalog,
        "hero": "skara",
        "offer_id": offer,
        "offer_cost": 2,
        "gold": 10,
        "round_num": 2,
        "unlocked_cells": 39,
        "storage_blobs": 2,
        "can_fit": lambda _v, _c: True,
    }
    args.update(kw)
    return plan_upgrade_swap(**args)  # type: ignore[arg-type]


def test_swaps_out_wooden_sword_for_carp_and_sells_it(catalog: Catalog) -> None:
    plan = _plan(catalog, _placed(BOARD), "carp")
    assert plan is not None
    assert plan.victim.item_id == "wooden_sword"
    assert plan.delta_ev >= MIN_SWAP_DELTA_EV
    assert not plan.keep_in_storage and plan.fate_reason == "no_later_use"
    assert plan.refund == catalog.items["wooden_sword"].sell_value


def test_falls_back_to_next_best_victim_when_offer_does_not_fit(catalog: Catalog) -> None:
    plan = _plan(
        catalog,
        _placed(BOARD),
        "carp",
        can_fit=lambda v, _c: v.item_id != "wooden_sword",
    )
    assert plan is not None
    assert plan.victim.item_id != "wooden_sword"
    assert plan.delta_ev >= MIN_SWAP_DELTA_EV


def test_no_swap_when_gain_is_too_small(catalog: Catalog) -> None:
    assert _plan(catalog, _placed(BOARD), "nightshade") is None


def test_no_swap_when_nothing_fits(catalog: Catalog) -> None:
    assert _plan(catalog, _placed(BOARD), "carp", can_fit=lambda _v, _c: False) is None


def test_never_swaps_relic_bags_or_items_bought_this_round(catalog: Catalog) -> None:
    placed = _placed(BOARD)
    placed[10] = placed[10].model_copy(update={"acquired_round": 2})  # wooden_sword bought now
    seen: list[str] = []

    def _record(v: TrackedItem, _c: tuple[Coord, ...]) -> bool:
        seen.append(v.item_id)
        return False

    _plan(catalog, placed, "carp", can_fit=_record)
    assert "gambler_s_dice" not in seen
    assert "wooden_sword" not in seen


def test_keeps_victim_in_storage_when_a_craft_partner_exists(catalog: Catalog) -> None:
    plan = _plan(catalog, _placed(BOARD), "carp", storage_ids=["wooden_sword"])
    assert plan is not None and plan.victim.item_id == "wooden_sword"
    assert plan.keep_in_storage and plan.fate_reason.startswith("craft:iron_sword")
    assert plan.refund == 0


def test_full_storage_forces_sell(catalog: Catalog) -> None:
    keep, reason = decide_victim_fate(
        "throwing_hatchet",
        catalog=catalog,
        board_ids=BOARD,
        storage_ids=["contender_s_cleaver"],
        offer_id="carp",
        storage_blobs=STORAGE_KEEP_MAX_BLOBS,
    )
    assert not keep and reason.startswith("storage_full")


def test_epic_without_partner_is_kept_to_place_back(catalog: Catalog) -> None:
    keep, reason = decide_victim_fate(
        "throwing_hatchet",
        catalog=catalog,
        board_ids=[b for b in BOARD if b != "throwing_hatchet"],
        storage_ids=[],
        offer_id="carp",
        storage_blobs=1,
    )
    assert keep and reason == "place_back_later(epic)"


def test_needs_gold_for_the_offer(catalog: Catalog) -> None:
    assert _plan(catalog, _placed(BOARD), "carp", gold=0, offer_cost=5) is None


def test_mixin_sells_victim_on_device_and_updates_tracker(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Device path: drag the victim to the sell zone, verify its cells cleared, credit gold."""
    import numpy as np

    from backpack_brawl_bot.automation import upgrade_swap as us
    from backpack_brawl_bot.automation.board_geometry import _sell_drop_xy
    from backpack_brawl_bot.models import GameState, GridState, ScreenState
    from backpack_brawl_bot.state import PersistentBoardTracker
    from backpack_brawl_bot.vision import load_calibration

    monkeypatch.setattr(us, "_find_storage_item_blobs", lambda _f, _c: [])
    monkeypatch.setattr(us.time, "sleep", lambda _s: None)
    cal = load_calibration().scale_to(1600, 720)
    tracker = PersistentBoardTracker(hero="skara", rows=6, cols=9, gold=10, round_num=2)
    tracker.placed_items = _placed(BOARD)
    sword = next(ti for ti in tracker.placed_items if ti.item_id == "wooden_sword")
    sword_cells = set(sword.occupied_cells(catalog))
    occupied = {c for ti in tracker.placed_items for c in ti.occupied_cells(catalog)}

    class _Ctrl:
        def __init__(self) -> None:
            self.drags: list[tuple[int, int, int, int]] = []

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 0) -> bool:
            del duration_ms
            self.drags.append((x1, y1, x2, y2))
            return True

        def screencap(self) -> np.ndarray:
            return np.zeros((1600, 720, 3), dtype=np.uint8)

    class _Rec:
        def detect_occupied_cells(self, _f: object, _m: object) -> set[Coord]:
            return occupied - sword_cells

        def parse_hud_int(self, _f: object, _k: str) -> int:
            return 11

    class _Host(us.UpgradeSwapMixin):
        def __init__(self) -> None:
            self._tracker = tracker
            self._catalog = catalog
            self._hero = "skara"
            self._settle_delay_s = 0.5
            self._controller = _Ctrl()
            self._recognizer = _Rec()
            self._last_visual_placed = [ti.to_placed_item() for ti in tracker.placed_items]
            self.thoughts: list[str] = []

        def _think(self, _tag: str, msg: str, **_kw: object) -> None:
            self.thoughts.append(msg)

    host = _Host()
    state = GameState(
        screen=ScreenState.SHOP,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=[[True] * 9 for _ in range(6)],
            placed_items=[ti.to_placed_item() for ti in tracker.placed_items],
        ),
        gold=10,
    )
    ops: list[dict[str, object]] = []
    ok, _frame, gold = host._try_upgrade_swap(
        last_frame=np.zeros((1600, 720, 3), dtype=np.uint8),
        cal=cal,
        current_state=state,
        offer_id="carp",
        offer_label="Carp",
        offer_cost=2,
        offer_score=28.9,
        gold=10,
        round_num=2,
        occupied=occupied,
        empty_cells=[],
        fits_after_removal=lambda _e, _o, _p: True,
        executed_ops=ops,
        deadline_ts=us.time.monotonic() + 300.0,
    )
    assert ok and gold == 11
    assert host._controller.drags[-1][2:] == _sell_drop_xy(cal)
    assert all(ti.item_id != "wooden_sword" for ti in tracker.placed_items)
    assert all(vp.item_id != "wooden_sword" for vp in host._last_visual_placed)
    assert ops[-1]["kind"] == "upgrade_swap_out" and ops[-1]["to"] == "sell"
    assert any("subpar" in t for t in host.thoughts)


def test_mixin_fails_closed_without_visual_confirmation(
    catalog: Catalog, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stale tracker coordinates without positive visual confirmation must NEVER drag."""
    import numpy as np

    from backpack_brawl_bot.automation import upgrade_swap as us
    from backpack_brawl_bot.models import GameState, GridState, PlacedItem, ScreenState
    from backpack_brawl_bot.state import PersistentBoardTracker
    from backpack_brawl_bot.vision import load_calibration

    monkeypatch.setattr(us, "_find_storage_item_blobs", lambda _f, _c: [])
    monkeypatch.setattr(us.time, "sleep", lambda _s: None)
    cal = load_calibration().scale_to(1600, 720)
    tracker = PersistentBoardTracker(hero="enoch", rows=6, cols=9, gold=10, round_num=8)
    stale_succulent = TrackedItem(
        instance_id="succulent#stale",
        item_id="succulent",
        origin=Coord(row=2, col=4),
        acquired_round=3,
        source="shop",
    )
    soulharvester = TrackedItem(
        instance_id="soulharvester#1",
        item_id="soulharvester",
        origin=Coord(row=2, col=3),
        acquired_round=7,
        source="vision",
    )
    tracker.placed_items = [stale_succulent, soulharvester]
    occupied = {Coord(row=2, col=4), *soulharvester.occupied_cells(catalog)}

    class _Ctrl:
        def __init__(self) -> None:
            self.drags: list[tuple[int, int, int, int]] = []

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 0) -> bool:
            del duration_ms
            self.drags.append((x1, y1, x2, y2))
            return True

        def screencap(self) -> np.ndarray:
            return np.zeros((1600, 720, 3), dtype=np.uint8)

    class _Rec:
        def detect_occupied_cells(self, _f: object, _m: object) -> set[Coord]:
            return occupied

    class _Host(us.UpgradeSwapMixin):
        def __init__(self) -> None:
            self._tracker = tracker
            self._catalog = catalog
            self._hero = "enoch"
            self._settle_delay_s = 0.5
            self._controller = _Ctrl()
            self._recognizer = _Rec()
            # Visual sync confirms Soulharvester at (2,3), NOT Succulent at (2,4)!
            self._last_visual_placed = [
                PlacedItem(
                    instance_id="dino_soulharvester_0",
                    item_id="soulharvester",
                    origin=Coord(row=2, col=3),
                    rotation=0,
                )
            ]
            self.thoughts: list[str] = []

        def _think(self, _tag: str, msg: str, **_kw: object) -> None:
            self.thoughts.append(msg)

    host = _Host()
    state = GameState(
        screen=ScreenState.SHOP,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=[[True] * 9 for _ in range(6)],
            placed_items=[ti.to_placed_item() for ti in tracker.placed_items],
        ),
        gold=10,
    )
    ops: list[dict[str, object]] = []
    ok, _frame, gold = host._try_upgrade_swap(
        last_frame=np.zeros((1600, 720, 3), dtype=np.uint8),
        cal=cal,
        current_state=state,
        offer_id="carp",
        offer_label="Carp",
        offer_cost=2,
        offer_score=28.9,
        gold=10,
        round_num=8,
        occupied=occupied,
        empty_cells=[],
        fits_after_removal=lambda _e, _o, _p: True,
        executed_ops=ops,
        deadline_ts=us.time.monotonic() + 300.0,
    )
    assert not ok
    assert gold == 10
    assert host._controller.drags == []
    assert ops == []


def test_placement_room_counts_empty_cells_and_bag_floor_only() -> None:
    """Extra rerolls need an empty bag cell or a 1x2 floor pocket beside the bags."""
    from backpack_brawl_bot.automation.board_geometry import _has_placement_room
    from backpack_brawl_bot.vision import load_calibration

    cal = load_calibration().scale_to(1600, 720)
    full = [[True] * 9 for _ in range(6)]
    assert not _has_placement_room(cal, full, [])
    assert _has_placement_room(cal, full, [Coord(row=2, col=2)])
    one_hole = [row[:] for row in full]
    one_hole[0][0] = False  # a lone floor cell fits no 2-cell bag
    assert not _has_placement_room(cal, one_hole, [])
    two_hole = [row[:] for row in one_hole]
    two_hole[0][1] = False
    assert _has_placement_room(cal, two_hole, [])


def _nick_board_mask() -> list[list[bool]]:
    """Skara board from Nick's 2026-12-10 screenshot: bag group with a hole at (2,4)/(3,4)."""
    bag = {(0, c) for c in range(1, 8)} | {(1, c) for c in range(1, 8)}
    bag |= {(2, c) for c in (1, 2, 3, 5, 6, 7, 8)} | {(3, c) for c in (0, 1, 2, 3, 5, 6, 7, 8)}
    bag |= {(4, c) for c in (2, 3, 4)}
    return [[(r, c) in bag for c in range(9)] for r in range(6)]


def test_two_cell_bag_fills_the_hole_in_the_bag_group() -> None:
    from backpack_brawl_bot.automation.board_geometry import _bag_candidate_plans
    from backpack_brawl_bot.vision import load_calibration

    cal = load_calibration().scale_to(1600, 720)
    plans = _bag_candidate_plans(cal, _nick_board_mask(), min_w=1, min_h=2)
    assert plans
    assert set(plans[0][2]) == {Coord(row=2, col=4), Coord(row=3, col=4)}


def test_bag_spot_that_seals_a_one_cell_hole_ranks_last() -> None:
    from backpack_brawl_bot.automation.board_geometry import _bag_candidate_plans, _holes_left
    from backpack_brawl_bot.vision import load_calibration

    cal = load_calibration().scale_to(1600, 720)
    mask = [[True] * 9 for _ in range(6)]
    for c in (3, 4, 5):
        mask[1][c] = False  # 1x3 floor strip
    # A 1x2 at cols 3-4 or 4-5 leaves a sealed 1-cell hole; nothing better exists, so only
    # check the scorer: either pair seals exactly one hole.
    assert _holes_left(mask, ((1, 3), (1, 4)), 6, 9) == 1
    plans = _bag_candidate_plans(cal, mask, min_w=1, min_h=3)
    assert set(plans[0][2]) == {Coord(row=1, col=3), Coord(row=1, col=4), Coord(row=1, col=5)}
