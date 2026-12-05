"""Pure ADB-free unit tests for automation/turn_phases.py seams."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.turn_phases import (
    BoardObserver,
    GestureExecutor,
    ObservedBoard,
    PlannedShopStep,
    ScoredOffer,
    ShopPlanner,
)
from backpack_brawl_bot.models import (
    Coord,
    GameState,
    GridState,
    HeroDef,
    PlacedItem,
    ScreenState,
    load_catalog,
    load_full_catalog,
)
from backpack_brawl_bot.state import PersistentBoardTracker
from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration


def _make_observed(
    *,
    gold: int = 10,
    round_num: int = 3,
    empty_count: int = 8,
    unlocked_cells: int = 20,
    weapons_count: int = 1,
    board_item_ids: tuple[str, ...] = ("wooden_sword", "wooden_buckler"),
    storage_items: tuple[str, ...] = (),
    stamina_demand_per_sec: float = 0.6,
    stamina_regen: float = 1.05,
) -> ObservedBoard:
    empty_cells = tuple(Coord(row=i // 9, col=i % 9) for i in range(empty_count))
    return ObservedBoard(
        board_item_ids=board_item_ids,
        unlocked_cells=unlocked_cells,
        occupied_cells=frozenset(),
        empty_cells=empty_cells,
        storage_items=storage_items,
        gold=gold,
        round_num=round_num,
        weapons_count=weapons_count,
        stamina_demand_per_sec=stamina_demand_per_sec,
        stamina_regen=stamina_regen,
    )


def test_value_objects_are_immutable() -> None:
    obs = _make_observed()
    step = PlannedShopStep(
        action="buy",
        slot_index=0,
        item_id="whetstone",
        score=12.5,
        reason="upgrade",
        target_cell=Coord(row=2, col=3),
        rotation=90,
    )
    offer = ScoredOffer(slot_index=0, item_id="whetstone", score=12.5, cost=3)

    with pytest.raises(FrozenInstanceError):
        obs.gold = 99  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        step.action = "fight"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        offer.score = 0.0  # type: ignore[misc]


def test_board_observer_offline_state_and_stamina_metrics() -> None:
    catalog = load_full_catalog()
    hero_def = HeroDef(id="ronan", name="Ronan", stamina_regen=1.05)
    observer = BoardObserver(catalog=catalog, hero_def=hero_def)

    mask = [[False] * 9 for _ in range(6)]
    for r in (2, 3):
        for c in (2, 3, 4, 5, 6):
            mask[r][c] = True

    state = GameState(
        screen=ScreenState.SHOP,
        round_num=4,
        gold=14,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=mask,
            placed_items=[
                PlacedItem(
                    instance_id="sw1",
                    item_id="wooden_sword",
                    origin=Coord(row=2, col=2),
                    rotation=0,
                ),
                PlacedItem(
                    instance_id="wh1",
                    item_id="whetstone",
                    origin=Coord(row=2, col=3),
                    rotation=0,
                ),
            ],
            storage_items=["cactus"],
        ),
    )

    obs = observer.observe(None, state, None)
    assert obs.unlocked_cells == 10
    assert obs.gold == 14
    assert obs.round_num == 4
    assert obs.board_item_ids == ("wooden_sword", "whetstone")
    assert obs.storage_items == ("cactus",)
    assert Coord(row=2, col=2) in obs.occupied_cells
    assert Coord(row=3, col=2) in obs.occupied_cells
    assert Coord(row=2, col=3) in obs.occupied_cells
    assert len(obs.occupied_cells) == 3
    assert obs.empty_count == 7
    assert obs.weapons_count == 1
    assert obs.stamina_demand_per_sec > 0.0
    assert obs.stamina_regen == pytest.approx(1.05)
    assert obs.stamina_ratio == pytest.approx(round(obs.stamina_demand_per_sec / 1.05, 4))


def test_board_observer_unions_tracked_footprints_with_visual_occupancy() -> None:
    catalog = load_catalog()
    tracker = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    # Place a known 1x2 wooden_sword at (2, 2) -> occupies (2, 2) and (3, 2).
    tracker.placed_items.clear()
    tracker.record_buy(
        "wooden_sword",
        origin=Coord(row=2, col=2),
        rotation=0,
        cost=0,
        catalog=catalog,
    )
    state = tracker.to_game_state(screen=ScreenState.SHOP)

    class _StubRecognizer:
        def detect_occupied_cells(
            self, frame: Any, unlocked_mask: list[list[bool]]
        ) -> set[Coord]:
            del frame, unlocked_mask
            # Vision sees only top cell (2, 2) + an untracked cell (2, 6).
            return {Coord(row=2, col=2), Coord(row=2, col=6)}

        def detect_unlocked_mask(self, frame: Any) -> list[list[bool]]:
            del frame
            # Occluded tooltip frame (<6 unlocked cells) must be ignored!
            occluded = [[False] * 9 for _ in range(6)]
            occluded[2][4] = True
            return occluded

    observer = BoardObserver(catalog=catalog, recognizer=_StubRecognizer())
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    obs = observer.observe(frame, state, tracker, use_live_unlocked_mask=True)

    assert obs.unlocked_cells == 10  # Ignored 1-cell occluded mask
    assert Coord(row=2, col=2) in obs.occupied_cells
    assert Coord(row=3, col=2) in obs.occupied_cells  # Unioned from tracked footprint
    assert Coord(row=2, col=6) in obs.occupied_cells  # Preserved from live vision
    assert obs.empty_count == 7


def test_shop_planner_buys_best_fitting_offer_and_prioritizes_bags_when_tight() -> None:
    planner = ShopPlanner(hero="ronan")

    # Roomy board (8 empty cells): higher-scoring weapon beats bag.
    roomy_obs = _make_observed(gold=12, round_num=4, empty_count=8)
    offers = [
        ScoredOffer(
            slot_index=0,
            item_id="leather_bag",
            score=11.0,
            cost=4,
            is_bag=True,
            reason="bag_expand",
        ),
        ScoredOffer(
            slot_index=1,
            item_id="fanged_axe",
            score=19.5,
            cost=8,
            target_cell=Coord(row=2, col=4),
            rotation=90,
            reason="carry_weapon",
        ),
        ScoredOffer(
            slot_index=2,
            item_id="excalibur",
            score=45.0,
            cost=9,
            can_fit=False,
            reason="no_fit",
        ),
    ]
    step_roomy = planner.plan_step(
        roomy_obs,
        offers,
        min_buy_score=2.5,
        rerolls_used=0,
        max_rerolls=3,
        can_lock=True,
        can_banish=True,
    )
    assert step_roomy.action == "buy"
    assert step_roomy.slot_index == 1
    assert step_roomy.item_id == "fanged_axe"
    assert step_roomy.target_cell == Coord(row=2, col=4)
    assert step_roomy.rotation == 90

    # Tight board (4 empty cells < 6): bag wins priority over higher-scoring weapon!
    tight_obs = _make_observed(gold=12, round_num=4, empty_count=4)
    step_tight = planner.plan_step(
        tight_obs,
        offers,
        min_buy_score=2.5,
        rerolls_used=0,
        max_rerolls=3,
        can_lock=True,
        can_banish=True,
    )
    assert step_tight.action == "buy"
    assert step_tight.slot_index == 0
    assert step_tight.item_id == "leather_bag"


def test_shop_planner_cramped_late_board_thresholds_ronan_and_enoch() -> None:
    # Ronan R10 with 3 empty cells raises min_buy_score floor to 12.0.
    ronan_planner = ShopPlanner(hero="ronan")
    cramped_ronan = _make_observed(gold=10, round_num=10, empty_count=3)
    assert ronan_planner.is_cramped_late_board(cramped_ronan) is True
    assert ronan_planner.effective_min_buy_score(cramped_ronan, base_min_buy_score=2.5) == 12.0

    mediocre_offer = ScoredOffer(
        slot_index=0, item_id="whetstone", score=8.5, cost=3, reason="filler"
    )
    step_reject = ronan_planner.plan_step(
        cramped_ronan,
        [mediocre_offer],
        min_buy_score=2.5,
        rerolls_used=0,
        max_rerolls=2,
        can_lock=False,
        can_banish=False,
    )
    assert step_reject.action == "reroll"

    # Strong offer above 12.0 or positive-score bag still buys on cramped late board.
    carry_offer = ScoredOffer(
        slot_index=1, item_id="bloodletter", score=15.0, cost=9, reason="carry_upgrade"
    )
    step_accept = ronan_planner.plan_step(
        cramped_ronan,
        [mediocre_offer, carry_offer],
        min_buy_score=2.5,
        rerolls_used=0,
        max_rerolls=2,
        can_lock=False,
        can_banish=False,
    )
    assert step_accept.action == "buy"
    assert step_accept.item_id == "bloodletter"

    # Enoch R8 with 4 empty cells raises floor from 5.0 to 10.0.
    enoch_planner = ShopPlanner(hero="enoch")
    cramped_enoch = _make_observed(gold=8, round_num=8, empty_count=4)
    assert enoch_planner.is_cramped_late_board(cramped_enoch) is True
    assert enoch_planner.effective_min_buy_score(cramped_enoch, base_min_buy_score=5.0) == 10.0
    step_enoch_skip = enoch_planner.plan_step(
        cramped_enoch,
        [ScoredOffer(slot_index=0, item_id="harvest_pumpkin", score=7.5, cost=3, reason="ok")],
        min_buy_score=5.0,
        rerolls_used=3,
        max_rerolls=3,
        can_lock=False,
        can_banish=False,
    )
    assert step_enoch_skip.action == "fight"

    # Non-cramped Enoch R8 with 6 empty cells stays at 5.0 and buys the 7.5 offer.
    roomy_enoch = _make_observed(gold=8, round_num=8, empty_count=6)
    step_enoch_buy = enoch_planner.plan_step(
        roomy_enoch,
        [ScoredOffer(slot_index=0, item_id="harvest_pumpkin", score=7.5, cost=3, reason="ok")],
        min_buy_score=5.0,
        rerolls_used=3,
        max_rerolls=3,
        can_lock=False,
        can_banish=False,
    )
    assert step_enoch_buy.action == "buy"
    assert step_enoch_buy.item_id == "harvest_pumpkin"


def test_shop_planner_lock_decision_respects_gap_score_and_flags() -> None:
    planner = ShopPlanner(hero="enoch")
    obs = _make_observed(gold=6, round_num=5, empty_count=6)
    offers = [
        # Too far above gold (6 + 5 = 11 < 14)
        ScoredOffer(slot_index=0, item_id="mythic_far", score=40.0, cost=14, reason="far"),
        # Within 5g and >= 18.0 -> lock target!
        ScoredOffer(
            slot_index=1,
            item_id="soulharvester",
            label="Soulharvester",
            score=28.0,
            cost=10,
            reason="scythe_carry",
        ),
        # Within 5g but below lock score 18.0
        ScoredOffer(slot_index=2, item_id="lantern", score=12.0, cost=8, reason="decent"),
    ]

    step_lock = planner.plan_step(
        obs,
        offers,
        min_buy_score=5.0,
        rerolls_used=0,
        max_rerolls=3,
        can_lock=True,
        can_banish=True,
    )
    assert step_lock.action == "lock"
    assert step_lock.slot_index == 1
    assert step_lock.item_id == "soulharvester"

    # Once already locked (or when can_lock=False), moves on to reroll.
    step_after_lock = planner.plan_step(
        obs,
        offers,
        min_buy_score=5.0,
        rerolls_used=0,
        max_rerolls=3,
        can_lock=True,
        can_banish=True,
        already_locked_labels={"soulharvester"},
    )
    assert step_after_lock.action == "reroll"

    step_no_lock = planner.plan_step(
        obs,
        offers,
        min_buy_score=5.0,
        rerolls_used=0,
        max_rerolls=3,
        can_lock=False,
        can_banish=False,
    )
    assert step_no_lock.action == "reroll"


def test_shop_planner_banish_priority_and_budget_gates() -> None:
    planner = ShopPlanner(hero="ronan")
    obs = _make_observed(gold=10, round_num=7, empty_count=5)
    offers = [
        # Common junk is never banished (rank 0).
        ScoredOffer(slot_index=0, item_id="rock", score=-30.0, cost=2, rarity="common"),
        # Rare junk (rank 1)
        ScoredOffer(slot_index=1, item_id="bad_rare", score=-25.0, cost=6, rarity="rare"),
        # Legendary junk (rank 3) -> highest rarity priority!
        ScoredOffer(
            slot_index=2,
            item_id="bad_legendary",
            score=-20.0,
            cost=12,
            rarity="legendary",
            reason="off_archetype",
        ),
    ]

    step_banish = planner.plan_step(
        obs,
        offers,
        min_buy_score=2.5,
        rerolls_used=0,
        max_rerolls=3,
        can_lock=True,
        can_banish=True,
        banish_uses=0,
    )
    assert step_banish.action == "banish"
    assert step_banish.slot_index == 2
    assert step_banish.item_id == "bad_legendary"
    assert "banish_legendary" in step_banish.reason

    # 2nd banish in same turn skips Rare (rank 1) when gold >= 20, only allows Epic+ (rank >= 2).
    rich_obs = _make_observed(gold=22, round_num=9, empty_count=5)
    only_rare = [ScoredOffer(slot_index=1, item_id="bad_rare", score=-25.0, cost=6, rarity="rare")]
    step_skip_rare_second = planner.plan_step(
        rich_obs,
        only_rare,
        min_buy_score=2.5,
        rerolls_used=0,
        max_rerolls=3,
        can_lock=False,
        can_banish=True,
        banish_uses=1,
        turn_banishes=1,
    )
    assert step_skip_rare_second.action == "reroll"

    # Match cap reached (banish_uses == 5) disables banish.
    step_capped = planner.plan_step(
        obs,
        offers,
        min_buy_score=2.5,
        rerolls_used=3,
        max_rerolls=3,
        can_lock=False,
        can_banish=True,
        banish_uses=5,
    )
    assert step_capped.action == "fight"


def test_shop_planner_reroll_vs_fight_decisions() -> None:
    ronan = ShopPlanner(hero="ronan")

    # Ronan R2 with 4g meets early min_reroll_gold=4 -> reroll.
    obs_r2 = _make_observed(gold=4, round_num=2, empty_count=6)
    step_r2 = ronan.plan_step(
        obs_r2,
        (),
        min_buy_score=2.5,
        rerolls_used=0,
        max_rerolls=2,
        can_lock=False,
        can_banish=False,
    )
    assert step_r2.action == "reroll"

    # Ronan R5 with 5g is below mid/late min_reroll_gold=6 -> fight.
    obs_r5 = _make_observed(gold=5, round_num=5, empty_count=6)
    step_r5 = ronan.plan_step(
        obs_r5,
        (),
        min_buy_score=2.5,
        rerolls_used=0,
        max_rerolls=2,
        can_lock=False,
        can_banish=False,
    )
    assert step_r5.action == "fight"
    assert step_r5.reason == "low_gold_for_reroll"

    # Rerolls exhausted -> fight.
    obs_rich = _make_observed(gold=15, round_num=5, empty_count=6)
    step_exhausted = ronan.plan_step(
        obs_rich,
        (),
        min_buy_score=2.5,
        rerolls_used=2,
        max_rerolls=2,
        can_lock=False,
        can_banish=False,
    )
    assert step_exhausted.action == "fight"
    assert step_exhausted.reason == "rerolls_exhausted"


def test_gesture_executor_against_dry_run_controller() -> None:
    ctrl = DryRunController(resolution=(720, 1600))
    executor = GestureExecutor(ctrl, max_retries=1, retry_delay_s=0.0)

    r_click = executor.click(360, 800)
    r_drag = executor.drag(100, 200, 400, 600, duration_ms=350)
    r_rot = executor.drag_and_rotate(
        120, 220, 420, 620, rotation_steps=1, tap_x=600, tap_y=900, duration_ms=400
    )
    # rotation_steps % 4 == 0 delegates cleanly to drag.
    r_rot0 = executor.drag_and_rotate(10, 20, 30, 40, rotation_steps=4, duration_ms=250)

    assert r_click.ok and r_click.op == "click" and r_click.attempts == 1
    assert r_drag.ok and r_drag.op == "drag" and r_drag.attempts == 1
    assert r_rot.ok and r_rot.op == "drag_and_rotate" and r_rot.attempts == 1
    assert r_rot0.ok and r_rot0.op == "drag" and r_rot0.attempts == 1
    assert len(executor.history) == 4

    assert [entry["op"] for entry in ctrl.gesture_log] == [
        "click",
        "drag",
        "drag_and_rotate",
        "drag",
    ]
    assert ctrl.gesture_log[2]["rotation_steps"] == 1
    assert ctrl.gesture_log[2]["tap_x"] == 600


def test_gesture_executor_retries_transient_failures_and_stops_at_cap() -> None:
    sleeps: list[float] = []

    class _FlakyController(DryRunController):
        def __init__(self, fail_clicks: int, fail_drags: int) -> None:
            super().__init__()
            self._fail_clicks = fail_clicks
            self._fail_drags = fail_drags

        def click(self, x: int, y: int) -> bool:
            if self._fail_clicks > 0:
                self._fail_clicks -= 1
                raise RuntimeError("transient adb hiccup")
            return super().click(x, y)

        def drag(
            self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300
        ) -> bool:
            if self._fail_drags > 0:
                self._fail_drags -= 1
                return False
            return super().drag(x1, y1, x2, y2, duration_ms=duration_ms)

    ctrl = _FlakyController(fail_clicks=1, fail_drags=3)
    executor = GestureExecutor(
        ctrl,
        max_retries=2,
        retry_delay_s=0.05,
        sleep_fn=sleeps.append,
    )

    res_click = executor.click(100, 200)
    assert res_click.ok is True
    assert res_click.attempts == 2
    assert sleeps == [0.05]

    res_drag = executor.drag(10, 20, 30, 40)
    assert res_drag.ok is False
    assert res_drag.attempts == 3
    assert res_drag.detail == "controller_returned_false"
    assert sleeps == [0.05, 0.05, 0.05]


def test_actions_exposes_turn_phase_seams() -> None:
    cal = load_calibration()
    catalog = load_catalog()
    ctrl = DryRunController()
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog)
    action = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        hero="enoch",
        settle_delay_s=0.0,
    )

    assert isinstance(action.board_observer, BoardObserver)
    assert isinstance(action.shop_planner, ShopPlanner)
    assert isinstance(action.gestures, GestureExecutor)
    assert action.shop_planner.hero == "enoch"
