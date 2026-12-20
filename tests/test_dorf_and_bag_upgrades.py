"""Regression tests for Dorf 11-win critic-panel upgrades, bag affinity, and 16:10 anchoring."""

from __future__ import annotations

from pathlib import Path

from backpack_brawl_bot.models import Coord, ItemDef, load_full_catalog
from backpack_brawl_bot.solver.board_ev import evaluate_board
from backpack_brawl_bot.solver.board_optimizer import rank_star_optimal_targets
from backpack_brawl_bot.solver.hero_strategy import (
    get_hero_profile,
    score_hero_boon,
    score_hero_offer,
)
from backpack_brawl_bot.solver.synergy import score_craft_path
from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker
from backpack_brawl_bot.vision.calibration import load_calibration
from backpack_brawl_bot.vision.tooltip import ItemTooltip


def test_dorf_profile_keeps_mining_inputs_and_values_snowballer_folded_steel() -> None:
    prof = get_hero_profile("dorf")
    for keep in ("rock", "pebble", "coal", "boulder", "snowball"):
        assert keep not in prof.junk_words

    coal_tip = ItemTooltip(
        name="Lumps of Coal",
        category="accessory",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc, rsn = score_hero_offer(
        "dorf",
        coal_tip,
        "lumps_of_coal",
        cost=2,
        on_sale=False,
        round_num=3,
        unlocked_cells=18,
        weapons_count=1,
        empty_cells=4,
    )
    assert sc > 0.0, f"Dorf should accept Lumps of Coal early, got {sc} ({rsn})"

    # Late raw-mat clutter cap triggers at R8+ when >=2 raw mats already on board.
    sc_late, rsn_late = score_hero_offer(
        "dorf",
        coal_tip,
        "lumps_of_coal",
        cost=2,
        on_sale=False,
        round_num=9,
        unlocked_cells=44,
        weapons_count=2,
        empty_cells=4,
        board_item_ids=["lumps_of_coal", "rock", "mining_pick"],
    )
    assert "dorf_raw_mat_cap" in rsn_late
    assert sc_late < sc

    assert score_hero_boon("dorf", "Snowballer") > 0.0
    assert score_hero_boon("dorf", "Folded Steel") >= 5.0


def test_multiset_and_partial_multi_recipe_craft_scoring() -> None:
    catalog = load_full_catalog()
    # 1x rock must NOT falsely trigger 3x rock -> boulder completion.
    ev_one = score_craft_path("rock", ["rock"], catalog, hero="dorf")
    assert "boulder" not in ev_one.direct_results

    # 2x rock on board + 1 offered rock completes 3x rock -> boulder.
    ev_two = score_craft_path("rock", ["rock", "rock"], catalog, hero="dorf")
    assert "boulder" in ev_two.direct_results
    assert ev_two.score_delta >= 12.0


def test_dorf_live_start_and_special_bag_straddle_bonus() -> None:
    catalog = load_full_catalog()
    tracker = PersistentBoardTracker.for_hero("dorf", catalog, live_start=True)
    assert sum(sum(r) for r in tracker.unlocked_mask) == 10
    assert (2, 4) in tracker.bag_bonuses
    assert "mineral" in tracker.bag_bonuses[(2, 4)][0]

    # Verify board_ev values Dorf Mining Chest items higher than generic filler.
    ev = evaluate_board(
        [ti.item_id for ti in tracker.placed_items],
        catalog,
        hero="dorf",
    )
    assert ev.hero_bag_ev > 0.0

    # Verify special-bag straddle bonus in rank_star_optimal_targets.
    mask = [[True] * 9 for _ in range(6)]
    plate = ItemDef(
        id="test_plate",
        name="Test Plate",
        width=2,
        height=2,
        cost=10,
        sell_value=5,
        base_power=6.0,
        rarity="epic",
        tags=["armor"],
        cells=[Coord(row=0, col=0), Coord(row=0, col=1), Coord(row=1, col=0), Coord(row=1, col=1)],
    )
    bonuses = {
        (0, 0): (("armor", "shield"), 3.0),
        (0, 1): (("weapon", "armor", "accessory"), 3.5),
        (0, 4): (("armor", "shield"), 3.0),
        (0, 5): (("armor", "shield"), 3.0),
    }
    all_empty = [Coord(row=r, col=c) for r in range(6) for c in range(9)]
    ranked = rank_star_optimal_targets(
        mask,
        all_empty,
        plate,
        catalog=catalog,
        placed_items=[],
        occupied_cells=set(),
        bag_bonuses=bonuses,
        limit=5,
    )
    assert ranked
    # Straddling both distinct bonus bags at (0,0)-(0,1) beats sitting on a single bag at (0,4)-(0,5).
    assert ranked[0].origin == Coord(row=0, col=0)


def test_native_tabs8_calibration_loads_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cal = load_calibration(repo_root / "config" / "calibration_1752x2800.yaml")
    assert cal.resolution.width == 1752
    assert cal.resolution.height == 2800
    assert cal.board_grid.x == 231
    assert cal.board_grid.width == 1288
