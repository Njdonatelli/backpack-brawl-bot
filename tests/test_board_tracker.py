"""Tests for PersistentBoardTracker, vision reconciliation, crafting, and JSON persistence."""

from __future__ import annotations

from pathlib import Path

from backpack_brawl_bot.models import (
    Coord,
    GridState,
    PlacedItem,
    PlacementSolution,
    ScreenState,
    ShopOffer,
    load_catalog,
)
from backpack_brawl_bot.state import PersistentBoardTracker, RoundSnapshot, TrackedItem


def test_for_hero_initializes_ronan_enoch_and_default() -> None:
    catalog = load_catalog()

    ronan = PersistentBoardTracker.for_hero("Ronan", catalog)
    assert ronan.hero == "ronan"
    assert ronan.round_num == 1
    assert ronan.unlocked_cell_count() == 16
    assert (2, 4) in ronan.bag_bonuses
    assert ronan.weapon_count(catalog) >= 1
    assert len(ronan.placed_items) >= 2

    enoch = PersistentBoardTracker.for_hero("enoch", catalog)
    assert enoch.hero == "enoch"
    assert enoch.unlocked_cell_count() == 16
    assert (2, 4) in enoch.bag_bonuses
    assert len(enoch.placed_items) >= 2

    other = PersistentBoardTracker.for_hero("chana", catalog)
    assert other.hero == "chana"
    assert other.unlocked_cell_count() == 16
    assert len(other.placed_items) >= 1


def test_mutations_bag_buy_move_sell_storage_boon_relic() -> None:
    catalog = load_catalog()
    tracker = PersistentBoardTracker.for_hero("ronan", catalog)
    start_gold = tracker.gold
    start_unlocked = tracker.unlocked_cell_count()

    # Bag expansion
    added_cells = tracker.record_bag_expansion(
        [Coord(row=0, col=3), Coord(row=0, col=4)],
        bonus_tags=("weapon",),
        bonus_value=1.5,
        cost=3,
    )
    assert added_cells == 2
    assert tracker.unlocked_cell_count() == start_unlocked + 2
    assert tracker.gold == start_gold - 3
    assert tracker.bag_bonuses[(0, 3)] == (("weapon",), 1.5)

    # Buy onto board
    bought = tracker.record_buy(
        "whetstone",
        origin=Coord(row=0, col=3),
        cost=4,
        catalog=catalog,
    )
    assert bought is not None
    assert bought.item_id == "whetstone"
    assert tracker.gold == start_gold - 7

    # Move item
    moved = tracker.record_move(bought.instance_id, Coord(row=0, col=4), dst_rotation=90)
    assert moved is not None
    assert moved.origin == Coord(row=0, col=4)
    assert moved.rotation == 90

    # Storage add/remove
    tracker.record_storage_add("red_apple")
    assert "red_apple" in tracker.storage_items
    placed_from_storage = tracker.record_storage_remove(
        "red_apple", dst_origin=Coord(row=0, col=3), catalog=catalog
    )
    assert placed_from_storage is not None
    assert "red_apple" not in tracker.storage_items

    # Sell from board returns refund and credits gold
    gold_before_sell = tracker.gold
    refund = tracker.record_sell(instance_id=bought.instance_id, catalog=catalog)
    assert refund == catalog.get_item("whetstone").sell_value
    assert tracker.gold == gold_before_sell + refund
    assert all(ti.instance_id != bought.instance_id for ti in tracker.placed_items)

    # Boon and relic deduplication
    tracker.record_boon("Iron Will")
    tracker.record_boon("Iron Will")
    tracker.record_relic("Spiked Crown")
    assert tracker.boons == ["Iron Will"]
    assert tracker.relics == ["Spiked Crown"]


def test_reconcile_observation_preserves_weapons_and_monotonic_mask() -> None:
    catalog = load_catalog()
    tracker = PersistentBoardTracker.for_hero("enoch", catalog)
    tracker.placed_items.clear()

    # Turn 1: buy a weapon (not recognized by template matching on turn 2, only occupied cells)
    w1 = tracker.record_buy(
        "simple_sickle",
        origin=Coord(row=1, col=3),
        cost=4,
        category="weapon",
        stamina_cost=1.2,
        cooldown=2.0,
        cells_override=(Coord(row=1, col=3), Coord(row=2, col=3)),
    )
    assert w1 is not None
    assert tracker.weapon_count(catalog) == 1
    assert tracker.stamina_weapon_count(catalog) == 1
    assert tracker.stamina_demand_per_sec(catalog) == 0.6

    # Turn 2: vision sees a partially occluded mask (only 4 cells) and no template match,
    # but cell (1, 3) is still occupied -> unlocked_mask must NOT shrink and weapon must persist!
    occluded_mask = [[False] * 9 for _ in range(7)]
    occluded_mask[1][3] = True
    occluded_mask[0][3] = True  # newly unlocked cell
    obs_grid = GridState(
        rows=7,
        cols=9,
        unlocked_mask=occluded_mask,
        placed_items=[],
        storage_items=[],
    )
    stats = tracker.reconcile_observation(
        obs_grid,
        occupied_cells={Coord(row=1, col=3), Coord(row=2, col=3)},
        round_num=2,
        gold=11,
        catalog=catalog,
    )
    assert tracker.unlocked_cell_count() == 17  # 16 + 1 new, never shrank!
    assert stats["preserved"] == 1
    assert stats["removed"] == 0
    assert tracker.weapon_count(catalog) == 1
    assert tracker.round_num == 2
    assert tracker.gold == 11

    # Turn 3: weapon cells cleared and a newly recognized whetstone appears at (3, 3)
    obs_grid_3 = GridState(
        rows=7,
        cols=9,
        unlocked_mask=occluded_mask,
        placed_items=[
            PlacedItem(
                instance_id="obs_1",
                item_id="whetstone",
                origin=Coord(row=3, col=3),
                rotation=0,
            )
        ],
    )
    stats3 = tracker.reconcile_observation(
        obs_grid_3,
        occupied_cells={Coord(row=3, col=3)},
        round_num=3,
        catalog=catalog,
    )
    assert stats3["removed"] == 1
    assert stats3["added"] == 1
    assert tracker.weapon_count(catalog) == 0
    assert [ti.item_id for ti in tracker.placed_items] == ["whetstone"]


def test_apply_pending_crafts_and_advance_round() -> None:
    catalog = load_catalog()
    tracker = PersistentBoardTracker.for_hero("ronan", catalog)
    tracker.placed_items.clear()

    # Check if starter catalog has a recipe whose result_id is also in catalog.items.
    valid_recipe = next(
        (r for r in catalog.recipes.values() if r.result_id in catalog.items),
        None,
    )
    if valid_recipe is not None:
        ing_a, ing_b = valid_recipe.ingredients
        tracker.record_buy(ing_a, origin=Coord(row=1, col=3), cost=0, catalog=catalog)
        tracker.record_buy(ing_b, origin=Coord(row=1, col=4), cost=0, catalog=catalog)
        crafted = tracker.apply_pending_crafts(catalog)
        assert crafted == [(ing_a, ing_b, valid_recipe.result_id)]
        assert any(ti.item_id == valid_recipe.result_id for ti in tracker.placed_items)

    snap = tracker.advance_round(won=True, gold_income=9, catalog=catalog)
    assert isinstance(snap, RoundSnapshot)
    assert snap.won is True
    assert tracker.trophies == 1
    assert tracker.lives == 5
    assert tracker.round_num == 2
    assert len(tracker.round_history) == 1

    snap2 = tracker.advance_round(won=False, gold_income=10, catalog=catalog)
    assert snap2.won is False
    assert tracker.trophies == 1
    assert tracker.lives == 4
    assert tracker.round_num == 3
    assert len(tracker.round_history) == 2


def test_apply_solution_and_json_roundtrip(tmp_path: Path) -> None:
    catalog = load_catalog()
    tracker = PersistentBoardTracker.for_hero("ronan", catalog)
    tracker.record_storage_add("whetstone")
    first_id = tracker.placed_items[0].instance_id
    first_item_id = tracker.placed_items[0].item_id

    sol = PlacementSolution(
        status="OPTIMAL",
        objective_value=25.0,
        placements=[
            PlacedItem(
                instance_id=first_id,
                item_id=first_item_id,
                origin=Coord(row=2, col=4),
                rotation=90,
            ),
            PlacedItem(
                instance_id="storage_0_whetstone",
                item_id="whetstone",
                origin=Coord(row=1, col=3),
                rotation=0,
            ),
        ],
        unplaced_instance_ids=[ti.instance_id for ti in tracker.placed_items[1:]],
        active_star_hits=2,
        craft_pairs=[],
        solve_ms=5.0,
    )
    tracker.apply_solution(sol, catalog=catalog)
    assert any(ti.origin == Coord(row=2, col=4) and ti.rotation == 90 for ti in tracker.placed_items)
    assert any(ti.item_id == "whetstone" for ti in tracker.placed_items)
    assert "whetstone" not in tracker.storage_items

    # Export to GameState
    gs = tracker.to_game_state(
        screen=ScreenState.SHOP,
        shop_offers=[ShopOffer(slot_index=0, item_id="red_apple", cost=2)],
    )
    assert gs.screen == ScreenState.SHOP
    assert gs.round_num == tracker.round_num
    assert len(gs.shop_offers) == 1

    # Save and reload JSON
    out_file = tracker.save_json(tmp_path / "match_state.json")
    assert out_file.exists()
    reloaded = PersistentBoardTracker.load_json(out_file)
    assert reloaded.hero == tracker.hero
    assert reloaded.round_num == tracker.round_num
    assert reloaded.gold == tracker.gold
    assert reloaded.unlocked_cell_count() == tracker.unlocked_cell_count()
    assert reloaded.bag_bonuses == tracker.bag_bonuses
    assert len(reloaded.placed_items) == len(tracker.placed_items)
    assert isinstance(reloaded.placed_items[0], TrackedItem)


def test_full_catalog_enoch_craft_and_cpstat() -> None:
    from backpack_brawl_bot.models import load_full_catalog, load_heroes
    from backpack_brawl_bot.solver import compute_board_stats

    catalog = load_full_catalog()
    heroes = load_heroes()
    tracker = PersistentBoardTracker.for_hero("enoch", catalog, heroes=heroes)
    assert tracker.lives == heroes["enoch"].lives
    assert any(ti.item_id == "simple_sickle" for ti in tracker.placed_items)

    # Place harvest_skull adjacent to simple_sickle and craft grim_scythe.
    sickle = next(ti for ti in tracker.placed_items if ti.item_id == "simple_sickle")
    adj_col = sickle.origin.col + 1
    tracker.placed_items = [sickle]
    tracker.record_buy(
        "harvest_skull",
        origin=Coord(row=sickle.origin.row, col=adj_col),
        cost=0,
        catalog=catalog,
    )
    crafted = tracker.apply_pending_crafts(catalog)
    assert any(res == "grim_scythe" for _, _, res in crafted)
    assert any(ti.item_id == "grim_scythe" for ti in tracker.placed_items)

    report = compute_board_stats(tracker.to_grid_state(), catalog, hero=heroes["enoch"])
    snap = tracker.snapshot(cpstat=report, catalog=catalog)
    assert snap.cpstat is not None
    assert snap.cpstat["weapon_count"] >= 1


def test_shop_turn_action_persists_tracker_and_emits_cpstat(tmp_path: Path) -> None:
    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.automation.controller import DryRunController
    from backpack_brawl_bot.automation.runner import BotRunner
    from backpack_brawl_bot.models import GameState, MoveOp, load_full_catalog, load_heroes
    from backpack_brawl_bot.solver import ShopAction
    from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration

    cal = load_calibration()
    catalog = load_full_catalog()
    heroes = load_heroes()
    ctrl = DryRunController()
    recognizer = BoardRecognizer(cal=cal, templates=TemplateLibrary())
    tracker = PersistentBoardTracker.for_hero("enoch", catalog, heroes=heroes)

    action = BackpackShopTurnAction(
        recognizer=recognizer,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        max_shop_steps=2,
        settle_delay_s=0.0,
        hero="enoch",
        tracker=tracker,
        hero_def=heroes["enoch"],
    )

    # Turn 1: observe empty vision grid (simulating missed template matches); tracker must retain starter weapon.
    obs_state = GameState(
        screen=ScreenState.SHOP,
        round_num=1,
        gold=8,
        lives=5,
        trophies=0,
        grid=GridState(
            rows=7,
            cols=9,
            unlocked_mask=[[False] * 9 for _ in range(7)],
            placed_items=[],
            storage_items=[],
        ),
        shop_offers=[],
    )
    summary1 = action.execute_turn(obs_state)
    assert summary1["weapons_tracked"] >= 1
    assert "cpstat" in summary1
    assert summary1["cpstat"]["unlocked_cells"] >= 16

    # Verify sell-weak-item execution path when ShopPolicy returns a sell op.
    first_item = tracker.placed_items[0]

    class _SellPolicy:
        def choose_actions(
            self, state: GameState, cat: object, hero: object = None
        ) -> list[ShopAction]:
            del state, cat, hero
            return [
                ShopAction(
                    op=MoveOp(
                        kind="sell",
                        item_id=first_item.item_id,
                        src_cell=first_item.origin,
                    ),
                    score=5.0,
                    reason="sell weak item",
                )
            ]

    sell_action = BackpackShopTurnAction(
        recognizer=recognizer,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        shop_policy=_SellPolicy(),  # type: ignore[arg-type]
        max_shop_steps=1,
        settle_delay_s=0.0,
        hero="enoch",
        tracker=tracker,
        hero_def=heroes["enoch"],
    )
    summary_sell = sell_action.execute_turn(obs_state)
    assert summary_sell["sells"] == 1

    # Verify BotRunner.run_dry persists tracker state JSON in runs_dir.
    runner = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=recognizer,
        runs_dir=tmp_path,
        heroes=heroes,
    )
    report = runner.run_dry(max_matches=1, max_turns=2, hero="enoch")
    state_json = report.log_path.parent / f"{report.log_path.stem}_m1_state.json"
    assert state_json.exists()
    loaded = PersistentBoardTracker.load_json(state_json)
    assert loaded.hero == "enoch"
