"""Tests for full catalog builder, hero loader, CP-STAT telemetry, and stamina-aware CP-SAT."""

from __future__ import annotations

import time

from backpack_brawl_bot.models import (
    Coord,
    CPStatReport,
    GameState,
    GridState,
    PlacedItem,
    ScreenState,
    ShopOffer,
    load_catalog,
    load_full_catalog,
    load_heroes,
)
from backpack_brawl_bot.solver import (
    PlacementSolver,
    ShopPolicy,
    choose_shop_actions,
    compute_board_stats,
)


def _make_mask(rows: int, cols: int, *, default: bool = True) -> list[list[bool]]:
    return [[default for _ in range(cols)] for _ in range(rows)]


def test_load_heroes_parses_all_10_with_compound_stats() -> None:
    heroes = load_heroes()
    assert len(heroes) == 10
    assert set(heroes.keys()) >= {"enoch", "ronan", "skara", "mycella", "zahir", "buzz"}

    enoch = heroes["enoch"]
    assert enoch.name == "Enoch"
    assert enoch.health == 120.0
    assert enoch.armor == 30.0
    assert enoch.stamina == 6.0
    assert enoch.stamina_regen == 1.15
    assert enoch.crit_damage == 0.60
    assert enoch.sale_chance == 0.20
    assert enoch.lives == 5

    # Compound values ("105+10", "5.5 +0.5", "0+10", raw_ocr 2-column tail fix)
    assert heroes["skara"].health == 115.0
    assert heroes["mycella"].stamina == 6.0
    assert heroes["ronan"].armor == 10.0
    assert heroes["ronan"].sale_chance == 0.10
    assert heroes["ronan"].lives == 4
    assert heroes["zahir"].health == 85.0
    assert heroes["zahir"].stamina_regen == 1.0


def test_load_full_catalog_fixes_ocr_offset_and_registers_recipes() -> None:
    starter = load_catalog()
    assert starter.starter_seed is True

    full = load_full_catalog()
    assert full.starter_seed is False
    assert len(full.items) >= 422
    assert load_catalog(include_unlocked=True).starter_seed is False

    # Verify raw_ocr 3-column offset fix (skipping stray glyph "汉")
    bumble = full.get_item("bumble_rat")
    assert bumble.damage_min == 6.0
    assert bumble.damage_max == 8.0
    assert bumble.accuracy == 0.80
    assert bumble.stamina_cost == 0.0
    assert bumble.cooldown == 3.3
    assert bumble.crit_chance == 0.05
    assert bumble.crit_damage == 0.55
    assert "bee" in bumble.tags

    sickle = full.get_item("simple_sickle")
    assert sickle.hero == "Enoch"
    assert sickle.damage_min == 6.0
    assert sickle.damage_max == 8.0
    assert sickle.accuracy == 0.85
    assert sickle.stamina_cost == 1.27
    assert sickle.cooldown == 2.5
    assert sickle.crit_chance == 0.10
    assert sickle.crit_damage == 0.60

    scythe = full.get_item("grim_scythe")
    assert scythe.damage_min == 11.0
    assert scythe.damage_max == 17.0
    assert scythe.stamina_cost == 1.5
    assert scythe.cooldown == 2.8

    # Verify Enoch, Ronan, and Shared recipes
    for recipe_id in ("grim_scythe", "jack_o_lantern", "spiked_shield", "chainmail", "honed_sword"):
        assert recipe_id in full.recipes
        rec = full.get_recipe(recipe_id)
        assert rec.ingredients[0] in full.items
        assert rec.ingredients[1] in full.items


def test_compute_board_stats_reports_stamina_and_combat_telemetry() -> None:
    catalog = load_full_catalog()
    enoch = load_heroes()["enoch"]

    mask = _make_mask(4, 4, default=True)
    grid = GridState(
        rows=4,
        cols=4,
        unlocked_mask=mask,
        bag_bonuses={(0, 0): (("weapon",), 1.5)},
        placed_items=[
            PlacedItem(instance_id="s1", item_id="simple_sickle", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="s2", item_id="simple_sickle", origin=Coord(row=0, col=1)),
            PlacedItem(instance_id="s3", item_id="simple_sickle", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="sk1", item_id="harvest_skull", origin=Coord(row=0, col=3)),
        ],
    )
    report = compute_board_stats(grid, catalog, hero=enoch)
    assert isinstance(report, CPStatReport)
    assert report.placed_count == 4
    assert report.unlocked_cells == 16
    assert report.occupied_cells == 7  # 3x (2x1) + 1x (1x1)
    assert report.weapon_count == 3
    assert report.bag_bonus_hits == 1
    assert report.craft_pair_count >= 1
    assert report.stamina_regen_per_sec == 1.15
    # 3 * (1.27 / 2.5) = 1.524 > 1.15 -> starved
    assert report.stamina_demand_per_sec > 1.5
    assert report.stamina_starved is True
    assert report.stamina_utilization > 1.3
    assert report.estimated_dps > 0.0


def test_placement_solver_stamina_overdraft_penalty_and_prior_placements() -> None:
    catalog = load_full_catalog()
    enoch = load_heroes()["enoch"]

    mask = _make_mask(5, 5, default=True)
    grid = GridState(
        rows=5,
        cols=5,
        unlocked_mask=mask,
        storage_items=["simple_sickle", "simple_sickle", "simple_sickle", "simple_sickle"],
    )
    solver = PlacementSolver(time_limit_s=1.0, num_search_workers=2)

    # Without stamina penalty: places all 4 sickles
    sol_free = solver.solve(grid, catalog)
    assert len(sol_free.placements) == 4

    # With default stamina penalty (18.0/s): drops excess 4th sickle
    sol_capped = solver.solve(
        grid,
        catalog,
        stamina_regen=enoch.stamina_regen,
        stamina_overdraft_penalty=18.0,
    )
    assert len(sol_capped.placements) < len(sol_free.placements)
    stats_free = compute_board_stats(grid, catalog, hero=enoch, solution=sol_free)
    stats_capped = compute_board_stats(grid, catalog, hero=enoch, solution=sol_capped)
    assert stats_capped.stamina_demand_per_sec < stats_free.stamina_demand_per_sec

    # With strict stamina penalty (25.0/s): eliminates stamina starvation completely (<= 2 sickles)
    sol_strict = solver.solve(
        grid,
        catalog,
        stamina_regen=enoch.stamina_regen,
        stamina_overdraft_penalty=25.0,
    )
    assert len(sol_strict.placements) <= 2
    stats_strict = compute_board_stats(grid, catalog, hero=enoch, solution=sol_strict)
    assert not stats_strict.stamina_starved

    # Prior placements warm-start keeps poses stable on re-solve
    grid_placed = GridState(
        rows=5,
        cols=5,
        unlocked_mask=mask,
        placed_items=sol_strict.placements,
    )
    t0 = time.perf_counter()
    sol_warm = solver.solve(
        grid_placed,
        catalog,
        stamina_regen=enoch.stamina_regen,
        stamina_overdraft_penalty=25.0,
        prior_placements=sol_strict.placements,
    )
    assert (time.perf_counter() - t0) < 1.0
    assert {(p.instance_id, p.origin, p.rotation) for p in sol_warm.placements} == {
        (p.instance_id, p.origin, p.rotation) for p in sol_strict.placements
    }


def test_enoch_craft_adjacency_places_grim_scythe_ingredients_together() -> None:
    catalog = load_full_catalog()
    mask = _make_mask(4, 4, default=True)
    grid = GridState(
        rows=4,
        cols=4,
        unlocked_mask=mask,
        placed_items=[
            PlacedItem(instance_id="sickle_1", item_id="simple_sickle", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="skull_1", item_id="harvest_skull", origin=Coord(row=3, col=3)),
        ],
    )
    sol = PlacementSolver(time_limit_s=1.0).solve(grid, catalog)
    assert ("sickle_1", "skull_1") in sol.craft_pairs


def test_shop_policy_recommends_sell_when_board_full() -> None:
    catalog = load_full_catalog()
    enoch = load_heroes()["enoch"]

    # 2x2 unlocked board completely filled with 4 weak 1x1 items
    mask = _make_mask(2, 2, default=True)
    grid = GridState(
        rows=2,
        cols=2,
        unlocked_mask=mask,
        placed_items=[
            PlacedItem(instance_id="a1", item_id="empty_flask", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="a2", item_id="red_apple", origin=Coord(row=0, col=1)),
            PlacedItem(instance_id="a3", item_id="red_apple", origin=Coord(row=1, col=0)),
            PlacedItem(instance_id="a4", item_id="red_apple", origin=Coord(row=1, col=1)),
        ],
    )
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=6,
        gold=10,
        grid=grid,
        shop_offers=[
            ShopOffer(slot_index=0, item_id="grim_scythe", cost=8, confidence=0.95),
        ],
    )
    actions = choose_shop_actions(state, catalog, hero=enoch)
    sell_actions = [a for a in actions if a.op.kind == "sell"]
    assert sell_actions, "Expected a sell recommendation on a 100% full board with weak items"
    assert sell_actions[0].op.item_id == "empty_flask"
    assert sell_actions[0].op.src_cell == Coord(row=0, col=0)

    # Also verify ShopPolicy.choose_actions accepts hero directly
    policy = ShopPolicy()
    actions2 = policy.choose_actions(state, catalog, hero=enoch, stamina_overdraft_penalty=18.0)
    assert any(a.op.kind == "sell" for a in actions2)
