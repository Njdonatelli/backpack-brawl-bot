"""Tests for full catalog builder, hero loader, CP-STAT telemetry, and stamina-aware CP-SAT."""

from __future__ import annotations

import time

import pytest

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
from backpack_brawl_bot.sim.ghosts import (
    META_ARCHETYPES,
    generate_ghost_board,
    select_meta_archetype,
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

    # Verify live v8.1.x official_encyclopedia.json primary stats
    bumble = full.get_item("bumble_rat")
    assert bumble.damage_min == 4.0
    assert bumble.damage_max == 6.0
    assert bumble.accuracy == 0.75
    assert bumble.stamina_cost == 0.0
    assert bumble.cooldown == 3.3
    assert bumble.crit_chance == 0.05
    assert bumble.crit_damage == 0.5
    assert "bee" in bumble.tags

    sickle = full.get_item("simple_sickle")
    assert sickle.hero == "Enoch"
    assert sickle.damage_min == 4.0
    assert sickle.damage_max == 6.0
    assert sickle.accuracy == 0.75
    assert sickle.stamina_cost == 1.27
    assert sickle.cooldown == 2.5
    assert sickle.crit_chance == 0.05
    assert sickle.crit_damage == 0.5

    scythe = full.get_item("grim_scythe")
    assert scythe.damage_min == 10.0
    assert scythe.damage_max == 16.0
    assert scythe.stamina_cost == 1.5
    assert scythe.cooldown == 2.8

    # Verify Enoch, Ronan, and Shared canonical wiki recipes (no synthetic starter crafts)
    for recipe_id in ("grim_scythe", "jack_o_lantern", "spiked_shield", "chainmail", "endurance_potion"):
        assert recipe_id in full.recipes
        rec = full.get_recipe(recipe_id)
        assert rec.ingredients[0] in full.items
        assert rec.ingredients[1] in full.items
    assert "honed_sword" not in full.recipes
    assert "honed_dagger" not in full.recipes
    assert len(full.multi_recipes) >= 10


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
    # Use a non-self-crafting weapon so stamina overdraft penalty isn't offset by 2x craft pairs
    grid = GridState(
        rows=5,
        cols=5,
        unlocked_mask=mask,
        storage_items=["training_blade", "training_blade", "training_blade", "training_blade"],
    )
    solver = PlacementSolver(time_limit_s=1.0, num_search_workers=2)

    # Without stamina penalty: places all 4 weapons
    sol_free = solver.solve(grid, catalog)
    assert len(sol_free.placements) == 4

    # With default stamina penalty (18.0/s): drops excess weapons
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

    # With strict stamina penalty (25.0/s): eliminates stamina starvation completely (<= 2 weapons)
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
            PlacedItem(instance_id="sickle_2", item_id="simple_sickle", origin=Coord(row=2, col=2)),
        ],
    )
    sol = PlacementSolver(time_limit_s=1.0).solve(grid, catalog)
    assert ("sickle_1", "sickle_2") in sol.craft_pairs or ("sickle_2", "sickle_1") in sol.craft_pairs


def test_shop_policy_recommends_sell_when_board_full() -> None:
    catalog = load_full_catalog()
    enoch = load_heroes()["enoch"]

    # 2x2 unlocked board completely filled with 4 weak 1x1 items (rock is cheapest/weakest)
    mask = _make_mask(2, 2, default=True)
    grid = GridState(
        rows=2,
        cols=2,
        unlocked_mask=mask,
        placed_items=[
            PlacedItem(instance_id="a1", item_id="rock", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="a2", item_id="apple", origin=Coord(row=0, col=1)),
            PlacedItem(instance_id="a3", item_id="apple", origin=Coord(row=1, col=0)),
            PlacedItem(instance_id="a4", item_id="apple", origin=Coord(row=1, col=1)),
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
    assert sell_actions[0].op.item_id in {"rock", "apple"}

    # Also verify ShopPolicy.choose_actions accepts hero directly
    policy = ShopPolicy()
    actions2 = policy.choose_actions(state, catalog, hero=enoch, stamina_overdraft_penalty=18.0)
    assert any(a.op.kind == "sell" for a in actions2)


def test_curated_enoch_and_shared_item_overrides_and_recipes() -> None:
    catalog = load_full_catalog()

    # Core Enoch weapon progression preserves verified wiki.gg shapes + curated tags
    sickle = catalog.get_item("simple_sickle")
    assert len(sickle.cells) == 3  # 3-cell L-shape from wiki.gg
    assert "curse" in sickle.tags

    scythe = catalog.get_item("grim_scythe")
    assert len(scythe.cells) == 4  # 4-cell L-shape from wiki.gg
    assert "melee" in scythe.tags and "curse" in scythe.tags

    soulharvester = catalog.get_item("soulharvester")
    assert len(soulharvester.cells) == 5  # 5-cell L-shape from wiki.gg
    assert "curse" in soulharvester.tags

    # Pumpkins, lanterns, cats, scarecrow, bats, masks, bags
    jack = catalog.get_item("jack_o_lantern")
    assert len(jack.cells) == 2
    assert "pumpkin" in jack.tags and "fire" in jack.tags

    cat_lantern = catalog.get_item("cat_o_lantern")
    assert len(cat_lantern.cells) == 2
    assert "cat" in cat_lantern.tags and "pumpkin" in cat_lantern.tags

    scarecrow = catalog.get_item("scarecrow")
    assert len(scarecrow.cells) == 6

    patch = catalog.get_item("pumpkin_patch")
    assert patch.is_bag is True
    assert len(patch.cells) == 6
    assert "pumpkin" in patch.bag_bonus_tags

    soul_bag = catalog.get_item("bag_of_lost_souls")
    assert soul_bag.is_bag is True
    assert len(soul_bag.cells) == 4
    assert "weapon" in soul_bag.bag_bonus_tags
    assert soul_bag.bag_bonus_value > 0.0

    visor = catalog.get_item("bloodsucker_s_visage")
    assert len(visor.cells) == 2
    assert len(visor.stars) == 4
    assert "vampire" in visor.tags

    # Shared staples preserve verified footprints (chainmail 2x3, banana 3-cell L-shape)
    assert len(catalog.get_item("spiked_shield").cells) == 4
    assert len(catalog.get_item("spiked_shield").stars) == 0
    assert len(catalog.get_item("chainmail").cells) == 6
    assert len(catalog.get_item("whetstone").stars) == 2
    assert len(catalog.get_item("banana").cells) == 3
    assert len(catalog.get_item("endurance_potion").cells) >= 1

    # Live Season 8.1 Enoch recipe tree registered (3 bogus Unique recipes removed)
    expected_enoch_recipes = {
        "grim_scythe": ("simple_sickle", "simple_sickle"),
        "duskreaver": ("grim_scythe", "graveyard_soil"),
        "soulharvester": ("duskreaver", "weathered_skull"),
        "reaper_s_judgment": ("soulharvester", "werewolf_paw"),
        "jack_o_lantern": ("harvest_pumpkin", "lantern"),
        "cat_o_lantern": ("jack_o_lantern", "black_cat"),
        "scarecrow": ("cemetery_sweeper", "jack_o_lantern"),
        "flying_broomstick": ("cemetery_sweeper", "hag_s_hat"),
        "cemetery_sweeper": ("broom", "graveyard_soil"),
        "all_seeing_bat": ("cave_bat", "eyeball_vessel"),
        "haunted_bat": ("cave_bat", "harvest_skull"),
    }
    for rec_id, ing_pair in expected_enoch_recipes.items():
        assert rec_id in catalog.recipes, f"Missing Season 8 recipe {rec_id}"
        assert sorted(catalog.get_recipe(rec_id).ingredients) == sorted(ing_pair)
    for bogus_unique in ("pumpkin_patch", "rebirth_mask", "bloodsucker_s_visage"):
        assert bogus_unique not in catalog.recipes


def test_meta_ghost_archetypes_deterministic_and_synergistic() -> None:
    catalog = load_full_catalog()
    heroes = load_heroes()

    # Bronze/Silver/Gold do not force a meta archetype by default
    for low_rank in ("bronze", "silver", "gold"):
        low_ghost = generate_ghost_board(
            round_num=5,
            rank=low_rank,
            catalog=catalog,
            seed=11,
            heroes=heroes,
        )
        assert low_ghost.archetype is None

    # Diamond/Heroic/Legendary deterministically cycle through all 5 meta archetypes
    expected_ids = {arch.id for arch in META_ARCHETYPES}
    assert len(expected_ids) == 5
    for high_rank in ("diamond", "heroic", "legendary"):
        seen_by_round = {
            generate_ghost_board(
                round_num=r,
                rank=high_rank,
                catalog=catalog,
                seed=42,
                heroes=heroes,
            ).archetype
            for r in range(1, 6)
        }
        assert seen_by_round == expected_ids

    # Each meta archetype generates matching hero + archetype-aligned items + determinism
    for arch in META_ARCHETYPES:
        g1 = generate_ghost_board(
            round_num=12,
            rank="heroic",
            catalog=catalog,
            seed=99,
            heroes=heroes,
            archetype=arch.id,
        )
        g2 = generate_ghost_board(
            round_num=12,
            rank="heroic",
            catalog=catalog,
            seed=99,
            heroes=heroes,
            archetype=arch.id,
        )
        assert g1 == g2
        assert g1.archetype == arch.id
        assert g1.hero_name.lower() == arch.hero.lower()
        assert g1.item_count >= 3

        pref_tags = set(arch.preferred_tags)
        core_ids = set(arch.core_item_ids)
        aligned_count = sum(
            1
            for placed in g1.grid.placed_items
            if placed.item_id in core_ids
            or bool(set(catalog.get_item(placed.item_id).tags) & pref_tags)
        )
        assert aligned_count >= max(2, g1.item_count // 2), (
            f"Archetype {arch.id} placed only {aligned_count}/{g1.item_count} aligned items"
        )

    # Heroic Enoch archetype should trigger real star synergies via star-aware placement
    enoch_ghost = generate_ghost_board(
        round_num=14,
        rank="heroic",
        catalog=catalog,
        seed=7,
        heroes=heroes,
        archetype="enoch_curse_scythe_pumpkin",
    )
    enoch_stats = compute_board_stats(enoch_ghost.grid, catalog, hero=heroes["enoch"])
    assert enoch_stats.active_star_hits >= 1

    # Invalid archetype raises ValueError
    with pytest.raises(ValueError, match="Unknown archetype"):
        select_meta_archetype(seed=1, round_num=5, rank="heroic", archetype="nonexistent_arch")
