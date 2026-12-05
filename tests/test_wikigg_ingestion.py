"""Unit tests for backpackbrawl.wiki.gg loaders and full catalog integration."""

from __future__ import annotations

from collections import Counter

from backpack_brawl_bot.models import (
    Coord,
    RecipeDef,
    load_catalog,
    load_full_catalog,
    load_wikigg_heroes,
    load_wikigg_items,
    load_wikigg_recipes,
)

EXPECTED_HERO_IDS: frozenset[str] = frozenset(
    {
        "buzz",
        "celeste",
        "chana",
        "dorf",
        "enoch",
        "fern",
        "harkon",
        "hob_gang",
        "kragg",
        "morrow",
        "mycella",
        "nymphedora",
        "pepper",
        "ronan",
        "sage",
        "tink",
        "zahir",
    }
)

EXPECTED_RARITIES: frozenset[str] = frozenset(
    {
        "Common",
        "Rare",
        "Epic",
        "Legendary",
        "Mythic",
        "Unique",
        "Relic",
        "Special",
    }
)


def test_load_wikigg_heroes_counts_and_structure() -> None:
    """Verify all 17 heroes, Shared info, 50 boons, 96 absorb effects, and 28 heists."""
    bundle = load_wikigg_heroes()

    assert len(bundle.heroes) == 17
    assert set(bundle.heroes.keys()) == EXPECTED_HERO_IDS
    assert bundle.shared.id == "shared"
    assert bundle.shared.wiki_page_exists is True

    assert len(bundle.boons) == 50
    assert all(boon.abilities or boon.level_up_abilities for boon in bundle.boons.values())
    assert len(bundle.absorb_effects) == 96
    assert len(bundle.heists) == 28
    assert all(heist.steps for heist in bundle.heists.values())

    ronan = bundle.heroes["ronan"]
    assert ronan.name == "Ronan"
    assert ronan.wiki_page_exists is True
    assert ronan.start_of_combat_stat == "Armor"
    assert ronan.start_of_combat_value == 5
    assert len(ronan.skins) >= 1
    assert ronan.lore.tagline
    assert ronan.level_unlocks


def test_load_wikigg_items_counts_rarities_and_grid_normalization() -> None:
    """Verify ~942 items across all 8 rarities, clean purchasable flags, and normalized grids."""
    items = load_wikigg_items()

    assert len(items) == 942
    rarities = {item.rarity for item in items.values()}
    assert rarities == EXPECTED_RARITIES

    heroes = {item.hero for item in items.values()}
    assert "Shared" in heroes
    assert len(heroes) == 18  # 17 heroes + Shared

    grid_items = [item for item in items.values() if item.cells]
    assert len(grid_items) >= 840
    for item in items.values():
        assert isinstance(item.purchasable, bool)
        if item.cells:
            assert min(r for r, _ in item.cells) == 0
            assert min(c for _, c in item.cells) == 0

    sword = items["wooden_sword"]
    assert sword.name == "Wooden Sword"
    assert sword.purchasable is True
    assert sword.cells == ((0, 0), (1, 0))
    assert sword.damage_min == 2.0
    assert sword.damage_max == 4.0


def test_load_wikigg_recipes_integrity_and_key_chains() -> None:
    """Verify deduplicated recipe graph and key Ronan/Shared crafting chains."""
    items = load_wikigg_items()
    recipes = load_wikigg_recipes()

    assert len(recipes) >= 450
    recipe_ids = [r.id for r in recipes]
    assert len(recipe_ids) == len(set(recipe_ids)), "Duplicate recipe IDs in wikigg_recipes.json"

    by_result: dict[str, list[tuple[str, ...]]] = {}
    for rec in recipes:
        assert len(rec.ingredients) >= 2
        by_result.setdefault(rec.result_id, []).append(tuple(sorted(rec.ingredients)))

    expected_chains: dict[str, tuple[str, str]] = {
        "spiked_shield": ("tusk", "wooden_buckler"),
        "iron_sword": ("wooden_sword", "wooden_sword"),
        "jagged_blade": ("cactus", "wooden_sword"),
        "fanged_blade": ("fanged_axe", "jagged_blade"),
        "excalibur": ("champion_s_ripper", "knight_s_sigil"),
    }
    for result_id, expected_pair in expected_chains.items():
        assert result_id in items, f"Result item {result_id} missing from wikigg_items"
        assert result_id in by_result, f"Recipe for {result_id} missing from wikigg_recipes"
        assert expected_pair in by_result[result_id], (
            f"Expected {expected_pair} for {result_id}, got {by_result[result_id]}"
        )

    assert "twinmaw" in by_result
    assert len(by_result["twinmaw"]) >= 2


def test_load_full_catalog_integrates_wikigg_items_and_recipes() -> None:
    """Verify load_full_catalog() merges wiki.gg items, recipes, and preserves curated overrides."""
    catalog = load_full_catalog()

    assert catalog.starter_seed is False
    assert len(catalog.items) >= 942

    # Key wiki.gg items previously missing from unlocked_catalog.json are now present
    for item_id in ("tusk", "fanged_axe", "fanged_blade", "knight_s_sigil", "excalibur"):
        assert item_id in catalog.items, f"Missing wiki.gg item {item_id} in full catalog"
        item = catalog.get_item(item_id)
        assert len(item.cells) >= 1

    # All recipes conform to 2-ingredient RecipeDef schema with valid item references
    # (starter-seed placeholder recipes may omit result items from items_starter.json).
    starter_recipe_ids = set(load_catalog().recipes.keys())
    assert len(catalog.recipes) >= 350
    for rec_id, rec in catalog.recipes.items():
        assert isinstance(rec, RecipeDef)
        assert rec.id == rec_id
        assert len(rec.ingredients) == 2
        assert rec.ingredients[0] in catalog.items
        assert rec.ingredients[1] in catalog.items
        if rec_id not in starter_recipe_ids:
            assert rec.result_id in catalog.items

    # Key Ronan/Shared recipes reflect accurate wiki.gg ingredients
    expected_catalog_recipes: dict[str, Counter[str]] = {
        "spiked_shield": Counter(("wooden_buckler", "tusk")),
        "iron_sword": Counter(("wooden_sword", "wooden_sword")),
        "jagged_blade": Counter(("wooden_sword", "cactus")),
        "fanged_blade": Counter(("jagged_blade", "fanged_axe")),
        "excalibur": Counter(("champion_s_ripper", "knight_s_sigil")),
    }
    for rec_id, expected_ings in expected_catalog_recipes.items():
        assert rec_id in catalog.recipes, f"Missing recipe {rec_id} in full catalog"
        assert Counter(catalog.get_recipe(rec_id).ingredients) == expected_ings

    # Verified wiki.gg geometry is preserved (never clobbered by legacy curated overrides)
    scythe = catalog.get_item("grim_scythe")
    assert set(scythe.cells) == {
        Coord(row=0, col=0),
        Coord(row=0, col=1),
        Coord(row=1, col=0),
        Coord(row=2, col=0),
    }
    pumpkin = catalog.get_item("harvest_pumpkin")
    assert set(pumpkin.cells) == {Coord(row=0, col=0), Coord(row=0, col=1)}
    assert len(pumpkin.stars) == 6
    sickle = catalog.get_item("simple_sickle")
    assert set(sickle.cells) == {Coord(row=0, col=0), Coord(row=0, col=1), Coord(row=1, col=0)}
    assert Counter(catalog.get_recipe("grim_scythe").ingredients) == Counter(
        ("simple_sickle", "harvest_skull")
    )
