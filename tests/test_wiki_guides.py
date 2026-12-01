"""Tests for ingested Backpack Brawl wiki.gg guides and Ronan craft-graph updates."""

from __future__ import annotations

from backpack_brawl_bot.automation.actions import _RONAN_CRAFT_PARTNERS
from backpack_brawl_bot.models.guide_rules import (
    load_wiki_absorb_effects,
    load_wiki_buffs_debuffs,
    load_wiki_guides,
    load_wiki_item_types,
    load_wiki_season_2_items,
    lookup_wiki_item_category,
    reroll_cost,
    sale_price,
    sell_refund,
)
from backpack_brawl_bot.solver.ronan_strategy import score_ronan_boon, score_ronan_offer
from backpack_brawl_bot.vision.tooltip import ItemTooltip, parse_tooltip_texts


def test_wiki_guides_json_and_economy_formulas() -> None:
    guides = load_wiki_guides()
    assert guides["mechanics"]["inventory_grid"]["rows"] == 6
    assert guides["mechanics"]["inventory_grid"]["cols"] == 9
    assert guides["mechanics"]["round_milestones"]["relic_round"] == 5
    assert guides["mechanics"]["round_milestones"]["unique_round"] == 9
    assert guides["hero_playstyles"]["ronan"]["archetype"] == "tank"
    assert "thorns" in guides["hero_playstyles"]["ronan"]["focus"]

    # Basic_Guide reroll tiers: 1-5 -> 1g, 6-10 -> 2g, 11+ -> 3g
    assert reroll_cost(1) == 1
    assert reroll_cost(5) == 1
    assert reroll_cost(6) == 2
    assert reroll_cost(10) == 2
    assert reroll_cost(11) == 3

    # Sell refund = half rounded up; Sale price = 33% off rounded up
    assert sell_refund(3) == 2
    assert sell_refund(4) == 2
    assert sell_refund(5) == 3
    assert sale_price(3) == 2
    assert sale_price(4) == 3
    assert sale_price(6) == 4


def test_ronan_verified_craft_ingredients_not_rejected() -> None:
    tusk = ItemTooltip(
        name="Tusk",
        category="accessory",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc_tusk, _ = score_ronan_offer(
        tusk, "tusk", cost=3, on_sale=False, round_num=3,
        unlocked_cells=22, weapons_count=2, empty_cells=6,
    )
    assert sc_tusk > 10.0

    skull_cap = ItemTooltip(
        name="Skull Cap",
        category="armor",
        rarity="rare",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc_cap, _ = score_ronan_offer(
        skull_cap, "skull_cap", cost=4, on_sale=False, round_num=5,
        unlocked_cells=28, weapons_count=2, empty_cells=6,
    )
    assert sc_cap > 10.0

    # Verify key real Ronan crafting chains are wired into adjacency placement.
    assert "tusk" in _RONAN_CRAFT_PARTNERS["wooden_buckler"]
    assert "wooden_sword" in _RONAN_CRAFT_PARTNERS["wooden_sword"]
    assert "jagged_blade" in _RONAN_CRAFT_PARTNERS["fanged_axe"]
    assert "knight_s_razor" in _RONAN_CRAFT_PARTNERS["hooked_blade"]
    assert "knight_s_sigil" in _RONAN_CRAFT_PARTNERS["champion_s_ripper"]


def test_community_guide_datasets_and_item_type_lookup() -> None:
    bd = load_wiki_buffs_debuffs()
    assert len(bd["buffs"]) == 7
    assert len(bd["debuffs"]) == 8
    assert "thorns" in bd["buffs"]
    assert "bleed" in bd["debuffs"]

    it = load_wiki_item_types()
    assert len(it["types"]) == 16
    assert lookup_wiki_item_category("Excalibur") == "weapon"
    assert lookup_wiki_item_category("Wooden Buckler") == "armor"
    assert lookup_wiki_item_category("Medium Bag") == "bag"
    assert lookup_wiki_item_category("Golden Eggnog") == "potion"

    # Tooltip parser leverages official wiki Item_Types even if header text is sparse.
    tip_eggnog = parse_tooltip_texts(["Golden Eggnog", "Mythic"])
    assert tip_eggnog.category == "potion"

    ab = load_wiki_absorb_effects()
    assert len(ab["ingredients"]) >= 50
    assert len(ab["charms"]) >= 30

    s2 = load_wiki_season_2_items()
    assert len(s2["items"]) == 20
    assert len(s2["present_items"]) == 15
    assert len(s2["boons"]) == 20
    assert score_ronan_boon("Folded Steel") > 0.0
