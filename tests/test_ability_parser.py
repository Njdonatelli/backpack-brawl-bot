"""Comprehensive tests for `backpack_brawl_bot.models.ability_parser`."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from backpack_brawl_bot.models.ability_parser import (
    BRACKET_TOKEN_CATEGORIES,
    OFFICIAL_BRACKET_TOKENS,
    OFFICIAL_ITEM_TYPES,
    SUBTYPE_PARENTS,
    BagSpec,
    ParsedItemAbilities,
    clear_ability_parser_cache,
    derive_star_tag_filter_and_bonus,
    expand_item_types,
    extract_bracket_tokens,
    extract_subtypes,
    load_official_bag_specs,
    load_official_parsed_abilities,
    normalize_bracket_token,
    normalize_item_type,
    parse_bag_spec,
    parse_encyclopedia_item,
)

_ENCYCLOPEDIA_PATH = Path(__file__).resolve().parents[1] / "data" / "official_encyclopedia.json"


@pytest.fixture(scope="module")
def raw_encyclopedia() -> dict:
    """Load the live refreshed `data/official_encyclopedia.json` once per module."""
    assert _ENCYCLOPEDIA_PATH.is_file(), f"Missing {_ENCYCLOPEDIA_PATH}"
    return json.loads(_ENCYCLOPEDIA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def parsed_items() -> dict[str, ParsedItemAbilities]:
    """Load all parsed items from the refreshed official encyclopedia."""
    clear_ability_parser_cache()
    parsed = load_official_parsed_abilities(_ENCYCLOPEDIA_PATH)
    assert len(parsed) >= 1100
    return parsed


@pytest.fixture(scope="module")
def bag_specs() -> dict[str, BagSpec]:
    """Load all parsed BagSpecs from the refreshed official encyclopedia."""
    return load_official_bag_specs(_ENCYCLOPEDIA_PATH)


# ---------------------------------------------------------------------------
# 1. Canonical Taxonomy: All 41 Official Item Types & Subtypes
# ---------------------------------------------------------------------------


def test_all_41_official_item_types_match_encyclopedia(raw_encyclopedia: dict) -> None:
    """Verify OFFICIAL_ITEM_TYPES matches all 41 types in refreshed official_encyclopedia.json."""
    assert len(OFFICIAL_ITEM_TYPES) == 41

    observed = {
        normalize_item_type(t)
        for entry in raw_encyclopedia["items"].values()
        for t in (entry.get("types") or ())
    }
    assert observed == OFFICIAL_ITEM_TYPES


def test_normalize_item_type_aliases_and_formatting() -> None:
    """Verify normalization of plurals, brackets, spaces, and legacy synonyms."""
    assert normalize_item_type("Melee Weapon") == "melee_weapon"
    assert normalize_item_type("Ranged Weapon") == "ranged_weapon"
    assert normalize_item_type("Jelly Bean") == "jelly_bean"
    assert normalize_item_type("[Type Food]") == "food"
    assert normalize_item_type("Type Fungus") == "fungus"
    assert normalize_item_type("Mushrooms") == "fungus"
    assert normalize_item_type("Bees") == "bee"
    assert normalize_item_type("Bloomers") == "bloomer"
    assert normalize_item_type("Bolts") == "bolt"
    assert normalize_item_type("Darts") == "dart"
    assert normalize_item_type("Katanas") == "katana"
    assert normalize_item_type("Crabs") == "crab"
    assert normalize_item_type("Lobsters") == "lobster"


def test_subtype_parents_hierarchy_and_expansion() -> None:
    """Verify SUBTYPE_PARENTS covers all required subtype -> parent links transitively."""
    assert "weapon" in expand_item_types(["Katana"])
    assert "melee" in expand_item_types(["Katana"])
    assert "weapon" in expand_item_types(["Dagger"])
    assert "food" in expand_item_types(["Fish"])

    for pet_subtype in ("Bee", "Fly", "Butterfly", "Rat", "Crab", "Lobster", "Golem"):
        assert "pet" in expand_item_types([pet_subtype]), f"{pet_subtype} must expand to pet"

    assert "mineral" in expand_item_types(["Golem"])
    assert {"bramble", "plant", "nature"}.issubset(expand_item_types(["Bramble"]))
    assert {"bloomer", "plant", "nature"}.issubset(expand_item_types(["Bloomer"]))
    assert "nature" in expand_item_types(["Herb"])
    assert "nature" in expand_item_types(["Plant"])
    assert {"bomb", "tool", "accessory"}.issubset(expand_item_types(["Bomb"]))
    assert {"part", "tool", "accessory"}.issubset(expand_item_types(["Part"]))

    # Fishing depth tags must NOT falsely promote non-fish items (like Rune of R'lyeh) to Fish
    rune_expanded = expand_item_types(["Abyssal", "Rune", "Accessory"])
    assert "fishing" in rune_expanded
    assert "fish" not in rune_expanded

    assert "katana" in SUBTYPE_PARENTS
    assert extract_subtypes(["Katana", "Melee Weapon"]) == ("katana", "melee_weapon")
    assert extract_subtypes(["Accessory"]) == ()


# ---------------------------------------------------------------------------
# 2. Canonical [Bracket] Tokens: All 58 Official Tokens + Aliases
# ---------------------------------------------------------------------------


def test_all_58_official_bracket_tokens_registered(raw_encyclopedia: dict) -> None:
    """Verify all 58 [Bracket] tokens in refreshed encyclopedia are registered & categorized."""
    assert len(OFFICIAL_BRACKET_TOKENS) == 58

    observed: set[str] = set()
    for entry in raw_encyclopedia["items"].values():
        for ab in entry.get("abilities") or ():
            for txt in (ab.get("trigger") or "", *(ab.get("effects") or ())):
                observed.update(re.findall(r"\[([^\]]+)\]", str(txt)))

    assert observed == set(OFFICIAL_BRACKET_TOKENS.keys())

    for raw_tok, canonical in OFFICIAL_BRACKET_TOKENS.items():
        assert normalize_bracket_token(raw_tok) == canonical
        assert normalize_bracket_token(f"[{raw_tok}]") == canonical
        assert canonical in BRACKET_TOKEN_CATEGORIES


def test_bracket_token_normalizer_aliases_and_season8_mechanics() -> None:
    """Verify Frost -> chill, Regen -> regeneration, and all Season 8 tokens."""
    assert normalize_bracket_token("Frost") == "chill"
    assert normalize_bracket_token("[Frost]") == "chill"
    assert normalize_bracket_token("Regen") == "regeneration"
    assert normalize_bracket_token("Stamina Recovery") == "stamina_recovery"
    assert normalize_bracket_token("Type Bag") == "type_bag"

    season8_tokens = (
        "chill",
        "light",
        "seal",
        "static",
        "resist",
        "slow",
        "stun",
        "disable",
        "insanity",
        "dawn",
        "day",
        "dusk",
        "night",
        "dodge",
        "invulnerable",
        "soul",
        "bloom",
        "cleanse",
        "steal",
        "fatigue",
        "stamina_recovery",
        "type_bag",
    )
    for tok in season8_tokens:
        assert normalize_bracket_token(tok) == tok
        assert tok in BRACKET_TOKEN_CATEGORIES

    extracted = extract_bracket_tokens(
        "On [Star] [Melee] hit: Inflict 2 [Frost] and gain 1 [Stamina Recovery]"
    )
    assert extracted == ("star", "melee", "chill", "stamina_recovery")


# ---------------------------------------------------------------------------
# 3. All 34 Bags: 22 Starting Hero Bags, 1 Round-8 Unique Bag, 11 Shop Bags
# ---------------------------------------------------------------------------


def test_all_34_bags_partitioned_and_parsed_accurately(bag_specs: dict[str, BagSpec]) -> None:
    """Verify exact 22 + 1 + 11 = 34 bag partition and key hero/shop bag rules."""
    assert len(bag_specs) == 34

    starting = {iid: b for iid, b in bag_specs.items() if b.is_starting_hero_bag}
    r8_unique = {iid: b for iid, b in bag_specs.items() if b.is_round8_unique_bag}
    shop = {
        iid: b
        for iid, b in bag_specs.items()
        if not b.is_starting_hero_bag and not b.is_round8_unique_bag
    }

    assert len(starting) == 22
    assert set(r8_unique.keys()) == {"retiarius_net"}
    assert len(shop) == 11

    # Plain / passive-only bags must have empty eligible_tags and 0.0 bonus
    for passive_bag_id in ("medium_bag", "armor_pack", "stamina_sack"):
        spec = bag_specs[passive_bag_id]
        assert spec.eligible_tags == ()
        assert spec.bonus_value == 0.0
        assert spec.bonus_kind == "passive_hero"

    # Enoch's Starting Hero Bag is pumpkin_patch, NOT bag_of_lost_souls
    assert bag_specs["pumpkin_patch"].is_starting_hero_bag is True
    assert bag_specs["pumpkin_patch"].hero == "enoch"
    assert "pumpkin" in bag_specs["pumpkin_patch"].eligible_tags
    assert bag_specs["bag_of_lost_souls"].is_starting_hero_bag is False
    assert bag_specs["bag_of_lost_souls"].rarity == "epic"

    # Morrow nets all include 'fish' (and deep/abyssal nets include crab/lobster)
    for morrow_bag in ("cast_net", "drift_net", "bottom_trawl", "briny_fish_basket"):
        assert "fish" in bag_specs[morrow_bag].eligible_tags
        assert bag_specs[morrow_bag].bonus_value > 0.0
    assert {"fish", "crab", "lobster"}.issubset(set(bag_specs["bottom_trawl"].eligible_tags))
    assert {"fish", "crab", "lobster"}.issubset(set(bag_specs["drift_net"].eligible_tags))

    # Tink toolbox & parts_satchel include tool + part
    assert {"tool", "part"}.issubset(set(bag_specs["toolbox"].eligible_tags))
    assert {"tool", "part"}.issubset(set(bag_specs["parts_satchel"].eligible_tags))

    # Skara Round-8 Unique bag retiarius_net targets ranged
    ret = bag_specs["retiarius_net"]
    assert ret.is_round8_unique_bag is True
    assert ret.eligible_tags == ("ranged",)
    assert ret.bonus_value > 0.0

    # Sage has 2 starting bags, Hob Gang has 3 starting bags
    sage_bags = {iid for iid, b in starting.items() if b.hero == "sage"}
    hob_bags = {iid for iid, b in starting.items() if b.hero == "hob_gang"}
    assert sage_bags == {"radiance_satchel", "shadow_satchel"}
    assert hob_bags == {"planner_s_pack", "tactical_knapsack", "grab_bag"}

    # Every single Starting Hero Bag gets real ability-driven tags & positive bonus
    for iid, b in starting.items():
        assert len(b.eligible_tags) >= 1, f"Starting bag {iid} missing eligible_tags"
        assert b.bonus_value > 0.0, f"Starting bag {iid} has non-positive bonus_value"


# ---------------------------------------------------------------------------
# 4. Star Clauses, Distinct-Type, Empty-Star & tag_filter / bonus Derivation
# ---------------------------------------------------------------------------


def test_zero_empty_tag_filter_on_explicit_star_target_items(
    parsed_items: dict[str, ParsedItemAbilities],
) -> None:
    """Every star item with empty tag_filter must be a genuine `[Star] item` wildcard."""
    star_items = [p for p in parsed_items.values() if p.star_count > 0]
    assert len(star_items) >= 500

    bonus_counter: Counter[float] = Counter()
    for p in star_items:
        tag_filter, bonus = derive_star_tag_filter_and_bonus(p)
        assert bonus > 0.0, f"Star item {p.item_id} derived non-positive bonus {bonus}"
        bonus_counter[bonus] += 1
        if not tag_filter:
            joined = " | ".join(sc.raw_text for sc in p.star_clauses)
            assert re.search(r"\[star\]\s+items?\b", joined, re.IGNORECASE), (
                f"Non-wildcard star item {p.item_id} got empty tag_filter: {joined!r}"
            )

    # Confirm bonus values are genuinely data-driven (not flat 2.0)
    assert len(bonus_counter) >= 25
    most_common_val, most_common_cnt = bonus_counter.most_common(1)[0]
    assert most_common_cnt / len(star_items) < 0.25, (
        f"Star bonus too concentrated at {most_common_val} ({most_common_cnt}/{len(star_items)})"
    )


def test_cursed_idol_level_bonus_star_clause(
    parsed_items: dict[str, ParsedItemAbilities],
) -> None:
    """Relic `cursed_idol` carries its `[Star] [Type Skull]` trigger in `level_bonus`."""
    ci = parsed_items["cursed_idol"]
    tf, bonus = derive_star_tag_filter_and_bonus(ci)
    assert tf == ("skull",)
    assert bonus > 0.0


def test_distinct_type_and_empty_star_items(
    parsed_items: dict[str, ParsedItemAbilities],
) -> None:
    """Verify ~65+ distinct-type star items and exact empty-bag-slot star items."""
    distinct_items = {iid for iid, p in parsed_items.items() if p.requires_distinct_star_types}
    assert len(distinct_items) >= 65
    for sample in ("apple", "banana", "croquette"):
        assert sample in distinct_items
        tf, _ = derive_star_tag_filter_and_bonus(parsed_items[sample])
        assert "food" in tf

    empty_items = {iid for iid, p in parsed_items.items() if p.requires_empty_star}
    assert {"nutmeg", "genin_nutmeg", "shinobi_nutmeg", "bag_of_maggots", "blood_moon_berry"}.issubset(
        empty_items
    )
    # `elixir_express_3000` restores an empty potion — NOT an empty bag slot!
    assert "elixir_express_3000" not in empty_items

    # `nutmeg` targets `[Star] Katana` AND `[Star] empty bag slot`
    nutmeg_tf, nutmeg_bonus = derive_star_tag_filter_and_bonus(parsed_items["nutmeg"])
    assert "katana" in nutmeg_tf
    assert nutmeg_bonus > 0.0

    # `blood_moon_berry` has BOTH Food distinct-type star AND empty-slot star
    bmb_tf, _ = derive_star_tag_filter_and_bonus(parsed_items["blood_moon_berry"])
    assert "food" in bmb_tf

    # Synthetic empty-star-only item must return `("empty_bag_slot",)` instead of wildcard `()`
    empty_only = parse_encyclopedia_item(
        "test_empty_only",
        {
            "id": "test_empty_only",
            "name": "Test Empty Only",
            "hero": "Shared",
            "rarity": "Rare",
            "types": ["Accessory"],
            "stars": [[0, 1]],
            "abilities": [
                {
                    "trigger": "Every 4 seconds",
                    "effects": ["Gain 2 [Armor] per [Star] empty bag slot"],
                }
            ],
        },
    )
    assert empty_only.requires_empty_star is True
    eo_tf, eo_bonus = derive_star_tag_filter_and_bonus(empty_only)
    assert eo_tf == ("empty_bag_slot",)
    assert eo_bonus > 0.0


# ---------------------------------------------------------------------------
# 5. Triggers, Quantitative Rates, Counts-As, Downsides, Absorbs & Spawns
# ---------------------------------------------------------------------------


def test_all_trigger_kinds_covered_across_encyclopedia(
    parsed_items: dict[str, ParsedItemAbilities],
) -> None:
    """Verify all 10 required trigger kinds appear across parsed abilities."""
    observed_kinds = {
        clause.trigger_kind
        for p in parsed_items.values()
        for clause in p.clauses
    }
    expected_kinds = {
        "periodic",
        "on_hit",
        "on_crit",
        "on_battle_start",
        "time_phase",
        "hp_threshold",
        "star_activated",
        "absorb",
        "on_shop_entered",
        "passive",
    }
    assert expected_kinds.issubset(observed_kinds)


def test_quantitative_rates_stamina_mana_ramp_and_counts_as(
    parsed_items: dict[str, ParsedItemAbilities],
) -> None:
    """Verify stamina/s, mana net/s, ramp latency, counts_as, downsides, absorbs, spawns."""
    # Stamina-using weapon has positive stamina_per_sec
    sword = parsed_items["wooden_sword"]
    assert sword.stamina_per_sec > 0.0

    # Mana producer has positive mana_net_per_sec
    robe = parsed_items["wizard_robe"]
    assert "mana" in robe.mechanics_produced
    assert robe.mana_net_per_sec > 0.0

    # `counts_as` Light / Cactus / Dragonleaf fold into expanded_types and mechanics
    halo = parsed_items["blinding_halo"]
    assert halo.counts_as.get("light") == 5
    assert "light" in halo.expanded_types
    assert "light" in halo.mechanics_produced

    cactrio = parsed_items["cactrio"]
    assert cactrio.counts_as.get("cactus") == 3
    assert "cactus" in cactrio.expanded_types

    # Self-downsides: self-only inflictions must NOT leak into offensive mechanics_produced
    compass = parsed_items["faulty_compass"]
    assert "self_insanity" in compass.self_downsides
    assert "insanity" not in compass.mechanics_produced

    unholy = parsed_items["unholy_skull"]
    assert "self_poison" in unholy.self_downsides
    assert "poison" not in unholy.mechanics_produced
    assert "curse" in unholy.mechanics_produced

    # Dual offensive + self infliction (`dragonbreath_chili` inflicts 2 Burn + 1 self Burn)
    chili = parsed_items["dragonbreath_chili"]
    assert "self_burn" in chili.self_downsides
    assert "burn" in chili.mechanics_produced

    # Both-player downsides: bloody_backpack inflicts Bleed on both players
    bloody = parsed_items["bloody_backpack"]
    assert "both_bleed" in bloody.self_downsides
    assert "bleed" in bloody.mechanics_produced

    # Absorb tags
    assert "charm" in parsed_items["apophian_saif"].absorbs_tags
    assert "reef_knot" in parsed_items["admiralty_anchor"].absorbs_tags
    assert "ingredient" in parsed_items["charcuterie_shield"].absorbs_tags

    # Generated items / fishing / mining
    assert "fishing_shallow" in parsed_items["cast_net"].generates_items
    assert "mining_surface" in parsed_items["reinforced_mining_bag"].generates_items
    assert "water_potion" in parsed_items["cauldron"].generates_items


def test_synthetic_item_parsing_and_immutability() -> None:
    """Verify standalone `parse_encyclopedia_item` and frozen dataclass immutability."""
    raw = {
        "id": "test_mana_blade",
        "name": "Test Mana Blade",
        "hero": "Chana",
        "rarity": "Epic",
        "types": ["Katana", "Melee Weapon"],
        "cooldown": 2.0,
        "stamina_cost": 1.0,
        "accuracy": 95.0,
        "crit_chance": 10.0,
        "stars": [[0, 1], [0, -1]],
        "abilities": [
            {
                "trigger": "On hit",
                "effects": ["Use 3 [Mana] to inflict 2 [Burn] and 1 [Frost]"],
            },
            {
                "trigger": "Start of [Dusk]",
                "effects": ["[Star] [Type Food] of another type gains +15% faster activations"],
            },
        ],
    }
    parsed = parse_encyclopedia_item("test_mana_blade", raw)
    assert parsed.stamina_per_sec == pytest.approx(0.5)
    assert "mana" in parsed.mechanics_consumed
    assert parsed.mana_net_per_sec < 0.0
    assert {"burn", "chill"}.issubset(parsed.mechanics_produced)
    assert parsed.requires_distinct_star_types is True
    assert parsed.star_target_tags == ("food",)
    tf, bonus = derive_star_tag_filter_and_bonus(parsed)
    assert tf == ("food",)
    assert bonus > 0.0

    # Frozen dataclasses reject mutation
    with pytest.raises(FrozenInstanceError):
        parsed.hero = "ronan"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        parsed.star_clauses[0].magnitude = 99.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        parsed.clauses[0].trigger_kind = "other"  # type: ignore[misc]

    bag = parse_bag_spec(
        "test_bag",
        {
            "id": "test_bag",
            "name": "Test Bag",
            "rarity": "Common",
            "types": ["Bag"],
            "cells": [[0, 0], [0, 1]],
            "abilities": [],
        },
    )
    assert bag.eligible_tags == ()
    assert bag.bonus_value == 0.0
    with pytest.raises(FrozenInstanceError):
        bag.bonus_value = 5.0  # type: ignore[misc]


def test_loader_caching_and_clear() -> None:
    """Verify `load_official_parsed_abilities` returns the cached object until cleared."""
    clear_ability_parser_cache()
    first = load_official_parsed_abilities(_ENCYCLOPEDIA_PATH)
    second = load_official_parsed_abilities(_ENCYCLOPEDIA_PATH)
    assert first is second
    clear_ability_parser_cache()
    third = load_official_parsed_abilities(_ENCYCLOPEDIA_PATH)
    assert third is not first
    assert len(third) == len(first)
