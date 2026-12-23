"""Regression tests for P0 #1 (overflow/caps), P0 #4 (dead mechanics & tier_s traps), and Season 2 Presents."""

from __future__ import annotations

import pytest

from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog
from backpack_brawl_bot.solver.hero_policy import (
    _RONAN_TIER_S,
    ENOCH_POLICY,
    RONAN_POLICY,
    get_hero_policy,
    validate_hero_policy,
)
from backpack_brawl_bot.solver.hero_strategy import (
    _HERO_YOUTUBE_TIER_S,
    _TRAP_RELIC_UNIQUE_PENALTIES,
    HERO_PROFILES,
    score_hero_offer,
)
from backpack_brawl_bot.solver.synergy import (
    _ARC_AFFINITIES,
    _HERO_CORE_MECHANICS,
    _STAMINA_POTION_IDS,
    detect_build_arc,
    evaluate_stamina_curve,
    score_craft_path,
    score_item_synergy,
)
from backpack_brawl_bot.vision.tooltip import ItemTooltip


def test_all_19_hero_policies_pass_validation_and_have_spawner_caps() -> None:
    """Every playable hero policy has zero contradictions and explicit overflow caps."""
    cat = load_compiled_catalog()
    assert len(HERO_PROFILES) == 19

    for hid in sorted(HERO_PROFILES):
        pol = get_hero_policy(hid)
        issues = validate_hero_policy(pol, catalog=cat)
        assert issues == [], f"{hid} policy contradictions: {issues}"
        # No hero falls back to only DEFAULT_POLICY's {'rock': 1, 'wooden_stick': 1}.
        assert set(pol.item_caps) - {"rock", "wooden_stick"}, (
            f"{hid} missing hero-specific spawner item_caps: {pol.item_caps}"
        )

    # Spot-check key round-spawning heroes across the roster.
    assert get_hero_policy("chana").cap_for_item("starbloom") == (3, False)
    assert get_hero_policy("nymphedora").cap_for_item("dragonleaf") == (4, False)
    assert get_hero_policy("pepper").cap_for_item("potato") == (3, False)
    assert get_hero_policy("pepper").cap_for_item("butter") == (3, False)
    assert get_hero_policy("pepper").cap_for_item("carrot") == (3, False)
    assert get_hero_policy("buzz").cap_for_item("caterpillar") == (2, False)
    assert get_hero_policy("buzz").cap_for_item("sunflower") == (3, False)
    assert get_hero_policy("mycella").cap_for_item("spore") == (3, False)
    assert get_hero_policy("mycella").cap_for_item("fleshcap") == (3, False)
    assert get_hero_policy("mycella").cap_for_item("mindcap") == (3, False)
    assert get_hero_policy("mycella").cap_for_item("rotcap") == (3, False)
    assert get_hero_policy("dorf").cap_for_item("rock") == (3, False)
    assert get_hero_policy("dorf").cap_for_item("iron_ore") == (3, False)
    assert get_hero_policy("skara").cap_for_item("bandage") == (3, False)
    assert get_hero_policy("celeste").cap_for_item("spark") == (3, False)
    assert get_hero_policy("maximus").cap_for_item("lumen") == (3, False)
    assert get_hero_policy("tink").cap_for_item("gear") == (3, False)
    assert get_hero_policy("morrow").cap_for_item("guppy") == (3, False)
    assert get_hero_policy("sage").cap_for_item("iron_bolt") == (3, False)
    assert get_hero_policy("kragg").cap_for_item("sturdy_stick") == (3, False)
    assert get_hero_policy("harkon").cap_for_item("fury_fungus") == (3, False)
    assert get_hero_policy("fern").cap_for_item("heartleaf") == (3, False)
    assert RONAN_POLICY.cap_for_item("cactus") == (2, True)
    assert ENOCH_POLICY.cap_for_item("harvest_pumpkin") == (2, False)


def test_synthesized_policies_do_not_auto_protect_common_spawners_in_storage() -> None:
    """Common/uncommon non-gear spawners are NOT locked in protected_storage_words, while Tier-S gear stays safe."""
    chana = get_hero_policy("chana")
    assert chana.is_protected_storage("Starbloom") is False
    assert chana.is_protected_board("Starbloom") is True
    assert chana.is_protected_storage("Conflagration Staff") is True
    assert chana.is_purgeable_storage("Starbloom", "plant", severe_overflow=False) is False
    assert chana.is_purgeable_storage("Starbloom", "plant", severe_overflow=True) is True
    assert chana.is_purgeable_storage("Conflagration Staff", "weapon", severe_overflow=True) is False

    nymph = get_hero_policy("nymphedora")
    assert nymph.is_protected_storage("Dragonleaf") is False
    assert nymph.is_protected_storage("Evergreen Arc") is True
    assert nymph.is_purgeable_storage("Dragonleaf", "plant", severe_overflow=False) is False
    assert nymph.is_purgeable_storage("Dragonleaf", "plant", severe_overflow=True) is True

    pepper = get_hero_policy("pepper")
    assert pepper.is_protected_storage("Bag of Flour") is False
    assert pepper.is_protected_storage("Potato") is False
    assert pepper.is_protected_storage("Butter") is False
    assert pepper.is_protected_board("Bag of Flour") is True
    assert pepper.is_purgeable_storage("Potato", "food", severe_overflow=False) is False
    assert pepper.is_purgeable_storage("Potato", "food", severe_overflow=True) is True

    buzz = get_hero_policy("buzz")
    assert buzz.is_protected_storage("Wildflower Seeds") is False
    assert buzz.is_protected_storage("Caterpillar") is False
    assert buzz.is_protected_storage("Starwing") is True

    assert get_hero_policy("maximus").is_protected_storage("Lumen") is False
    assert get_hero_policy("tink").is_protected_storage("Gear") is False
    assert get_hero_policy("tink").is_protected_storage("Spring") is False


def test_iron_and_steel_bar_protected_only_for_forge_heroes() -> None:
    """Iron Bar and Steel Bar are protected in Storage only for Ronan and Dorf, never Chana/non-forge heroes."""
    for forge_hero in ("ronan", "dorf"):
        pol = get_hero_policy(forge_hero)
        assert pol.is_protected_storage("Iron Bar") is True, forge_hero
        assert pol.is_protected_storage("Steel Bar") is True, forge_hero

    for non_forge in ("chana", "buzz", "enoch", "mycella", "pepper", "nymphedora", "skara", "zahir"):
        pol = get_hero_policy(non_forge)
        assert pol.is_protected_storage("Iron Bar") is False, non_forge
        assert pol.is_protected_storage("Steel Bar") is False, non_forge


def test_dup_saturation_scales_across_board_and_storage_copies() -> None:
    """dup_saturation counts board + storage copies and enforces hero item_caps even for stack-exempt/rare spawners."""
    cat = load_compiled_catalog()

    starbloom_tip = ItemTooltip(
        name="Starbloom", category="plant", rarity="common", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    sc_under, rsn_under = score_hero_offer(
        "chana",
        starbloom_tip,
        "starbloom",
        cost=3,
        on_sale=False,
        round_num=6,
        unlocked_cells=32,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=["blazing_rod", "starbloom"],
        storage_item_ids=["starbloom"],
        catalog=cat,
    )
    assert "dup_saturation" not in rsn_under

    sc_at_cap, rsn_at_cap = score_hero_offer(
        "chana",
        starbloom_tip,
        "starbloom",
        cost=3,
        on_sale=False,
        round_num=6,
        unlocked_cells=32,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=["blazing_rod", "starbloom"],
        storage_item_ids=["starbloom", "starbloom"],
        catalog=cat,
    )
    assert "dup_saturation(3x/cap3,-14)" in rsn_at_cap
    assert sc_at_cap < sc_under

    sc_over, rsn_over = score_hero_offer(
        "chana",
        starbloom_tip,
        "starbloom",
        cost=3,
        on_sale=False,
        round_num=6,
        unlocked_cells=32,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=["blazing_rod", "starbloom"],
        storage_item_ids=["starbloom", "starbloom", "starbloom", "starbloom"],
        catalog=cat,
    )
    assert "dup_saturation(5x/cap3,-28)" in rsn_over
    assert sc_over < sc_at_cap

    # Stack-exempt hero spawner (Pepper Potato) respects cap=3 once board+storage hits 3.
    potato_tip = ItemTooltip(
        name="Potato", category="food", rarity="common", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    _sc_p2, rsn_p2 = score_hero_offer(
        "pepper",
        potato_tip,
        "potato",
        cost=3,
        on_sale=False,
        round_num=5,
        unlocked_cells=28,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=["potato"],
        storage_item_ids=["potato"],
        catalog=cat,
    )
    assert "dup_saturation" not in rsn_p2

    _sc_p3, rsn_p3 = score_hero_offer(
        "pepper",
        potato_tip,
        "potato",
        cost=3,
        on_sale=False,
        round_num=5,
        unlocked_cells=28,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=["potato"],
        storage_item_ids=["potato", "potato"],
        catalog=cat,
    )
    assert "dup_saturation(3x/cap3,-14)" in rsn_p3

    # Rare round-spawner (Mycella Fleshcap, cap=3) also triggers dup_saturation at cap.
    fleshcap_tip = ItemTooltip(
        name="Fleshcap", category="armor", rarity="rare", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    _sc_fc, rsn_fc = score_hero_offer(
        "mycella",
        fleshcap_tip,
        "fleshcap",
        cost=5,
        on_sale=False,
        round_num=6,
        unlocked_cells=30,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=["fleshcap", "fleshcap"],
        storage_item_ids=["fleshcap"],
        catalog=cat,
    )
    assert "dup_saturation(3x/cap3,-14)" in rsn_fc


def test_p0_4_chana_chill_arc_affinities_and_endurance_potion() -> None:
    """Chana uses 'chill' (not dead 'frost'), _ARC_AFFINITIES drops dead keys, and endurance_potion gives stamina regen."""
    assert "frost" not in _HERO_CORE_MECHANICS["chana"]
    assert _HERO_CORE_MECHANICS["chana"]["chill"] == 4.5

    syn = score_item_synergy(
        "frost_tome",
        "Frost Tome",
        ["frost_scroll", "frostbite_wand"],
        hero="chana",
        round_num=5,
    )
    assert syn.hero_delta > 6.0
    # In Season 8 (v8.1.2), Chana's Frost items inflict `[Slow]` (alongside legacy `chill` key).
    assert any("slow" in r or "chill" in r for r in syn.reasons), syn.reasons
    assert "slow" in syn.matched_mechanics or "chill" in syn.matched_mechanics

    # Dead keys removed from _ARC_AFFINITIES.
    assert "shield" not in _ARC_AFFINITIES["thorns_fortress"]
    assert "weapon" not in _ARC_AFFINITIES["crit_bleed"]
    assert "stamina" not in _ARC_AFFINITIES["haste_sustain"]

    # Endurance Potion recognized as a stamina potion for belted regen and stamina-curve supply.
    assert "endurance_potion" in _STAMINA_POTION_IDS
    arc_belted = detect_build_arc(
        ["vanguard_belt", "endurance_potion"], hero="ronan", hero_stamina_regen=1.05, round_num=6
    )
    arc_base = detect_build_arc(["vanguard_belt"], hero="ronan", hero_stamina_regen=1.05, round_num=6)
    assert arc_belted.effective_stamina_regen == pytest.approx(arc_base.effective_stamina_regen + 0.85)

    tight_arc = detect_build_arc(
        ["jagged_blade", "iron_sword"], hero="ronan", hero_stamina_regen=1.0, round_num=6
    )
    tight_arc_high_demand = type(tight_arc)(
        arc=tight_arc.arc,
        buff_counts=tight_arc.buff_counts,
        debuff_counts=tight_arc.debuff_counts,
        effective_stamina_regen=1.0,
        stamina_demand_per_sec=1.1,
    )
    stam_delta, stam_rsn = evaluate_stamina_curve(
        offer_stamina_cost=0.0,
        offer_cooldown=0.0,
        offer_label="Endurance Potion",
        arc_summary=tight_arc_high_demand,
        weapons_count=2,
    )
    assert stam_delta == 6.0
    assert stam_rsn == "need_stamina_regen(+6)"


def test_score_craft_path_zeroes_bar_intermediates_for_non_forge_and_guards_storage_self_craft() -> None:
    """Non-forge heroes stop buying Iron Bar to merge Steel Bar, and Storage-only copies never inflate X+X self-craft."""
    cat = load_compiled_catalog()

    # Chana with an Iron Bar on board and no forge consumer must get 0.0 for buying another Iron Bar.
    ev_chana_bar = score_craft_path("iron_bar", ["blazing_rod", "iron_bar"], cat, hero="chana")
    assert ev_chana_bar.score_delta == 0.0
    assert ev_chana_bar.direct_results == ()

    ev_chana_steel = score_craft_path("steel_bar", ["blazing_rod", "steel_bar"], cat, hero="chana")
    assert ev_chana_steel.score_delta == 0.0

    # Chana owning an actual forge consumer (platemail) can still craft bars.
    ev_chana_consumer = score_craft_path(
        "iron_bar", ["blazing_rod", "platemail", "iron_bar"], cat, hero="chana"
    )
    assert ev_chana_consumer.score_delta > 0.0
    assert "steel_bar" in ev_chana_consumer.direct_results

    # Forge heroes (dorf, ronan) still value bar merges when partner is on the board.
    ev_dorf_board = score_craft_path("iron_bar", ["mining_pick", "iron_bar"], cat, hero="dorf")
    assert ev_dorf_board.score_delta > 0.0
    assert "steel_bar" in ev_dorf_board.direct_results

    # Stranded Storage-only Iron Bar does NOT trigger X+X self-craft even on Dorf.
    ev_dorf_storage_only = score_craft_path(
        "iron_bar", ["mining_pick"], cat, hero="dorf", storage_item_ids=["iron_bar"]
    )
    assert ev_dorf_storage_only.score_delta == 0.0

    # Cross-item craft with a Storage partner still works (Leather Armor in Storage + shop Iron Bar -> Chainmail in v8.1.2).
    ev_ronan_cross = score_craft_path(
        "iron_bar", ["wooden_buckler"], cat, hero="ronan", storage_item_ids=["leather_armor"]
    )
    assert "chainmail" in ev_ronan_cross.direct_results
    assert ev_ronan_cross.score_delta > 0.0


def test_p0_4_tier_s_trap_removals() -> None:
    """Bare Cauldron removed from Ronan, Queen/Worker Bee from Buzz, and trap Relics/Uniques filtered for all heroes."""
    # Ronan bare cauldron removed, Hag's Cauldron preserved.
    assert "cauldron" not in _RONAN_TIER_S
    assert RONAN_POLICY.is_tier_s("Cauldron") is False
    assert RONAN_POLICY.is_tier_s("Hag's Cauldron") is True

    # Buzz bee traps removed from Tier-S.
    assert "queen bee" not in _HERO_YOUTUBE_TIER_S["buzz"]
    assert "worker bee" not in _HERO_YOUTUBE_TIER_S["buzz"]
    assert "queen bee" not in HERO_PROFILES["buzz"].tier_s
    assert "worker bee" not in HERO_PROFILES["buzz"].tier_s
    assert get_hero_policy("buzz").is_tier_s("Queen Bee") is False
    assert get_hero_policy("buzz").is_tier_s("Worker Bee") is False

    # Trap Relics/Uniques filtered out of auto-promoted sig_items & tier_s across ALL heroes.
    assert "proto-golem" not in HERO_PROFILES["dorf"].signature_items
    assert "proto-golem" not in HERO_PROFILES["dorf"].tier_s
    assert get_hero_policy("dorf").is_tier_s("Proto-Golem") is False
    for hid, traps in _TRAP_RELIC_UNIQUE_PENALTIES.items():
        prof = HERO_PROFILES[hid]
        for tk in traps:
            tk_norm = tk.lower().replace("-", " ").strip()
            assert not any(tk_norm in s.lower().replace("-", " ") for s in prof.signature_items), (
                f"{hid} trap {tk!r} leaked into signature_items"
            )
            assert not any(tk_norm in s.lower().replace("-", " ") for s in prof.tier_s), (
                f"{hid} trap {tk!r} leaked into tier_s"
            )


@pytest.mark.parametrize(
    ("item_id", "name"),
    [
        ("banana_shaped_present", "Banana-shaped Present"),
        ("axe_shaped_present", "Axe-shaped Present"),
        ("hammer_shaped_present", "Hammer-shaped Present"),
    ],
)
@pytest.mark.parametrize("hero", ["ronan", "enoch", "chana", "dorf", "buzz"])
def test_season2_presents_never_trigger_tier_s_or_protection(
    hero: str,
    item_id: str,
    name: str,
) -> None:
    """Season 2 Presents must never match banana/axe/hammer Tier-S, Tier-A, or protection rules."""
    cat = load_compiled_catalog()
    pol = get_hero_policy(hero)
    assert pol.is_tier_s(name) is False
    assert pol.is_tier_a(name) is False
    assert pol.is_protected_board(name) is False
    assert pol.is_protected_storage(name) is False
    assert pol.is_junk_shop(name) is True
    assert pol.is_junk_board(name) is True
    assert pol.is_junk_storage(name) is True

    tip = ItemTooltip(
        name=name, category="accessory", rarity="special", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    sc, rsn = score_hero_offer(
        hero,
        tip,
        item_id,
        cost=4,
        on_sale=False,
        round_num=5,
        unlocked_cells=28,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=["wooden_sword"],
        catalog=cat,
    )
    assert sc <= -20.0, f"{hero} failed to hard-reject {name}: {sc} ({rsn})"
    assert "hard_reject_junk" in rsn
    assert "tier_s" not in rsn
    assert "tier_a" not in rsn
