"""Regression, boundary, and Tier-1 parity tests for 2026-12-18 5-channel YouTube ingestion."""

from __future__ import annotations

from backpack_brawl_bot.models import Coord, GridState, PlacedItem, load_full_catalog
from backpack_brawl_bot.solver.board_ev import evaluate_board
from backpack_brawl_bot.solver.hero_policy import (
    RONAN_POLICY,
    get_hero_policy,
    validate_hero_policy,
)
from backpack_brawl_bot.solver.hero_strategy import (
    _HERO_YOUTUBE_TIER_S,
    HERO_PROFILES,
    score_hero_boon,
    score_hero_offer,
    score_hero_relic_or_unique,
)
from backpack_brawl_bot.solver.placement import PlacementSolver
from backpack_brawl_bot.solver.synergy import (
    _HERO_CORE_MECHANICS,
    load_wiki_synergy_index,
    lookup_item_synergy_profile,
)
from backpack_brawl_bot.vision.tooltip import ItemTooltip


def test_catalog_official_hero_attribution_covers_maximus_zahir_skara_sage() -> None:
    """p-01: Hero-exclusive official_encyclopedia items must carry exact hero attribution (not Shared)."""
    catalog = load_full_catalog()
    expected_heroes = {
        "exalted_ratriarch": "maximus",
        "word_of_judgment": "maximus",
        "lumen": "maximus",
        "jambiya": "zahir",
        "stolen_moment": "zahir",
        "twilight_scarab": "zahir",
        "bookie_s_coin_purse": "skara",
        "dragonfang_talisman": "skara",
        "nutmeg": "sage",
        "shinobi_nutmeg": "sage",
    }
    for iid, expected in expected_heroes.items():
        assert iid in catalog.items, f"Missing catalog item {iid}"
        assert catalog.items[iid].hero.strip().lower() == expected, (
            f"{iid} expected hero={expected}, got {catalog.items[iid].hero!r}"
        )
    # Boundary: true shared staples must remain Shared.
    for shared_id in ("water_potion", "ethereal_cloak", "man_o_lorian_helmet"):
        assert catalog.items[shared_id].hero.strip().lower() == "shared"


def test_synergy_index_covers_skara_maximus_zahir_mycella_and_sage() -> None:
    """p-02: load_wiki_synergy_index() must resolve Season 6-8 official_encyclopedia items."""
    idx = load_wiki_synergy_index()
    assert len(idx) >= 1100
    checks = {
        "bandage": "skara",
        "main_event_maul": "skara",
        "final_verdict": "maximus",
        "word_of_judgment": "maximus",
        "fungalmancer_focus": "mycella",
        "twilight_scarab": "zahir",
        "nutmeg": "sage",
        "cemetery_sweeper": "enoch",
        "ivory_knife": "nymphedora",
    }
    for iid, expected_hero in checks.items():
        prof = lookup_item_synergy_profile(iid)
        assert prof is not None, f"Synergy index missing {iid}"
        assert prof.hero == expected_hero, f"{iid} synergy hero={prof.hero!r}, expected {expected_hero!r}"


def test_synergy_core_mechanics_cover_all_19_heroes() -> None:
    """p-03: All 19 playable heroes must have non-empty core mechanic weights in synergy.py."""
    assert len(HERO_PROFILES) == 19
    for hid in HERO_PROFILES:
        assert hid in _HERO_CORE_MECHANICS, f"Missing _HERO_CORE_MECHANICS for {hid}"
        assert len(_HERO_CORE_MECHANICS[hid]) >= 5


def test_hero_policy_man_o_lorian_water_potion_and_mycella_donut() -> None:
    """p-04: Fix Man-o-lorian ghost token, un-junk Water Potion on Ronan, unprotect Mycella standalone Donut."""
    catalog = load_full_catalog()
    # Positive: Man-o-lorian Helmet matches Ronan and Default Tier-S.
    assert RONAN_POLICY.is_tier_s("Man-o-lorian Helmet")
    assert get_hero_policy("pepper").is_tier_s("Man-o-lorian Helmet")
    assert get_hero_policy("zahir").is_tier_s("Ethereal Cloak")
    # Positive: Water Potion is no longer junk on Ronan board or storage.
    assert not RONAN_POLICY.is_junk_board("Water Potion")
    assert not RONAN_POLICY.is_junk_storage("Water Potion")
    # Boundary: Mycella no longer protects standalone Donut in Storage saturation purge, while Pepper still does.
    assert get_hero_policy("mycella").is_purgeable_storage("Donut", category="food")
    assert not get_hero_policy("pepper").is_purgeable_storage("Donut", category="food")
    # Parity: Zero policy contradictions across all 19 heroes against the live catalog.
    for hid in HERO_PROFILES:
        issues = validate_hero_policy(get_hero_policy(hid), catalog=catalog)
        assert not issues, f"Policy contradictions for {hid}: {issues}"


def test_youtube_hero_tier_s_profiles_all_catalog_verified() -> None:
    """p-05: Every token in _HERO_YOUTUBE_TIER_S must match >=1 real catalog item (zero ghost IDs)."""
    catalog = load_full_catalog()
    all_names = [it.name.lower() for it in catalog.items.values()]
    for hero_id, tokens in _HERO_YOUTUBE_TIER_S.items():
        assert hero_id in HERO_PROFILES
        prof = HERO_PROFILES[hero_id]
        for tok in tokens:
            assert any(tok in nm for nm in all_names), f"Ghost token {tok!r} in _HERO_YOUTUBE_TIER_S[{hero_id!r}]"
            assert tok in prof.tier_s, f"{tok!r} missing from HERO_PROFILES[{hero_id!r}].tier_s"


def test_hero_specific_traps_and_counters() -> None:
    """p-06: Verify Mycella Donut, Maximus V8.1.1 nerfs, Pepper Replenishment, Buzz Butterfly Mana, Ronan Large Water Potion."""
    catalog = load_full_catalog()

    # Mycella penalizes standalone Donut, but NOT when holding Fleshcap Cluster (Apple Fritter Critter craft).
    donut_tip = ItemTooltip(name="Donut", rarity="epic", category="food", is_bag=False, stamina_cost=0.0, has_craft=True)
    sc_no_cluster, r_no = score_hero_offer(
        "mycella", donut_tip, "donut", 8, False, 7, 34, 1, 6, board_item_ids=["walkermelon", "rotcap"], catalog=catalog
    )
    sc_with_cluster, r_yes = score_hero_offer(
        "mycella", donut_tip, "donut", 8, False, 7, 34, 1, 6, board_item_ids=["fleshcap_cluster", "walkermelon"], catalog=catalog
    )
    assert "mycella_trap_standalone_donut" in r_no
    assert "mycella_trap_standalone_donut" not in r_yes
    assert sc_with_cluster > sc_no_cluster + 15.0

    # Maximus V8.1.1 nerfed traps penalized.
    scales_tip = ItemTooltip(name="Scales of Justice", rarity="unique", category="accessory", is_bag=False, stamina_cost=0.0, has_craft=False)
    _sc_s, r_scales = score_hero_offer("maximus", scales_tip, "scales_of_justice", 10, False, 8, 36, 2, 6, catalog=catalog)
    assert "maximus_v811_nerfed_trap" in r_scales

    # Pepper penalizes Scroll of Replenishment.
    rep_tip = ItemTooltip(name="Scroll of Replenishment", rarity="epic", category="accessory", is_bag=False, stamina_cost=0.0, has_craft=False)
    _sc_p, r_rep = score_hero_offer("pepper", rep_tip, "scroll_of_replenishment", 7, False, 8, 36, 1, 6, catalog=catalog)
    assert "pepper_trap_replenishment" in r_rep

    # Buzz holding Butterfly carry boosts Mana Potion (boundary: does NOT fire without butterfly).
    mana_tip = ItemTooltip(name="Mana Potion", rarity="epic", category="potion", is_bag=False, stamina_cost=0.0, has_craft=False)
    sc_bf, r_bf = score_hero_offer(
        "buzz", mana_tip, "mana_potion", 7, False, 9, 38, 1, 6, board_item_ids=["starwing", "wildflower_symphony"], catalog=catalog
    )
    sc_no_bf, r_no_bf = score_hero_offer(
        "buzz", mana_tip, "mana_potion", 7, False, 9, 38, 1, 6, board_item_ids=["caterpillar", "sunflower"], catalog=catalog
    )
    assert "buzz_butterfly_mana_supply" in r_bf
    assert "buzz_butterfly_mana_supply" not in r_no_bf
    assert sc_bf > sc_no_bf

    # Ronan Large Water Potion at R8 must NOT trigger late_small_craft_clutter(-16).
    lwp_tip = ItemTooltip(name="Large Water Potion", rarity="rare", category="potion", is_bag=False, stamina_cost=0.0, has_craft=False)
    sc_lwp, r_lwp = score_hero_offer(
        "ronan", lwp_tip, "large_water_potion", 5, False, 8, 34, 2, 6, board_item_ids=["jagged_blade", "spiked_shield"], catalog=catalog
    )
    assert "late_small_craft_clutter" not in r_lwp
    assert sc_lwp > 10.0


def test_hero_aware_relic_and_unique_scoring() -> None:
    """p-07: Hero-aware Relic/Unique scorer boosts verified carries and penalizes hero traps."""
    assert score_hero_relic_or_unique("mycella", "Phylactery Truffle Relic") > score_hero_relic_or_unique("mycella", "Healing Seed Relic")
    assert score_hero_relic_or_unique("mycella", "Fungalmancer Focus Unique") > score_hero_relic_or_unique("mycella", "Fleshfeeder Slug Unique")
    assert score_hero_relic_or_unique("maximus", "Final Verdict Unique") > score_hero_relic_or_unique("maximus", "Scales of Justice Unique")
    assert score_hero_relic_or_unique("ronan", "Knight's Blessing Unique") > score_hero_relic_or_unique("ronan", "Frostbite Ring Relic")
    assert score_hero_relic_or_unique("pepper", "Rolling Pin Nunchucks Unique") >= 8.0
    assert score_hero_relic_or_unique("hob_gang", "Concentrated Dilution Liquid Unique") > score_hero_relic_or_unique("hob_gang", "Fortress Ring Relic")


def test_boon_scoring_heistmas_faunakinesis_and_ronan_transmutation() -> None:
    """p-08: Verify Spirit of Heistmas, Faunakinesis, Mycella Spooky Supplies, and Ronan Transmutation penalty."""
    assert score_hero_boon("ronan", "The Spirit of Heistmas") >= 8.0
    assert score_hero_boon("pepper", "Faunakinesis stun attacking enemy pets") >= 5.0
    assert score_hero_boon("mycella", "Spooky Supplies add Hag's Hat") >= 5.5
    assert score_hero_boon("fern", "Photosynthesis plant scaling") >= 6.0
    # Boundary: Transmutation is positive on non-armored heroes (Nymphedora) but penalized on armored Ronan.
    assert score_hero_boon("nymphedora", "Transmutation") > 0.0
    assert score_hero_boon("ronan", "Transmutation") < 0.0


def test_board_ev_hero_bag_rules_zahir_mycella_nymphedora_maximus() -> None:
    """p-09: Hero Bag EV rules reward true hero-bag triggers and exclude Mycella non-mushrooms."""
    catalog = load_full_catalog()

    # Mycella: Rotcap (mushroom) gets higher Hero Bag EV than Spore Print Scroll (non-mushroom).
    ev_shroom = evaluate_board(["rotcap"], catalog, hero="mycella", round_num=4, unlocked_cells=20)
    ev_scroll = evaluate_board(["spore_print_scroll"], catalog, hero="mycella", round_num=4, unlocked_cells=20)
    assert ev_shroom.hero_bag_ev > ev_scroll.hero_bag_ev + 2.0

    # Nymphedora: Dragonleaf inside Ranger's Satchel outscores generic apple in Hero Bag EV.
    ev_leaf = evaluate_board(["dragonleaf"], catalog, hero="nymphedora", round_num=3, unlocked_cells=20)
    ev_apple = evaluate_board(["apple"], catalog, hero="nymphedora", round_num=3, unlocked_cells=20)
    assert ev_leaf.hero_bag_ev > ev_apple.hero_bag_ev + 3.0

    # Maximus: Lumen (Light) inside Templar's Backpack outscores generic apple in Hero Bag EV.
    ev_lumen = evaluate_board(["lumen"], catalog, hero="maximus", round_num=3, unlocked_cells=20)
    ev_app_m = evaluate_board(["apple"], catalog, hero="maximus", round_num=3, unlocked_cells=20)
    assert ev_lumen.hero_bag_ev > ev_app_m.hero_bag_ev + 2.0


def test_placement_skips_speed_bag_bonus_on_zero_cooldown_items() -> None:
    """p-10: CP-SAT must not award Fanny Pack speed-bag bonus to cooldown==0 items while keeping it for cooldown>0."""
    catalog = load_full_catalog()
    assert catalog.items["ethereal_cloak"].cooldown == 0.0
    assert catalog.items["errant_lance"].cooldown > 0.0

    mask = [[True] * 5 for _ in range(4)]
    fanny_tags = ("weapon", "accessory", "armor", "food", "pet", "potion", "tool")
    # Zero-cooldown item: speed bag yields zero bonus over empty bag_bonuses.
    g_cloak_speed = GridState(
        rows=4, cols=5, unlocked_mask=mask,
        placed_items=[PlacedItem(instance_id="c1", item_id="ethereal_cloak", origin=Coord(row=0, col=0))],
        bag_bonuses={(0, 0): (fanny_tags, 3.5)},
    )
    g_cloak_plain = GridState(
        rows=4, cols=5, unlocked_mask=mask,
        placed_items=[PlacedItem(instance_id="c1", item_id="ethereal_cloak", origin=Coord(row=0, col=0))],
        bag_bonuses={},
    )
    sol_cs = PlacementSolver(time_limit_s=1.0).solve(g_cloak_speed, catalog)
    sol_cp = PlacementSolver(time_limit_s=1.0).solve(g_cloak_plain, catalog)
    assert sol_cs.objective_value == sol_cp.objective_value

    # Active-cooldown item: speed bag STILL awards full bonus.
    g_lance_speed = GridState(
        rows=4, cols=5, unlocked_mask=mask,
        placed_items=[PlacedItem(instance_id="w1", item_id="errant_lance", origin=Coord(row=0, col=0))],
        bag_bonuses={(0, 0): (fanny_tags, 3.5)},
    )
    g_lance_plain = GridState(
        rows=4, cols=5, unlocked_mask=mask,
        placed_items=[PlacedItem(instance_id="w1", item_id="errant_lance", origin=Coord(row=0, col=0))],
        bag_bonuses={},
    )
    sol_ls = PlacementSolver(time_limit_s=1.0).solve(g_lance_speed, catalog)
    sol_lp = PlacementSolver(time_limit_s=1.0).solve(g_lance_plain, catalog)
    assert sol_ls.objective_value > sol_lp.objective_value + 2.0
