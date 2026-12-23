"""Phase 2 per-hero policy & solver boost tests (Ronan, Dorf, Skara, Enoch, Buzz, Chana/Pepper)."""

from __future__ import annotations

import pytest

from backpack_brawl_bot.models import Coord, GridState, PlacedItem, load_full_catalog, load_heroes
from backpack_brawl_bot.solver.hero_policy import (
    ENOCH_POLICY,
    RONAN_POLICY,
    get_hero_policy,
    validate_hero_policy,
)
from backpack_brawl_bot.solver.hero_strategy import (
    HERO_PROFILES,
    RONAN_PROFILE,
    get_hero_profile,
    score_hero_offer,
)
from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
from backpack_brawl_bot.solver.stats import compute_board_stats
from backpack_brawl_bot.vision.tooltip import ItemTooltip


def _full_mask(rows: int = 6, cols: int = 9) -> list[list[bool]]:
    return [[True] * cols for _ in range(rows)]


def test_ronan_profile_and_unblocked_shared_items_and_word_boundaries() -> None:
    """Ronan raises bag/economy targets, unblocks shared sustain/food/cloak/essence, and uses word boundaries."""
    cat = load_full_catalog()

    # Profile targets raised for disabled optimized_strategies.json
    assert RONAN_PROFILE.target_bag_cells == 46
    assert RONAN_PROFILE.bag_priority_until_round == 10
    assert RONAN_PROFILE.sale_bonus == 6.0
    assert RONAN_PROFILE.cost_weight == 0.85

    # Bags stay prioritized up to 46 cells via score_hero_offer("ronan", ...) when board isn't overly empty
    bag_tip = ItemTooltip(
        name="Leather Bag", category="bag", rarity="common", is_bag=True, stamina_cost=0.0, has_craft=False
    )
    sc_bag_40, rsn_bag_40 = score_hero_offer(
        "ronan", bag_tip, "leather_bag", cost=4, on_sale=False, round_num=9,
        unlocked_cells=40, weapons_count=2, empty_cells=5, catalog=cat,
    )
    assert sc_bag_40 > 15.0, rsn_bag_40
    sc_bag_46, _ = score_hero_offer(
        "ronan", bag_tip, "leather_bag", cost=4, on_sale=False, round_num=9,
        unlocked_cells=46, weapons_count=2, empty_cells=5, catalog=cat,
    )
    assert sc_bag_46 < 0.0

    # Tier-S Wrath Potion must NEVER be rejected by substring match on "rat"
    wrath_tip = ItemTooltip(
        name="Wrath Potion", category="potion", rarity="legendary", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    sc_wrath, rsn_wrath = score_ronan_offer(
        wrath_tip, "wrath_potion", cost=9, on_sale=False, round_num=8,
        unlocked_cells=36, weapons_count=2, empty_cells=6,
        board_item_ids=["jagged_blade", "iron_sword", "spiked_shield"], catalog=cat,
    )
    assert sc_wrath > 20.0, f"Wrath Potion wrongly rejected: {sc_wrath} ({rsn_wrath})"
    assert "tier_s(+10)" in rsn_wrath
    assert "hard_reject_junk" not in rsn_wrath

    # Unblocked strong shared sustain/food/cloak items are no longer hard-rejected at -20/-25
    for name, iid, catg, rar, cost in (
        ("Leather Cloak", "leather_cloak", "armor", "common", 4),
        ("Apple", "apple", "food", "rare", 4),
        ("Tender Sausage", "tender_sausage", "food", "rare", 5),
        ("Coconut", "coconut", "food", "rare", 4),
        ("Succulent", "succulent", "food", "rare", 5),
        ("Spice", "spice", "accessory", "legendary", 8),
        ("Bronze Bar", "bronze_bar", "accessory", "epic", 6),
    ):
        tip = ItemTooltip(name=name, category=catg, rarity=rar, is_bag=False, stamina_cost=0.0, has_craft=True)
        sc, rsn = score_ronan_offer(
            tip, iid, cost=cost, on_sale=False, round_num=3,
            unlocked_cells=22, weapons_count=2, empty_cells=6,
            board_item_ids=["jagged_blade", "wooden_buckler"], catalog=cat,
        )
        assert "hard_reject_junk" not in rsn and "hard_reject_off_class" not in rsn, (
            f"Ronan still hard-rejected {name}: {sc} ({rsn})"
        )
        assert sc > 0.0, f"Expected positive score for {name} on Ronan, got {sc} ({rsn})"
        assert not RONAN_POLICY.is_junk_shop(name)
        assert not RONAN_POLICY.is_junk_board(name)

    # Life Essence is no longer unconditionally hard-rejected (-25); buyable when Ronan holds Mana supply
    life_tip = ItemTooltip(
        name="Life Essence", category="accessory", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    sc_life_mana, rsn_life_mana = score_ronan_offer(
        life_tip, "life_essence", cost=8, on_sale=False, round_num=8,
        unlocked_cells=36, weapons_count=2, empty_cells=6,
        board_item_ids=["jagged_blade", "spiked_shield", "celestial_teapot"], catalog=cat,
    )
    assert "hard_reject_off_class" not in rsn_life_mana
    assert sc_life_mana > 0.0, rsn_life_mana

    # Word-boundary protection: Healing Seed & Rat King's Crown are not rejected by seed/rat
    for relic_name, relic_id in (("Healing Seed", "healing_seed"), ("Rat King's Crown", "rat_king_s_crown")):
        assert not RONAN_POLICY.is_junk_shop(relic_name), f"Word-boundary leak on {relic_name}"
        tip = ItemTooltip(
            name=relic_name, category="accessory", rarity="relic", is_bag=False, stamina_cost=0.0, has_craft=False
        )
        sc_rel, rsn_rel = score_ronan_offer(
            tip, relic_id, cost=8, on_sale=False, round_num=7,
            unlocked_cells=34, weapons_count=2, empty_cells=6, catalog=cat,
        )
        assert "hard_reject_junk" not in rsn_rel and sc_rel > 0.0, rsn_rel

    assert validate_hero_policy(RONAN_POLICY, catalog=cat) == []


def test_dorf_demoted_raw_minerals_purge_free_dps_and_banana_exemption() -> None:
    """Dorf demotes raw minerals from tier_s/free_dps, allows crowded purge, and preserves Banana sustain."""
    cat = load_full_catalog()
    dorf_prof = get_hero_profile("dorf")
    dorf_pol = get_hero_policy("dorf")

    # Raw common minerals demoted out of dorf_core_tier_s
    for raw_min in ("iron ore", "adamantite ore", "gold ore", "lumps of coal", "lava rock"):
        assert raw_min not in dorf_prof.tier_s, f"{raw_min} still in Dorf tier_s"
        assert not dorf_pol.is_tier_s(raw_min), f"{raw_min} still tier_s in Dorf policy"

    # Real forged Dorf cores remain Tier-S
    for core_item in ("mining pick", "steel pickaxe", "iron forge hammer", "gem-studded forgeplate", "diamond"):
        assert core_item in dorf_prof.tier_s
        assert dorf_pol.is_tier_s(core_item)

    # Raw minerals & snowballs must NOT receive free_dps_weapon(+10), need_weapons(+24), or upgrade_weapon(+12)
    for name, iid, rar in (
        ("Iron Ore", "iron_ore", "common"),
        ("Gold Ore", "gold_ore", "epic"),
        ("Adamantite Ore", "adamantite_ore", "epic"),
        ("Lumps of Coal", "lumps_of_coal", "common"),
        ("Lava Rock", "lava_rock", "epic"),
        ("Snowball", "snowball", "special"),
    ):
        tip = ItemTooltip(name=name, category="weapon", rarity=rar, is_bag=False, stamina_cost=0.0, has_craft=True)
        _sc, rsn = score_hero_offer(
            "dorf", tip, iid, cost=3, on_sale=False, round_num=4,
            unlocked_cells=24, weapons_count=1, empty_cells=6, catalog=cat,
        )
        assert "free_dps_weapon" not in rsn, f"{name} got free_dps_weapon: {rsn}"
        assert "need_weapons(+24)" not in rsn, f"{name} got need_weapons: {rsn}"
        assert "upgrade_weapon(+12)" not in rsn, f"{name} got upgrade_weapon: {rsn}"

    # Storage purge: raw minerals protected at normal levels, purgeable when crowded (severe_overflow=True)
    assert dorf_pol.is_purgeable_storage("Iron Ore", "material", severe_overflow=False) is False
    assert dorf_pol.is_purgeable_storage("Iron Ore", "material", severe_overflow=True) is True
    assert dorf_pol.is_purgeable_storage("Iron Ore", "weapon", severe_overflow=True) is True
    assert dorf_pol.is_purgeable_storage("Lumps of Coal", "weapon", severe_overflow=True) is True
    assert dorf_pol.is_purgeable_storage("Lava Rock", "weapon", severe_overflow=True) is True
    assert dorf_pol.is_purgeable_storage("Rock", "weapon", severe_overflow=True) is True
    # Precious minerals and real weapons remain protected even under severe_overflow
    assert dorf_pol.is_purgeable_storage("Silver Sand", "material", severe_overflow=True) is False
    assert dorf_pol.is_purgeable_storage("Quartz Crystal", "material", severe_overflow=True) is False
    assert dorf_pol.is_purgeable_storage("Mining Pick", "weapon", severe_overflow=True) is False

    # Banana exempted from dorf_retire_early_food at all rounds; other early foods gated to R10+
    banana_tip = ItemTooltip(
        name="Banana", category="food", rarity="common", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    for rnd in (6, 9, 12):
        sc_ban, rsn_ban = score_hero_offer(
            "dorf", banana_tip, "banana", cost=3, on_sale=False, round_num=rnd,
            unlocked_cells=36, weapons_count=2, empty_cells=6,
            board_item_ids=["mining_pick", "iron_forge_hammer"], catalog=cat,
        )
        assert "dorf_retire_early_food" not in rsn_ban, f"Banana retired on R{rnd}: {rsn_ban}"
        assert sc_ban > 5.0, f"Banana scored too low on Dorf R{rnd}: {sc_ban} ({rsn_ban})"

    apple_tip = ItemTooltip(
        name="Apple", category="food", rarity="rare", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    _sc_r8, rsn_r8 = score_hero_offer(
        "dorf", apple_tip, "apple", cost=4, on_sale=False, round_num=8,
        unlocked_cells=36, weapons_count=2, empty_cells=6,
        board_item_ids=["mining_pick", "iron_forge_hammer", "banana"], catalog=cat,
    )
    assert "dorf_retire_early_food" not in rsn_r8
    _sc_r10, rsn_r10 = score_hero_offer(
        "dorf", apple_tip, "apple", cost=4, on_sale=False, round_num=10,
        unlocked_cells=40, weapons_count=2, empty_cells=6,
        board_item_ids=["mining_pick", "iron_forge_hammer", "banana"], catalog=cat,
    )
    assert "dorf_retire_early_food" in rsn_r10


def test_skara_and_generic_hard_stamina_overdraft_preemptive_sustain_and_shields() -> None:
    """Hard stamina overdraft rejects overflow weapons, preemptive sustain fires at 2+ weapons, and shields boost."""
    cat = load_full_catalog()

    # Hard stamina overdraft on Skara: 3rd/4th stamina weapon with 0 sustain pushing demand > supply is rejected
    maul_tip = ItemTooltip(
        name="Main Event Maul", category="weapon", rarity="legendary", is_bag=False, stamina_cost=1.8, has_craft=False
    )
    sc_ovf, rsn_ovf = score_hero_offer(
        "skara", maul_tip, "main_event_maul", cost=9, on_sale=False, round_num=8,
        unlocked_cells=36, weapons_count=3, empty_cells=6,
        board_item_ids=["bonebreaker_s_bludgeon", "wooden_club", "iron_sword"],
        stamina_demand_per_sec=1.35, catalog=cat,
    )
    assert sc_ovf <= -15.0, f"Skara allowed 4th-weapon overdraft: {sc_ovf} ({rsn_ovf})"
    assert "hard_stamina_overdraft" in rsn_ovf or "hard_stamina_cap" in rsn_ovf

    # Even at weapons_count=2 (< cap 3 on R7), heavy 3rd weapon with 0 sustain overdrafting > max_ratio hard-rejects
    sc_ovf2, rsn_ovf2 = score_hero_offer(
        "skara", maul_tip, "main_event_maul", cost=9, on_sale=False, round_num=7,
        unlocked_cells=34, weapons_count=2, empty_cells=6,
        board_item_ids=["bonebreaker_s_bludgeon", "iron_sword"],
        stamina_demand_per_sec=1.20, catalog=cat,
    )
    assert sc_ovf2 <= -15.0 and "hard_stamina_overdraft" in rsn_ovf2, rsn_ovf2

    # Preemptive stamina sustain boost (Banana, Apple, Stamina Sack) at weapons_count >= 2, sustain_count == 0
    for name, iid, catg, rar, is_bag, expected_tag in (
        ("Banana", "banana", "food", "common", False, "preemptive_stamina_sustain(+12)"),
        ("Apple", "apple", "food", "rare", False, "preemptive_stamina_sustain(+12)"),
        ("Stamina Sack", "stamina_sack", "bag", "rare", True, "preemptive_stamina_sack(+10)"),
    ):
        tip = ItemTooltip(
            name=name, category=catg, rarity=rar, is_bag=is_bag, stamina_cost=0.0, has_craft=False
        )
        sc_no_sus, rsn_no_sus = score_hero_offer(
            "skara", tip, iid, cost=4, on_sale=False, round_num=5,
            unlocked_cells=28, weapons_count=2, empty_cells=6,
            board_item_ids=["wooden_club", "iron_sword"],
            stamina_demand_per_sec=0.80, catalog=cat,
        )
        assert expected_tag in rsn_no_sus, f"{name} missing {expected_tag}: {rsn_no_sus}"
        assert sc_no_sus > 10.0, f"{name} scored too low: {sc_no_sus} ({rsn_no_sus})"

        # Once board already holds a Banana (sustain_count >= 1), preemptive boost does NOT double-fire
        _sc_has_sus, rsn_has_sus = score_hero_offer(
            "skara", tip, iid, cost=4, on_sale=False, round_num=5,
            unlocked_cells=28, weapons_count=2, empty_cells=6,
            board_item_ids=["wooden_club", "iron_sword", "banana"],
            stamina_demand_per_sec=0.80, catalog=cat,
        )
        assert expected_tag not in rsn_has_sus, f"{name} double-fired preemptive boost: {rsn_has_sus}"

    # Shield & mitigation boost for non-high-heal heroes (Dorf, Skara, Buzz)
    buckler_tip = ItemTooltip(
        name="Wooden Buckler", category="armor", rarity="common", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    plate_tip = ItemTooltip(
        name="Plate Armor", category="armor", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    for hero in ("dorf", "skara", "buzz"):
        sc_sh, rsn_sh = score_hero_offer(
            hero, buckler_tip, "wooden_buckler", cost=3, on_sale=False, round_num=6,
            unlocked_cells=32, weapons_count=2, empty_cells=6,
            board_item_ids=["wooden_sword", "shield_spikes"], catalog=cat,
        )
        assert "hero_need_shield(+16)" in rsn_sh, f"{hero} missing shield boost: {rsn_sh}"
        assert "late_common_filler(-8)" not in rsn_sh, f"{hero} penalized Wooden Buckler as filler: {rsn_sh}"
        assert sc_sh > 15.0, f"{hero} Wooden Buckler scored low: {sc_sh} ({rsn_sh})"

        sc_arm, rsn_arm = score_hero_offer(
            hero, plate_tip, "plate_armor", cost=8, on_sale=False, round_num=6,
            unlocked_cells=32, weapons_count=2, empty_cells=6,
            board_item_ids=["wooden_sword", "wooden_buckler"], catalog=cat,
        )
        assert "hero_need_armor(+10)" in rsn_arm, f"{hero} missing armor boost: {rsn_arm}"
        assert sc_arm > 15.0, f"{hero} Plate Armor scored low: {sc_arm} ({rsn_arm})"

        pol = get_hero_policy(hero)
        for gear in ("Wooden Buckler", "Spiked Shield", "Unbreakable Wall", "Gem-Studded Forgeplate"):
            assert pol.is_protected_board(gear), f"{hero} policy failed to protect {gear}"

    # Skara trap Dragonscale Cuirass must NEVER get hero_need_armor(+10)
    cuirass_tip = ItemTooltip(
        name="Dragonscale Cuirass", category="armor", rarity="unique", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    _sc_c, rsn_c = score_hero_offer(
        "skara", cuirass_tip, "dragonscale_cuirass", cost=10, on_sale=False, round_num=9,
        unlocked_cells=38, weapons_count=2, empty_cells=6,
        board_item_ids=["wooden_club"], catalog=cat,
    )
    assert "skara_trap_dragonscale_cuirass(-14)" in rsn_c
    assert "hero_need_armor" not in rsn_c


def test_enoch_permanent_caps_for_whetstone_and_wooden_sword() -> None:
    """Enoch permanent_cap_ids includes whetstone and wooden_sword to stop infinite buy-sell loops."""
    cat = load_full_catalog()
    assert ENOCH_POLICY.cap_for_item("whetstone") == (1, True)
    assert ENOCH_POLICY.cap_for_item("wooden_sword") == (1, True)
    assert "whetstone" in ENOCH_POLICY.permanent_cap_ids
    assert "wooden_sword" in ENOCH_POLICY.permanent_cap_ids
    assert "whetstone" not in HERO_PROFILES["enoch"].tier_s
    assert validate_hero_policy(ENOCH_POLICY, catalog=cat) == []


def test_stats_weapon_count_excludes_zero_stam_bees_flies_minerals_and_snowballs() -> None:
    """compute_board_stats excludes 0-stamina bees/flies and raw minerals/snowballs from weapon_count."""
    cat = load_full_catalog()
    heroes = load_heroes()

    # Buzz board full of 0-stamina bees & flies -> weapon_count == 0, DPS still tracked
    buzz_bees = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="b1", item_id="honey_bee", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="b2", item_id="worker_bee", origin=Coord(row=0, col=1)),
            PlacedItem(instance_id="b3", item_id="champion_bee", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="b4", item_id="queen_bee", origin=Coord(row=0, col=3)),
            PlacedItem(instance_id="f1", item_id="arcanefly", origin=Coord(row=1, col=0)),
            PlacedItem(instance_id="f2", item_id="pyrefly", origin=Coord(row=1, col=1)),
        ],
    )
    rep_bees = compute_board_stats(buzz_bees, cat, hero=heroes.get("buzz"))
    assert rep_bees.weapon_count == 0
    assert rep_bees.estimated_dps > 0.0

    # Adding a real weapon to Buzz increments weapon_count to 1
    buzz_with_wpn = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            *buzz_bees.placed_items,
            PlacedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=2, col=0)),
        ],
    )
    assert compute_board_stats(buzz_with_wpn, cat, hero=heroes.get("buzz")).weapon_count == 1

    # Dorf board full of raw minerals & snowballs -> weapon_count == 0
    dorf_mats = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="m1", item_id="iron_ore", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="m2", item_id="gold_ore", origin=Coord(row=0, col=1)),
            PlacedItem(instance_id="m3", item_id="adamantite_ore", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="m4", item_id="lumps_of_coal", origin=Coord(row=0, col=3)),
            PlacedItem(instance_id="m5", item_id="rock", origin=Coord(row=1, col=0)),
            PlacedItem(instance_id="m6", item_id="lava_rock", origin=Coord(row=1, col=1)),
            PlacedItem(instance_id="m7", item_id="snowball", origin=Coord(row=1, col=2)),
            PlacedItem(instance_id="m8", item_id="boulder", origin=Coord(row=2, col=0)),
        ],
    )
    rep_mats = compute_board_stats(dorf_mats, cat, hero=heroes.get("dorf"))
    assert rep_mats.weapon_count == 0
    assert rep_mats.estimated_dps > 0.0

    # Real Dorf stamina weapons still count accurately
    dorf_real = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            *dorf_mats.placed_items,
            PlacedItem(instance_id="w1", item_id="mining_pick", origin=Coord(row=3, col=0)),
            PlacedItem(instance_id="w2", item_id="iron_forge_hammer", origin=Coord(row=3, col=3)),
        ],
    )
    assert compute_board_stats(dorf_real, cat, hero=heroes.get("dorf")).weapon_count == 2


@pytest.mark.parametrize(
    ("hero", "item_id", "name", "category", "rarity", "cost", "board", "min_score"),
    [
        ("chana", "mana_strudel", "Mana Strudel", "food", "epic", 7, ["blazing_rod", "starbloom"], 35.0),
        ("chana", "speed_essence", "Speed Essence", "accessory", "epic", 8, ["blazing_rod", "starbloom"], 37.0),
        ("chana", "life_essence", "Life Essence", "accessory", "epic", 8, ["blazing_rod", "starbloom"], 15.0),
        ("pepper", "donut", "Donut", "food", "epic", 7, ["potato", "mild_cheese"], 23.0),
        ("pepper", "mild_cheese", "Mild Cheese", "food", "rare", 5, ["potato", "watermelon"], 20.0),
        ("pepper", "speed_essence", "Speed Essence", "accessory", "epic", 8, ["potato", "mild_cheese", "mana_strudel"], 32.0),
    ],
)
def test_chana_and_pepper_essence_and_food_scoring_preserved(
    hero: str,
    item_id: str,
    name: str,
    category: str,
    rarity: str,
    cost: int,
    board: list[str],
    min_score: float,
) -> None:
    """Chana & Pepper Essence + Food scoring remains strong and un-degraded."""
    cat = load_full_catalog()
    tip = ItemTooltip(name=name, category=category, rarity=rarity, is_bag=False, stamina_cost=0.0, has_craft=True)
    sc, rsn = score_hero_offer(
        hero, tip, item_id, cost=cost, on_sale=False, round_num=7,
        unlocked_cells=34, weapons_count=1, empty_cells=6,
        board_item_ids=board, catalog=cat,
    )
    assert sc >= min_score, f"{hero} {name} degraded: {sc} < {min_score} ({rsn})"
    assert "hero_need_shield" not in rsn


def test_all_19_heroes_policy_zero_contradictions() -> None:
    """Every playable hero's synthesized/explicit policy has zero catalog contradictions."""
    cat = load_full_catalog()
    assert len(HERO_PROFILES) == 19
    for hid in HERO_PROFILES:
        issues = validate_hero_policy(get_hero_policy(hid), catalog=cat)
        assert not issues, f"Policy contradictions for {hid}: {issues}"
