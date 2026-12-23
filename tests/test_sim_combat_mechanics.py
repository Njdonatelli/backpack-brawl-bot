"""Unit and integration tests for Phase 3 combat simulator mechanics."""

from __future__ import annotations

import pytest

from backpack_brawl_bot.models import (
    Catalog,
    Coord,
    GridState,
    ItemDef,
    PlacedItem,
    StarOffset,
    load_full_catalog,
)
from backpack_brawl_bot.sim.combat import (
    _apply_chill,
    _CombatantState,
    _gain_haste,
    simulate_combat,
)
from backpack_brawl_bot.sim.engine import StrategyConfig


def _full_mask(rows: int = 6, cols: int = 9) -> list[list[bool]]:
    return [[True for _ in range(cols)] for _ in range(rows)]


@pytest.fixture(scope="module")
def full_catalog() -> Catalog:
    return load_full_catalog()


# ---------------------------------------------------------------------------
# StrategyConfig default
# ---------------------------------------------------------------------------


def test_strategy_config_default_target_bag_cells() -> None:
    cfg = StrategyConfig()
    assert cfg.target_bag_cells == 44


# ---------------------------------------------------------------------------
# Mana generation & consumption
# ---------------------------------------------------------------------------


def test_mana_generation_feeds_mana_consumer_real_catalog(full_catalog: Catalog) -> None:
    """Chana's Frostbite Wand spends Mana from Mana Crystal/Strudel to inflict Chill & boost DPS."""
    dummy_grid = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="wooden_sword", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="o2", item_id="wooden_buckler", origin=Coord(row=0, col=2)),
        ],
    )

    # Frostbite Wand alone has no Mana generator -> 0 mana spent (base 2 Slow on hit in Season 8.1.2).
    wand_only = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="w1", item_id="frostbite_wand", origin=Coord(row=0, col=0)),
        ],
    )
    # Frostbite Wand paired with Mana generators -> generates & spends Mana for +4 Slow per spend.
    wand_with_mana = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="w1", item_id="frostbite_wand", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="m1", item_id="mana_crystal", origin=Coord(row=2, col=0)),
            PlacedItem(instance_id="m2", item_id="mana_strudel", origin=Coord(row=2, col=2)),
        ],
    )

    res_no_mana = simulate_combat(
        wand_only,
        dummy_grid,
        full_catalog,
        seed=11,
        max_seconds=30.0,
        player_hp_override=350.0,
        opponent_hp_override=350.0,
        record_events=True,
    )
    res_with_mana = simulate_combat(
        wand_with_mana,
        dummy_grid,
        full_catalog,
        seed=11,
        max_seconds=30.0,
        player_hp_override=350.0,
        opponent_hp_override=350.0,
        record_events=True,
    )

    assert res_no_mana.player_mana_generated == 0.0
    assert res_no_mana.player_mana_spent == 0.0
    assert res_with_mana.player_mana_generated > 0.0
    assert res_with_mana.player_mana_spent > 0.0
    assert res_with_mana.player_chill_applied > res_no_mana.player_chill_applied
    assert any(ev.kind == "mana_spend" for ev in res_with_mana.events)
    # Over an identical 30s window, extra Slow/Chill slows the opponent so it deals less damage back.
    assert res_with_mana.opponent_damage_dealt < res_no_mana.opponent_damage_dealt


def test_mana_synthetic_generator_and_consumer() -> None:
    """Synthetic starter-seed catalog honors mana_gen and mana_spend tags deterministically."""
    mana_orb = ItemDef(
        id="test_mana_orb",
        name="Test Mana Orb",
        cost=4,
        sell_value=2,
        rarity="rare",
        tags=("magic", "mana_gen"),
        cells=(Coord(row=0, col=0),),
        base_power=6.0,
        cooldown=1.5,
    )
    mana_staff = ItemDef(
        id="test_mana_staff",
        name="Test Mana Staff",
        cost=8,
        sell_value=4,
        rarity="epic",
        tags=("weapon", "magic", "mana_spend", "mana_burn"),
        cells=(Coord(row=0, col=0),),
        base_power=8.0,
        cooldown=2.0,
        stamina_cost=0.5,
        damage_min=6.0,
        damage_max=8.0,
    )
    target_dummy = ItemDef(
        id="test_dummy",
        name="Dummy",
        cost=2,
        sell_value=1,
        rarity="common",
        tags=("armor",),
        cells=(Coord(row=0, col=0),),
        base_power=2.0,
        cooldown=4.0,
        armor_gain=2.0,
    )
    cat = Catalog(
        items={
            "test_mana_orb": mana_orb,
            "test_mana_staff": mana_staff,
            "test_dummy": target_dummy,
        },
        recipes={},
    )
    dummy_grid = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[PlacedItem(instance_id="d1", item_id="test_dummy", origin=Coord(row=0, col=0))],
    )
    without_orb = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[PlacedItem(instance_id="s1", item_id="test_mana_staff", origin=Coord(row=0, col=0))],
    )
    with_orb = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[
            PlacedItem(instance_id="s1", item_id="test_mana_staff", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="o1", item_id="test_mana_orb", origin=Coord(row=2, col=2)),
        ],
    )
    res_no = simulate_combat(without_orb, dummy_grid, cat, seed=5, max_seconds=20.0, opponent_hp_override=400.0)
    res_yes = simulate_combat(with_orb, dummy_grid, cat, seed=5, max_seconds=20.0, opponent_hp_override=400.0)

    assert res_no.player_mana_spent == 0.0
    assert res_yes.player_mana_generated > 0.0
    assert res_yes.player_mana_spent > 0.0
    assert res_yes.player_damage_dealt > res_no.player_damage_dealt


# ---------------------------------------------------------------------------
# Haste & Frost / Chill mechanics
# ---------------------------------------------------------------------------


def test_haste_accelerates_attacks_and_chill_slows_opponent() -> None:
    """Haste boosts weapon DPS; Chill slows opponent attack cadence; Haste/Chill cancel 1:1."""
    # Direct unit test of 1:1 cancellation per wiki.
    a = _CombatantState(
        name="a", max_hp=100, hp=100, armor=0, max_stamina=5, stamina=5,
        stamina_regen=1, crit_damage_bonus=0.5, items=[],
    )
    b = _CombatantState(
        name="b", max_hp=100, hp=100, armor=0, max_stamina=5, stamina=5,
        stamina_regen=1, crit_damage_bonus=0.5, items=[],
    )
    _gain_haste(b, 10.0)
    assert b.haste == 10.0 and b.chill == 0.0
    _apply_chill(a, b, 14.0)
    assert b.haste == 0.0 and b.chill == 4.0
    _gain_haste(b, 6.0)
    assert b.haste == 2.0 and b.chill == 0.0

    # Combat verification with synthetic Haste & Frost items.
    sword = ItemDef(
        id="test_fast_blade",
        name="Fast Blade",
        cost=4,
        sell_value=2,
        rarity="common",
        tags=("weapon", "melee"),
        cells=(Coord(row=0, col=0),),
        base_power=5.0,
        cooldown=2.0,
        stamina_cost=0.2,
        damage_min=10.0,
        damage_max=10.0,
        accuracy=1.0,
        crit_chance=0.0,
    )
    haste_charm = ItemDef(
        id="test_haste_charm",
        name="Haste Charm",
        cost=5,
        sell_value=2,
        rarity="rare",
        tags=("accessory", "haste"),
        cells=(Coord(row=0, col=0),),
        base_power=12.0,
        cooldown=1.5,
    )
    frost_orb = ItemDef(
        id="test_frost_orb",
        name="Frost Orb",
        cost=5,
        sell_value=2,
        rarity="rare",
        tags=("magic", "frost"),
        cells=(Coord(row=0, col=0),),
        base_power=16.0,
        cooldown=1.5,
    )
    cat = Catalog(
        items={"test_fast_blade": sword, "test_haste_charm": haste_charm, "test_frost_orb": frost_orb},
        recipes={},
    )
    base_grid = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[PlacedItem(instance_id="w1", item_id="test_fast_blade", origin=Coord(row=0, col=0))],
    )
    haste_grid = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[
            PlacedItem(instance_id="w1", item_id="test_fast_blade", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="h1", item_id="test_haste_charm", origin=Coord(row=2, col=2)),
        ],
    )
    frost_grid = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[
            PlacedItem(instance_id="w1", item_id="test_fast_blade", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="f1", item_id="test_frost_orb", origin=Coord(row=2, col=2)),
        ],
    )

    res_mirror = simulate_combat(
        base_grid, base_grid, cat, seed=3, max_seconds=20.0, player_hp_override=500.0, opponent_hp_override=500.0
    )
    res_haste = simulate_combat(
        haste_grid, base_grid, cat, seed=3, max_seconds=20.0, player_hp_override=500.0, opponent_hp_override=500.0
    )
    res_frost = simulate_combat(
        frost_grid, base_grid, cat, seed=3, max_seconds=20.0, player_hp_override=500.0, opponent_hp_override=500.0
    )

    assert res_haste.player_haste_end > 0.0
    assert res_haste.player_damage_dealt > res_mirror.player_damage_dealt
    assert res_frost.player_chill_applied > 0.0
    assert res_frost.opponent_chill_end > 0.0
    assert res_frost.opponent_damage_dealt < res_mirror.opponent_damage_dealt


# ---------------------------------------------------------------------------
# Luck & Crit scaling
# ---------------------------------------------------------------------------


def test_luck_boosts_accuracy_and_crit_damage() -> None:
    """Luck (+3% accuracy, +1% crit chance per stack) lifts hit rate & DPS of inaccurate weapons."""
    wild_axe = ItemDef(
        id="test_wild_axe",
        name="Wild Axe",
        cost=5,
        sell_value=2,
        rarity="rare",
        tags=("weapon", "melee"),
        cells=(Coord(row=0, col=0),),
        base_power=8.0,
        cooldown=1.5,
        stamina_cost=0.1,
        damage_min=10.0,
        damage_max=10.0,
        accuracy=0.55,
        crit_chance=0.05,
        crit_damage=1.0,
    )
    luck_talisman = ItemDef(
        id="test_luck_talisman",
        name="Luck Talisman",
        cost=4,
        sell_value=2,
        rarity="rare",
        tags=("accessory", "luck"),
        cells=(Coord(row=0, col=0),),
        base_power=16.0,
        cooldown=1.2,
    )
    cat = Catalog(items={"test_wild_axe": wild_axe, "test_luck_talisman": luck_talisman}, recipes={})
    empty = GridState(rows=4, cols=4, unlocked_mask=_full_mask(4, 4), placed_items=[])
    axe_only = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[PlacedItem(instance_id="w1", item_id="test_wild_axe", origin=Coord(row=0, col=0))],
    )
    axe_luck = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[
            PlacedItem(instance_id="w1", item_id="test_wild_axe", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="l1", item_id="test_luck_talisman", origin=Coord(row=2, col=2)),
        ],
    )

    dmg_no_luck = 0.0
    dmg_with_luck = 0.0
    crits_no_luck = 0
    crits_with_luck = 0
    for s in range(10):
        r0 = simulate_combat(
            axe_only, empty, cat, seed=s, max_seconds=20.0, opponent_hp_override=800.0, record_events=True
        )
        r1 = simulate_combat(
            axe_luck, empty, cat, seed=s, max_seconds=20.0, opponent_hp_override=800.0, record_events=True
        )
        assert r1.player_luck_end > 0.0
        dmg_no_luck += r0.player_damage_dealt
        dmg_with_luck += r1.player_damage_dealt
        crits_no_luck += sum(1 for e in r0.events if e.kind == "crit")
        crits_with_luck += sum(1 for e in r1.events if e.kind == "crit")

    assert dmg_with_luck > dmg_no_luck * 1.25
    assert crits_with_luck > crits_no_luck


# ---------------------------------------------------------------------------
# Food star-adjacency speed scaling & Essence passive star triggers
# ---------------------------------------------------------------------------


def test_food_distinct_star_adjacency_and_essence_passive_triggers(full_catalog: Catalog) -> None:
    """Adjacent distinct Food & Essences trigger passive Haste/Mana/Burn far more than isolated items."""
    # Isolated: Speed Essence + Magic Essence + Dragonbreath Chili + Mana Strudel + Apple + Banana spaced apart
    isolated = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="e1", item_id="speed_essence", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="e2", item_id="magic_essence", origin=Coord(row=0, col=4)),
            PlacedItem(instance_id="f1", item_id="dragonbreath_chili", origin=Coord(row=0, col=8)),
            PlacedItem(instance_id="f2", item_id="mana_strudel", origin=Coord(row=4, col=0)),
            PlacedItem(instance_id="f3", item_id="apple", origin=Coord(row=4, col=4)),
            PlacedItem(instance_id="f4", item_id="banana", origin=Coord(row=4, col=7)),
        ],
    )

    # Clustered: Speed Essence at (2,3) has diagonal stars at (1,2),(1,4),(3,2),(3,4);
    # place distinct Foods right on its stars AND adjacent to each other's stars.
    clustered = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="e1", item_id="speed_essence", origin=Coord(row=2, col=3)),
            PlacedItem(instance_id="e2", item_id="magic_essence", origin=Coord(row=2, col=5)),
            PlacedItem(instance_id="f1", item_id="dragonbreath_chili", origin=Coord(row=1, col=2)),
            PlacedItem(instance_id="f2", item_id="mana_strudel", origin=Coord(row=1, col=4)),
            PlacedItem(instance_id="f3", item_id="apple", origin=Coord(row=3, col=2)),
            PlacedItem(instance_id="f4", item_id="banana", origin=Coord(row=3, col=4)),
        ],
    )

    dummy = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[PlacedItem(instance_id="o1", item_id="wooden_sword", origin=Coord(row=0, col=0))],
    )

    res_iso = simulate_combat(
        isolated, dummy, full_catalog, seed=42, max_seconds=25.0, player_hp_override=300.0, opponent_hp_override=300.0
    )
    res_clu = simulate_combat(
        clustered, dummy, full_catalog, seed=42, max_seconds=25.0, player_hp_override=300.0, opponent_hp_override=300.0
    )

    assert res_clu.player_star_hits > res_iso.player_star_hits
    assert res_clu.player_haste_end > res_iso.player_haste_end
    assert res_clu.player_mana_generated > res_iso.player_mana_generated
    assert res_clu.player_damage_dealt > res_iso.player_damage_dealt


def test_single_use_potion_does_not_spam_triggers(full_catalog: Catalog) -> None:
    """Health Potion (wiki cd=0.4s, one use left) heals at most once per combat."""
    potion_grid = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[PlacedItem(instance_id="p1", item_id="health_potion", origin=Coord(row=0, col=0))],
    )
    attacker_grid = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[PlacedItem(instance_id="o1", item_id="iron_sword", origin=Coord(row=0, col=0))],
    )
    res = simulate_combat(
        potion_grid, attacker_grid, full_catalog, seed=1, record_events=True
    )
    potion_heals = [e for e in res.events if e.actor == "player" and e.item_id == "health_potion" and e.kind == "heal"]
    assert len(potion_heals) == 1


# ---------------------------------------------------------------------------
# Comparative sanity test: Chana & Pepper Essence+Food boards
# ---------------------------------------------------------------------------


def test_chana_and_pepper_essence_food_boards_realistic_power(full_catalog: Catalog) -> None:
    """Chana (Mana/Burn/Frost + Essence/Food) and Pepper (Food/Spice + Essence) beat basic weapon boards."""
    baseline_melee = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="iron_sword", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="o2", item_id="whetstone", origin=Coord(row=0, col=1)),
            PlacedItem(instance_id="o3", item_id="wooden_buckler", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="o4", item_id="leather_armor", origin=Coord(row=2, col=0)),
        ],
    )

    chana_board = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="c1", item_id="conflagration_staff", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="c2", item_id="frostbite_wand", origin=Coord(row=0, col=4)),
            PlacedItem(instance_id="c3", item_id="mana_crystal", origin=Coord(row=1, col=3)),
            PlacedItem(instance_id="c4", item_id="mana_strudel", origin=Coord(row=2, col=1)),
            PlacedItem(instance_id="c5", item_id="speed_essence", origin=Coord(row=2, col=3)),
            PlacedItem(instance_id="c6", item_id="banana", origin=Coord(row=3, col=1)),
            PlacedItem(instance_id="c7", item_id="magic_essence", origin=Coord(row=3, col=4)),
        ],
    )

    pepper_board = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="p1", item_id="croissant_crossbow", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="p2", item_id="nice_spice_rack", origin=Coord(row=2, col=2)),
            PlacedItem(instance_id="p3", item_id="dragonbreath_chili", origin=Coord(row=1, col=1)),
            PlacedItem(instance_id="p4", item_id="mana_strudel", origin=Coord(row=1, col=4)),
            PlacedItem(instance_id="p5", item_id="apple", origin=Coord(row=3, col=1)),
            PlacedItem(instance_id="p6", item_id="speed_essence", origin=Coord(row=3, col=3)),
            PlacedItem(instance_id="p7", item_id="magic_essence", origin=Coord(row=2, col=4)),
            PlacedItem(instance_id="p8", item_id="banana", origin=Coord(row=4, col=2)),
        ],
    )

    chana_wins = 0
    pepper_wins = 0
    for seed in range(5):
        c_res = simulate_combat(chana_board, baseline_melee, full_catalog, round_num=8, seed=seed)
        p_res = simulate_combat(pepper_board, baseline_melee, full_catalog, round_num=8, seed=seed)
        assert c_res.player_mana_generated > 0.0
        assert c_res.player_mana_spent > 0.0
        assert c_res.player_damage_dealt > 100.0
        assert p_res.player_damage_dealt > 100.0
        if c_res.won:
            chana_wins += 1
        if p_res.won:
            pepper_wins += 1

    assert chana_wins >= 4, f"Expected Chana Essence+Mana board to beat basic melee (won {chana_wins}/5)"
    assert pepper_wins >= 4, f"Expected Pepper Food+Essence board to beat basic melee (won {pepper_wins}/5)"


def test_star_adjacency_synthetic_food_cluster_scales_cooldown() -> None:
    """Synthetic Food items with StarOffsets accelerate via FOOD_STAR_SPEED_PER_TYPE."""
    stars = (
        StarOffset(row=0, col=1, tag_filter=("food",), bonus=1.0),
        StarOffset(row=0, col=-1, tag_filter=("food",), bonus=1.0),
    )
    chili = ItemDef(
        id="syn_chili",
        name="Chili",
        cost=3,
        sell_value=1,
        rarity="common",
        tags=("food",),
        cells=(Coord(row=0, col=0),),
        stars=stars,
        base_power=3.0,
        cooldown=3.0,
        burn_apply=2.0,
    )
    berry = ItemDef(
        id="syn_berry",
        name="Berry",
        cost=3,
        sell_value=1,
        rarity="common",
        tags=("food",),
        cells=(Coord(row=0, col=0),),
        stars=stars,
        base_power=3.0,
        cooldown=3.0,
        heal_amount=3.0,
    )
    cat = Catalog(items={"syn_chili": chili, "syn_berry": berry}, recipes={})
    empty = GridState(rows=4, cols=4, unlocked_mask=_full_mask(4, 4), placed_items=[])

    apart = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[
            PlacedItem(instance_id="c", item_id="syn_chili", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="b", item_id="syn_berry", origin=Coord(row=3, col=3)),
        ],
    )
    adjacent = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[
            PlacedItem(instance_id="c", item_id="syn_chili", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="b", item_id="syn_berry", origin=Coord(row=0, col=1)),
        ],
    )
    r_apart = simulate_combat(apart, empty, cat, seed=1, max_seconds=20.0, opponent_hp_override=300.0)
    r_adj = simulate_combat(adjacent, empty, cat, seed=1, max_seconds=20.0, opponent_hp_override=300.0)
    assert r_adj.player_star_hits > 0
    assert r_adj.player_damage_dealt > r_apart.player_damage_dealt
