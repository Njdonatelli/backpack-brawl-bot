"""Season 8 combat simulator tests: official specs, star dedup, bags, and Season 8 mechanics."""

from __future__ import annotations

import json
from pathlib import Path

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
from backpack_brawl_bot.models.ability_parser import (
    load_official_bag_specs,
    load_official_parsed_abilities,
)
from backpack_brawl_bot.sim.combat import (
    _compile_board_full,
    _compile_board_items,
    _load_official_bag_combat_specs,
    _load_wiki_combat_specs,
    simulate_combat,
)


def _full_mask(rows: int = 6, cols: int = 9) -> list[list[bool]]:
    return [[True for _ in range(cols)] for _ in range(rows)]


@pytest.fixture(scope="module")
def full_catalog() -> Catalog:
    return load_full_catalog()


# ---------------------------------------------------------------------------
# 1. Official ability_parser.py primary source & Season 7-8 item coverage
# ---------------------------------------------------------------------------


def test_official_specs_cover_season7_8_items_and_all_34_bags() -> None:
    """Primary spec loader populates Season 7-8 items missing from legacy wikigg_items.json."""
    specs = _load_wiki_combat_specs()
    bag_specs = _load_official_bag_combat_specs()
    official_bags = load_official_bag_specs()

    # All 34 official bags compile cleanly into combat specs.
    assert len(official_bags) == 34
    assert len(bag_specs) == 34
    for required_bag in (
        "retiarius_net",
        "pumpkin_patch",
        "bolstering_bag",
        "stamina_sack",
        "armor_pack",
        "fanny_pack",
        "critical_sack",
        "recharge_rucksack",
        "bloody_backpack",
        "medium_bag",
    ):
        assert required_bag in bag_specs

    # Key Season 7-8 items must load non-empty parsed combat specs.
    for iid in (
        "blinding_halo",
        "first_light",
        "light_s_justice",
        "light_s_vengeance",
        "final_verdict",
        "empyrean_edict",
        "atonement_grail",
        "seraph_watcher",
        "codex_of_sins",
        "gladius",
        "bloodsport_spatha",
        "headliner_s_halberd",
        "sweetie",
        "chain_lightning_codex",
        "charged_tesseract",
        "electrobat",
        "electric_crown",
        "cyclone_gem",
        "abyssal_embrace",
        "everdrift_anchor",
        "the_voidcaller",
        "diamond_dust",
        "grim_scythe",
        "duskreaver",
        "all_seeing_bat",
        "haunted_bat",
        "barkskin_horn",
        "bloodwood_spear",
        "crownwood_lur",
        "aeonglass",
        "ethereal_cloak",
        "blood_moon_berry",
        "apophian_saif",
    ):
        assert iid in specs, f"Missing Season 8 combat spec for {iid}"
        assert specs[iid].has_any_wiki_ability, f"Empty combat spec for {iid}"

    # Verify Season 7-8 grid items absent from stale wikigg_items.json now get real specs.
    wikigg_path = Path(__file__).resolve().parents[1] / "data" / "wikigg_items.json"
    wikigg_ids = set(json.loads(wikigg_path.read_text(encoding="utf-8")).get("items", {}).keys())
    official = load_official_parsed_abilities()
    season78_combat_ids = [
        iid
        for iid, p in official.items()
        if iid not in wikigg_ids
        and p.bag_spec is None
        and bool(p.raw_types)  # Exclude 0-cell Boons
        and any(c.trigger_kind not in ("on_shop_entered", "absorb") for c in p.clauses)
    ]
    covered = [iid for iid in season78_combat_ids if iid in specs]
    assert len(season78_combat_ids) >= 100
    assert len(covered) / len(season78_combat_ids) >= 0.85


# ---------------------------------------------------------------------------
# 2. Multi-cell star deduplication, real tag_filter, distinct & empty stars
# ---------------------------------------------------------------------------


def test_multicell_star_target_not_double_counted() -> None:
    """A 2-cell target occupying 2 stars of the same source is counted ONCE, not twice."""
    source_item = ItemDef(
        id="syn_star_src",
        name="Star Source",
        cost=5,
        sell_value=2,
        rarity="rare",
        tags=("accessory",),
        cells=(Coord(row=0, col=0),),
        stars=(
            StarOffset(row=0, col=1, tag_filter=("weapon",), bonus=3.0),
            StarOffset(row=1, col=1, tag_filter=("weapon",), bonus=3.0),
        ),
        base_power=4.0,
        cooldown=3.0,
    )
    tall_sword = ItemDef(
        id="syn_tall_sword",
        name="Tall Sword",
        cost=6,
        sell_value=3,
        rarity="rare",
        tags=("weapon", "melee"),
        cells=(Coord(row=0, col=0), Coord(row=1, col=0)),
        base_power=6.0,
        cooldown=2.0,
        damage_min=10.0,
        damage_max=10.0,
    )
    short_sword = ItemDef(
        id="syn_short_sword",
        name="Short Sword",
        cost=6,
        sell_value=3,
        rarity="rare",
        tags=("weapon", "melee"),
        cells=(Coord(row=0, col=0),),
        base_power=6.0,
        cooldown=2.0,
        damage_min=10.0,
        damage_max=10.0,
    )
    cat = Catalog(
        items={
            "syn_star_src": source_item,
            "syn_tall_sword": tall_sword,
            "syn_short_sword": short_sword,
        },
        recipes={},
    )

    grid_tall = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[
            PlacedItem(instance_id="s1", item_id="syn_star_src", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="w1", item_id="syn_tall_sword", origin=Coord(row=0, col=1)),
        ],
    )
    grid_short = GridState(
        rows=4,
        cols=4,
        unlocked_mask=_full_mask(4, 4),
        placed_items=[
            PlacedItem(instance_id="s1", item_id="syn_star_src", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="w1", item_id="syn_short_sword", origin=Coord(row=0, col=1)),
        ],
    )

    items_tall, hits_tall = _compile_board_items(grid_tall, cat)
    items_short, hits_short = _compile_board_items(grid_short, cat)

    assert hits_tall == 1
    assert hits_short == 1
    assert items_tall[0].star_target_count == 1
    # Multi-cell target must receive exact same speed & damage scaling as 1-cell target.
    assert items_tall[1].cooldown == pytest.approx(items_short[1].cooldown)
    assert items_tall[1].damage_max == pytest.approx(items_short[1].damage_max)


def test_star_tag_filter_distinct_and_empty_star_rules(full_catalog: Catalog) -> None:
    """Honors real StarOffset.tag_filter (no wildcard inflation), distinct-type, and empty-star rules."""
    # 1. Tag filter: mana_crystal stars only match 'starbloom', not wooden_sword.
    mc_with_sword = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="m1", item_id="mana_crystal", origin=Coord(row=2, col=2)),
            PlacedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=0, col=2)),
        ],
    )
    _, hits_mismatch = _compile_board_items(mc_with_sword, full_catalog)
    assert hits_mismatch == 0

    mc_with_starbloom = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="m1", item_id="mana_crystal", origin=Coord(row=2, col=2)),
            PlacedItem(instance_id="sb1", item_id="starbloom", origin=Coord(row=1, col=2)),
        ],
    )
    items_match, hits_match = _compile_board_items(mc_with_starbloom, full_catalog)
    assert hits_match >= 1
    assert items_match[0].star_target_count == 1

    # 2. Distinct star types: nice_spice_rack at (0,2) has stars at (2,1) and (2,4).
    # Two identical Apples count once; Apple + Banana count twice.
    rack_dup = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="r1", item_id="nice_spice_rack", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="a1", item_id="apple", origin=Coord(row=2, col=1)),
            PlacedItem(instance_id="a2", item_id="apple", origin=Coord(row=2, col=4)),
        ],
    )
    rack_distinct = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="r1", item_id="nice_spice_rack", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="a1", item_id="apple", origin=Coord(row=2, col=1)),
            PlacedItem(instance_id="b1", item_id="banana", origin=Coord(row=2, col=4)),
        ],
    )
    items_dup, _ = _compile_board_items(rack_dup, full_catalog)
    items_dist, _ = _compile_board_items(rack_distinct, full_catalog)
    assert items_dup[0].distinct_star_food_count == 1
    assert items_dist[0].distinct_star_food_count == 2
    assert items_dup[0].star_target_count == 1
    assert items_dist[0].star_target_count == 2

    # 3. Empty star rule: blood_moon_berry inflicts Bleed per empty unlocked star slot.
    berry_open = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="bm1", item_id="blood_moon_berry", origin=Coord(row=2, col=2)),
        ],
    )
    items_berry, _ = _compile_board_items(berry_open, full_catalog)
    assert items_berry[0].empty_star_count > 0
    empty_opp = GridState(rows=6, cols=9, unlocked_mask=_full_mask(), placed_items=[])
    res_berry = simulate_combat(
        berry_open,
        empty_opp,
        full_catalog,
        seed=7,
        max_seconds=25.0,
        player_hp_override=400.0,
        opponent_hp_override=400.0,
    )
    assert res_berry.player_damage_dealt > 0.0


# ---------------------------------------------------------------------------
# 3. Season 8 hero & mechanic integration tests
# ---------------------------------------------------------------------------


def test_maximus_light_seal_and_blinding_halo(full_catalog: Catalog) -> None:
    """Maximus Light count, Blinding Halo Blind->Burn milestone, and Seal stacking/burst fire."""
    maximus_board = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            # first_light at (1,2) has Light stars at (1,1) and (1,3) -> blinding_halo at (1,1) = 5 Light!
            PlacedItem(instance_id="fl1", item_id="first_light", origin=Coord(row=1, col=2)),
            PlacedItem(instance_id="bh1", item_id="blinding_halo", origin=Coord(row=1, col=1)),
            PlacedItem(instance_id="lg1", item_id="light_golem", origin=Coord(row=3, col=3)),
            PlacedItem(instance_id="mc1", item_id="mana_strudel", origin=Coord(row=3, col=6)),
            PlacedItem(instance_id="ee1", item_id="empyrean_edict", origin=Coord(row=1, col=4)),
        ],
    )
    opponent_board = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="iron_sword", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="o2", item_id="iron_sword", origin=Coord(row=0, col=2)),
        ],
    )
    heavy_opponent = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="headliner_s_halberd", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="o2", item_id="bloodsport_spatha", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="o3", item_id="gladius", origin=Coord(row=0, col=4)),
        ],
    )

    res = simulate_combat(
        maximus_board,
        opponent_board,
        full_catalog,
        seed=42,
        max_seconds=25.0,
        player_hp_override=350.0,
        opponent_hp_override=500.0,
        record_events=True,
    )
    # blinding_halo (5 Light) + light_golem (3 Light) = 8 Light
    assert res.player_light_count == 8
    assert res.player_seal_end >= 5.0
    assert res.player_resist_end > 0.0
    assert res.player_damage_dealt > 80.0

    # Verify Seal detonation fires when HP drops below 30%.
    burst_res = simulate_combat(
        maximus_board,
        heavy_opponent,
        full_catalog,
        seed=42,
        max_seconds=25.0,
        player_hp_override=95.0,
        opponent_hp_override=500.0,
        record_events=True,
    )
    assert any(ev.kind == "seal_burst" for ev in burst_res.events)


def test_resist_absorbs_debuffs_and_reduces_dot_damage(full_catalog: Catalog) -> None:
    """Resist stacks prevent incoming debuffs 1:1 and reduce damage taken from DoT boards."""
    dot_attacker = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="a1", item_id="dragonbreath_chili", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="a2", item_id="gladius", origin=Coord(row=0, col=2)),
        ],
    )
    no_resist = GridState(rows=6, cols=9, unlocked_mask=_full_mask(), placed_items=[])
    with_resist = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="r1", item_id="bolstered_helmet", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="r2", item_id="barkskin_horn", origin=Coord(row=2, col=0)),
        ],
    )

    r_base = simulate_combat(
        no_resist, dot_attacker, full_catalog, seed=5, max_seconds=20.0, player_hp_override=300.0, opponent_hp_override=300.0
    )
    r_res = simulate_combat(
        with_resist, dot_attacker, full_catalog, seed=5, max_seconds=20.0, player_hp_override=300.0, opponent_hp_override=300.0
    )
    assert r_base.player_debuffs_resisted == 0.0
    assert r_res.player_debuffs_resisted > 0.0
    assert r_res.player_hp_remaining > r_base.player_hp_remaining


def test_skara_retiarius_net_bleed_disable_and_bolstering_bag(full_catalog: Catalog) -> None:
    """Skara's Retiarius Net grants Ranged crit+Bleed and Disables enemy items on phase change; Bolstering Bag halves Disable."""
    skara_net_board = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="b1", item_id="retiarius_net", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="w1", item_id="headliner_s_halberd", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="w2", item_id="gladius", origin=Coord(row=2, col=3)),
        ],
    )
    opp_plain = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="iron_sword", origin=Coord(row=0, col=0)),
        ],
    )
    opp_bolstered = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="ob1", item_id="bolstering_bag", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="o1", item_id="iron_sword", origin=Coord(row=0, col=0)),
        ],
    )

    res_plain = simulate_combat(
        skara_net_board,
        opp_plain,
        full_catalog,
        seed=9,
        max_seconds=25.0,
        player_hp_override=400.0,
        opponent_hp_override=400.0,
        record_events=True,
    )
    res_bolstered = simulate_combat(
        skara_net_board,
        opp_bolstered,
        full_catalog,
        seed=9,
        max_seconds=25.0,
        player_hp_override=400.0,
        opponent_hp_override=400.0,
        record_events=True,
    )

    assert res_plain.player_disable_applied_s > 0.0
    assert res_plain.player_damage_dealt > 100.0
    assert any(ev.kind == "disable" for ev in res_plain.events)
    # Bolstering Bag reduces Disable duration by 50% on items inside.
    assert res_bolstered.player_disable_applied_s < res_plain.player_disable_applied_s
    assert res_bolstered.opponent_damage_dealt >= res_plain.opponent_damage_dealt


def test_stun_and_slow_interrupt_opponent_attacks(full_catalog: Catalog) -> None:
    """Stun (Sweetie) and Slow (Everdrift Anchor) delay opponent activations and lower incoming DPS."""
    opp = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="iron_sword", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="o2", item_id="wooden_sword", origin=Coord(row=0, col=2)),
        ],
    )
    empty = GridState(rows=6, cols=9, unlocked_mask=_full_mask(), placed_items=[])
    stun_slow_board = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="s1", item_id="sweetie", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="a1", item_id="everdrift_anchor", origin=Coord(row=0, col=3)),
        ],
    )

    r_empty = simulate_combat(
        empty, opp, full_catalog, seed=3, max_seconds=20.0, player_hp_override=500.0, opponent_hp_override=500.0
    )
    r_cc = simulate_combat(
        stun_slow_board,
        opp,
        full_catalog,
        seed=3,
        max_seconds=20.0,
        player_hp_override=500.0,
        opponent_hp_override=500.0,
        record_events=True,
    )

    assert r_cc.player_stun_applied_s > 0.0
    assert r_cc.player_slow_applied > 0.0
    assert r_cc.opponent_slow_end > 0.0
    assert r_cc.opponent_damage_dealt < r_empty.opponent_damage_dealt
    assert any(ev.kind == "stun" for ev in r_cc.events)


def test_celeste_static_stacking_and_discharge(full_catalog: Catalog) -> None:
    """Celeste Static items + Recharge Rucksack accumulate Static and fire Discharge."""
    celeste_board = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            # charged_tesseract at (0,1) stars (1,1) -> feeds electrobat at (1,1);
            # chain_lightning_codex at (1,3) stars (1,2) -> also feeds electrobat at (1,1)-(1,2)!
            PlacedItem(instance_id="bg1", item_id="recharge_rucksack", origin=Coord(row=1, col=1)),
            PlacedItem(instance_id="eb1", item_id="electrobat", origin=Coord(row=1, col=1)),
            PlacedItem(instance_id="ct1", item_id="charged_tesseract", origin=Coord(row=0, col=1)),
            PlacedItem(instance_id="cl1", item_id="chain_lightning_codex", origin=Coord(row=1, col=3)),
        ],
    )
    opp = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="iron_sword", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="o2", item_id="wooden_buckler", origin=Coord(row=0, col=2)),
        ],
    )

    res = simulate_combat(
        celeste_board,
        opp,
        full_catalog,
        seed=17,
        max_seconds=28.0,
        player_hp_override=450.0,
        opponent_hp_override=450.0,
        record_events=True,
    )
    assert res.player_static_gained >= 17.0
    assert res.player_discharges >= 1
    assert any(ev.kind == "discharge" for ev in res.events)


def test_morrow_insanity_madness_damage_and_scaling(full_catalog: Catalog) -> None:
    """Morrow Insanity (The Voidcaller + Diamond Dust) inflicts Insanity and deals madness damage."""
    morrow_board = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="vc1", item_id="the_voidcaller", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="dd1", item_id="diamond_dust", origin=Coord(row=0, col=3)),
            PlacedItem(instance_id="ae1", item_id="abyssal_embrace", origin=Coord(row=2, col=0)),
        ],
    )
    opp = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="wooden_sword", origin=Coord(row=0, col=0)),
        ],
    )

    res = simulate_combat(
        morrow_board,
        opp,
        full_catalog,
        seed=21,
        max_seconds=25.0,
        player_hp_override=500.0,
        opponent_hp_override=500.0,
    )
    assert res.player_insanity_applied > 0.0
    assert res.opponent_insanity_end > 0.0
    assert res.player_damage_dealt > 120.0


def test_enoch_pumpkin_patch_bag_and_soul_trapping(full_catalog: Catalog) -> None:
    """Enoch's Pumpkin Patch bag + Soul weapons (Grim Scythe, Haunted Bat) trap Souls and gain Regen."""
    enoch_board = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="pp1", item_id="pumpkin_patch", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="gs1", item_id="grim_scythe", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="hb1", item_id="haunted_bat", origin=Coord(row=2, col=0)),
            PlacedItem(instance_id="dr1", item_id="duskreaver", origin=Coord(row=0, col=3)),
        ],
    )
    opp = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="o1", item_id="iron_sword", origin=Coord(row=0, col=0)),
        ],
    )

    items, bags, _ = _compile_board_full(enoch_board, full_catalog)
    assert len(bags) == 1
    assert bags[0].item_id == "pumpkin_patch"
    # Grim Scythe sits inside Pumpkin Patch and receives its on-hit Regen hook.
    scythe = next(it for it in items if it.item_id == "grim_scythe")
    assert len(scythe.bag_on_hit_effects) >= 1

    res = simulate_combat(
        enoch_board,
        opp,
        full_catalog,
        seed=13,
        max_seconds=25.0,
        player_hp_override=450.0,
        opponent_hp_override=450.0,
    )
    assert res.player_souls_trapped >= 5
    assert res.player_damage_dealt > 100.0


def test_fern_bloom_activations_and_bonus(full_catalog: Catalog) -> None:
    """Barkskin Horn triggers Bloom on starred Bloodwood Spear, increasing Bloom count and DPS."""
    opp = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[PlacedItem(instance_id="o1", item_id="wooden_buckler", origin=Coord(row=0, col=0))],
    )
    spear_alone = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[PlacedItem(instance_id="sp1", item_id="bloodwood_spear", origin=Coord(row=1, col=1))],
    )
    # Place barkskin_horn directly adjacent so its stars touch bloodwood_spear
    spear_with_horn = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="sp1", item_id="bloodwood_spear", origin=Coord(row=1, col=1)),
            PlacedItem(instance_id="bh1", item_id="barkskin_horn", origin=Coord(row=1, col=2)),
        ],
    )

    r_alone = simulate_combat(
        spear_alone, opp, full_catalog, seed=8, max_seconds=22.0, player_hp_override=400.0, opponent_hp_override=400.0
    )
    r_bloom = simulate_combat(
        spear_with_horn,
        opp,
        full_catalog,
        seed=8,
        max_seconds=22.0,
        player_hp_override=400.0,
        opponent_hp_override=400.0,
        record_events=True,
    )
    assert r_alone.player_bloom_activations == 0
    assert r_bloom.player_bloom_activations >= 2
    assert any(ev.kind == "bloom" for ev in r_bloom.events)
    assert r_bloom.player_damage_dealt > r_alone.player_damage_dealt


def test_dodge_invulnerable_and_time_of_day_phases(full_catalog: Catalog) -> None:
    """Dodge evades hits, Invulnerable blocks damage, and Dawn/Day/Dusk/Night phase triggers fire."""
    attacker = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="a1", item_id="iron_sword", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="a2", item_id="iron_sword", origin=Coord(row=0, col=2)),
        ],
    )
    naked = GridState(rows=6, cols=9, unlocked_mask=_full_mask(), placed_items=[])
    dodge_invuln = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="ae1", item_id="aeonglass", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="ec1", item_id="ethereal_cloak", origin=Coord(row=0, col=2)),
            PlacedItem(instance_id="sw1", item_id="seraph_watcher", origin=Coord(row=2, col=0)),
            PlacedItem(instance_id="ap1", item_id="armor_pack", origin=Coord(row=4, col=0)),
        ],
    )

    r_naked = simulate_combat(
        naked, attacker, full_catalog, seed=19, max_seconds=35.0, player_hp_override=600.0, opponent_hp_override=600.0
    )
    r_def = simulate_combat(
        dodge_invuln,
        attacker,
        full_catalog,
        seed=19,
        max_seconds=35.0,
        player_hp_override=600.0,
        opponent_hp_override=600.0,
        record_events=True,
    )

    assert r_def.phases_reached == ["dawn", "day", "dusk", "night"]
    assert r_def.player_dodges_triggered >= 3
    assert r_def.player_invulnerable_blocked_dmg > 0.0
    assert r_def.opponent_damage_dealt < r_naked.opponent_damage_dealt
    assert any(ev.kind == "dodge" for ev in r_def.events)
    assert any(ev.kind == "invulnerable" for ev in r_def.events)
    assert [ev.detail for ev in r_def.events if ev.kind == "time_phase"] == ["day", "dusk", "night"]


def test_season8_combat_is_strictly_deterministic(full_catalog: Catalog) -> None:
    """Identical Season 8 boards with all mechanics active produce identical results across runs."""
    board_a = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="b1", item_id="retiarius_net", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="w1", item_id="headliner_s_halberd", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="m1", item_id="first_light", origin=Coord(row=2, col=0)),
            PlacedItem(instance_id="bh1", item_id="blinding_halo", origin=Coord(row=2, col=2)),
            PlacedItem(instance_id="ec1", item_id="ethereal_cloak", origin=Coord(row=4, col=0)),
        ],
    )
    board_b = GridState(
        rows=6,
        cols=9,
        unlocked_mask=_full_mask(),
        placed_items=[
            PlacedItem(instance_id="b2", item_id="recharge_rucksack", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="eb1", item_id="electrobat", origin=Coord(row=0, col=0)),
            PlacedItem(instance_id="vc1", item_id="the_voidcaller", origin=Coord(row=0, col=3)),
            PlacedItem(instance_id="gs1", item_id="grim_scythe", origin=Coord(row=3, col=0)),
        ],
    )

    r1 = simulate_combat(board_a, board_b, full_catalog, round_num=10, seed=1234, record_events=True)
    r2 = simulate_combat(board_a, board_b, full_catalog, round_num=10, seed=1234, record_events=True)
    assert r1 == r2
