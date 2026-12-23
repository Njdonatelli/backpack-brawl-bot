"""Comprehensive Season 8 synergy engine unit and integration tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import pytest
from typer.testing import CliRunner

from backpack_brawl_bot.cli import app
from backpack_brawl_bot.models.schemas import Coord, GridState, PlacedItem
from backpack_brawl_bot.synergy_engine import (
    ALL_HEROES,
    OWNED_HEROES,
    assess_board,
    assess_item,
    build_hero_relic_unique_matrix,
    detect_hero_archetypes,
    format_board_assessment_md,
    format_item_assessment_md,
    format_synergy_matrix_md,
    get_hero_archetypes,
    get_synergy_graph,
    get_unlocked_relics_for_heroes,
    score_relic_given_board,
    score_unique_given_board_and_relic,
    validate_run_constraints,
)

# ---------------------------------------------------------------------------
# 1. Catalog & Graph Invariants
# ---------------------------------------------------------------------------


def test_synergy_graph_season8_partitions_and_invariants() -> None:
    """Verify exact Season 8 node partitions, acyclic craft DAG, and holiday exclusion."""
    g = get_synergy_graph()
    assert len(g.relic_ids) == 37
    assert sum(len(v) for v in g.starting_bags_by_hero.values()) == 22
    assert sum(len(v) for v in g.round8_uniques_by_hero.values()) == 153
    assert len(g.shop_bag_ids) == 11
    assert "twilight_scarb" not in g.catalog.items

    # All 37 Relics are Shared (zero off-hero restriction).
    for rid in g.relic_ids:
        assert g.catalog.items[rid].hero.strip().lower() == "shared"

    # Starting Hero Bags: 2 for Sage, 3 for Hob Gang, 1 for all other 17 heroes.
    assert set(g.starting_bags_by_hero["sage"]) == {"radiance_satchel", "shadow_satchel"}
    assert set(g.starting_bags_by_hero["hob_gang"]) == {
        "grab_bag",
        "planner_s_pack",
        "tactical_knapsack",
    }
    assert g.starting_bags_by_hero["enoch"] == ("pumpkin_patch",)
    assert g.starting_bags_by_hero["skara"] == ("bloody_backpack",)
    for h in ALL_HEROES:
        if h == "sage":
            assert len(g.starting_bags_by_hero[h]) == 2
            assert len(g.round8_uniques_by_hero[h]) == 9
        elif h == "hob_gang":
            assert len(g.starting_bags_by_hero[h]) == 3
            assert len(g.round8_uniques_by_hero[h]) == 8
        else:
            assert len(g.starting_bags_by_hero[h]) == 1
            assert len(g.round8_uniques_by_hero[h]) == 8

    # Skara's retiarius_net is a Round-8 Unique Bag distinct from bloody_backpack.
    assert "retiarius_net" in g.round8_uniques_by_hero["skara"]
    assert "retiarius_net" not in g.starting_bags_by_hero["skara"]
    assert g.catalog.items["retiarius_net"].is_bag is True

    # Holiday Shared Special items excluded by default, Sage Nutmeg evolutions kept connected!
    assert "axe_shaped_present" not in g.graph
    assert "genin_nutmeg" in g.graph
    assert "shinobi_nutmeg" in g.graph
    assert g.craft_dag.has_edge("nutmeg", "genin_nutmeg")
    assert g.craft_dag.has_edge("genin_nutmeg", "shinobi_nutmeg")

    # Full crafting DAG is strictly cycle-free with 0 self-loops and 0 Relic/Unique outputs.
    assert nx.is_directed_acyclic_graph(g.craft_dag)
    assert not any(u == v for u, v in g.craft_dag.edges())
    for _, res in g.craft_dag.edges():
        assert g.catalog.items[res].rarity.strip().lower() not in ("relic", "unique")

    # All 6 directed edge layers exist in the MultiDiGraph.
    edge_types = {data["edge_type"] for _, _, data in g.graph.edges(data=True)}
    assert edge_types == {
        "STAR_BUFFS",
        "MECH_FEEDS",
        "MECH_STACKS",
        "CRAFTS_INTO",
        "ABSORBS",
        "BAG_SYNERGY",
        "ANTI_SYNERGY",
    }

    # Include-holiday option restores seasonal items cleanly.
    g_hol = get_synergy_graph(include_holiday=True)
    assert "axe_shaped_present" in g_hol.graph
    assert g_hol.graph.number_of_nodes() > g.graph.number_of_nodes()


def test_19_hero_catalog_derived_archetypes() -> None:
    """Every one of the 19 heroes derives >=3 catalog-backed archetypes and detects live boards."""
    for hero in ALL_HEROES:
        arcs = get_hero_archetypes(hero)
        assert len(arcs) >= 3, f"{hero} derived only {len(arcs)} archetypes"
        for arc in arcs:
            assert arc.hero == hero
            assert arc.core_mechanics
            assert arc.starting_bags

    detected = detect_hero_archetypes(
        "enoch", ["pumpkin_patch", "grim_scythe", "soulstealer", "cursed_idol"]
    )
    assert detected
    assert detected[0][1] > 0.0


# ---------------------------------------------------------------------------
# 2. Hard Run Constraints (<=1 Relic, <=1 Round-8 Unique, Starting Bags Exempt)
# ---------------------------------------------------------------------------


def test_validate_run_constraints_all_19_heroes_legal_boards() -> None:
    """Every hero's Starting Hero Bag(s) + 1 Round-8 Unique + 1 Shared Relic is strictly legal."""
    g = get_synergy_graph()
    sample_relic = g.relic_ids[0]
    for hero in ALL_HEROES:
        sbs = list(g.starting_bags_by_hero[hero])
        r8u = g.round8_uniques_by_hero[hero][0]
        errs = validate_run_constraints(hero, [*sbs, r8u, sample_relic])
        assert errs == [], f"Unexpected errors for legal {hero} board: {errs}"


def test_validate_run_constraints_rejects_violations_and_handles_special_cases() -> None:
    """Verify 2-Relic, 2-Unique, cross-hero Unique, locked Relic, Sage Nutmeg, Hob Gang, Skara."""
    # Rejects 2 Relics
    errs_2r = validate_run_constraints("ronan", ["warrior_backpack", "fortress_ring", "power_stone"])
    assert any("Relic cap violated" in e for e in errs_2r)

    # Rejects 2 Round-8 Uniques
    errs_2u = validate_run_constraints("skara", ["bloody_backpack", "retiarius_net", "rudis"])
    assert any("Round-8 Unique cap violated" in e for e in errs_2u)

    # Accepts Skara's Starting Bag + retiarius_net (Round-8 Unique Bag) + 1 Relic
    assert validate_run_constraints("skara", ["bloody_backpack", "retiarius_net", "blood_moon_berry"]) == []

    # Rejects cross-hero Round-8 Unique
    errs_xh = validate_run_constraints("ronan", ["warrior_backpack", "blinding_halo"])
    assert any("Cross-hero Round-8 Unique" in e for e in errs_xh)

    # Accepts Sage's 2 Starting Bags + Nutmeg evolution lineage + 1 Relic
    assert (
        validate_run_constraints(
            "sage",
            ["radiance_satchel", "shadow_satchel", "shinobi_nutmeg", "plaguebringer_s_pendant"],
        )
        == []
    )
    assert (
        validate_run_constraints(
            "sage",
            ["radiance_satchel", "shadow_satchel", "nutmeg", "genin_nutmeg", "plaguebringer_s_pendant"],
        )
        == []
    )

    # Rejects Sage holding evolved Nutmeg + second Round-8 Unique
    errs_sage_2u = validate_run_constraints(
        "sage", ["radiance_satchel", "shadow_satchel", "shinobi_nutmeg", "plague_ichor"]
    )
    assert any("Round-8 Unique cap violated" in e for e in errs_sage_2u)

    # Accepts Hob Gang's 3 Starting Bags + 1 Round-8 Unique + 1 Relic
    g = get_synergy_graph()
    hob_u = g.round8_uniques_by_hero["hob_gang"][0]
    assert (
        validate_run_constraints(
            "hob_gang",
            ["grab_bag", "planner_s_pack", "tactical_knapsack", hob_u, "counterfeit_coin"],
        )
        == []
    )

    # Enforces unlocked_relics filter
    errs_locked = validate_run_constraints(
        "ronan",
        ["warrior_backpack", "arctic_core"],
        unlocked_relics=("fortress_ring", "gladiator_s_emblem"),
    )
    assert any("locked" in e for e in errs_locked)


# ---------------------------------------------------------------------------
# 3. Complete 5,661-Pair Matrix & Live Relic/Unique Scorers
# ---------------------------------------------------------------------------


def test_complete_5661_pair_matrix_across_all_19_heroes() -> None:
    """Verify exact 296/333 pairs per hero (5,661 total) with 0 NaNs and non-empty abilities."""
    g = get_synergy_graph()
    total_pairs = 0
    for hero in ALL_HEROES:
        matrix = build_hero_relic_unique_matrix(hero)
        expected = 333 if hero == "sage" else 296
        assert len(matrix) == expected, f"{hero} got {len(matrix)} != {expected}"
        total_pairs += len(matrix)

        # Every pair is finite, non-NaN, and references real parsed abilities.
        for p in matrix:
            assert p.hero == hero
            assert not math.isnan(p.total_score)
            assert not math.isnan(p.direct_synergy)
            assert not math.isnan(p.pool_support_depth)
            assert not math.isnan(p.weakness_coverage)
            assert not math.isnan(p.geometric_fit)
            assert not math.isnan(p.conflict_penalties)
            assert p.relic_id in g.abilities
            assert p.unique_id in g.abilities
            assert p.starting_bags == g.starting_bags_by_hero[hero]

    assert total_pairs == 5661

    # Owned-hero Relic filter shrinks pool cleanly (baseline + 10 owned hero unlocks < 37).
    owned_relics = get_unlocked_relics_for_heroes(OWNED_HEROES)
    assert 21 <= len(owned_relics) < 37
    filtered_matrix = build_hero_relic_unique_matrix("ronan", owned_heroes=OWNED_HEROES)
    assert len(filtered_matrix) == len(owned_relics) * 8


def test_live_relic_and_unique_scorers() -> None:
    """Verify board-aware Relic and Round-8 Unique scoring returns finite, sensible scores."""
    s_burn = score_relic_given_board(
        "chana", "fire_lord_s_brand", ["wizard_s_pouch", "conflagration_staff"]
    )
    s_locked = score_relic_given_board(
        "chana", "fire_lord_s_brand", ["wizard_s_pouch"], unlocked_relics=("power_stone",)
    )
    assert not math.isnan(s_burn)
    assert s_burn > 0.0
    assert s_locked < 0.0

    u_skara = score_unique_given_board_and_relic(
        "skara", "retiarius_net", ["bloody_backpack"], locked_relic_id="blood_moon_berry"
    )
    u_cross = score_unique_given_board_and_relic("ronan", "blinding_halo", ["warrior_backpack"])
    assert not math.isnan(u_skara)
    assert u_skara > 0.0
    assert u_cross < 0.0


# ---------------------------------------------------------------------------
# 4. Item & Board Assessments Across Representative Season 8 Heroes/Items
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("item_id", "hero"),
    [
        ("blinding_halo", "maximus"),
        ("retiarius_net", "skara"),
        ("nutmeg", "sage"),
        ("shinobi_nutmeg", "sage"),
        ("conflagration_staff", "chana"),
        ("iceburn_scepter", "chana"),
        ("charcuterie_shield", "pepper"),
        ("pumpkin_patch", "enoch"),
        ("ancient_soul", "enoch"),
        ("winged_thorns", "ronan"),
        ("chain_lightning_codex", "celeste"),
        ("abyssal_embrace", "morrow"),
    ],
)
def test_assess_item_representative_season8_items(item_id: str, hero: str) -> None:
    """Verify item assessment covers Strengths, 7 Synergy groups, Weaknesses, and Counter Exposure."""
    res = assess_item(item_id, hero=hero)
    assert res.item_id == item_id
    assert res.hero == hero
    assert 0.0 <= res.overall_score <= 100.0
    assert not math.isnan(res.overall_score)
    assert res.strengths
    assert set(res.synergies_by_category.keys()) == {
        "star_positioning",
        "crafting_absorb",
        "types_subtypes",
        "buffs_debuffs",
        "best_relics",
        "best_uniques",
        "best_bags",
    }
    md = format_item_assessment_md(res)
    assert f"`{item_id}`" in md
    assert "## Strengths" in md
    assert "## Weaknesses" in md
    assert "## Counter-Matchup Exposure" in md


def test_assess_item_nutmeg_craft_lineage_and_opportunity_cost() -> None:
    """Sage's nutmeg exposes its genin/shinobi craft lineage and 1-Unique opportunity cost."""
    res = assess_item("nutmeg", hero="sage")
    assert "shinobi_nutmeg" in res.craft_lineage.final_targets
    assert res.best_relic_pairings
    assert any("1-Unique slot opportunity cost" in w for w in res.weaknesses)


def test_assess_board_legal_illegal_and_grid_integration() -> None:
    """Verify assess_board legality, 10-axis radar, Top-5 upgrades, and GridState integration."""
    legal_res = assess_board(
        "ronan",
        ["warrior_backpack", "winged_thorns", "thornwall", "champion_s_ripper", "spiked_shield"],
        round_num=9,
    )
    assert legal_res.is_legal is True
    assert legal_res.legality_errors == ()
    assert legal_res.unique_id == "winged_thorns"
    assert legal_res.relic_id is None
    assert legal_res.starting_bags == ("warrior_backpack",)
    assert 0.0 <= legal_res.overall_score <= 100.0
    assert len(legal_res.top_upgrades) >= 1
    # Because Relic slot is open, Top-5 upgrades include a Relic pick suggestion.
    assert any(u.kind == "relic_pick" for u in legal_res.top_upgrades)
    md = format_board_assessment_md(legal_res)
    assert "LEGAL" in md
    assert "## 10-Axis Radar" in md

    # Illegal board (2 Relics) flags violation cleanly
    illegal_res = assess_board(
        "ronan",
        ["warrior_backpack", "fortress_ring", "power_stone"],
    )
    assert illegal_res.is_legal is False
    assert any("Relic cap violated" in e for e in illegal_res.legality_errors)

    # Real 6x9 GridState integration delegates to board_optimizer
    mask = [[True] * 9 for _ in range(6)]
    grid = GridState(
        rows=6,
        cols=9,
        unlocked_mask=mask,
        placed_items=[
            PlacedItem(instance_id="p1", item_id="thornwall", origin=Coord(row=1, col=2), rotation=0),
            PlacedItem(instance_id="p2", item_id="spiked_shield", origin=Coord(row=1, col=4), rotation=0),
        ],
    )
    grid_res = assess_board("ronan", ["warrior_backpack", "thornwall", "spiked_shield"], grid_state=grid)
    assert grid_res.is_legal is True
    assert grid_res.placement_feasibility["mode"] == "grid_state"
    assert grid_res.placement_feasibility["board_dims"] == "6x9"


# ---------------------------------------------------------------------------
# 5. CLI Read-Only Command Smoke Tests
# ---------------------------------------------------------------------------


def test_cli_synergy_commands_md_and_json(tmp_path: Path) -> None:
    """Verify assess-item, assess-board, and synergy-matrix CLI commands in md and json modes."""
    runner = CliRunner()

    r1 = runner.invoke(app, ["assess-item", "blinding_halo", "--hero", "maximus"])
    assert r1.exit_code == 0, r1.output
    assert "blinding_halo" in r1.output

    r2 = runner.invoke(app, ["assess-item", "nutmeg", "--hero", "sage", "--format", "json"])
    assert r2.exit_code == 0, r2.output
    parsed_item = json.loads(r2.output)
    assert parsed_item["item_id"] == "nutmeg"
    assert "shinobi_nutmeg" in parsed_item["craft_lineage"]["final_targets"]

    r3 = runner.invoke(
        app,
        [
            "assess-board",
            "--hero",
            "ronan",
            "--items",
            "warrior_backpack,thornwall,champion_s_ripper,spiked_shield",
            "--format",
            "json",
        ],
    )
    assert r3.exit_code == 0, r3.output
    parsed_board = json.loads(r3.output)
    assert parsed_board["is_legal"] is True
    assert parsed_board["hero"] == "ronan"

    out_file = tmp_path / "skara_matrix.md"
    r4 = runner.invoke(
        app,
        ["synergy-matrix", "--hero", "skara", "--top", "10", "--out", str(out_file)],
    )
    assert r4.exit_code == 0, r4.output
    assert out_file.is_file()
    content = out_file.read_text(encoding="utf-8")
    assert "Season 8 Synergy Matrix: `skara`" in content
    assert "bloody_backpack" in content

    # Verify formatter directly with owned-heroes subset
    owned_pairs = build_hero_relic_unique_matrix("skara", owned_heroes=OWNED_HEROES)
    md_owned = format_synergy_matrix_md("skara", owned_pairs, top=5)
    assert "| 1 |" in md_owned

    # Verify --account-relics CLI option uses live audited data/unlocked_relics.json
    r5 = runner.invoke(
        app,
        ["synergy-matrix", "--hero", "ronan", "--account-relics", "--top", "5", "--format", "json"],
    )
    assert r5.exit_code == 0, r5.output
    parsed_acct = json.loads(r5.output)
    assert parsed_acct["total_legal_pairs"] == 25 * 8


def test_all_37_relics_have_verified_season8_unlock_hero_partition() -> None:
    """Verify 18 baseline Shared Relics + 19 Emerald Hero Relics (1 per hero) and account loader."""
    from backpack_brawl_bot.synergy_engine import load_account_unlocked_relics

    g = get_synergy_graph()
    relics = [g.catalog.items[rid] for rid in g.relic_ids]
    assert len(relics) == 37
    shared_relics = [r for r in relics if not r.unlock_hero]
    hero_relics = {r.unlock_hero: r.id for r in relics if r.unlock_hero}
    assert len(shared_relics) == 18
    assert len(hero_relics) == 19
    assert hero_relics["skara"] == "dormant_dragon_egg"
    assert hero_relics["mycella"] == "phylactery_truffle"
    assert hero_relics["maximus"] == "templar_s_signet_ring"

    acct = load_account_unlocked_relics()
    assert acct is not None
    assert len(acct) == 25
    assert "phylactery_truffle" in acct
    assert "fire_lord_s_brand" not in acct
    assert "templar_s_signet_ring" not in acct
