"""Regression tests for data purge, unified hero policy, tooltip sanitization, and periodic audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from backpack_brawl_bot.automation.architecture_audit import run_architecture_and_data_audit
from backpack_brawl_bot.models.catalog_builder import load_full_catalog
from backpack_brawl_bot.sim.telemetry import calibrate_from_live_runs
from backpack_brawl_bot.solver.hero_policy import (
    DEFAULT_POLICY,
    RONAN_POLICY,
    get_hero_policy,
    validate_hero_policy,
)
from backpack_brawl_bot.solver.synergy import get_dynamic_craft_partners, score_craft_path
from backpack_brawl_bot.vision.tooltip import ItemTooltip, sanitize_tooltip


def test_full_catalog_purges_synthetic_seeds_and_preserves_real_geometry() -> None:
    cat = load_full_catalog()
    for fake in ("honed_sword", "honed_dagger", "spiced_apple", "flame_axe", "arcane_wand"):
        assert fake not in cat.recipes

    for junk in ("leve", "locked", "locked_rity", "ked", "ndiscovered"):
        assert junk not in cat.items

    # Platemail from enrichment is registered as 2x3 armor.
    plate = cat.get_item("platemail")
    assert len(plate.cells) == 6
    assert "armor" in plate.tags

    # Leather Boots preserves its true 3-cell L-shape (not overwritten to 2x2).
    boots = cat.get_item("leather_boots")
    assert len(boots.cells) == 3

    # Live 8.0.1 override gives Jagged Blade its 1x3 footprint.
    jb = cat.get_item("jagged_blade")
    assert len(jb.cells) == 3

    # 3+-ingredient Mythic crafts (e.g. Flaming Sword) are preserved and scored.
    assert len(cat.multi_recipes) >= 10
    partners = get_dynamic_craft_partners("fine_sword", cat)
    assert "speed_essence" in partners or len(partners) >= 1
    ev = score_craft_path("whetstone", {"fine_sword", "speed_essence"}, cat, hero="ronan")
    assert "flaming_sword" in ev.direct_results
    assert ev.score_delta > 0.0


def test_sanitize_tooltip_rejects_ocr_junk_and_normalizes_catalog_stats() -> None:
    cat = load_full_catalog()

    junk_tip = ItemTooltip(
        name="Reduce duration by 30%",
        category="accessory",
        rarity="rare",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    assert sanitize_tooltip(junk_tip, catalog=cat) is None

    bad_plate = ItemTooltip(
        name="Platemail",
        category="accessory",
        rarity="legendary",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    clean_plate = sanitize_tooltip(bad_plate, catalog=cat)
    assert clean_plate is not None
    assert clean_plate.category == "armor"

    bad_lance = ItemTooltip(
        name="Tournament Lance",
        category="weapon",
        rarity="epic",
        is_bag=False,
        stamina_cost=9.0,
        has_craft=False,
    )
    clean_lance = sanitize_tooltip(bad_lance, catalog=cat)
    assert clean_lance is not None
    assert clean_lance.stamina_cost <= 4.0


def test_round_normalized_calibration_eliminates_simpsons_paradox(tmp_path: Path) -> None:
    """Late-game carry winning 50% in hard R14 (25% baseline) must get positive lift, not negative."""
    log_file = tmp_path / "run_20261202_000001_000001.jsonl"
    recs: list[dict[str, object]] = [{"event": "live_start", "hero": "ronan", "bot_version": "0.9.20"}]
    # 4 matches: R1 has 75% overall WR (Stinkbug loses the 1 loss, wins 1 = 50% -> negative lift vs 75% R1 baseline)
    # R14 has 25% overall WR (Wing Clipper wins the 1 win, loses 1 = 50% -> positive lift vs 25% R14 baseline)
    r1_outcomes = [
        ("Stinkbug", True),
        ("Stinkbug", False),
        ("Banana", True),
        ("Banana", True),
        ("Stinkbug", False),
        ("Stinkbug", True),
        ("Banana", True),
        ("Banana", True),
    ]
    for name, won in r1_outcomes:
        recs.append({"screen": "SHOP", "round_num": 1, "occupied_cells": 8, "unlocked_cells": 16, "buys": 1, "gold": 2, "bought_names": [name]})
        recs.append({"screen": "UNKNOWN", "ocr_texts": ["Victory!" if won else "Defeat!"]})
        recs.append({"event": "match_summary", "outcome": "WIN" if won else "LOSS"})

    r14_outcomes = [
        ("Wing Clipper", True),
        ("Wing Clipper", True),
        ("Wing Clipper", False),
        ("Wing Clipper", False),
        ("Rock", False),
        ("Rock", False),
        ("Rock", False),
        ("Rock", False),
    ]
    for name, won in r14_outcomes:
        recs.append({"screen": "SHOP", "round_num": 14, "occupied_cells": 30, "unlocked_cells": 40, "buys": 1, "gold": 2, "bought_names": [name]})
        recs.append({"screen": "UNKNOWN", "ocr_texts": ["Victory!" if won else "Defeat!"]})
        recs.append({"event": "match_summary", "outcome": "WIN" if won else "LOSS"})

    log_file.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    fb = calibrate_from_live_runs(
        runs_dir=tmp_path,
        output_path=None,
        hero="ronan",
        min_item_samples=4,
        include_active=True,
        min_bot_version="0.9.19",
    )
    assert fb["round_normalized"] is True
    assert fb["item_score_deltas"]["wing_clipper"] > 0.0
    assert fb["item_score_deltas"]["stinkbug"] < 0.0


def test_unified_hero_policy_has_zero_contradictions() -> None:
    for pol in (RONAN_POLICY, DEFAULT_POLICY):
        assert validate_hero_policy(pol) == []

    ronan = get_hero_policy("ronan")
    assert ronan.is_junk_board("Speed Essence") is False
    assert ronan.is_junk_board("Ethereal Cloak") is False
    assert ronan.is_junk_board("Heavenly Skull") is False
    assert ronan.is_junk_board("Weathered Skull") is True
    assert ronan.cap_for_item("wooden_sword") == (2, True)


def test_ingame_tooltip_grid_extractor_parses_l_shape_and_stars() -> None:
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from scrape_ingame_catalog import extract_grid_and_stars_from_tooltip_crop

    # Build a synthetic 100x100 5x5 mini-grid (each cell 20x20):
    # Dark slate background BGR=(30, 28, 25), filled L-shape at (1,1),(2,1),(2,2) BGR=(120, 145, 165),
    # bright gold star at (1,2) BGR=(0, 235, 255) and cyan star at (0,1) BGR=(255, 235, 0).
    img = np.full((100, 100, 3), (30, 28, 25), dtype=np.uint8)
    for r, c in ((1, 1), (2, 1), (2, 2)):
        img[r * 20 + 2 : (r + 1) * 20 - 2, c * 20 + 2 : (c + 1) * 20 - 2] = (120, 145, 165)
    # Gold star center at (1, 2)
    img[1 * 20 + 5 : 2 * 20 - 5, 2 * 20 + 5 : 3 * 20 - 5] = (0, 235, 255)
    # Cyan star center at (0, 1)
    img[0 * 20 + 5 : 1 * 20 - 5, 1 * 20 + 5 : 2 * 20 - 5] = (255, 235, 0)

    cells, stars = extract_grid_and_stars_from_tooltip_crop(img, grid_rows=5, grid_cols=5)
    assert cells == [[0, 0], [1, 0], [1, 1]]
    assert stars == [[-1, 0], [0, 1]]


def test_periodic_architecture_audit_passes_cleanly() -> None:
    rep = run_architecture_and_data_audit()
    assert rep.healthy is True, f"Blocking issues: {rep.blocking_issues}"
    assert rep.synthetic_seed_leaks == []
    assert rep.ocr_junk_catalog_ids == []
    assert rep.clobbered_wiki_shapes == []
    assert rep.tooltip_cache_corrupt_count == 0
    assert rep.policy_contradictions == []
    assert rep.calibration_round_normalized is True


def test_catalog_for_hero_isolates_pool_and_preserves_verified_shapes() -> None:
    full = load_full_catalog()
    enoch_cat = full.for_hero("enoch")
    assert "simple_sickle" in enoch_cat.items
    assert "harvest_pumpkin" in enoch_cat.items
    assert "wooden_buckler" in enoch_cat.items  # Shared
    assert "jagged_blade" not in enoch_cat.items  # Ronan-exclusive excluded
    assert len(enoch_cat.items) < len(full.items) // 2
    for rec in enoch_cat.recipes.values():
        assert rec.ingredients[0] in enoch_cat.items
        assert rec.ingredients[1] in enoch_cat.items
    # Verified wiki footprints are intact (not clobbered by legacy overrides)
    assert len(enoch_cat.get_item("harvest_pumpkin").cells) == 2
    assert len(enoch_cat.get_item("simple_sickle").cells) == 3
    assert len(enoch_cat.get_item("black_cat").cells) == 3
    assert len(full.get_item("banana").cells) == 3
