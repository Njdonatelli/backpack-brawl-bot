"""Unit and integration tests for build-time compiled catalog artifact and fast loader."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from backpack_brawl_bot import __version__
from backpack_brawl_bot.cli import app
from backpack_brawl_bot.models.ability_parser import load_official_parsed_abilities
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.catalog_builder import load_full_catalog
from backpack_brawl_bot.models.catalog_compiler import (
    CATALOG_SOURCE_FILES,
    COMPILED_SCHEMA_VERSION,
    DEFAULT_COMPILED_CATALOG_PATH,
    _validate_compiled_catalog,
    clear_compiled_catalog_cache,
    compile_catalog_artifact,
    load_compiled_catalog,
)
from backpack_brawl_bot.models.schemas import Coord, RecipeDef


def test_compiled_catalog_deterministic_bytes_and_metadata(tmp_path: Path) -> None:
    """Two consecutive compiles with identical inputs must emit byte-for-byte identical JSON."""
    out_a = tmp_path / "compiled_a.json"
    out_b = tmp_path / "compiled_b.json"

    art_a = compile_catalog_artifact(output_path=out_a)
    art_b = compile_catalog_artifact(output_path=out_b)

    bytes_a = out_a.read_bytes()
    bytes_b = out_b.read_bytes()
    assert bytes_a == bytes_b
    assert art_a == art_b

    assert art_a["schema_version"] == COMPILED_SCHEMA_VERSION
    assert art_a["bot_version"] == __version__
    assert art_a["starter_seed"] is False
    assert set(art_a["source_mtimes"].keys()) == set(CATALOG_SOURCE_FILES)
    assert list(art_a["items"].keys()) == sorted(art_a["items"].keys())
    assert list(art_a["recipes"].keys()) == sorted(art_a["recipes"].keys())
    assert art_a["counts"]["items"] == len(art_a["items"])
    assert art_a["counts"]["recipes"] == len(art_a["recipes"])
    assert art_a["counts"]["multi_recipes"] == len(art_a["multi_recipes"])
    assert art_a["counts"]["synergy_enriched_items"] > 500


def test_compiled_catalog_exact_parity_with_live_merge(tmp_path: Path) -> None:
    """Compiled Catalog must have 100% exact item/recipe/cell/star parity with live merge."""
    assert DEFAULT_COMPILED_CATALOG_PATH.is_file(), "Run `bbb build-catalog` to generate artifact."

    live = load_full_catalog(use_compiled=False)
    clear_compiled_catalog_cache()
    compiled = load_compiled_catalog()
    assert compiled is not None

    assert compiled.starter_seed == live.starter_seed
    assert set(compiled.items.keys()) == set(live.items.keys())
    assert set(compiled.recipes.keys()) == set(live.recipes.keys())
    assert compiled.multi_recipes == live.multi_recipes

    for item_id, live_item in live.items.items():
        comp_item = compiled.items[item_id]
        assert comp_item == live_item, f"Item mismatch on {item_id}"
        assert comp_item.cells == live_item.cells
        assert comp_item.stars == live_item.stars
        assert comp_item.tags == live_item.tags

    for rec_id, live_rec in live.recipes.items():
        assert compiled.recipes[rec_id] == live_rec, f"Recipe mismatch on {rec_id}"

    # Hero-scoped views must match identically too.
    for hero in ("ronan", "enoch", "chana"):
        assert compiled.for_hero(hero) == live.for_hero(hero)

    # Default load_full_catalog() uses the compiled path and matches live merge.
    default_cat = load_full_catalog()
    assert default_cat == live


def test_compiled_artifact_contains_preparsed_synergy_mechanics() -> None:
    """Each compiled item entry carries sorted synergy tags and mechanics from ability_parser."""
    raw = json.loads(DEFAULT_COMPILED_CATALOG_PATH.read_text(encoding="utf-8"))
    parsed_official = load_official_parsed_abilities()

    checked = 0
    for item_id, entry in raw["items"].items():
        assert "star_target_tags" in entry
        assert "mechanics_produced" in entry
        assert "mechanics_consumed" in entry
        assert entry["star_target_tags"] == sorted(entry["star_target_tags"])
        assert entry["mechanics_produced"] == sorted(entry["mechanics_produced"])
        assert entry["mechanics_consumed"] == sorted(entry["mechanics_consumed"])
        prof = parsed_official.get(item_id)
        if prof is not None:
            assert entry["star_target_tags"] == sorted(prof.star_target_tags)
            assert entry["mechanics_produced"] == sorted(prof.mechanics_produced)
            assert entry["mechanics_consumed"] == sorted(prof.mechanics_consumed)
            checked += 1

    assert checked >= 1000


def test_load_compiled_catalog_staleness_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale, missing, corrupt, or wrong-schema compiled artifacts return None; allow_stale overrides."""
    # Missing file -> None
    assert load_compiled_catalog(tmp_path / "missing.json") is None

    # Corrupt JSON -> None
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    assert load_compiled_catalog(corrupt_path) is None

    # Compile into isolated synthetic repo root and test source mtime staleness
    fake_repo = tmp_path / "repo"
    fake_data = fake_repo / "data"
    fake_data.mkdir(parents=True)
    (fake_data / "wikigg_items.json").write_text(
        json.dumps(
            {
                "items": {
                    "wooden_sword": {
                        "id": "wooden_sword",
                        "name": "Wooden Sword",
                        "rarity": "Common",
                        "hero": "Shared",
                        "cost": 3,
                        "cells": [[0, 0], [1, 0]],
                        "stars": [],
                        "types": ["Melee Weapon"],
                    },
                    "cactus": {
                        "id": "cactus",
                        "name": "Cactus",
                        "rarity": "Common",
                        "hero": "Shared",
                        "cost": 3,
                        "cells": [[0, 0]],
                        "stars": [],
                        "types": ["Plant"],
                    },
                    "jagged_blade": {
                        "id": "jagged_blade",
                        "name": "Jagged Blade",
                        "rarity": "Rare",
                        "hero": "Ronan",
                        "cost": 6,
                        "cells": [[0, 0], [1, 0], [2, 0]],
                        "stars": [],
                        "types": ["Melee Weapon"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    (fake_data / "wikigg_recipes.json").write_text(
        json.dumps(
            [
                {
                    "id": "jagged_blade",
                    "ingredients": ["wooden_sword", "cactus"],
                    "result_id": "jagged_blade",
                    "result_name": "Jagged Blade",
                }
            ]
        ),
        encoding="utf-8",
    )

    compiled_file = fake_data / "catalog_compiled.json"
    compile_catalog_artifact(output_path=compiled_file, repo_root=fake_repo)

    # Fresh -> loads cleanly
    loaded = load_compiled_catalog(compiled_file)
    assert loaded is not None
    assert set(loaded.items.keys()) == {"wooden_sword", "cactus", "jagged_blade"}
    assert "jagged_blade" in loaded.recipes

    # Bump source file mtime -> stale -> returns None unless allow_stale=True
    wiki_file = fake_data / "wikigg_items.json"
    future_ts = time.time() + 60.0
    os.utime(wiki_file, (future_ts, future_ts))

    assert load_compiled_catalog(compiled_file) is None
    stale_ok = load_compiled_catalog(compiled_file, allow_stale=True)
    assert stale_ok is not None
    assert "jagged_blade" in stale_ok.items

    # Wrong schema version -> None even with allow_stale=True
    bad_schema_data = json.loads(compiled_file.read_text(encoding="utf-8"))
    bad_schema_data["schema_version"] = 999
    bad_schema_path = tmp_path / "bad_schema.json"
    bad_schema_path.write_text(json.dumps(bad_schema_data), encoding="utf-8")
    assert load_compiled_catalog(bad_schema_path, allow_stale=True) is None

    # Fallback path in load_full_catalog() when compiled loader returns None
    monkeypatch.setattr(
        "backpack_brawl_bot.models.catalog_compiler.load_compiled_catalog",
        lambda *args, **kwargs: None,
    )
    fallback_cat = load_full_catalog()
    assert len(fallback_cat.items) >= 942
    assert len(fallback_cat.recipes) >= 350


def test_validate_compiled_catalog_rejects_clobbered_shape_and_bad_recipe() -> None:
    """Compiler validation must reject clobbered shapes, disconnected cells, cycles, and illegal recipes."""
    live = load_full_catalog(use_compiled=False)
    repo_root = Path(__file__).resolve().parents[1]

    # Clobber a verified official encyclopedia shape (grim_scythe has 4 cells)
    bad_items = dict(live.items)
    bad_items["grim_scythe"] = bad_items["grim_scythe"].model_copy(
        update={"cells": (Coord(row=0, col=0),)}
    )
    bad_shape_cat = Catalog(
        items=bad_items,
        recipes=live.recipes,
        starter_seed=False,
        multi_recipes=live.multi_recipes,
    )
    with pytest.raises(ValueError, match="official encyclopedia shapes clobbered"):
        _validate_compiled_catalog(bad_shape_cat, repo_root)

    # Disconnected cell footprint must be rejected
    disc_items = dict(live.items)
    disc_items["grim_scythe"] = disc_items["grim_scythe"].model_copy(
        update={"cells": (Coord(row=0, col=0), Coord(row=2, col=2))}
    )
    with pytest.raises(ValueError, match="non-4-connected"):
        _validate_compiled_catalog(
            Catalog(
                items=disc_items,
                recipes=live.recipes,
                starter_seed=False,
                multi_recipes=live.multi_recipes,
            ),
            repo_root,
        )

    # Inject a broken recipe referencing a missing item
    bad_recipes = dict(live.recipes)
    bad_recipes["broken_recipe"] = RecipeDef(
        id="broken_recipe",
        ingredients=("wooden_sword", "nonexistent_item_xyz"),
        result_id="iron_sword",
    )
    bad_rec_cat = Catalog(
        items=live.items,
        recipes=bad_recipes,
        starter_seed=False,
        multi_recipes=live.multi_recipes,
    )
    with pytest.raises(ValueError, match="invalid recipe refs"):
        _validate_compiled_catalog(bad_rec_cat, repo_root)

    # Self-loop recipe must be rejected
    loop_recipes = dict(live.recipes)
    loop_recipes["self_loop_rock"] = RecipeDef(
        id="self_loop_rock",
        ingredients=("rock", "wooden_sword"),
        result_id="rock",
    )
    with pytest.raises(ValueError, match="self-loop recipes"):
        _validate_compiled_catalog(
            Catalog(
                items=live.items,
                recipes=loop_recipes,
                starter_seed=False,
                multi_recipes=live.multi_recipes,
            ),
            repo_root,
        )

    # Recipe producing a Relic or Unique must be rejected
    uniq_recipes = dict(live.recipes)
    uniq_recipes["pumpkin_patch"] = RecipeDef(
        id="pumpkin_patch",
        ingredients=("harvest_pumpkin", "graveyard_soil"),
        result_id="pumpkin_patch",
    )
    with pytest.raises(ValueError, match="Relic/Unique items"):
        _validate_compiled_catalog(
            Catalog(
                items=live.items,
                recipes=uniq_recipes,
                starter_seed=False,
                multi_recipes=live.multi_recipes,
            ),
            repo_root,
        )


def test_compiled_catalog_fast_load_latency() -> None:
    """Compiled catalog loader should be dramatically faster than live multi-source merge."""
    clear_compiled_catalog_cache()
    t0 = time.perf_counter()
    cold_cat = load_compiled_catalog()
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert cold_cat is not None

    t1 = time.perf_counter()
    warm_cat = load_compiled_catalog()
    warm_ms = (time.perf_counter() - t1) * 1000.0
    assert warm_cat is not None

    assert warm_ms < 15.0, f"Expected warm compiled load <15ms, got {warm_ms:.2f}ms"
    assert cold_ms < 100.0, f"Expected cold compiled load <100ms, got {cold_ms:.2f}ms"


def test_cli_build_catalog_exits_zero_and_writes_artifact(tmp_path: Path) -> None:
    """`bbb build-catalog --output <path>` exits 0, writes valid artifact, and prints summary."""
    out_path = tmp_path / "catalog_compiled.json"
    runner = CliRunner()
    result = runner.invoke(app, ["build-catalog", "--output", str(out_path)])

    assert result.exit_code == 0, result.output
    assert out_path.is_file()
    assert "items=" in result.output
    assert "recipes=" in result.output
    assert "elapsed=" in result.output

    loaded = load_compiled_catalog(out_path)
    assert loaded is not None
    assert len(loaded.items) >= 942
    assert len(loaded.recipes) >= 350


def test_pm047_pm048_compiled_catalog_unique_cells_and_bag_tag_parity() -> None:
    """PM-047 & PM-048 invariants: 0 duplicate item cells, exact Spore 1x1, and exact is_bag <-> bag tag parity on both live build and shipped artifact."""
    compiled_cat = load_compiled_catalog()
    assert compiled_cat is not None, "Expected shipped data/catalog_compiled.json to load"
    for label, cat in (("compiled_artifact", compiled_cat), ("full_build", load_full_catalog())):
        dups = [k for k, it in cat.items.items() if len(it.cells) != len(set(it.cells))]
        bag_mismatch = [k for k, it in cat.items.items() if bool(it.is_bag) != ("bag" in it.tags)]
        assert dups == [], f"{label}: duplicate cell coords found: {dups[:10]}"
        assert bag_mismatch == [], f"{label}: is_bag/tag parity mismatch: {bag_mismatch[:10]}"
        assert [(c.row, c.col) for c in cat.items["spore"].cells] == [(0, 0)]
        assert cat.items["sporeweaver_s_sac"].is_bag is True
        assert "bag" in cat.items["sporeweaver_s_sac"].tags


def test_season8_catalog_relic_unique_bag_and_star_invariants() -> None:
    """Verify Season 8.1 catalog invariants on compiled artifact and live build."""
    cat = load_compiled_catalog()
    assert cat is not None
    assert "twilight_scarb" not in cat.items

    relics = [it for it in cat.items.values() if it.rarity == "relic"]
    starting_bags = [it for it in cat.items.values() if it.is_starting_hero_bag]
    round8_uniques = [it for it in cat.items.values() if it.is_round8_unique]
    assert len(relics) == 37
    assert all(it.hero == "Shared" for it in relics)
    assert len(starting_bags) == 22
    assert len(round8_uniques) == 153
    assert all(not (it.is_starting_hero_bag and it.is_round8_unique) for it in cat.items.values())

    # Plain medium_bag carries no fake bonuses; hero/special bags carry parsed bonuses.
    assert cat.items["medium_bag"].bag_bonus_tags == ()
    assert cat.items["medium_bag"].bag_bonus_value == 0.0
    assert "pumpkin" in cat.items["pumpkin_patch"].bag_bonus_tags
    assert cat.items["pumpkin_patch"].is_starting_hero_bag is True
    assert cat.items["retiarius_net"].is_round8_unique is True

    # No bogus Enoch Unique recipes; Sage Special nutmeg evolutions remain valid.
    for bogus in ("pumpkin_patch", "rebirth_mask", "bloodsucker_s_visage"):
        assert bogus not in cat.recipes
    assert "genin_nutmeg" in cat.recipes
    assert "shinobi_nutmeg" in cat.recipes

    # 0 empty StarOffset.tag_filter on items with explicit star_target_tags.
    empty_tf = [
        it.id
        for it in cat.items.values()
        if it.stars and it.star_target_tags and all(not s.tag_filter for s in it.stars)
    ]
    assert empty_tf == []
