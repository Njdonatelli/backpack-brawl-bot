"""Tests for automatic unlock registration and post-unlock catalog/synergy recalculation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from typer.testing import CliRunner

from backpack_brawl_bot.cli import app
from backpack_brawl_bot.models.collection_registry import (
    AccountCollectionRegistry,
    extract_level_from_texts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_isolated_repo(tmp_path: Path) -> Path:
    """Copy minimal data files into an isolated repo root so tests never mutate repo `data/`."""
    data_dst = tmp_path / "data"
    data_dst.mkdir(parents=True)
    for rel in (
        "official_encyclopedia.json",
        "wikigg_items.json",
        "wikigg_recipes.json",
        "wikigg_heroes.json",
        "wiki_catalog_enrichment.json",
        "wiki_buffs_debuffs.json",
        "ingame_catalog_shapes.json",
        "unlocked_catalog.json",
        "unlocked_relics.json",
        "catalog_compiled.json",
    ):
        src = REPO_ROOT / "data" / rel
        if src.is_file():
            shutil.copy2(src, data_dst / rel)
    return tmp_path


def test_extract_level_from_texts() -> None:
    """Verify Level N extraction from live tooltip & modal OCR lines."""
    assert extract_level_from_texts(["Cursed Clover", "Epic, Level 9"]) == 9
    assert extract_level_from_texts("Phylactery Truffle Level 1") == 1
    assert extract_level_from_texts(["No level here"]) is None
    assert extract_level_from_texts(["Level 999"]) is None


def test_register_new_item_level_up_and_fail_closed(tmp_path: Path) -> None:
    """Registering a new item writes atomically, rejects OCR junk, and bumps level on upgrade."""
    iso = _make_isolated_repo(tmp_path)
    # Remove a real canonical item (`excalibur`) from the isolated unlocked catalog first
    items_file = iso / "data" / "unlocked_catalog.json"
    rows = json.loads(items_file.read_text(encoding="utf-8"))
    rows = [r for r in rows if r.get("id") != "excalibur" and str(r.get("name", "")).lower() != "excalibur"]
    items_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    reg = AccountCollectionRegistry(repo_root=iso)

    # 1. Fail-closed on unknown / OCR noise
    bad = reg.register_observed_item("not_a_real_item_xyz", source="shop_tooltip")
    assert bad.changed is False
    assert bad.kind == "ignored"
    assert reg.has_pending_recalculation is False

    # 2. First observation registers new unlocked item
    r1 = reg.register_observed_item("Excalibur", level=1, source="shop_tooltip")
    assert r1.changed is True
    assert r1.was_new is True
    assert r1.kind == "item"
    assert r1.item_id == "excalibur"
    assert reg.has_pending_recalculation is True
    assert "excalibur" in reg.pending_unlocks

    # 3. Repeated observation at same level is a fast no-op
    r2 = reg.register_observed_item("excalibur", level=1, source="shop_tooltip")
    assert r2.changed is False
    assert r2.was_new is False

    # 4. Higher level updates persisted item record
    r3 = reg.register_observed_item("Excalibur", level=4, source="shop_tooltip")
    assert r3.changed is True
    assert r3.was_new is False
    assert r3.level_updated is True
    saved = json.loads(items_file.read_text(encoding="utf-8"))
    ex = next(r for r in saved if r.get("id") == "excalibur")
    assert ex["level"] == 4


def test_register_new_relic_transitions_locked_and_recalculates_synergies(tmp_path: Path) -> None:
    """Unlocking a locked Relic moves it to unlocked_relics and recalculates catalog + synergies."""
    iso = _make_isolated_repo(tmp_path)
    reg = AccountCollectionRegistry(repo_root=iso)

    # `fire_lord_s_brand` starts locked in the S8+ audit (25/37)
    before_doc = json.loads((iso / "data" / "unlocked_relics.json").read_text(encoding="utf-8"))
    assert "fire_lord_s_brand" in before_doc["locked_ids"]
    assert "fire_lord_s_brand" not in before_doc["unlocked_ids"]

    res = reg.register_observed_item("Fire Lord's Brand", level=1, source="relic_modal")
    assert res.changed is True
    assert res.was_new is True
    assert res.kind == "relic"
    assert res.item_id == "fire_lord_s_brand"
    assert reg.has_pending_recalculation is True

    after_doc = json.loads((iso / "data" / "unlocked_relics.json").read_text(encoding="utf-8"))
    assert "fire_lord_s_brand" in after_doc["unlocked_ids"]
    assert "fire_lord_s_brand" not in after_doc["locked_ids"]
    assert after_doc["metadata"]["relics_found"] == len(before_doc["unlocked_ids"]) + 1

    # Full recalculation recompiles catalog_compiled.json & exports updated synergy matrices
    rep = reg.recalculate_if_needed()
    assert rep is not None
    assert rep.unlocked_relics_count == len(before_doc["unlocked_ids"]) + 1
    assert rep.catalog_items >= 1000
    assert rep.graph_nodes >= 1000
    assert rep.graph_edges > 50_000
    assert "fire_lord_s_brand" in rep.registered_unlocks
    assert reg.has_pending_recalculation is False

    # Verify exported JSON and Markdown exist and reflect the newly unlocked Relic
    syn_json = json.loads((iso / "data" / "synergy_matrix_s8_account.json").read_text(encoding="utf-8"))
    assert "fire_lord_s_brand" in syn_json["account_relic_pool"]["unlocked_ids"]
    assert syn_json["account_relic_pool"]["unlocked_count"] == rep.unlocked_relics_count
    assert (iso / "docs" / "synergy_matrix_s8_account.md").is_file()


def test_register_unlocks_from_ocr_texts_chest_reveal(tmp_path: Path) -> None:
    """Chest OCR scanner requires unlock signal and registers exact catalog item/relic matches."""
    iso = _make_isolated_repo(tmp_path)
    reg = AccountCollectionRegistry(repo_root=iso)

    # No unlock signal -> ignored
    none_hits = reg.register_unlocks_from_ocr_texts(["Grandpaw's Pepper Mill", "Continue"])
    assert none_hits == []

    # With chest unlock signal -> registers newly unlocked Relic
    hits = reg.register_unlocks_from_ocr_texts(
        ["NEW!", "Grandpaw's Pepper Mill", "Relic", "Level 1", "0 / 40"]
    )
    assert len(hits) == 1
    assert hits[0].item_id == "grandpaw_s_pepper_mill"
    assert hits[0].kind == "relic"
    assert hits[0].was_new is True


def test_cli_register_unlock_already_known_noop() -> None:
    """CLI `register-unlock --no-recalc` succeeds cleanly on an already-unlocked item."""
    runner = CliRunner()
    res = runner.invoke(app, ["register-unlock", "wooden_sword", "--no-recalc"])
    assert res.exit_code == 0, res.output
    assert "wooden_sword" in res.output
