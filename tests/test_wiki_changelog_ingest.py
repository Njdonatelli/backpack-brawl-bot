"""Unit tests for Backpack Brawl Wiki 90-day changelog ingestion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ingest_wiki_changelog import merge_into_enrichment, parse_wiki_item_template

from backpack_brawl_bot.models.catalog_builder import load_full_catalog


def test_parse_item_template_excalibur() -> None:
    """Parse legacy `{{Item}}` format with stats, normalized grid, and recipe."""
    wikitext = """{{Item
| name=Excalibur
| rarity=Mythic
| type1=Melee Weapon
| cost=16
| hero=Ronan
| purchasable=No
| damageMin=55
| damageMax=67
| cooldown=4
| accuracy=75
| staminaCost=2.1
| critChance=10
| critDamage=55
| r2c3=i
| r3c3=i
| r4c2=i
| r4c3=i
| r4c4=i
| r5c3=i
| recipe1Result=Excalibur
| recipe1Ingredient1=Champion's Ripper
| recipe1Ingredient2=Knight's Sigil
}}"""
    parsed = parse_wiki_item_template(wikitext, "Excalibur")
    assert parsed is not None
    assert parsed["slug"] == "excalibur"
    assert parsed["template"] == "Item"
    assert parsed["damage_min"] == 55
    assert parsed["damage_max"] == 67
    assert parsed["cooldown"] == 4.0
    assert parsed["stamina_cost"] == 2.1
    assert len(parsed["cells"]) == 6
    assert min(r for r, _ in parsed["cells"]) == 0
    assert min(c for _, c in parsed["cells"]) == 0
    assert parsed["recipes"] == [
        {
            "ingredients": ["champion_s_ripper", "knight_s_sigil"],
            "ingredient_names": ["Champion's Ripper", "Knight's Sigil"],
            "result_id": "excalibur",
            "result_name": "Excalibur",
            "source_page": "Excalibur",
        }
    ]


def test_parse_nitem_template_sturdy_targe() -> None:
    """Parse `{{NItem}}` format with `Rr` and `Cr` recipes."""
    wikitext = """{{NItem
| name=Sturdy Targe
| rarity=Rare
| type1=Armor
| cost=6
| hero=Shared
| purchasable=No
| Rr1i1=Wooden Buckler
| Rr1i2=Wooden Buckler
| Rr1=Sturdy Targe
| Cr1i1=Sturdy Targe
| Cr1i2=Leather Cloak
| Cr1=Heater Shield
| Cr2i1=Sturdy Targe
| Cr2i2=Rotcap
| Cr2=Toadstool Targe
}}"""
    parsed = parse_wiki_item_template(wikitext, "Sturdy Targe")
    assert parsed is not None
    assert parsed["slug"] == "sturdy_targe"
    assert parsed["template"] == "NItem"
    assert parsed["cells"] == []
    results = {r["result_id"]: r["ingredients"] for r in parsed["recipes"]}
    assert results["sturdy_targe"] == ["wooden_buckler", "wooden_buckler"]
    assert results["heater_shield"] == ["sturdy_targe", "leather_cloak"]
    assert results["toadstool_targe"] == ["sturdy_targe", "rotcap"]


def test_merge_into_enrichment_filters_to_2_ingredients(tmp_path: Path) -> None:
    """Only 2-ingredient recipes are merged into `wiki_catalog_enrichment.json`."""
    wikitext = """{{NItem
| name=Spring
| rarity=Common
| type1=Part
| cost=2
| hero=Tink
| Cr2=Pliers
| Cr2i1=Wooden Sword
| Cr2i2=Spring
| Cr3=Goblin Gizmo
| Cr3i1=Gear
| Cr3i2=Steel Bolts
| Cr3i3=Spring
}}"""
    parsed = parse_wiki_item_template(wikitext, "Spring")
    assert parsed is not None
    assert len(parsed["recipes"]) == 2

    enr_path = tmp_path / "enrichment.json"
    enr_path.write_text(json.dumps({"items": {}, "recipes": []}), encoding="utf-8")
    stats = merge_into_enrichment(
        {"items": {"spring": parsed}, "recipes": parsed["recipes"]},
        enr_path,
    )
    assert stats["items_added"] == 0  # NItem has no rXcY grid
    assert stats["recipes_added"] == 1  # Only Pliers (2-ing), not Goblin Gizmo (3-ing)
    merged = json.loads(enr_path.read_text(encoding="utf-8"))
    assert [r["result_id"] for r in merged["recipes"]] == ["pliers"]


def test_ingested_changelog_and_catalog_recipes() -> None:
    """Verify `data/wiki_changelog_90d.json` and updated Ronan shield recipes."""
    repo_root = Path(__file__).resolve().parents[1]
    changelog_path = repo_root / "data" / "wiki_changelog_90d.json"
    assert changelog_path.exists()
    data = json.loads(changelog_path.read_text(encoding="utf-8"))
    assert "summary" in data and "recent_changes" in data
    assert data["summary"]["total_rc_entries"] >= 100

    catalog = load_full_catalog()
    assert catalog.recipes["sturdy_targe"].ingredients == ("wooden_buckler", "wooden_buckler")
    assert catalog.recipes["heater_shield"].ingredients == ("sturdy_targe", "leather_cloak")
