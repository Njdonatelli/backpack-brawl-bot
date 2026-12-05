"""Unit tests for wiki catalog enrichment and catalog_builder merge."""

from __future__ import annotations

import json
from pathlib import Path

from backpack_brawl_bot.models.catalog_builder import load_full_catalog
from backpack_brawl_bot.models.schemas import Coord


def test_wiki_enrichment_reduces_placeholders() -> None:
    """Wiki enrichment should reduce 1x1 placeholder cells and missing star patterns."""
    repo_root = Path(__file__).resolve().parents[1]
    enrichment_path = repo_root / "data" / "wiki_catalog_enrichment.json"
    assert enrichment_path.exists()

    baseline = load_full_catalog(enrichment_path=repo_root / "data" / "_nonexistent.json")
    enriched = load_full_catalog()

    assert len(enriched.items) >= len(baseline.items)

    baseline_1x1 = sum(1 for i in baseline.items.values() if len(i.cells) == 1)
    enriched_1x1 = sum(1 for i in enriched.items.values() if len(i.cells) == 1)
    assert enriched_1x1 < baseline_1x1

    baseline_no_stars = sum(1 for i in baseline.items.values() if not i.stars)
    enriched_no_stars = sum(1 for i in enriched.items.values() if not i.stars)
    assert enriched_no_stars < baseline_no_stars


def test_curated_overrides_preserved() -> None:
    """Verified wiki.gg shapes win over legacy hand overrides while curated tags merge cleanly."""
    catalog = load_full_catalog()
    scythe = catalog.items["grim_scythe"]
    assert set(scythe.cells) == {
        Coord(row=0, col=0),
        Coord(row=0, col=1),
        Coord(row=1, col=0),
        Coord(row=2, col=0),
    }
    assert "curse" in scythe.tags
    assert "enoch" in scythe.tags


def test_enrichment_json_is_deterministic_and_valid() -> None:
    """Enrichment JSON must have sorted item keys and valid normalized cells."""
    repo_root = Path(__file__).resolve().parents[1]
    raw = json.loads(
        (repo_root / "data" / "wiki_catalog_enrichment.json").read_text(encoding="utf-8")
    )
    items = raw["items"]
    keys = list(items.keys())
    assert keys == sorted(keys)
    assert len(keys) > 0
    for item_id, entry in items.items():
        cells = entry["cells"]
        assert len(cells) >= 1, f"{item_id} has empty cells"
        assert min(r for r, _ in cells) == 0
        assert min(c for _, c in cells) == 0
