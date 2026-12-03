"""Sync item grid shapes, star patterns, and crafting recipes from backpackbrawlpro.com."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from backpack_brawl_bot.models.catalog_builder import load_full_catalog, slugify_name

BUILDER_API_URL = "https://backpackbrawlpro.com/api/builder-items?page={page}"
USER_AGENT = "Mozilla/5.0 (compatible; backpack-brawl-bot/1.0)"

_STAR_TAG_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("weapon", "weapon"),
    ("melee", "melee"),
    ("ranged", "ranged"),
    ("armor", "armor"),
    ("shield", "shield"),
    ("accessory", "accessory"),
    ("food", "food"),
    ("potion", "potion"),
    ("pet", "pet"),
    ("magic", "magic"),
    ("gem", "gem"),
    ("relic", "relic"),
    ("curse", "curse"),
    ("pumpkin", "pumpkin"),
    ("plant", "plant"),
    ("fish", "fish"),
    ("bag", "bag"),
    ("tool", "tool"),
)


def _fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_builder_items() -> list[dict[str, Any]]:
    """Fetch all pages from backpackbrawlpro.com/api/builder-items."""
    items: list[dict[str, Any]] = []
    page = 1
    while True:
        payload = _fetch_json(BUILDER_API_URL.format(page=page))
        batch = payload.get("items") or []
        items.extend(batch)
        if not payload.get("hasMore"):
            break
        page += 1
    return items


def parse_grid(
    grid: list[list[str]],
    *,
    is_bag: bool = False,
) -> tuple[list[list[int]], list[list[int]]]:
    """Extract normalized (cells, stars) from a 2D builder grid.

    For bags (`is_bag=True`), `'is'` denotes a bag-bonus tile on the bag's own footprint
    rather than an external adjacency star, so only pure `'s'` tiles become `stars`.
    """
    raw_cells: list[tuple[int, int]] = []
    raw_stars: list[tuple[int, int]] = []
    for r, row in enumerate(grid):
        for c, val in enumerate(row):
            code = str(val or "").strip().lower()
            if "i" in code:
                raw_cells.append((r, c))
            if code == "s" or (not is_bag and "s" in code):
                raw_stars.append((r, c))

    if not raw_cells:
        return [], []

    min_r = min(r for r, _ in raw_cells)
    min_c = min(c for _, c in raw_cells)
    cells = sorted([r - min_r, c - min_c] for r, c in raw_cells)
    stars = sorted([r - min_r, c - min_c] for r, c in raw_stars)
    return cells, stars


def extract_star_tags(description: str) -> list[str]:
    """Infer star tag_filter keywords from item description."""
    lower = description.lower()
    if "star" not in lower:
        return []
    # Look at text near "star"
    tags: list[str] = []
    for m in re.finditer(r"star.{0,80}", lower):
        window = m.group(0)
        for kw, tag in _STAR_TAG_KEYWORDS:
            if kw in window and tag not in tags:
                tags.append(tag)
    return tags


def build_enrichment() -> dict[str, Any]:
    """Build deterministic enrichment dictionary for catalog_builder."""
    builder_items = fetch_builder_items()
    by_slug: dict[str, dict[str, Any]] = {}
    for entry in builder_items:
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        slug = slugify_name(name)
        if not slug:
            continue
        grid = entry.get("grid") or []
        is_bag_flag = bool(entry.get("isBag", False))
        cells, stars = parse_grid(grid, is_bag=is_bag_flag)
        if not cells:
            continue
        desc = str(entry.get("description") or "")
        star_tags = extract_star_tags(desc)
        record: dict[str, Any] = {
            "name": name,
            "cells": cells,
            "stars": stars,
            "star_tags": star_tags,
            "star_bonus": 2.0 if stars else 0.0,
            "is_bag": bool(entry.get("isBag", False)),
        }
        if entry.get("price") is not None:
            record["cost"] = int(entry["price"])
        if entry.get("cooldown") is not None:
            record["cooldown"] = round(float(entry["cooldown"]), 2)
        if entry.get("hero"):
            record["hero"] = str(entry["hero"]).strip().title()
        if entry.get("rarity"):
            record["rarity"] = str(entry["rarity"]).strip().lower()
        # Keep first non-bag or overwrite if better
        if slug not in by_slug:
            by_slug[slug] = record

    return {
        "source": "backpackbrawlpro.com/api/builder-items",
        "items": dict(sorted(by_slug.items())),
        "recipes": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync wiki catalog enrichment.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "wiki_catalog_enrichment.json",
    )
    args = parser.parse_args()

    enrichment = build_enrichment()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(enrichment, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    catalog = load_full_catalog()
    matched = sum(1 for item_id in catalog.items if item_id in enrichment["items"])
    print(
        f"Wrote {len(enrichment['items'])} wiki items to {args.out} "
        f"(matched {matched}/{len(catalog.items)} catalog items)"
    )


if __name__ == "__main__":
    main()
