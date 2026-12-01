"""Structured game-mechanic rules ingested from Backpack Brawl wiki.gg guides."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_WIKI_GUIDES_PATH = _DATA_DIR / "wiki_guides.json"
DEFAULT_WIKI_BUFFS_DEBUFFS_PATH = _DATA_DIR / "wiki_buffs_debuffs.json"
DEFAULT_WIKI_ITEM_TYPES_PATH = _DATA_DIR / "wiki_item_types.json"
DEFAULT_WIKI_ABSORB_EFFECTS_PATH = _DATA_DIR / "wiki_absorb_effects.json"
DEFAULT_WIKI_SEASON_2_PATH = _DATA_DIR / "wiki_season_2_items.json"

_ITEM_CATEGORY_CACHE: dict[str, str] | None = None


def load_wiki_guides(path: Path = DEFAULT_WIKI_GUIDES_PATH) -> dict[str, Any]:
    """Load the ingested wiki.gg guides JSON (`Basic_Guide`, `Community's_Guide`, etc.)."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_wiki_buffs_debuffs(path: Path = DEFAULT_WIKI_BUFFS_DEBUFFS_PATH) -> dict[str, Any]:
    """Load the ingested `Buffs_and_Debuffs` dataset."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_wiki_item_types(path: Path = DEFAULT_WIKI_ITEM_TYPES_PATH) -> dict[str, Any]:
    """Load the ingested `Item_Types` dataset (16 main types)."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_wiki_absorb_effects(path: Path = DEFAULT_WIKI_ABSORB_EFFECTS_PATH) -> dict[str, Any]:
    """Load the ingested `List_of_Ingredient_and_Charm's_Absorb_Effects` dataset."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_wiki_season_2_items(path: Path = DEFAULT_WIKI_SEASON_2_PATH) -> dict[str, Any]:
    """Load the ingested `Season_2_Items` dataset (items, presents, and Season 2 boons)."""
    return json.loads(path.read_text(encoding="utf-8"))


def lookup_wiki_item_category(item_name: str) -> str | None:
    """Return canonical bot category (`bag`/`weapon`/`armor`/`potion`/`food`/`accessory`) from wiki `Item_Types`."""
    global _ITEM_CATEGORY_CACHE
    if _ITEM_CATEGORY_CACHE is None:
        cache: dict[str, str] = {}
        if DEFAULT_WIKI_ITEM_TYPES_PATH.is_file():
            raw = load_wiki_item_types()
            types_map = raw.get("types", {})
            # Priority order: bag > weapon > armor > potion > food > accessory
            priority = [
                ("bag", "bag"),
                ("melee", "weapon"),
                ("ranged", "weapon"),
                ("armor", "armor"),
                ("potion", "potion"),
                ("food", "food"),
                ("plant", "food"),
                ("pet", "accessory"),
                ("accessory", "accessory"),
                ("charm", "accessory"),
                ("mineral", "accessory"),
                ("ingredient", "accessory"),
                ("tool", "accessory"),
                ("fish", "accessory"),
                ("rat", "accessory"),
                ("skull", "accessory"),
            ]
            for wiki_key, bot_cat in priority:
                for slug in types_map.get(wiki_key, {}).get("items", []):
                    cache.setdefault(str(slug), bot_cat)
        _ITEM_CATEGORY_CACHE = cache
    slug = re.sub(r"[^a-z0-9]+", "_", item_name.lower()).strip("_")
    if not slug:
        return None
    return _ITEM_CATEGORY_CACHE.get(slug)


def reroll_cost(reroll_number: int) -> int:
    """Return exact gold cost for the Nth (1-indexed) shop reroll in a round.

    Per `Basic_Guide` (oldid=9564): 1st-5th = 1g, 6th-10th = 2g, 11th+ = 3g.
    """
    if reroll_number <= 5:
        return 1
    if reroll_number <= 10:
        return 2
    return 3


def sell_refund(original_cost: int) -> int:
    """Return sell refund gold: half original price rounded up (`Basic_Guide`)."""
    if original_cost <= 0:
        return 0
    return math.ceil(original_cost / 2)


def sale_price(original_cost: int) -> int:
    """Return on-sale item price: 33% off rounded up (`Basic_Guide`)."""
    if original_cost <= 0:
        return 0
    return math.ceil(original_cost * 2 / 3)
