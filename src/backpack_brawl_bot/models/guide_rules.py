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
DEFAULT_OPTIMIZED_STRATEGIES_PATH = _DATA_DIR / "optimized_strategies.json"
DEFAULT_LIVE_FEEDBACK_PATH = _DATA_DIR / "live_calibration_feedback.json"

_ITEM_CATEGORY_CACHE: dict[str, str] | None = None
_BUFF_DEBUFF_CACHE: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] | None = None
_ABSORB_CACHE: dict[str, dict[str, Any]] | None = None
_SEASON_2_ITEMS_CACHE: frozenset[str] | None = None
_SEASON_2_PRESENTS_CACHE: frozenset[str] | None = None
_SEASON_2_BOONS_CACHE: dict[str, dict[str, Any]] | None = None
_OPTIMIZED_STRAT_CACHE: dict[str, Any] | None = None
_STAMINA_GAIN_RE = re.compile(r"gain\s+(\d+(?:\.\d+)?)\s+stamina", re.IGNORECASE)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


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


def lookup_item_buffs_debuffs(item_name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return `(buffs, debuffs)` associated with `item_name` from `wiki_buffs_debuffs.json`."""
    global _BUFF_DEBUFF_CACHE
    if _BUFF_DEBUFF_CACHE is None:
        buff_map: dict[str, list[str]] = {}
        debuff_map: dict[str, list[str]] = {}
        if DEFAULT_WIKI_BUFFS_DEBUFFS_PATH.is_file():
            raw = load_wiki_buffs_debuffs()
            for b_key, b_val in raw.get("buffs", {}).items():
                for slug in b_val.get("items", []):
                    s = _slug(str(slug))
                    if s and s != "item":
                        buff_map.setdefault(s, []).append(str(b_key).lower())
            for d_key, d_val in raw.get("debuffs", {}).items():
                for slug in d_val.get("items", []):
                    s = _slug(str(slug))
                    if s and s != "item":
                        debuff_map.setdefault(s, []).append(str(d_key).lower())
        all_keys = set(buff_map) | set(debuff_map)
        _BUFF_DEBUFF_CACHE = {
            k: (tuple(sorted(set(buff_map.get(k, ())))), tuple(sorted(set(debuff_map.get(k, ())))))
            for k in all_keys
        }
    slug = _slug(item_name)
    if not slug:
        return (), ()
    return _BUFF_DEBUFF_CACHE.get(slug, ((), ()))


def lookup_absorb_effect(item_name: str) -> dict[str, Any] | None:
    """Return parsed absorb/charm effect entry from `wiki_absorb_effects.json`, or None."""
    global _ABSORB_CACHE
    if _ABSORB_CACHE is None:
        cache: dict[str, dict[str, Any]] = {}
        if DEFAULT_WIKI_ABSORB_EFFECTS_PATH.is_file():
            raw = load_wiki_absorb_effects()
            for bucket in ("ingredients", "charms"):
                for entry in raw.get(bucket, []):
                    if not isinstance(entry, dict) or not entry.get("Item"):
                        continue
                    slug = _slug(str(entry["Item"]))
                    effect_txt = str(entry.get("Effect", ""))
                    m_stam = _STAMINA_GAIN_RE.search(effect_txt)
                    cache[slug] = {
                        "item": str(entry["Item"]),
                        "bucket": bucket,
                        "hero": str(entry.get("Hero", "")),
                        "types": str(entry.get("Types", "")),
                        "effect": effect_txt,
                        "stamina_gain": float(m_stam.group(1)) if m_stam else 0.0,
                    }
        _ABSORB_CACHE = cache
    slug = _slug(item_name)
    if not slug:
        return None
    return _ABSORB_CACHE.get(slug)


def _ensure_season_2_cache() -> None:
    global _SEASON_2_ITEMS_CACHE, _SEASON_2_PRESENTS_CACHE, _SEASON_2_BOONS_CACHE
    if _SEASON_2_ITEMS_CACHE is not None:
        return
    items: set[str] = set()
    presents: set[str] = set()
    boons: dict[str, dict[str, Any]] = {}
    if DEFAULT_WIKI_SEASON_2_PATH.is_file():
        raw = load_wiki_season_2_items()
        for entry in raw.get("items", []):
            if isinstance(entry, dict) and entry.get("Item"):
                items.add(_slug(str(entry["Item"])))
        for entry in raw.get("present_items", []):
            if isinstance(entry, dict) and entry.get("Item"):
                s = _slug(str(entry["Item"]))
                presents.add(s)
                items.add(s)
        for entry in raw.get("boons", []):
            if isinstance(entry, dict) and entry.get("Item"):
                boons[_slug(str(entry["Item"]))] = dict(entry)
    _SEASON_2_ITEMS_CACHE = frozenset(items)
    _SEASON_2_PRESENTS_CACHE = frozenset(presents)
    _SEASON_2_BOONS_CACHE = boons


def is_season_2_item(item_name: str) -> bool:
    """Return True if `item_name` is a Season 2 event item."""
    _ensure_season_2_cache()
    assert _SEASON_2_ITEMS_CACHE is not None
    return _slug(item_name) in _SEASON_2_ITEMS_CACHE


def is_season_2_present(item_name: str) -> bool:
    """Return True if `item_name` is a Season 2 Present (low-tempo event box)."""
    _ensure_season_2_cache()
    assert _SEASON_2_PRESENTS_CACHE is not None
    return _slug(item_name) in _SEASON_2_PRESENTS_CACHE


def lookup_season_2_boon(boon_name: str) -> dict[str, Any] | None:
    """Return Season 2 Boon metadata if `boon_name` matches a known Season 2 boon."""
    _ensure_season_2_cache()
    assert _SEASON_2_BOONS_CACHE is not None
    return _SEASON_2_BOONS_CACHE.get(_slug(boon_name))


def load_optimized_strategy(
    hero: str,
    rank: str = "silver",
    path: Path | None = None,
) -> dict[str, Any] | None:
    """Load the best offline-optimized StrategyConfig dict for `(hero, rank)`."""
    global _OPTIMIZED_STRAT_CACHE
    resolved = path or DEFAULT_OPTIMIZED_STRATEGIES_PATH
    data: dict[str, Any]
    if path is None:
        if _OPTIMIZED_STRAT_CACHE is None:
            if resolved.is_file():
                try:
                    _OPTIMIZED_STRAT_CACHE = json.loads(resolved.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    _OPTIMIZED_STRAT_CACHE = {}
            else:
                _OPTIMIZED_STRAT_CACHE = {}
        data = _OPTIMIZED_STRAT_CACHE
    else:
        if not resolved.is_file():
            return None
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    strategies = data.get("strategies", {})
    hero_map = strategies.get(hero.strip().lower(), {})
    if not isinstance(hero_map, dict) or not hero_map:
        return None
    rank_entry = hero_map.get(rank.strip().lower())
    if not isinstance(rank_entry, dict):
        # Fallback to first available rank for the hero.
        rank_entry = next((v for v in hero_map.values() if isinstance(v, dict)), None)
    if not isinstance(rank_entry, dict):
        return None
    best_cfg = rank_entry.get("best_config")
    return dict(best_cfg) if isinstance(best_cfg, dict) else None


def load_live_calibration_feedback(path: Path | None = None) -> dict[str, Any]:
    """Load optional live-telemetry calibration feedback (item score deltas & placement rates)."""
    resolved = path or DEFAULT_LIVE_FEEDBACK_PATH
    if not resolved.is_file():
        return {}
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}
