"""Full catalog and hero builder merging starter data with unlocked OCR dumps."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from backpack_brawl_bot.models.ability_parser import (
    ParsedItemAbilities,
    derive_star_tag_filter_and_bonus,
    parse_encyclopedia_item,
)
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    HeroDef,
    ItemDef,
    RecipeDef,
    StarOffset,
)
from backpack_brawl_bot.models.wikigg_loader import (
    WikiItem,
    load_wikigg_items,
    load_wikigg_recipes,
)

_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_STAT_TOKEN_RE = re.compile(
    r"^[+-]?\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?%?(?:\s*\(\d+(?:\.\d+)?/s\))?$"
)
_LEADING_FLOAT_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)")
_EVERY_SEC_RE = re.compile(r"every\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_HEAL_RE = re.compile(r"heal(?:\s+(?:for|another))?\s+(\d+(?:\.\d+)?)", re.IGNORECASE)
_GAIN_RE = re.compile(r"gain\s+\+?(\d+(?:\.\d+)?)", re.IGNORECASE)
_INFLICT_RE = re.compile(r"inflict\s+\+?(\d+(?:\.\d+)?)", re.IGNORECASE)

_RARITY_BASE_COST: dict[str, int] = {
    "common": 3,
    "uncommon": 4,
    "rare": 5,
    "epic": 7,
    "legendary": 9,
    "mythic": 11,
    "unique": 10,
    "relic": 10,
    "special": 6,
}

_RARITY_POWER_BONUS: dict[str, float] = {
    "common": 1.0,
    "uncommon": 2.0,
    "rare": 3.0,
    "epic": 5.0,
    "legendary": 7.5,
    "mythic": 10.0,
    "unique": 9.0,
    "relic": 9.5,
    "special": 5.0,
}

# Real crafting recipes (ing_a, ing_b, result_id, craft_bonus) registered when all 3 exist.
_KNOWN_RECIPES: tuple[tuple[str, str, str, float], ...] = (
    # Enoch (verified against live v8.1.0 gameplay)
    ("simple_sickle", "simple_sickle", "grim_scythe", 15.0),
    ("grim_scythe", "graveyard_soil", "duskreaver", 16.0),
    ("duskreaver", "weathered_skull", "soulharvester", 18.0),
    ("soulharvester", "werewolf_paw", "reaper_s_judgment", 20.0),
    ("harvest_pumpkin", "lantern", "jack_o_lantern", 14.0),
    ("jack_o_lantern", "black_cat", "cat_o_lantern", 16.0),
    ("jack_o_lantern", "broom", "scarecrow", 16.0),
    ("eyeball", "water_potion", "eyeball_vessel", 12.0),
    ("cemetery_sweeper", "hag_s_hat", "flying_broomstick", 16.0),
    ("broom", "graveyard_soil", "cemetery_sweeper", 14.0),
    ("candy_corn", "boo_bar", "trick_or_treat_bucket", 13.0),
    ("candy_corn", "harvest_skull", "cursed_candy", 14.0),
    ("cave_bat", "eyeball", "all_seeing_bat", 14.0),
    ("cave_bat", "ancient_soul", "haunted_bat", 14.0),
    # Ronan
    ("wooden_buckler", "tusk", "spiked_shield", 14.0),
    ("training_blade", "whetstone", "hooked_blade", 12.0),
    ("wooden_sword", "cactus", "jagged_blade", 14.0),
    ("jagged_blade", "iron_bar", "champion_s_ripper", 16.0),
    ("heater_shield", "cactus", "thornwall", 16.0),
    ("sturdy_targe", "leather_cloak", "heater_shield", 14.0),
    ("leather_armor", "cactus", "spinegrowth_breastplate", 15.0),
    ("cactus", "water_potion", "prickly_potion", 12.0),
    ("wooden_sword", "iron_bar", "knight_s_razor", 14.0),
    # Shared
    ("wooden_sword", "wooden_sword", "iron_sword", 12.0),
    ("iron_sword", "whetstone", "fine_sword", 14.0),
    ("leather_armor", "iron_bar", "chainmail", 14.0),
    ("dagger", "nightshade", "poison_dagger", 12.0),
    ("dagger", "fisherman_s_hook", "hooked_dagger", 12.0),
    ("apple", "nightshade", "poison_apple", 11.0),
    ("water_potion", "ginseng_root", "health_potion", 11.0),
    ("health_potion", "water_potion", "strong_health_potion", 14.0),
    ("banana", "water_potion", "endurance_potion", 11.0),
    ("water_potion", "nightshade", "poison_potion", 11.0),
    ("broom", "shovel", "double_ender", 12.0),
    ("wooden_stick", "rock", "wooden_club", 10.0),
    ("brown_rat", "mild_cheese", "muck_rat", 11.0),
    ("brown_rat", "watermelon", "ratomelon", 12.0),
    ("wooden_buckler", "wooden_buckler", "sturdy_targe", 13.0),
    ("leather_cap", "iron_bar", "bolstered_helmet", 13.0),
)


def _rect_cells(rows: int, cols: int) -> tuple[Coord, ...]:
    """Return a normalized rectangular cell footprint of size rows x cols."""
    return tuple(Coord(row=r, col=c) for r in range(rows) for c in range(cols))


def _stars(
    offsets: tuple[tuple[int, int], ...],
    tag_filter: tuple[str, ...],
    bonus: float,
) -> tuple[StarOffset, ...]:
    """Build a tuple of StarOffset entries sharing a tag filter and bonus."""
    return tuple(
        StarOffset(row=r, col=c, tag_filter=tag_filter, bonus=bonus)
        for r, c in offsets
    )


# Curated geometry, star webs, and canonical tags for Enoch's core kit and key Shared staples.
# Applied after merging starter + unlocked OCR data so exact shapes and synergy stars are locked in.
_CURATED_ITEM_OVERRIDES: dict[str, dict[str, Any]] = {
    # --- Enoch Scythe / Soul Weapons ---
    "simple_sickle": {
        "cells": _rect_cells(2, 1),
        "stars": _stars(((0, 1), (0, -1)), ("pumpkin", "magic", "food", "pet"), 2.0),
        "tags": ("weapon", "melee", "enoch", "curse"),
    },
    "harvest_skull": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("weapon", "enoch", "pumpkin"), 2.5),
        "tags": ("pumpkin", "magic", "curse", "enoch"),
    },
    "grim_scythe": {
        "cells": _rect_cells(3, 1),
        "stars": _stars(((0, 1), (1, 1), (2, 1)), ("enoch", "pumpkin", "magic", "food", "pet"), 2.5),
        "tags": ("weapon", "melee", "curse", "enoch"),
    },
    "duskreaver": {
        "cells": _rect_cells(3, 1),
        "stars": _stars(((0, 1), (1, 1), (2, 1), (0, -1)), ("enoch", "pumpkin", "magic", "pet"), 3.0),
        "tags": ("weapon", "melee", "curse", "enoch"),
    },
    "soulharvester": {
        "cells": (Coord(row=0, col=0), Coord(row=0, col=1), Coord(row=1, col=0), Coord(row=2, col=0)),
        "stars": _stars(
            ((1, 1), (2, 1), (0, -1), (1, -1)),
            ("enoch", "pumpkin", "magic", "pet", "food"),
            3.5,
        ),
        "tags": ("weapon", "melee", "magic", "curse", "enoch"),
    },
    # --- Enoch Pumpkins, Lanterns, Cats & Scarecrow ---
    "harvest_pumpkin": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("pumpkin", "food", "enoch", "weapon"), 2.0),
        "tags": ("pumpkin", "food", "enoch"),
    },
    "lantern": {
        "cells": _rect_cells(2, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 1), (1, -1)), ("pumpkin", "enoch", "weapon", "pet"), 2.5),
        "tags": ("fire", "magic", "enoch"),
    },
    "jack_o_lantern": {
        "cells": _rect_cells(2, 2),
        "stars": _stars(
            ((-1, 0), (-1, 1), (2, 0), (2, 1), (0, -1), (0, 2)),
            ("pumpkin", "enoch", "weapon", "pet", "food"),
            3.0,
        ),
        "tags": ("pumpkin", "fire", "curse", "enoch"),
    },
    "black_cat": {
        "cells": _rect_cells(2, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 1)), ("pumpkin", "pet", "enoch", "food"), 2.5),
        "tags": ("cat", "pet", "weapon", "curse", "enoch"),
    },
    "cat_o_lantern": {
        "cells": _rect_cells(2, 2),
        "stars": _stars(
            ((-1, 0), (-1, 1), (2, 0), (2, 1), (0, -1), (1, 2)),
            ("pumpkin", "cat", "pet", "enoch", "weapon"),
            3.5,
        ),
        "tags": ("pumpkin", "cat", "pet", "fire", "curse", "enoch"),
    },
    "pumpkin_patch": {
        "cells": _rect_cells(2, 2),
        "stars": (),
        "tags": ("bag", "pumpkin", "food", "enoch"),
        "is_bag": True,
        "bag_bonus_tags": ("pumpkin", "food", "enoch"),
        "bag_bonus_value": 2.0,
    },
    "bag_of_lost_souls": {
        "cells": _rect_cells(2, 2),
        "stars": (),
        "tags": ("bag", "magic", "enoch"),
        "is_bag": True,
        "bag_bonus_tags": ("enoch", "weapon", "magic", "pet"),
        "bag_bonus_value": 2.0,
    },
    "scarecrow": {
        "cells": _rect_cells(2, 2),
        "stars": _stars(
            ((-1, 0), (-1, 1), (0, -1), (1, -1), (0, 2), (1, 2)),
            ("pumpkin", "enoch", "pet", "weapon", "food"),
            3.5,
        ),
        "tags": ("pumpkin", "curse", "enoch"),
    },
    # --- Enoch Souls, Bats, Masks & Brooms ---
    "ancient_soul": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("weapon", "enoch", "magic", "pumpkin"), 3.0),
        "tags": ("weapon", "magic", "curse", "enoch"),
    },
    "cave_bat": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1)), ("pet", "enoch", "weapon"), 2.0),
        "tags": ("weapon", "pet", "vampire"),
    },
    "haunted_bat": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("pet", "enoch", "pumpkin", "weapon"), 3.0),
        "tags": ("pumpkin", "weapon", "pet", "curse", "enoch"),
    },
    "all_seeing_bat": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("pet", "enoch", "weapon", "magic"), 3.0),
        "tags": ("weapon", "pet", "curse", "enoch"),
    },
    "bat_visor": {
        "cells": _rect_cells(1, 2),
        "stars": _stars(((1, 0), (1, 1)), ("pet", "enoch", "weapon"), 2.5),
        "tags": ("armor", "pet", "enoch"),
    },
    "bloodsucker_s_visage": {
        "cells": _rect_cells(1, 2),
        "stars": _stars(((1, 0), (1, 1), (-1, 0), (-1, 1)), ("pet", "enoch", "weapon", "vampire"), 3.0),
        "tags": ("armor", "pet", "vampire", "enoch"),
    },
    "rebirth_mask": {
        "cells": _rect_cells(1, 2),
        "stars": _stars(((1, 0), (1, 1)), ("enoch", "magic", "pumpkin", "weapon"), 2.5),
        "tags": ("armor", "magic", "curse", "enoch"),
    },
    "flying_broomstick": {
        "cells": _rect_cells(3, 1),
        "stars": _stars(((0, 1), (1, 1), (2, 1)), ("pet", "enoch", "magic", "pumpkin"), 3.0),
        "tags": ("weapon", "melee", "pet", "curse", "enoch"),
    },
    "cemetery_sweeper": {
        "cells": _rect_cells(3, 1),
        "stars": _stars(((0, 1), (1, 1), (0, -1)), ("enoch", "pumpkin", "magic", "food"), 2.5),
        "tags": ("weapon", "melee", "curse", "enoch"),
    },
    # --- Enoch Utility, Web, Soil, Treats & Candy ---
    "spiderweb": {
        "cells": _rect_cells(2, 2),
        "stars": _stars(((-1, 0), (-1, 1), (2, 0), (2, 1)), ("pet", "enoch", "weapon"), 2.5),
        "tags": ("pet", "curse", "enoch"),
    },
    "graveyard_soil": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("pumpkin", "enoch", "food", "nature"), 2.5),
        "tags": ("nature", "curse", "enoch"),
    },
    "eyeball": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1)), ("enoch", "pet", "weapon", "magic"), 2.0),
        "tags": ("magic", "curse", "enoch"),
    },
    "candy_corn": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1)), ("food", "treat", "enoch"), 2.0),
        "tags": ("food", "treat", "curse", "enoch"),
    },
    "boo_bar": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1)), ("food", "treat", "enoch"), 2.0),
        "tags": ("food", "treat", "enoch"),
    },
    "trick_or_treat_bucket": {
        "cells": _rect_cells(2, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 1), (1, -1)), ("food", "treat", "enoch"), 2.5),
        "tags": ("food", "treat", "enoch"),
    },
    "cursed_candy": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("food", "treat", "enoch", "weapon"), 3.0),
        "tags": ("food", "treat", "curse", "enoch"),
    },
    "jelly_jar": {
        "cells": _rect_cells(2, 1),
        "stars": _stars(((0, 1), (0, -1)), ("food", "jelly_bean", "enoch"), 2.5),
        "tags": ("food", "jelly_bean", "enoch"),
    },
    # --- Shared Staples ---
    "wooden_buckler": {
        "cells": _rect_cells(2, 2),
        "stars": (),
        "tags": ("armor", "shield"),
    },
    "spiked_shield": {
        "cells": _rect_cells(2, 2),
        "stars": _stars(((0, 2), (1, 2)), ("armor", "thorns", "weapon"), 2.5),
        "tags": ("armor", "shield", "thorns"),
    },
    "leather_armor": {
        "cells": _rect_cells(2, 2),
        "stars": _stars(((-1, 0), (-1, 1)), ("armor", "shield", "weapon"), 2.0),
        "tags": ("armor",),
    },
    "chainmail": {
        "cells": _rect_cells(2, 2),
        "stars": _stars(((-1, 0), (-1, 1), (2, 0), (2, 1)), ("armor", "shield", "weapon"), 2.5),
        "tags": ("armor",),
    },
    "plate_armor": {
        "cells": _rect_cells(2, 2),
        "stars": _stars(((-1, 0), (-1, 1), (2, 0), (2, 1)), ("armor", "shield", "weapon"), 3.0),
        "tags": ("armor",),
    },
    "gem_studded_forgeplate": {
        "cells": _rect_cells(2, 2),
        "stars": _stars(((-1, 0), (-1, 1), (2, 0), (2, 1)), ("armor", "shield", "weapon"), 3.0),
        "tags": ("armor",),
    },
    "whetstone": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("weapon",), 2.5),
        "tags": ("accessory", "craft"),
    },
    "cactus": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1)), ("armor", "shield", "thorns", "nature"), 2.0),
        "tags": ("nature", "thorns", "ronan"),
    },
    "banana": {
        "cells": _rect_cells(1, 2),
        "stars": _stars(((1, 0), (1, 1)), ("food", "weapon"), 2.0),
        "tags": ("food",),
    },
    "clover": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("weapon", "food", "nature", "pet"), 2.0),
        "tags": ("nature", "accessory"),
    },
    "lucky_clover": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (0, -1), (1, 0), (-1, 0)), ("weapon", "food", "nature", "pet"), 2.0),
        "tags": ("nature", "accessory"),
    },
    "health_potion": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (1, 0)), ("potion", "food", "armor"), 2.0),
        "tags": ("potion",),
    },
    "stamina_potion": {
        "cells": _rect_cells(1, 1),
        "stars": _stars(((0, 1), (1, 0)), ("weapon", "potion"), 2.5),
        "tags": ("potion", "food"),
    },
}


def slugify_name(name: str) -> str:
    """Convert a display name into a lowercase underscore item/hero identifier."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _parse_sum_float(value: str | None, default: float = 0.0) -> float:
    """Parse values like '105+10', '5.5 +0.5', '0+10', or '120' into their float sum."""
    if not value:
        return default
    cleaned = value.replace(" ", "").strip()
    if not cleaned:
        return default
    parts = cleaned.split("+")
    total = 0.0
    parsed_any = False
    for part in parts:
        if not part:
            continue
        try:
            total += float(part)
            parsed_any = True
        except ValueError:
            return default
    return total if parsed_any else default


def _parse_rate(value: str | None, default: float = 1.0) -> float:
    """Parse stamina regen rates like '1.15/s' into a float."""
    if not value:
        return default
    cleaned = value.lower().replace("/s", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return default


def _parse_percent(value: str | None, default: float = 0.0) -> float:
    """Parse percentage strings like '+60%', '20%', '80%' into a decimal fraction."""
    if not value:
        return default
    cleaned = value.strip().lstrip("+")
    is_pct = cleaned.endswith("%")
    if is_pct:
        cleaned = cleaned[:-1].strip()
    try:
        num = float(cleaned)
    except ValueError:
        return default
    return num / 100.0 if is_pct or abs(num) > 2.0 else num


def _parse_stamina_cost(value: str | None, default: float = 0.0) -> float:
    """Parse stamina cost tokens like '1.27 (0.51/s)', '1 (0.5/s)', or '0'."""
    if not value:
        return default
    match = _LEADING_FLOAT_RE.match(value.strip())
    if not match:
        return default
    try:
        return max(0.0, float(match.group(1)))
    except ValueError:
        return default


def _parse_damage_range(value: str | None) -> tuple[float, float]:
    """Parse damage strings like '6-8' or '10' into (damage_min, damage_max)."""
    if not value:
        return 0.0, 0.0
    cleaned = value.strip().replace("%", "")
    if "-" in cleaned:
        parts = cleaned.split("-", 1)
        try:
            lo = float(parts[0].strip())
            hi = float(parts[1].strip())
            return min(lo, hi), max(lo, hi)
        except ValueError:
            return 0.0, 0.0
    try:
        val = float(cleaned)
        return val, val
    except ValueError:
        return 0.0, 0.0


def _collect_stat_tokens(
    raw_ocr: list[str],
    start_idx: int,
    count: int,
    max_scan: int = 8,
) -> list[str]:
    """Collect `count` stat-like tokens starting at `start_idx`, skipping stray OCR glyphs."""
    found: list[str] = []
    end_idx = min(len(raw_ocr), start_idx + max_scan)
    for idx in range(start_idx, end_idx):
        tok = raw_ocr[idx].strip()
        lower = tok.lower()
        if lower in (
            "damage",
            "accuracy",
            "stamina cost",
            "cooldown",
            "critical chance",
            "critical damage",
            "level bonus",
            "next level",
        ) or lower.startswith(("on ", "every ", "start ", "when ")):
            break
        if _STAT_TOKEN_RE.match(tok):
            found.append(tok)
            if len(found) == count:
                break
    return found


def _parse_hero_raw_ocr_tail(raw_ocr: list[str]) -> tuple[float | None, int | None, float | None]:
    """Extract (sale_chance, lives, xp_bonus) from hero raw_ocr to avoid 2-col shift bugs."""
    lower_ocr = [tok.strip().lower() for tok in raw_ocr]
    sale_chance: float | None = None
    lives: int | None = None
    xp_bonus: float | None = None

    if "sale chance" not in lower_ocr:
        return sale_chance, lives, xp_bonus

    idx = lower_ocr.index("sale chance")
    headers: list[str] = ["sale_chance"]
    cursor = idx + 1
    while cursor < len(lower_ocr) and lower_ocr[cursor] in ("lives", "xp bonus"):
        headers.append(lower_ocr[cursor].replace(" ", "_"))
        cursor += 1

    values = _collect_stat_tokens(raw_ocr, cursor, len(headers), max_scan=6)
    for header, val in zip(headers, values, strict=False):
        if header == "sale_chance":
            sale_chance = _parse_percent(val, default=0.10)
        elif header == "lives":
            try:
                lives = int(float(val.rstrip("%")))
            except ValueError:
                lives = None
        elif header == "xp_bonus":
            xp_bonus = _parse_percent(val, default=0.0)
    return sale_chance, lives, xp_bonus


def load_heroes(heroes_path: Path | None = None) -> dict[str, HeroDef]:
    """Load all playable heroes from `data/unlocked_heroes.json` keyed by lowercase hero id."""
    repo_root = Path(__file__).resolve().parents[3]
    resolved_path = heroes_path or (repo_root / "data" / "unlocked_heroes.json")
    raw_entries: list[dict[str, Any]] = json.loads(resolved_path.read_text(encoding="utf-8"))

    heroes: dict[str, HeroDef] = {}
    for entry in raw_entries:
        name = str(entry["name"])
        hero_id = slugify_name(name)
        stats: dict[str, Any] = entry.get("stats") or {}
        raw_ocr: list[str] = [str(x) for x in (entry.get("raw_ocr") or [])]

        ocr_sale, ocr_lives, ocr_xp = _parse_hero_raw_ocr_tail(raw_ocr)

        sale_chance = (
            ocr_sale
            if ocr_sale is not None
            else _parse_percent(stats.get("sale_chance"), default=0.10)
        )
        if ocr_lives is not None:
            lives = ocr_lives
        elif stats.get("lives") is not None:
            lives = int(_parse_sum_float(str(stats["lives"]), default=5.0))
        else:
            lives = 5

        xp_bonus = (
            ocr_xp
            if ocr_xp is not None
            else _parse_percent(stats.get("xp_bonus"), default=0.0)
        )

        heroes[hero_id] = HeroDef(
            id=hero_id,
            name=name,
            owned=bool(entry.get("owned", True)),
            rating=int(entry.get("rating") or 0),
            level=int(entry.get("level") or 1),
            title=str(entry.get("title") or ""),
            health=_parse_sum_float(stats.get("health"), default=100.0),
            armor=_parse_sum_float(stats.get("armor"), default=0.0),
            stamina=_parse_sum_float(stats.get("stamina"), default=5.0),
            stamina_regen=_parse_rate(stats.get("stamina_regen"), default=1.0),
            crit_damage=_parse_percent(stats.get("critical_damage"), default=0.5),
            start_of_combat_bonus=_parse_sum_float(stats.get("start_of_combat"), default=0.0),
            sale_chance=sale_chance,
            lives=lives,
            xp_bonus=xp_bonus,
        )
    return heroes


def _parse_item_combat_stats(entry: dict[str, Any]) -> dict[str, float]:
    """Parse combat stats from `raw_ocr` first, falling back to `stats` only if headers missing."""
    raw_ocr = [str(tok).strip() for tok in (entry.get("raw_ocr") or [])]
    lower_ocr = [tok.lower() for tok in raw_ocr]
    effects = [str(line) for line in (entry.get("effects") or [])]

    dmg_min = 0.0
    dmg_max = 0.0
    accuracy = 1.0
    stamina_cost = 0.0
    cooldown = 0.0
    crit_chance = 0.05
    crit_damage = 0.5

    parsed_dmg_block = False
    parsed_cd_block = False

    # 1. Parse 3-column Damage / Accuracy / Stamina cost block from raw_ocr.
    for idx in range(len(lower_ocr) - 2):
        if lower_ocr[idx : idx + 3] == ["damage", "accuracy", "stamina cost"]:
            vals = _collect_stat_tokens(raw_ocr, idx + 3, 3)
            if len(vals) >= 1:
                dmg_min, dmg_max = _parse_damage_range(vals[0])
            if len(vals) >= 2:
                accuracy = _parse_percent(vals[1], default=1.0)
            if len(vals) >= 3:
                stamina_cost = _parse_stamina_cost(vals[2], default=0.0)
            parsed_dmg_block = True
            break

    # 2. Parse 3-column Cooldown / Critical Chance / Critical Damage block, or standalone Cooldown.
    for idx in range(len(lower_ocr)):
        if lower_ocr[idx] == "cooldown":
            if (
                idx + 2 < len(lower_ocr)
                and lower_ocr[idx + 1] == "critical chance"
                and lower_ocr[idx + 2] == "critical damage"
            ):
                vals = _collect_stat_tokens(raw_ocr, idx + 3, 3)
                if len(vals) >= 1:
                    cooldown = _parse_sum_float(vals[0], default=0.0)
                if len(vals) >= 2:
                    crit_chance = _parse_percent(vals[1], default=0.05)
                if len(vals) >= 3:
                    crit_damage = _parse_percent(vals[2], default=0.5)
                parsed_cd_block = True
            else:
                vals = _collect_stat_tokens(raw_ocr, idx + 1, 1, max_scan=4)
                if vals:
                    cooldown = _parse_sum_float(vals[0], default=0.0)
                    parsed_cd_block = True
            break

    # 3. Fallback to `stats` dict ONLY if headers were missing from raw_ocr.
    stats_dict: dict[str, Any] = entry.get("stats") or {}
    if not parsed_dmg_block and stats_dict:
        raw_dmg = stats_dict.get("damage")
        raw_acc = stats_dict.get("accuracy")
        raw_stam = stats_dict.get("stamina_cost")
        if raw_dmg:
            dmg_min, dmg_max = _parse_damage_range(str(raw_dmg))
        # Guard against the known 3-column shift bug where accuracy/stamina equal damage.
        if raw_acc and str(raw_acc) != str(raw_dmg):
            accuracy = _parse_percent(str(raw_acc), default=1.0)
        if raw_stam and str(raw_stam) != str(raw_dmg):
            stamina_cost = _parse_stamina_cost(str(raw_stam), default=0.0)

    if not parsed_cd_block and stats_dict:
        raw_cd = stats_dict.get("cooldown")
        raw_cc = stats_dict.get("crit_chance")
        raw_cdmg = stats_dict.get("crit_damage")
        if raw_cd:
            cooldown = _parse_sum_float(str(raw_cd), default=0.0)
        if raw_cc and str(raw_cc) != str(raw_cd):
            crit_chance = _parse_percent(str(raw_cc), default=0.05)
        if raw_cdmg and str(raw_cdmg) != str(raw_cd):
            crit_damage = _parse_percent(str(raw_cdmg), default=0.5)

    # 4. Periodic non-weapon items ("Every X seconds:").
    if cooldown <= 0.0:
        for line in effects:
            match = _EVERY_SEC_RE.search(line)
            if match:
                cooldown = float(match.group(1))
                break

    return {
        "damage_min": dmg_min,
        "damage_max": dmg_max,
        "accuracy": min(max(accuracy, 0.0), 1.5),
        "stamina_cost": max(stamina_cost, 0.0),
        "cooldown": max(cooldown, 0.0),
        "crit_chance": min(max(crit_chance, 0.0), 1.0),
        "crit_damage": max(crit_damage, 0.0),
    }


def _extract_tags(entry: dict[str, Any], combat: dict[str, float]) -> tuple[str, ...]:
    """Extract normalized tags from raw_ocr tag lines plus item metadata."""
    tags: list[str] = []
    seen: set[str] = set()

    def _add(tag: str) -> None:
        norm = slugify_name(tag)
        if norm and norm not in seen and len(norm) >= 2:
            seen.add(norm)
            tags.append(norm)

    raw_ocr = [str(tok).strip() for tok in (entry.get("raw_ocr") or [])]
    for idx, tok in enumerate(raw_ocr):
        if tok.lower().startswith("level ") and idx + 1 < len(raw_ocr):
            next_tok = raw_ocr[idx + 1]
            # Tag lines in raw_ocr look like "Bee,", "Weapon, Melee", "Honey,"
            if "," in next_tok and not next_tok.lower().startswith(("on ", "every ", "start ", "when ")):
                for part in next_tok.split(","):
                    part_clean = part.strip()
                    if part_clean and part_clean.replace(" ", "").isalpha():
                        _add(part_clean)
            break

    name_lower = str(entry.get("name") or "").lower()
    hero = str(entry.get("hero") or "Shared")
    if entry.get("is_bag"):
        _add("bag")
    if combat["damage_max"] > 0.0:
        _add("weapon")

    keyword_tags: tuple[tuple[tuple[str, ...], str], ...] = (
        (("sword", "blade", "axe", "dagger", "knife", "scythe", "sickle", "hammer", "club", "lance", "spear", "broom"), "melee"),
        (("bow", "crossbow", "quiver", "dart", "sling"), "ranged"),
        (("shield", "buckler", "targe", "aegis", "wall"), "shield"),
        (("armor", "helmet", "cap", "hat", "cloak", "boots", "chainmail", "breastplate", "robe", "visor", "mask"), "armor"),
        (("potion", "elixir", "brew", "flask"), "potion"),
        (("apple", "banana", "carrot", "cheese", "sausage", "honey", "candy", "sweet", "pumpkin", "melon", "berry", "stew", "cookie"), "food"),
        (("wand", "staff", "book", "crystal", "soul", "mana", "essence", "arcane", "magic"), "magic"),
        (("bee", "fly", "rat", "bat", "cat", "spider", "widow", "worm", "slug", "fish", "shark", "tuna", "cod", "carp", "guppy"), "pet"),
        (("herb", "flower", "rose", "clover", "root", "cactus", "cactrio", "seed", "mushroom", "nightshade", "agaric"), "nature"),
        (("thorn", "cactus", "cactrio", "spiked", "prickly", "spine", "bramble"), "thorns"),
        (("fire", "flame", "torch", "lava", "blazing", "pyre", "lantern"), "fire"),
    )
    for keywords, tag in keyword_tags:
        if any(kw in name_lower for kw in keywords):
            _add(tag)

    if hero != "Shared":
        _add(hero.lower())

    if not tags:
        _add("accessory")

    return tuple(tags)


def _extract_effects(entry: dict[str, Any], tags: tuple[str, ...]) -> dict[str, float]:
    """Infer defensive and status-effect magnitudes from OCR effect text and item flavor."""
    name_lower = str(entry.get("name") or "").lower()
    hero_lower = str(entry.get("hero") or "").lower()
    effects = [str(line) for line in (entry.get("effects") or [])]

    # Stop before "Level Bonus" so base stats are not double-counted.
    base_lines: list[str] = []
    for line in effects:
        if line.strip().lower() == "level bonus":
            break
        base_lines.append(line)
    joined = " ".join(base_lines)

    armor_gain = 0.0
    thorns_gain = 0.0
    heal_amount = 0.0
    poison_apply = 0.0
    burn_apply = 0.0
    curse_apply = 0.0
    bleed_apply = 0.0
    lifesteal_gain = 0.0

    for m in _HEAL_RE.finditer(joined):
        heal_amount += float(m.group(1))

    gains = [float(m.group(1)) for m in _GAIN_RE.finditer(joined)]
    inflicts = [float(m.group(1)) for m in _INFLICT_RE.finditer(joined)]
    total_gain = sum(gains)
    total_inflict = sum(inflicts)

    if "thorns" in tags or any(k in name_lower for k in ("thorn", "cactus", "cactrio", "spiked", "prickly", "spine", "bramble")):
        thorns_gain += max(total_gain, 2.0)
    if "armor" in tags or "shield" in tags or any(k in name_lower for k in ("armor", "shield", "buckler", "helmet", "chainmail", "breastplate", "targe", "aegis")):
        armor_gain += max(total_gain, 4.0)
    if any(k in name_lower for k in ("vampire", "blood", "bat", "leech")):
        lifesteal_gain += max(total_gain * 0.5, 1.0)
    if "food" in tags and heal_amount == 0.0 and total_gain > 0.0:
        heal_amount += total_gain

    if total_inflict > 0.0:
        if any(k in name_lower for k in ("poison", "venom", "plague", "botulinum", "nightshade", "spider", "widow", "stinkbug", "foul", "agaric")):
            poison_apply += total_inflict
        elif "fire" in tags or any(k in name_lower for k in ("fire", "flame", "torch", "lava", "blazing", "pyre", "burn", "sun")):
            burn_apply += total_inflict
        elif any(k in name_lower for k in ("bleed", "fanged", "hooked", "jagged", "ripper", "razor", "teeth", "tusk", "lance")):
            bleed_apply += total_inflict
        elif hero_lower == "enoch" or any(k in name_lower for k in ("curse", "skull", "soul", "scythe", "haunted", "dusk", "spectral", "boo", "eyeball")):
            curse_apply += total_inflict
        elif hero_lower == "buzz" or hero_lower == "mycella":
            poison_apply += total_inflict
        elif hero_lower == "chana":
            burn_apply += total_inflict
        elif hero_lower == "ronan":
            bleed_apply += total_inflict
        else:
            poison_apply += total_inflict * 0.5

    return {
        "armor_gain": armor_gain,
        "thorns_gain": thorns_gain,
        "heal_amount": heal_amount,
        "poison_apply": poison_apply,
        "burn_apply": burn_apply,
        "curse_apply": curse_apply,
        "bleed_apply": bleed_apply,
        "lifesteal_gain": lifesteal_gain,
    }


def _infer_cells(entry: dict[str, Any], tags: tuple[str, ...]) -> tuple[Coord, ...]:
    """Infer a realistic backpack footprint for an unlocked catalog item."""
    name_lower = str(entry.get("name") or "").lower()
    is_bag = bool(entry.get("is_bag"))

    if is_bag:
        if any(k in name_lower for k in ("fanny", "pouch", "sash", "quiver")):
            return (Coord(row=0, col=0), Coord(row=0, col=1))
        if any(k in name_lower for k in ("satchel", "belt")):
            return (Coord(row=0, col=0), Coord(row=0, col=1), Coord(row=1, col=0))
        return (
            Coord(row=0, col=0),
            Coord(row=0, col=1),
            Coord(row=1, col=0),
            Coord(row=1, col=1),
        )

    # 2x2 large items
    if any(
        k in name_lower
        for k in (
            "shield",
            "buckler",
            "aegis",
            "targe",
            "thornwall",
            "armor",
            "chainmail",
            "breastplate",
            "cauldron",
            "pumpkin patch",
            "weapons rack",
            "scarecrow",
            "golem",
        )
    ):
        return (
            Coord(row=0, col=0),
            Coord(row=0, col=1),
            Coord(row=1, col=0),
            Coord(row=1, col=1),
        )

    # 3x1 long weapons
    if any(
        k in name_lower
        for k in (
            "scythe",
            "soulharvester",
            "duskreaver",
            "bow",
            "lance",
            "staff",
            "broom",
            "sweeper",
            "harpoon",
            "shovel",
            "double ender",
            "twinmaw",
        )
    ):
        return (Coord(row=0, col=0), Coord(row=1, col=0), Coord(row=2, col=0))

    # 2x1 medium items (weapons, helmets, robes, cloaks, lanterns, buckets)
    if (
        "weapon" in tags
        and not any(k in name_lower for k in ("dagger", "knife", "bee", "fly", "rat", "bat", "worm", "fang", "teeth", "tusk", "claw", "rock"))
    ) or any(
        k in name_lower
        for k in ("helmet", "cap", "hat", "robe", "cloak", "boots", "lantern", "bucket", "book", "visor", "mask", "cowl")
    ):
        return (Coord(row=0, col=0), Coord(row=1, col=0))

    # Default 1x1 compact item (food, potions, herbs, gems, pets, daggers, accessories)
    return (Coord(row=0, col=0),)


def _infer_stars(
    entry: dict[str, Any],
    tags: tuple[str, ...],
    cells: tuple[Coord, ...],
) -> tuple[StarOffset, ...]:
    """Infer sensible star synergy offsets for items with cross-item interactions."""
    if entry.get("is_bag"):
        return ()

    hero = str(entry.get("hero") or "Shared")
    rarity = str(entry.get("rarity") or "common").lower()
    bonus = 2.0 if rarity in ("common", "uncommon") else (2.5 if rarity == "rare" else 3.0)
    max_r = max(c.row for c in cells)

    if hero == "Enoch":
        if any(t in tags for t in ("food", "magic", "accessory")) or "lantern" in str(entry.get("name", "")).lower():
            return (
                StarOffset(row=0, col=1, tag_filter=("enoch", "weapon", "food"), bonus=bonus),
                StarOffset(row=0, col=-1, tag_filter=("enoch", "weapon", "food"), bonus=bonus),
            )
        if "weapon" in tags:
            return (StarOffset(row=0, col=1, tag_filter=("enoch", "magic", "food"), bonus=bonus),)

    if hero == "Ronan":
        if "armor" in tags or "shield" in tags or "thorns" in tags:
            return (StarOffset(row=0, col=1, tag_filter=("armor", "weapon", "thorns"), bonus=bonus),)
        if "weapon" in tags:
            return (StarOffset(row=0, col=1, tag_filter=("armor", "weapon"), bonus=bonus),)

    if "bee" in tags or "nature" in tags or "food" in tags:
        return (StarOffset(row=0, col=1, tag_filter=("food", "nature", "pet"), bonus=bonus * 0.8),)

    if "weapon" in tags and max_r >= 1:
        return (StarOffset(row=0, col=1, tag_filter=("weapon", "accessory"), bonus=bonus * 0.8),)

    return ()


def _infer_base_power(
    rarity: str,
    cost: int,
    combat: dict[str, float],
    effects: dict[str, float],
    is_bag: bool,
) -> float:
    """Compute a consistent base_power score on the ~1.0..24.0 scale."""
    if is_bag:
        return 1.0

    avg_dmg = 0.5 * (combat["damage_min"] + combat["damage_max"])
    cd = combat["cooldown"] if combat["cooldown"] > 0.0 else 4.0
    crit_mult = 1.0 + combat["crit_chance"] * combat["crit_damage"]
    dps = (avg_dmg * combat["accuracy"] * crit_mult) / cd if avg_dmg > 0.0 else 0.0

    effect_score = (
        effects["armor_gain"] * 0.25
        + effects["thorns_gain"] * 0.5
        + effects["heal_amount"] * 0.3
        + effects["poison_apply"] * 0.8
        + effects["burn_apply"] * 0.8
        + effects["curse_apply"] * 0.9
        + effects["bleed_apply"] * 0.7
        + effects["lifesteal_gain"] * 0.9
    )

    rarity_bonus = _RARITY_POWER_BONUS.get(rarity, 1.5)
    raw_power = rarity_bonus + dps * 1.4 + effect_score + cost * 0.25
    return round(max(1.5, min(raw_power, 26.0)), 2)


def _build_item_from_unlocked(entry: dict[str, Any], item_id: str) -> ItemDef:
    """Convert one raw entry from `unlocked_catalog.json` into an `ItemDef`."""
    name = str(entry["name"])
    hero = str(entry.get("hero") or "Shared")
    rarity = str(entry.get("rarity") or "common").lower()
    is_bag = bool(entry.get("is_bag", False))
    raw_cost = entry.get("cost")
    cost = int(raw_cost) if isinstance(raw_cost, int) and raw_cost >= 0 else _RARITY_BASE_COST.get(rarity, 4)
    sell_value = max(1, cost // 2)

    combat = _parse_item_combat_stats(entry)
    tags = _extract_tags(entry, combat)
    effects = _extract_effects(entry, tags)
    cells = _infer_cells(entry, tags)
    stars = _infer_stars(entry, tags, cells)
    base_power = _infer_base_power(rarity, cost, combat, effects, is_bag)

    bag_bonus_tags: tuple[str, ...] = ()
    bag_bonus_value = 0.0
    if is_bag:
        if hero != "Shared":
            bag_bonus_tags = (hero.lower(), "weapon", "armor")
            bag_bonus_value = 1.5
        else:
            bag_bonus_tags = ("weapon", "armor", "food")
            bag_bonus_value = 1.0

    return ItemDef(
        id=item_id,
        name=name,
        cost=cost,
        sell_value=sell_value,
        rarity=rarity,
        tags=tags,
        cells=cells,
        stars=stars,
        base_power=base_power,
        is_bag=is_bag,
        bag_bonus_tags=bag_bonus_tags,
        bag_bonus_value=bag_bonus_value,
        hero=hero,
        stamina_cost=combat["stamina_cost"],
        cooldown=combat["cooldown"],
        damage_min=combat["damage_min"],
        damage_max=combat["damage_max"],
        accuracy=combat["accuracy"],
        crit_chance=combat["crit_chance"],
        crit_damage=combat["crit_damage"],
        armor_gain=effects["armor_gain"],
        thorns_gain=effects["thorns_gain"],
        heal_amount=effects["heal_amount"],
        poison_apply=effects["poison_apply"],
        burn_apply=effects["burn_apply"],
        curse_apply=effects["curse_apply"],
        bleed_apply=effects["bleed_apply"],
        lifesteal_gain=effects["lifesteal_gain"],
    )


def _extract_wikigg_tags(wiki_item: WikiItem) -> tuple[str, ...]:
    """Derive normalized lowercase tags from a `WikiItem`'s Cargo types and hero."""
    tags: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        norm = slugify_name(raw)
        if norm and norm not in seen and len(norm) >= 2:
            seen.add(norm)
            tags.append(norm)

    for raw_type in wiki_item.types:
        _add(raw_type)
        for token in raw_type.split():
            _add(token)

    if wiki_item.damage_max and wiki_item.damage_max > 0.0:
        _add("weapon")

    if wiki_item.hero and wiki_item.hero != "Shared":
        _add(wiki_item.hero)

    if not tags:
        _add("accessory")

    return tuple(tags)


def _build_item_from_wikigg(
    wiki_item: WikiItem,
    *,
    apply_wiki_geometry: bool = True,
) -> ItemDef:
    """Convert one `WikiItem` from `data/wikigg_items.json` into an `ItemDef`."""
    rarity = (wiki_item.rarity or "common").lower()
    is_bag = any("bag" in t.lower() for t in wiki_item.types)
    cost = wiki_item.cost if wiki_item.cost > 0 else _RARITY_BASE_COST.get(rarity, 4)
    sell_value = max(1, (cost + 1) // 2)

    combat = {
        "damage_min": max(0.0, float(wiki_item.damage_min or 0.0)),
        "damage_max": max(0.0, float(wiki_item.damage_max or 0.0)),
        "accuracy": min(
            max((wiki_item.accuracy / 100.0) if wiki_item.accuracy is not None else 1.0, 0.0),
            1.5,
        ),
        "stamina_cost": max(0.0, float(wiki_item.stamina_cost or 0.0)),
        "cooldown": max(0.0, float(wiki_item.cooldown or 0.0)),
        "crit_chance": min(
            max((wiki_item.crit_chance / 100.0) if wiki_item.crit_chance is not None else 0.05, 0.0),
            1.0,
        ),
        "crit_damage": max(
            (wiki_item.crit_damage / 100.0) if wiki_item.crit_damage is not None else 0.5,
            0.0,
        ),
    }

    tags = _extract_wikigg_tags(wiki_item)
    ability_lines = [
        f"{ab.trigger}: {' '.join(ab.effects)}" if ab.trigger else " ".join(ab.effects)
        for ab in wiki_item.abilities
    ]
    synthetic_entry: dict[str, Any] = {
        "name": wiki_item.name,
        "hero": wiki_item.hero,
        "is_bag": is_bag,
        "effects": ability_lines,
    }
    effects = _extract_effects(synthetic_entry, tags)

    if apply_wiki_geometry and wiki_item.cells:
        cells = tuple(Coord(row=r, col=c) for r, c in wiki_item.cells)
    else:
        cells = _infer_cells(synthetic_entry, tags)

    if apply_wiki_geometry and wiki_item.stars:
        stars = tuple(StarOffset(row=r, col=c, tag_filter=(), bonus=2.0) for r, c in wiki_item.stars)
    else:
        stars = ()

    base_power = _infer_base_power(rarity, cost, combat, effects, is_bag)

    bag_bonus_tags: tuple[str, ...] = ()
    bag_bonus_value = 0.0
    if is_bag:
        if wiki_item.hero != "Shared":
            bag_bonus_tags = (slugify_name(wiki_item.hero), "weapon", "armor")
            bag_bonus_value = 1.5
        else:
            bag_bonus_tags = ("weapon", "armor", "food")
            bag_bonus_value = 1.0

    return ItemDef(
        id=wiki_item.id,
        name=wiki_item.name,
        cost=cost,
        sell_value=sell_value,
        rarity=rarity,
        tags=tags,
        cells=cells,
        stars=stars,
        base_power=base_power,
        is_bag=is_bag,
        bag_bonus_tags=bag_bonus_tags,
        bag_bonus_value=bag_bonus_value,
        hero=wiki_item.hero,
        stamina_cost=combat["stamina_cost"],
        cooldown=combat["cooldown"],
        damage_min=combat["damage_min"],
        damage_max=combat["damage_max"],
        accuracy=combat["accuracy"],
        crit_chance=combat["crit_chance"],
        crit_damage=combat["crit_damage"],
        armor_gain=effects["armor_gain"],
        thorns_gain=effects["thorns_gain"],
        heal_amount=effects["heal_amount"],
        poison_apply=effects["poison_apply"],
        burn_apply=effects["burn_apply"],
        curse_apply=effects["curse_apply"],
        bleed_apply=effects["bleed_apply"],
        lifesteal_gain=effects["lifesteal_gain"],
    )


_OCR_JUNK_UNLOCKED_SLUGS: frozenset[str] = frozenset(
    {
        "leve",
        "locked",
        "locked_rity",
        "ked",
        "ndiscovered",
        "ian",
        "1an",
        "d_po",
        "unknown",
        "unknown_item",
        "chana",
        "enoch",
        "ronan",
        "nymphedora",
        "pepper",
        "zahir",
        "buzz",
        "skara",
        "mycella",
        "tink",
        "morrow",
        "celeste",
        "sage",
        "dorf",
        "harkon",
        "hob_gang",
        "maximus",
    }
)


def _build_official_hero_map(official_payload: dict[str, Any]) -> dict[str, str]:
    """Map hero-exclusive item IDs from `official_encyclopedia.json['heroes']` to display hero names."""
    heroes_block = official_payload.get("heroes")
    if not isinstance(heroes_block, dict):
        return {}
    owners_by_item: dict[str, set[str]] = {}
    display_by_key: dict[str, str] = {}
    for hk, hd in heroes_block.items():
        if not isinstance(hd, dict):
            continue
        disp = str(hd.get("name") or str(hk).replace("_", " ").title()).strip()
        if not disp:
            continue
        display_by_key[str(hk)] = disp
        for bucket in ("unique_items", "craftable_items", "shop_items", "other_items"):
            for raw_id in hd.get(bucket) or ():
                iid = str(raw_id).strip()
                if iid:
                    owners_by_item.setdefault(iid, set()).add(str(hk))
    # Only assign hero attribution when an item belongs exclusively to one hero (never shared staples).
    return {
        iid: display_by_key[next(iter(owners))]
        for iid, owners in owners_by_item.items()
        if len(owners) == 1
    }


def _official_entry_to_wiki_item(
    item_id: str,
    rec: dict[str, Any],
    *,
    hero_override: str | None = None,
) -> WikiItem:
    """Adapt an `official_encyclopedia.json` item dict into a `WikiItem` for canonical building."""
    from backpack_brawl_bot.models.wikigg_loader import WikiAbility

    abilities = tuple(
        WikiAbility(
            trigger=(str(a.get("trigger") or "").strip() or None),
            effects=tuple(str(e).strip() for e in (a.get("effects") or []) if str(e).strip()),
        )
        for a in (rec.get("abilities") or [])
        if isinstance(a, dict)
    )
    cells = tuple((int(r), int(c)) for r, c in (rec.get("cells") or []))
    stars = tuple((int(r), int(c)) for r, c in (rec.get("stars") or []))
    raw_hero = str(rec.get("hero") or "").strip()
    if raw_hero.lower() in ("", "shared", "none", "debuff mechanics", "unique selection"):
        eff_hero = hero_override or "Shared"
    else:
        eff_hero = raw_hero
    return WikiItem(
        id=item_id,
        name=str(rec.get("name") or item_id.replace("_", " ").title()),
        page_title=str(rec.get("name") or ""),
        hero=eff_hero,
        rarity=str(rec.get("rarity") or "Common"),
        types=tuple(str(t) for t in (rec.get("types") or []) if t),
        cost=int(rec.get("cost") or 0),
        purchasable=int(rec.get("cost") or 0) > 0,
        damage_min=rec.get("damage_min"),
        damage_max=rec.get("damage_max"),
        cooldown=rec.get("cooldown"),
        accuracy=rec.get("accuracy"),
        stamina_cost=rec.get("stamina_cost"),
        crit_chance=rec.get("crit_chance"),
        crit_damage=rec.get("crit_damage"),
        cells=cells,
        stars=stars,
        abilities=abilities,
    )


def _is_ocr_junk_unlocked_entry(entry: dict[str, Any]) -> bool:
    """Return True if an `unlocked_catalog.json` OCR entry is UI noise rather than a real item."""
    raw_name = str(entry.get("name") or "").strip()
    if len(raw_name) < 3:
        return True
    if any(ord(ch) > 127 for ch in raw_name):
        return True
    slug = slugify_name(raw_name)
    if not slug or len(slug) < 3 or slug in _OCR_JUNK_UNLOCKED_SLUGS:
        return True
    hero_slug = slugify_name(str(entry.get("hero") or ""))
    if hero_slug and slug == hero_slug:
        return True
    return slug.startswith(("locked", "undiscovered", "ndiscovered"))


_STRIPPED_TYPO_ITEM_IDS: frozenset[str] = frozenset({"twilight_scarb"})


def _ensure_4_connected_coords(cells: Sequence[Coord]) -> tuple[Coord, ...]:
    """Deduplicate `cells` and retain only the largest 4-connected component."""
    unique = sorted({(c.row, c.col) for c in cells})
    if len(unique) <= 1:
        return tuple(Coord(row=r, col=c) for r, c in unique)
    remaining = set(unique)
    components: list[list[tuple[int, int]]] = []
    while remaining:
        start = min(remaining)
        comp: list[tuple[int, int]] = []
        stack = [start]
        remaining.remove(start)
        while stack:
            r, c = stack.pop()
            comp.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (r + dr, c + dc)
                if nb in remaining:
                    remaining.remove(nb)
                    stack.append(nb)
        components.append(sorted(comp))
    if len(components) == 1:
        return tuple(Coord(row=r, col=c) for r, c in components[0])
    components.sort(key=lambda comp: (-len(comp), comp[0]))
    return tuple(Coord(row=r, col=c) for r, c in components[0])


# Season 6-8 Emerald-rank Hero Relics missing from legacy wiki.gg dumps (verified live v8.1.2 S8+).
_SEASON8_RELIC_UNLOCK_OVERRIDES: dict[str, str] = {
    "dormant_dragon_egg": "skara",
    "phylactery_truffle": "mycella",
    "templar_s_signet_ring": "maximus",
}


def _load_relic_unlock_heroes(
    wikigg_items: dict[str, WikiItem],
    wikigg_heroes_path: Path | None,
) -> dict[str, str]:
    """Build `relic_id -> unlock_hero_slug` from wiki.gg item & hero rank-unlock metadata."""
    unlocks: dict[str, str] = dict(_SEASON8_RELIC_UNLOCK_OVERRIDES)
    for wiki_id, wiki_item in wikigg_items.items():
        if (wiki_item.rarity or "").strip().lower() != "relic":
            continue
        raw_hero = (wiki_item.hero or "").strip()
        if raw_hero and raw_hero.lower() != "shared":
            unlocks[wiki_id] = slugify_name(raw_hero)

    if wikigg_heroes_path is not None and wikigg_heroes_path.is_file():
        try:
            raw_heroes = json.loads(wikigg_heroes_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_heroes = {}
        heroes_block = raw_heroes.get("heroes") if isinstance(raw_heroes, dict) else None
        if isinstance(heroes_block, dict):
            for hk, hd in heroes_block.items():
                if not isinstance(hd, dict):
                    continue
                rank_unlocks = hd.get("rank_unlocks")
                if not isinstance(rank_unlocks, dict):
                    continue
                emerald_name = str(rank_unlocks.get("emerald") or "").strip()
                if emerald_name:
                    relic_slug = slugify_name(emerald_name)
                    if relic_slug and relic_slug not in unlocks:
                        unlocks[relic_slug] = slugify_name(str(hk))
    return unlocks


def _build_official_starting_hero_bags(official_payload: dict[str, Any]) -> dict[str, str]:
    """Map every `rarity == 'Unique'` item in `heroes[h]['starting_backpack']` to its hero key."""
    heroes_block = official_payload.get("heroes")
    items_block = official_payload.get("items")
    if not isinstance(heroes_block, dict) or not isinstance(items_block, dict):
        return {}
    starting_bags: dict[str, str] = {}
    for hk, hd in heroes_block.items():
        if not isinstance(hd, dict):
            continue
        for raw_id in hd.get("starting_backpack") or ():
            iid = str(raw_id).strip()
            rec = items_block.get(iid)
            if (
                isinstance(rec, dict)
                and rec.get("cells")
                and str(rec.get("rarity") or "").strip().lower() == "unique"
            ):
                starting_bags[iid] = str(hk).strip().lower()
    return starting_bags


def _build_item_from_official(
    item_id: str,
    rec: dict[str, Any],
    *,
    parsed: ParsedItemAbilities,
    starting_hero_bags: dict[str, str],
    relic_unlock_heroes: dict[str, str],
    hero_override: str | None = None,
    apply_geometry: bool = True,
    wiki_fallback: WikiItem | None = None,
) -> ItemDef:
    """Build a canonical Season 8 `ItemDef` directly from `official_encyclopedia.json` + `ability_parser`."""
    name = str(rec.get("name") or item_id.replace("_", " ").title())
    rarity = str(rec.get("rarity") or "common").strip().lower()
    raw_types = tuple(str(t).strip() for t in (rec.get("types") or ()) if str(t).strip())
    is_bag = any(t.lower() == "bag" for t in raw_types)

    raw_hero = str(rec.get("hero") or "").strip()
    if rarity == "relic":
        hero = "Shared"
        unlock_hero = relic_unlock_heroes.get(item_id, "")
    else:
        if raw_hero.lower() in ("", "shared", "none", "debuff mechanics", "unique selection"):
            hero = hero_override or "Shared"
        else:
            hero = raw_hero
        unlock_hero = ""

    is_starting_hero_bag = rarity == "unique" and item_id in starting_hero_bags
    is_round8_unique = rarity == "unique" and item_id not in starting_hero_bags

    raw_cost = int(rec.get("cost") or 0)
    cost = raw_cost if raw_cost > 0 else _RARITY_BASE_COST.get(rarity, 4)
    sell_value = max(1, (cost + 1) // 2)

    dmg_min = max(0.0, float(rec["damage_min"])) if rec.get("damage_min") is not None else 0.0
    dmg_max = max(0.0, float(rec["damage_max"])) if rec.get("damage_max") is not None else 0.0
    accuracy = (
        min(max(float(rec["accuracy"]) / 100.0, 0.0), 1.5)
        if rec.get("accuracy") is not None
        else 1.0
    )
    stamina_cost = (
        max(0.0, float(rec["stamina_cost"])) if rec.get("stamina_cost") is not None else 0.0
    )
    if rec.get("cooldown") is not None:
        cooldown = max(0.0, float(rec["cooldown"]))
    else:
        periodic_cd = next(
            (cl.cadence_s for cl in parsed.clauses if cl.trigger_kind == "periodic" and cl.cadence_s > 0.0),
            0.0,
        )
        if periodic_cd > 0.0:
            cooldown = periodic_cd
        elif wiki_fallback is not None and wiki_fallback.cooldown is not None:
            cooldown = max(0.0, float(wiki_fallback.cooldown))
        else:
            cooldown = 0.0
    crit_chance = (
        min(max(float(rec["crit_chance"]) / 100.0, 0.0), 1.0)
        if rec.get("crit_chance") is not None
        else 0.05
    )
    crit_damage = (
        max(float(rec["crit_damage"]) / 100.0, 0.0)
        if rec.get("crit_damage") is not None
        else 0.5
    )
    combat = {
        "damage_min": dmg_min,
        "damage_max": dmg_max,
        "accuracy": accuracy,
        "stamina_cost": stamina_cost,
        "cooldown": cooldown,
        "crit_chance": crit_chance,
        "crit_damage": crit_damage,
    }

    tag_list: list[str] = []
    seen_tags: set[str] = set()

    def _add_tag(raw: str) -> None:
        norm = slugify_name(raw)
        if not norm or len(norm) < 2 or norm in seen_tags:
            return
        if norm == "bag" and not is_bag:
            return
        seen_tags.add(norm)
        tag_list.append(norm)

    if is_bag:
        _add_tag("bag")
    for raw_t in raw_types:
        _add_tag(raw_t)
        for part in raw_t.split():
            _add_tag(part)
    for exp_t in sorted(parsed.expanded_types):
        _add_tag(exp_t)
    if dmg_max > 0.0:
        _add_tag("weapon")
    if hero.strip().lower() not in ("", "shared"):
        _add_tag(hero)
    if not tag_list:
        _add_tag("accessory")
    tags = tuple(tag_list)

    ability_lines = [
        f"{ab.get('trigger')}: {' '.join(ab.get('effects') or ())}"
        if ab.get("trigger")
        else " ".join(ab.get("effects") or ())
        for ab in (rec.get("abilities") or ())
        if isinstance(ab, dict)
    ]
    synthetic_entry: dict[str, Any] = {
        "name": name,
        "hero": hero,
        "is_bag": is_bag,
        "effects": ability_lines,
    }
    effects = _extract_effects(synthetic_entry, tags)

    raw_cells = rec.get("cells") or []
    if apply_geometry and raw_cells:
        cells = _ensure_4_connected_coords(
            tuple(Coord(row=int(r), col=int(c)) for r, c in raw_cells)
        )
    else:
        cells = _infer_cells(synthetic_entry, tags)

    star_tf, star_bonus = derive_star_tag_filter_and_bonus(parsed)
    raw_stars = rec.get("stars") or []
    if apply_geometry and raw_stars:
        stars = tuple(
            StarOffset(row=int(r), col=int(c), tag_filter=star_tf, bonus=star_bonus)
            for r, c in raw_stars
        )
    else:
        stars = ()

    bag_bonus_tags: tuple[str, ...] = ()
    bag_bonus_value = 0.0
    if is_bag and parsed.bag_spec is not None:
        bag_bonus_tags = tuple(parsed.bag_spec.eligible_tags)
        bag_bonus_value = float(parsed.bag_spec.bonus_value)

    base_power = _infer_base_power(rarity, cost, combat, effects, is_bag)

    return ItemDef(
        id=item_id,
        name=name,
        cost=cost,
        sell_value=sell_value,
        rarity=rarity,
        tags=tags,
        cells=cells,
        stars=stars,
        base_power=base_power,
        is_bag=is_bag,
        bag_bonus_tags=bag_bonus_tags,
        bag_bonus_value=bag_bonus_value,
        hero=hero,
        stamina_cost=stamina_cost,
        cooldown=cooldown,
        damage_min=dmg_min,
        damage_max=dmg_max,
        accuracy=accuracy,
        crit_chance=crit_chance,
        crit_damage=crit_damage,
        armor_gain=effects["armor_gain"],
        thorns_gain=effects["thorns_gain"],
        heal_amount=effects["heal_amount"],
        poison_apply=effects["poison_apply"],
        burn_apply=effects["burn_apply"],
        curse_apply=effects["curse_apply"],
        bleed_apply=effects["bleed_apply"],
        lifesteal_gain=effects["lifesteal_gain"],
        unlock_hero=unlock_hero,
        is_starting_hero_bag=is_starting_hero_bag,
        is_round8_unique=is_round8_unique,
        subtypes=tuple(sorted(parsed.subtypes)),
        star_target_tags=tuple(sorted(parsed.star_target_tags)),
        mechanics_produced=tuple(sorted(parsed.mechanics_produced)),
        mechanics_consumed=tuple(sorted(parsed.mechanics_consumed)),
        requires_distinct_star_types=bool(parsed.requires_distinct_star_types),
        requires_empty_star=bool(parsed.requires_empty_star),
    )


def _wiki_item_to_raw_entry(wiki_item: WikiItem) -> dict[str, Any]:
    """Convert a `WikiItem` into the raw dict shape expected by `parse_encyclopedia_item`."""
    return {
        "name": wiki_item.name,
        "hero": wiki_item.hero,
        "rarity": wiki_item.rarity,
        "types": list(wiki_item.types),
        "cost": wiki_item.cost,
        "cooldown": wiki_item.cooldown,
        "stamina_cost": wiki_item.stamina_cost,
        "cells": [[r, c] for r, c in wiki_item.cells],
        "stars": [[r, c] for r, c in wiki_item.stars],
        "abilities": [
            {"trigger": ab.trigger or "", "effects": list(ab.effects)}
            for ab in wiki_item.abilities
        ],
    }


def _enrich_item_with_parsed(
    item: ItemDef,
    parsed: ParsedItemAbilities,
    *,
    update_stars: bool = True,
    update_bag: bool = True,
) -> ItemDef:
    """Attach parsed subtypes, star metadata, bag bonuses, and mechanics to a fallback `ItemDef`."""
    star_tf, star_bonus = derive_star_tag_filter_and_bonus(parsed)
    updates: dict[str, Any] = {
        "subtypes": tuple(sorted(parsed.subtypes)),
        "star_target_tags": tuple(sorted(parsed.star_target_tags)),
        "mechanics_produced": tuple(sorted(parsed.mechanics_produced)),
        "mechanics_consumed": tuple(sorted(parsed.mechanics_consumed)),
        "requires_distinct_star_types": bool(parsed.requires_distinct_star_types),
        "requires_empty_star": bool(parsed.requires_empty_star),
    }
    if update_stars and item.stars:
        updates["stars"] = tuple(
            StarOffset(row=s.row, col=s.col, tag_filter=star_tf, bonus=star_bonus)
            for s in item.stars
        )
    if update_bag and item.is_bag and parsed.bag_spec is not None:
        updates["bag_bonus_tags"] = tuple(parsed.bag_spec.eligible_tags)
        updates["bag_bonus_value"] = float(parsed.bag_spec.bonus_value)
    return item.model_copy(update=updates)


def _would_create_cycle(dag: nx.DiGraph, ingredients: Sequence[str], result_id: str) -> bool:
    """Return True if adding edges `ing -> result_id` introduces a self-loop or cycle."""
    if result_id in ingredients:
        return True
    if result_id not in dag:
        return False
    descendants = nx.descendants(dag, result_id)
    return any(ing in descendants for ing in ingredients)


def load_full_catalog(
    items_path: Path | None = None,
    recipes_path: Path | None = None,
    unlocked_path: Path | None = None,
    enrichment_path: Path | None = None,
    wikigg_items_path: Path | None = None,
    wikigg_recipes_path: Path | None = None,
    ingame_shapes_path: Path | None = None,
    official_encyclopedia_path: Path | None = None,
    *,
    use_compiled: bool = True,
) -> Catalog:
    """Build canonical Season 8 catalog with `official_encyclopedia.json` as primary source of truth.

    Precedence:
      1. `data/official_encyclopedia.json` (primary stats, abilities, 4-connected cells, stars,
         recipes, hero ownership, Starting Hero Bag vs Round-8 Unique partitioning, and all 34 Bags
         parsed via `models/ability_parser.py`).
      2. `data/wikigg_items.json` / `data/wikigg_recipes.json` (fallback for items absent from the
         official encyclopedia, plus `unlock_hero` metadata for Relics).
      3. `data/unlocked_catalog.json` and `data/wiki_catalog_enrichment.json` (legacy fallbacks
         for items absent from both primary sources).
      4. `data/ingame_catalog_shapes.json` (verified live screenshot geometry overrides, retaining
         parsed `StarOffset.tag_filter` and data-driven `StarOffset.bonus`).

    Synthetic starter seeds (`items_starter.json` / `recipes_starter.json`) are excluded by
    default; pass explicit `items_path` / `recipes_path` only for isolated unit fixtures.
    """
    if (
        use_compiled
        and items_path is None
        and recipes_path is None
        and unlocked_path is None
        and enrichment_path is None
        and wikigg_items_path is None
        and wikigg_recipes_path is None
        and ingame_shapes_path is None
        and official_encyclopedia_path is None
    ):
        from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog

        compiled = load_compiled_catalog()
        if compiled is not None:
            return compiled

    repo_root = Path(__file__).resolve().parents[3]
    resolved_unlocked = unlocked_path or (repo_root / "data" / "unlocked_catalog.json")
    resolved_enrichment = enrichment_path or (repo_root / "data" / "wiki_catalog_enrichment.json")
    resolved_wikigg_items = wikigg_items_path or (repo_root / "data" / "wikigg_items.json")
    resolved_wikigg_recipes = wikigg_recipes_path or (repo_root / "data" / "wikigg_recipes.json")
    resolved_ingame_shapes = ingame_shapes_path or (repo_root / "data" / "ingame_catalog_shapes.json")
    resolved_official = official_encyclopedia_path or (repo_root / "data" / "official_encyclopedia.json")
    resolved_wikigg_heroes = resolved_wikigg_items.parent / "wikigg_heroes.json"

    starter_items: dict[str, ItemDef] = {}
    if items_path is not None and items_path.exists():
        items_raw = json.loads(items_path.read_text(encoding="utf-8"))
        starter_items = {
            entry["id"]: ItemDef.model_validate(entry)
            for entry in items_raw.get("items", [])
            if entry.get("id") not in _STRIPPED_TYPO_ITEM_IDS
        }
    items: dict[str, ItemDef] = dict(starter_items)
    verified_geometry_ids: set[str] = set()
    verified_star_ids: set[str] = set()
    official_built_ids: set[str] = set()
    parsed_official_map: dict[str, ParsedItemAbilities] = {}

    # Keep placeholder baseline comparisons working when caller disables enrichment_path
    # without overriding wikigg_items_path or official_encyclopedia_path.
    apply_verified_geometry = (
        resolved_enrichment.exists()
        or wikigg_items_path is not None
        or official_encyclopedia_path is not None
    )

    wikigg_items: dict[str, WikiItem] = {}
    if resolved_wikigg_items.exists():
        wikigg_items = {
            wid: witem
            for wid, witem in load_wikigg_items(resolved_wikigg_items).items()
            if wid not in _STRIPPED_TYPO_ITEM_IDS
        }
    relic_unlock_heroes = _load_relic_unlock_heroes(wikigg_items, resolved_wikigg_heroes)

    # 1. PRIMARY: official_encyclopedia.json
    official_items_raw: dict[str, dict[str, Any]] = {}
    official_starting_bags: dict[str, str] = {}
    if resolved_official.exists():
        official_payload = json.loads(resolved_official.read_text(encoding="utf-8"))
        official_items_raw = official_payload.get("items") or {}
        official_hero_map = _build_official_hero_map(official_payload)
        official_starting_bags = _build_official_starting_hero_bags(official_payload)
        for off_id, off_rec in official_items_raw.items():
            if (
                off_id in _STRIPPED_TYPO_ITEM_IDS
                or not isinstance(off_rec, dict)
                or not off_rec.get("cells")
            ):
                continue
            off_hero_override = official_hero_map.get(off_id)
            parsed = parse_encyclopedia_item(
                off_id,
                off_rec,
                starting_hero_bags=official_starting_bags,
                hero_override=off_hero_override,
            )
            parsed_official_map[off_id] = parsed
            built = _build_item_from_official(
                off_id,
                off_rec,
                parsed=parsed,
                starting_hero_bags=official_starting_bags,
                relic_unlock_heroes=relic_unlock_heroes,
                hero_override=off_hero_override,
                apply_geometry=apply_verified_geometry,
                wiki_fallback=wikigg_items.get(off_id),
            )
            if off_id in starter_items:
                merged_tags = tuple(dict.fromkeys((*built.tags, *starter_items[off_id].tags)))
                if not built.is_bag:
                    merged_tags = tuple(t for t in merged_tags if t != "bag")
                built = built.model_copy(update={"tags": merged_tags})
            items[off_id] = built
            official_built_ids.add(off_id)
            if apply_verified_geometry and off_rec.get("cells"):
                verified_geometry_ids.add(off_id)
            if apply_verified_geometry:
                # Official encyclopedia is authoritative even when an item legitimately has 0 stars.
                verified_star_ids.add(off_id)

    # 2. FALLBACK 1: wikigg_items.json (only for items absent from official_encyclopedia.json)
    for wiki_id, wiki_item in wikigg_items.items():
        if wiki_id in official_built_ids:
            continue
        raw_entry = _wiki_item_to_raw_entry(wiki_item)
        parsed_wiki = parse_encyclopedia_item(wiki_id, raw_entry)
        if wiki_id not in items:
            built_wiki = _build_item_from_wikigg(
                wiki_item, apply_wiki_geometry=apply_verified_geometry
            )
            built_wiki = _enrich_item_with_parsed(built_wiki, parsed_wiki)
            if built_wiki.rarity.strip().lower() == "relic":
                built_wiki = built_wiki.model_copy(
                    update={
                        "hero": "Shared",
                        "unlock_hero": relic_unlock_heroes.get(wiki_id, ""),
                    }
                )
            items[wiki_id] = built_wiki
            if apply_verified_geometry and wiki_item.cells:
                verified_geometry_ids.add(wiki_id)
            if apply_verified_geometry and wiki_item.stars:
                verified_star_ids.add(wiki_id)
            continue

        # Merge into explicit starter item fixture when official_encyclopedia is absent.
        existing_item = items[wiki_id]
        wiki_update: dict[str, Any] = {}
        if apply_verified_geometry:
            if wiki_item.cells:
                wiki_update["cells"] = _ensure_4_connected_coords(
                    tuple(Coord(row=r, col=c) for r, c in wiki_item.cells)
                )
                verified_geometry_ids.add(wiki_id)
            if wiki_item.stars:
                star_tf, star_bonus = derive_star_tag_filter_and_bonus(parsed_wiki)
                wiki_update["stars"] = tuple(
                    StarOffset(row=r, col=c, tag_filter=star_tf, bonus=star_bonus)
                    for r, c in wiki_item.stars
                )
                verified_star_ids.add(wiki_id)
        if wiki_item.cooldown is not None and existing_item.cooldown == 0.0:
            wiki_update["cooldown"] = float(wiki_item.cooldown)
        if wiki_item.damage_max is not None and existing_item.damage_max == 0.0:
            wiki_update["damage_min"] = float(wiki_item.damage_min or 0.0)
            wiki_update["damage_max"] = float(wiki_item.damage_max)
        if (
            wiki_item.stamina_cost is not None
            and existing_item.stamina_cost == 0.0
            and existing_item.damage_max == 0.0
        ):
            wiki_update["stamina_cost"] = float(wiki_item.stamina_cost)
        wiki_tags = _extract_wikigg_tags(wiki_item)
        base_tags = existing_item.tags
        if wiki_item.types:
            wiki_is_bag = any(t.strip().lower() == "bag" for t in wiki_item.types)
            if existing_item.is_bag != wiki_is_bag:
                logging.getLogger(__name__).warning(
                    "wiki.gg overrides is_bag for '%s': %s -> %s",
                    wiki_id,
                    existing_item.is_bag,
                    wiki_is_bag,
                )
                wiki_update["is_bag"] = wiki_is_bag
                if not wiki_is_bag:
                    wiki_update["bag_bonus_tags"] = ()
                    wiki_update["bag_bonus_value"] = 0.0
            if not wiki_is_bag:
                base_tags = tuple(t for t in base_tags if t != "bag")
        merged_tags = tuple(dict.fromkeys((*base_tags, *wiki_tags)))
        if merged_tags != existing_item.tags:
            wiki_update["tags"] = merged_tags
        if wiki_item.rarity:
            wiki_rar = wiki_item.rarity.strip().lower()
            if existing_item.rarity.strip().lower() == "common" and wiki_rar in (
                "unique",
                "relic",
                "mythic",
                "legendary",
                "epic",
            ):
                wiki_update["rarity"] = wiki_rar
        if (wiki_update.get("rarity") or existing_item.rarity).strip().lower() == "relic":
            wiki_update["hero"] = "Shared"
            wiki_update["unlock_hero"] = relic_unlock_heroes.get(wiki_id, "")
        updated = existing_item.model_copy(update=wiki_update) if wiki_update else existing_item
        items[wiki_id] = _enrich_item_with_parsed(updated, parsed_wiki, update_stars=False)

    # 3. FALLBACK 2: unlocked_catalog.json (only for items missing from official + wiki.gg)
    unlocked_raw: list[dict[str, Any]] = (
        json.loads(resolved_unlocked.read_text(encoding="utf-8"))
        if resolved_unlocked.exists()
        else []
    )
    seen_unlocked_ids: set[str] = set()
    for entry in unlocked_raw:
        if not isinstance(entry, dict) or _is_ocr_junk_unlocked_entry(entry):
            continue
        base_slug = slugify_name(str(entry["name"])) or "unknown_item"
        if base_slug in _STRIPPED_TYPO_ITEM_IDS or base_slug in official_built_ids:
            continue
        if base_slug in starter_items and base_slug not in seen_unlocked_ids and base_slug not in wikigg_items:
            built = _build_item_from_unlocked(entry, base_slug)
            starter = starter_items[base_slug]
            merged_tags = tuple(dict.fromkeys((*starter.tags, *built.tags)))
            items[base_slug] = starter.model_copy(
                update={
                    "hero": built.hero,
                    "tags": merged_tags,
                    "stamina_cost": built.stamina_cost,
                    "cooldown": built.cooldown,
                    "damage_min": built.damage_min,
                    "damage_max": built.damage_max,
                    "accuracy": built.accuracy,
                    "crit_chance": built.crit_chance,
                    "crit_damage": built.crit_damage,
                    "armor_gain": built.armor_gain,
                    "thorns_gain": built.thorns_gain,
                    "heal_amount": built.heal_amount,
                    "poison_apply": built.poison_apply,
                    "burn_apply": built.burn_apply,
                    "curse_apply": built.curse_apply,
                    "bleed_apply": built.bleed_apply,
                    "lifesteal_gain": built.lifesteal_gain,
                }
            )
            seen_unlocked_ids.add(base_slug)
            continue
        if base_slug in items:
            continue
        items[base_slug] = _build_item_from_unlocked(entry, base_slug)
        seen_unlocked_ids.add(base_slug)

    # 4. FALLBACK 3: wiki_catalog_enrichment.json (only missing items or unverified shapes)
    enrichment_recipes: list[dict[str, Any]] = []
    if resolved_enrichment.exists():
        enrichment_raw = json.loads(resolved_enrichment.read_text(encoding="utf-8"))
        enrichment_items: dict[str, dict[str, Any]] = enrichment_raw.get("items") or {}
        enrichment_recipes = enrichment_raw.get("recipes") or []
        for e_id, e_rec in enrichment_items.items():
            if (
                e_id in _STRIPPED_TYPO_ITEM_IDS
                or e_id in items
                or not isinstance(e_rec, dict)
                or not e_rec.get("cells")
            ):
                continue
            e_name = str(e_rec.get("name") or e_id.replace("_", " ").title())
            e_rarity = str(e_rec.get("rarity") or "rare").lower()
            e_cost = int(e_rec.get("cost") or _RARITY_BASE_COST.get(e_rarity, 5))
            e_is_bag = bool(e_rec.get("is_bag", False))
            e_cells = _ensure_4_connected_coords(
                tuple(Coord(row=int(r), col=int(c)) for r, c in e_rec["cells"])
            )
            e_star_tags = tuple(e_rec.get("star_tags") or ())
            e_star_bonus = float(e_rec.get("star_bonus", 2.0))
            e_stars = tuple(
                StarOffset(row=int(r), col=int(c), tag_filter=e_star_tags, bonus=e_star_bonus)
                for r, c in (e_rec.get("stars") or [])
            )
            low_n = e_name.lower()
            e_tags: list[str] = []
            if e_is_bag:
                e_tags.append("bag")
            elif any(w in low_n for w in ("armor", "mail", "plate", "shield", "buckler", "helm", "boots", "gloves")):
                e_tags.append("armor")
            elif any(w in low_n for w in ("sword", "axe", "blade", "dagger", "lance", "spear", "bow", "hammer", "mace")):
                e_tags.append("weapon")
            elif "potion" in low_n:
                e_tags.append("potion")
            else:
                e_tags.append("accessory")
            items[e_id] = ItemDef(
                id=e_id,
                name=e_name,
                cost=e_cost,
                sell_value=max(1, (e_cost + 1) // 2),
                rarity=e_rarity,
                tags=tuple(e_tags),
                cells=e_cells,
                stars=e_stars,
                base_power=float(_RARITY_POWER_BONUS.get(e_rarity, 3.0) + e_cost * 0.5),
                is_bag=e_is_bag,
                hero="Shared" if e_rarity == "relic" else str(e_rec.get("hero") or "Shared"),
                cooldown=float(e_rec.get("cooldown") or 0.0),
                unlock_hero=relic_unlock_heroes.get(e_id, "") if e_rarity == "relic" else "",
            )
            verified_geometry_ids.add(e_id)
            if e_stars:
                verified_star_ids.add(e_id)

        for item_id, existing_item in list(items.items()):
            if item_id in official_built_ids:
                continue
            wiki = enrichment_items.get(item_id) or enrichment_items.get(
                slugify_name(existing_item.name)
            )
            if not wiki:
                continue
            wiki_update = {}
            wiki_cells = wiki.get("cells") or []
            if wiki_cells and item_id not in verified_geometry_ids:
                wiki_update["cells"] = _ensure_4_connected_coords(
                    tuple(Coord(row=r, col=c) for r, c in wiki_cells)
                )
                verified_geometry_ids.add(item_id)
            wiki_stars = wiki.get("stars") or []
            if wiki_stars and item_id not in verified_star_ids:
                star_tags = tuple(wiki.get("star_tags") or ())
                star_bonus = float(wiki.get("star_bonus", 2.0))
                wiki_update["stars"] = tuple(
                    StarOffset(row=r, col=c, tag_filter=star_tags, bonus=star_bonus)
                    for r, c in wiki_stars
                )
                verified_star_ids.add(item_id)
            elif wiki_stars and item_id in verified_star_ids:
                star_tags = tuple(wiki.get("star_tags") or ())
                if star_tags and existing_item.stars and all(not s.tag_filter for s in existing_item.stars):
                    wiki_update["stars"] = tuple(
                        StarOffset(row=s.row, col=s.col, tag_filter=star_tags, bonus=s.bonus)
                        for s in existing_item.stars
                    )
            if wiki.get("cooldown") is not None and existing_item.cooldown == 0.0:
                wiki_update["cooldown"] = float(wiki["cooldown"])
            if wiki_update:
                items[item_id] = existing_item.model_copy(update=wiki_update)

    # 5. Verified live-screenshot geometry overrides (preserving parsed star tag_filter & bonus).
    if resolved_ingame_shapes.exists():
        ingame_raw = json.loads(resolved_ingame_shapes.read_text(encoding="utf-8"))
        ingame_items: dict[str, dict[str, Any]] = ingame_raw.get("items") or {}
        for item_id, shape_rec in ingame_items.items():
            if item_id not in items or not isinstance(shape_rec, dict):
                continue
            existing_item = items[item_id]
            ig_update: dict[str, Any] = {}
            ig_cells = shape_rec.get("cells") or []
            if ig_cells:
                ig_update["cells"] = _ensure_4_connected_coords(
                    tuple(Coord(row=int(r), col=int(c)) for r, c in ig_cells)
                )
                verified_geometry_ids.add(item_id)
            ig_stars = shape_rec.get("stars") or []
            if ig_stars:
                parsed_off = parsed_official_map.get(item_id)
                if parsed_off is not None:
                    star_tags, star_bonus = derive_star_tag_filter_and_bonus(parsed_off)
                else:
                    star_tags = tuple(shape_rec.get("star_tags") or ())
                    star_bonus = float(shape_rec.get("star_bonus", 2.0))
                ig_update["stars"] = tuple(
                    StarOffset(row=int(r), col=int(c), tag_filter=star_tags, bonus=star_bonus)
                    for r, c in ig_stars
                )
                verified_star_ids.add(item_id)
            if ig_update:
                items[item_id] = existing_item.model_copy(update=ig_update)

    # 6. Curated tag enrichment only (never clobber verified geometry, stars, or parsed bag specs).
    for override_id, override_fields in _CURATED_ITEM_OVERRIDES.items():
        if override_id not in items:
            continue
        existing_item = items[override_id]
        update_payload: dict[str, Any] = dict(override_fields)
        if override_id in verified_geometry_ids:
            update_payload.pop("cells", None)
        if override_id in verified_star_ids or override_id in official_built_ids:
            update_payload.pop("stars", None)
        if override_id in official_built_ids:
            update_payload.pop("is_bag", None)
            update_payload.pop("bag_bonus_tags", None)
            update_payload.pop("bag_bonus_value", None)
        if "tags" in update_payload:
            curated_tags = tuple(update_payload["tags"])
            merged = tuple(dict.fromkeys((*curated_tags, *existing_item.tags)))
            if not existing_item.is_bag:
                merged = tuple(t for t in merged if t != "bag")
            update_payload["tags"] = merged
        if update_payload:
            items[override_id] = existing_item.model_copy(update=update_payload)

    # 7. Recipes (official_encyclopedia.json PRIMARY; wikigg / _KNOWN_RECIPES fallback only).
    recipes: dict[str, RecipeDef] = {}
    multi_recipes_list: list[tuple[tuple[str, ...], str]] = []
    seen_multi: set[tuple[tuple[str, ...], str]] = set()
    craft_dag: nx.DiGraph = nx.DiGraph()

    def _can_register_recipe(ings: Sequence[str], result_id: str) -> bool:
        if result_id not in items or result_id in _STRIPPED_TYPO_ITEM_IDS:
            return False
        if any(ing not in items or ing in _STRIPPED_TYPO_ITEM_IDS for ing in ings):
            return False
        if items[result_id].rarity.strip().lower() in ("relic", "unique"):
            return False
        return not _would_create_cycle(craft_dag, ings, result_id)

    def _record_dag_edges(ings: Sequence[str], result_id: str) -> None:
        for ing in ings:
            craft_dag.add_edge(ing, result_id)

    if recipes_path is not None and recipes_path.exists():
        recipes_raw = json.loads(recipes_path.read_text(encoding="utf-8"))
        for entry in recipes_raw.get("recipes", []):
            rec_obj = RecipeDef.model_validate(entry)
            recipes[rec_obj.id] = rec_obj
            _record_dag_edges(rec_obj.ingredients, rec_obj.result_id)

    existing_pairs: set[tuple[str, str]] = {
        tuple(sorted(r.ingredients))  # type: ignore[misc]
        for r in recipes.values()
    }

    # 7a. PRIMARY: official_encyclopedia.json craft trees
    name_to_id: dict[str, str] = {slugify_name(it.name): iid for iid, it in items.items()}
    for off_id, off_rec in official_items_raw.items():
        if off_id not in items or not isinstance(off_rec, dict):
            continue
        raw_ings = off_rec.get("craft_ingredients") or []
        if len(raw_ings) < 2:
            continue
        ing_ids = [
            slugify_name(str(raw_ing))
            if slugify_name(str(raw_ing)) in items
            else name_to_id.get(slugify_name(str(raw_ing)), "")
            for raw_ing in raw_ings
        ]
        if not _can_register_recipe(ing_ids, off_id):
            continue
        if len(ing_ids) == 2:
            ing_a, ing_b = ing_ids[0], ing_ids[1]
            pair = (ing_a, ing_b) if ing_a <= ing_b else (ing_b, ing_a)
            if pair not in existing_pairs and off_id not in recipes:
                recipes[off_id] = RecipeDef(
                    id=off_id,
                    ingredients=(ing_a, ing_b),
                    result_id=off_id,
                    craft_bonus=12.0,
                    requires_adjacency=True,
                )
                existing_pairs.add(pair)
                _record_dag_edges((ing_a, ing_b), off_id)
        elif len(ing_ids) >= 3:
            key = (tuple(sorted(ing_ids)), off_id)
            if key not in seen_multi:
                seen_multi.add(key)
                multi_recipes_list.append((tuple(ing_ids), off_id))
                _record_dag_edges(ing_ids, off_id)

    # 7b. FALLBACK: wikigg_recipes.json (only for items absent from official_encyclopedia.json)
    if resolved_wikigg_recipes.exists():
        for wiki_rec in load_wikigg_recipes(resolved_wikigg_recipes):
            if wiki_rec.result_id in official_items_raw:
                continue
            if not _can_register_recipe(wiki_rec.ingredients, wiki_rec.result_id):
                continue
            if len(wiki_rec.ingredients) > 2:
                key = (tuple(sorted(wiki_rec.ingredients)), wiki_rec.result_id)
                if key not in seen_multi:
                    seen_multi.add(key)
                    multi_recipes_list.append((tuple(wiki_rec.ingredients), wiki_rec.result_id))
                    _record_dag_edges(wiki_rec.ingredients, wiki_rec.result_id)
                continue
            if len(wiki_rec.ingredients) != 2:
                continue
            ing_a, ing_b = wiki_rec.ingredients
            pair = (ing_a, ing_b) if ing_a <= ing_b else (ing_b, ing_a)
            if pair not in existing_pairs and wiki_rec.id not in recipes:
                recipes[wiki_rec.id] = RecipeDef(
                    id=wiki_rec.id,
                    ingredients=(ing_a, ing_b),
                    result_id=wiki_rec.result_id,
                    craft_bonus=12.0,
                    requires_adjacency=True,
                )
                existing_pairs.add(pair)
                _record_dag_edges((ing_a, ing_b), wiki_rec.result_id)

    # 7c. FALLBACK: _KNOWN_RECIPES (only for items absent from official_encyclopedia.json)
    for ing_a, ing_b, result_id, bonus in _KNOWN_RECIPES:
        if result_id in official_items_raw:
            continue
        if not _can_register_recipe((ing_a, ing_b), result_id):
            continue
        pair = (ing_a, ing_b) if ing_a <= ing_b else (ing_b, ing_a)
        if pair not in existing_pairs and result_id not in recipes:
            recipes[result_id] = RecipeDef(
                id=result_id,
                ingredients=(ing_a, ing_b),
                result_id=result_id,
                craft_bonus=bonus,
                requires_adjacency=True,
            )
            existing_pairs.add(pair)
            _record_dag_edges((ing_a, ing_b), result_id)

    # 7d. FALLBACK: enrichment_recipes (only for items absent from official_encyclopedia.json)
    for rec in enrichment_recipes:
        ings = rec.get("ingredients") or []
        result_id = str(rec.get("result_id") or "")
        if result_id in official_items_raw or len(ings) != 2:
            continue
        ing_a, ing_b = str(ings[0]), str(ings[1])
        if not _can_register_recipe((ing_a, ing_b), result_id):
            continue
        pair = (ing_a, ing_b) if ing_a <= ing_b else (ing_b, ing_a)
        if pair not in existing_pairs and result_id not in recipes:
            recipes[result_id] = RecipeDef(
                id=result_id,
                ingredients=(ing_a, ing_b),
                result_id=result_id,
                craft_bonus=float(rec.get("craft_bonus", 12.0)),
                requires_adjacency=bool(rec.get("requires_adjacency", True)),
            )
            existing_pairs.add(pair)
            _record_dag_edges((ing_a, ing_b), result_id)

    # 8. Final hard invariants: 4-connected unique cells, is_bag <-> "bag" parity, Relic hero="Shared",
    #    and strict Starting Hero Bag vs Round-8 Unique separation.
    for strip_id in _STRIPPED_TYPO_ITEM_IDS:
        items.pop(strip_id, None)

    for iid, item in list(items.items()):
        inv_update: dict[str, Any] = {}
        clean_cells = _ensure_4_connected_coords(item.cells)
        if clean_cells != item.cells:
            inv_update["cells"] = clean_cells
        if item.is_bag and "bag" not in item.tags:
            inv_update["tags"] = tuple(dict.fromkeys(("bag", *item.tags)))
        elif not item.is_bag and "bag" in item.tags:
            inv_update["tags"] = tuple(t for t in item.tags if t != "bag")
        if item.rarity.strip().lower() == "relic" and item.hero != "Shared":
            inv_update["hero"] = "Shared"
        if item.is_starting_hero_bag and item.is_round8_unique:
            inv_update["is_round8_unique"] = False
        if inv_update:
            items[iid] = item.model_copy(update=inv_update)

    return Catalog(
        items=items,
        recipes=recipes,
        starter_seed=False,
        multi_recipes=tuple(multi_recipes_list),
    )
