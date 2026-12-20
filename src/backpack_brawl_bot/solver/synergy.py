"""Build-arc detection, dynamic stamina-curve fitting, and multi-step craft-path valuation.

Uses the full 1,030-item / 391-recipe catalog alongside ingested wiki.gg
Buffs/Debuffs, Absorb Effects, Season 2 metadata, and live telemetry feedback.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.guide_rules import (
    is_season_2_present,
    load_live_calibration_feedback,
    lookup_absorb_effect,
    lookup_item_buffs_debuffs,
)
from backpack_brawl_bot.models.schemas import ItemDef

_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
_WIKIGG_ITEMS_PATH = _DATA_DIR / "wikigg_items.json"
_WIKIGG_HEROES_PATH = _DATA_DIR / "wikigg_heroes.json"
_WIKI_ENRICHMENT_PATH = _DATA_DIR / "wiki_catalog_enrichment.json"
_OFFICIAL_ENCYCLOPEDIA_PATH = _DATA_DIR / "official_encyclopedia.json"

_RARITY_TIER: dict[str, int] = {
    "common": 1,
    "uncommon": 2,
    "rare": 3,
    "epic": 4,
    "legendary": 5,
    "mythic": 6,
    "unique": 5,
    "relic": 5,
}

# Buff/debuff affinities for Ronan & Enoch archetypes (from wiki_buffs_debuffs.json + wikigg_items.json).
_ARC_AFFINITIES: dict[str, dict[str, float]] = {
    "thorns_fortress": {
        "thorns": 5.5,
        "regeneration": 3.0,
        "empower": 2.5,
        "armor": 4.5,
        "shield": 4.0,
    },
    "crit_bleed": {
        "bleed": 5.0,
        "empower": 4.5,
        "luck": 4.0,
        "haste": 3.5,
        "weapon": 3.0,
    },
    "haste_sustain": {
        "haste": 5.0,
        "regeneration": 4.0,
        "lifesteal": 4.0,
        "luck": 3.0,
        "stamina": 3.5,
    },
    # Enoch archetypes
    "soul_scythe": {
        "soul_trapper": 6.0,
        "max_health": 4.5,
        "lifesteal": 4.5,
        "curse": 4.0,
        "regeneration": 3.5,
        "haste": 3.0,
    },
    "curse_drain": {
        "curse": 5.5,
        "blind": 4.5,
        "poison": 3.5,
        "lifesteal": 4.0,
        "max_health": 3.5,
        "steal_buff": 3.5,
    },
    "pumpkin_feast": {
        "max_health": 4.5,
        "curse": 4.0,
        "regeneration": 4.0,
        "haste": 3.5,
        "lifesteal": 3.0,
        "luck": 2.5,
    },
    "pet_swarm": {
        "soul_trapper": 4.5,
        "curse": 4.5,
        "poison": 3.5,
        "steal_buff": 4.0,
        "lifesteal": 3.5,
        "luck": 3.0,
        "armor": 2.5,
    },
}

_HERO_CORE_MECHANICS: dict[str, dict[str, float]] = {
    "enoch": {
        "soul_trapper": 5.5,
        "curse": 4.5,
        "lifesteal": 4.0,
        "max_health": 3.5,
        "regeneration": 3.5,
        "blind": 3.5,
        "steal_buff": 3.0,
        "poison": 2.5,
        "luck": 2.5,
        "haste": 2.5,
        "armor": 2.0,
    },
    "ronan": {
        "thorns": 4.5,
        "armor": 4.0,
        "bleed": 4.0,
        "empower": 3.5,
        "haste": 3.5,
        "regeneration": 3.0,
        "luck": 3.0,
        "lifesteal": 2.5,
    },
    # PM-049: Seed core mechanics for remaining playable heroes so hero_mech synergy fires cleanly.
    "mycella": {
        "poison": 5.0,
        "regeneration": 4.0,
        "steal_buff": 4.0,
        "max_health": 3.5,
        "lifesteal": 3.0,
        "thorns": 2.5,
        "haste": 2.5,
        "luck": 2.0,
    },
    "dorf": {
        "armor": 4.5,
        "burn": 4.0,
        "empower": 4.0,
        "thorns": 3.5,
        "haste": 3.0,
        "regeneration": 2.5,
        "luck": 2.5,
    },
    "skara": {
        "bleed": 5.0,
        "haste": 4.0,
        "empower": 4.0,
        "lifesteal": 3.5,
        "armor": 3.5,
        "thorns": 3.0,
        "luck": 2.5,
    },
    "chana": {
        "burn": 5.0,
        "frost": 4.5,
        "mana": 4.5,
        "haste": 3.5,
        "armor": 3.0,
        "luck": 2.5,
        "blind": 2.5,
    },
    "buzz": {
        "poison": 4.5,
        "thorns": 4.0,
        "haste": 4.0,
        "regeneration": 3.5,
        "mana": 3.0,
        "empower": 3.0,
        "luck": 2.5,
        "armor": 2.0,
    },
    # Remaining owned + roster heroes (verified against Tier 1 abilities + 5-channel YouTube ingestion).
    "zahir": {
        "poison": 4.5,
        "burn": 4.5,
        "haste": 4.0,
        "luck": 3.5,
        "regeneration": 3.5,
        "chill": 3.0,
        "curse": 2.5,
        "steal_buff": 2.5,
    },
    "pepper": {
        "regeneration": 5.0,
        "haste": 4.5,
        "max_health": 4.0,
        "lifesteal": 3.5,
        "burn": 3.0,
        "bleed": 3.0,
        "luck": 3.0,
        "armor": 2.5,
    },
    "nymphedora": {
        "haste": 5.5,
        "luck": 4.5,
        "bleed": 4.0,
        "blind": 3.5,
        "empower": 3.5,
        "chill": 2.5,
        "regeneration": 2.5,
    },
    "maximus": {
        "armor": 5.0,
        "blind": 4.5,
        "burn": 4.5,
        "seal": 5.0,
        "luck": 3.0,
        "haste": 3.0,
        "mana": 2.5,
    },
    "fern": {
        "regeneration": 5.0,
        "max_health": 4.5,
        "thorns": 4.0,
        "haste": 3.5,
        "empower": 3.0,
        "bleed": 2.5,
    },
    "sage": {
        "poison": 5.0,
        "bleed": 4.5,
        "burn": 3.5,
        "haste": 3.5,
        "luck": 3.0,
        "mana": 2.5,
    },
    "tink": {
        "armor": 4.5,
        "burn": 4.0,
        "mana": 4.0,
        "regeneration": 3.5,
        "steal_buff": 3.5,
        "haste": 3.0,
        "bleed": 2.5,
    },
    "kragg": {
        "armor": 5.0,
        "empower": 4.0,
        "haste": 4.0,
        "regeneration": 3.5,
        "burn": 3.0,
        "luck": 2.5,
    },
    "harkon": {
        "empower": 5.0,
        "max_health": 4.0,
        "regeneration": 4.0,
        "lifesteal": 3.5,
        "armor": 3.0,
        "haste": 3.0,
    },
    "morrow": {
        "chill": 5.0,
        "max_health": 4.5,
        "luck": 3.5,
        "haste": 3.5,
        "curse": 3.0,
        "bleed": 2.5,
    },
    "celeste": {
        "mana": 5.0,
        "empower": 4.5,
        "armor": 4.0,
        "haste": 3.5,
        "luck": 3.5,
        "chill": 3.0,
    },
    "hob_gang": {
        "poison": 4.5,
        "blind": 4.0,
        "steal_buff": 4.0,
        "haste": 3.5,
        "luck": 3.0,
        "max_health": 3.0,
        "armor": 2.5,
    },
}

_STAR_TYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("melee", re.compile(r"\bstar\b[^.\n]{0,40}\bmelee(?:\s+weapon)?\b", re.IGNORECASE)),
    ("ranged", re.compile(r"\bstar\b[^.\n]{0,40}\branged(?:\s+weapon)?\b", re.IGNORECASE)),
    ("weapon", re.compile(r"\bstar\b[^.\n]{0,40}\bweapon\b", re.IGNORECASE)),
    ("pet", re.compile(r"\bstar\b[^.\n]{0,40}\bpet\b", re.IGNORECASE)),
    ("pumpkin", re.compile(r"\bstar\b[^.\n]{0,40}\bpumpkin\b", re.IGNORECASE)),
    ("skull", re.compile(r"\bstar\b[^.\n]{0,40}\bskull\b", re.IGNORECASE)),
    ("food", re.compile(r"\bstar\b[^.\n]{0,40}\bfood\b", re.IGNORECASE)),
    ("ingredient", re.compile(r"\bstar\b[^.\n]{0,40}\bingredient\b", re.IGNORECASE)),
    ("plant", re.compile(r"\bstar\b[^.\n]{0,40}\bplant\b", re.IGNORECASE)),
    ("fungus", re.compile(r"\bstar\b[^.\n]{0,40}\b(?:fungus|mushroom)\b", re.IGNORECASE)),
    ("light", re.compile(r"\bstar\b[^.\n]{0,40}\blight\b", re.IGNORECASE)),
    ("dragonleaf", re.compile(r"\bstar\b[^.\n]{0,40}\bdragonleaf\b", re.IGNORECASE)),
    ("bolt", re.compile(r"\bstar\b[^.\n]{0,40}\b(?:bolt|dart)\b", re.IGNORECASE)),
    ("fish", re.compile(r"\bstar\b[^.\n]{0,40}\bfish\b", re.IGNORECASE)),
    ("armor", re.compile(r"\bstar\b[^.\n]{0,40}\barmor\b", re.IGNORECASE)),
    ("potion", re.compile(r"\bstar\b[^.\n]{0,40}\bpotion\b", re.IGNORECASE)),
    ("cat", re.compile(r"\bstar\b[^.\n]{0,40}\bcat\b", re.IGNORECASE)),
    ("rat", re.compile(r"\bstar\b[^.\n]{0,40}\brat\b", re.IGNORECASE)),
    ("accessory", re.compile(r"\bstar\b[^.\n]{0,40}\baccessory\b", re.IGNORECASE)),
    ("tool", re.compile(r"\bstar\b[^.\n]{0,40}\btool\b", re.IGNORECASE)),
    ("gem", re.compile(r"\bstar\b[^.\n]{0,40}\bgem\b", re.IGNORECASE)),
    ("soul_trapper", re.compile(r"\bstar\b[^.\n]{0,40}\btrap(?:s)?\s+a\s+soul\b", re.IGNORECASE)),
)

_MECH_PRODUCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("soul_trapper", re.compile(r"\btrap\s+\d+\s+soul|\btraps?\s+another\s+soul", re.IGNORECASE)),
    ("curse", re.compile(r"\binflict\s+[^.\n]{0,20}\bcurse\b|\bgain\s+[^.\n]{0,20}\bcurse\b", re.IGNORECASE)),
    ("blind", re.compile(r"\binflict\s+[^.\n]{0,20}\bblind\b", re.IGNORECASE)),
    ("poison", re.compile(r"\binflict\s+[^.\n]{0,20}\bpoison\b", re.IGNORECASE)),
    ("bleed", re.compile(r"\binflict\s+[^.\n]{0,20}\bbleed\b", re.IGNORECASE)),
    ("burn", re.compile(r"\binflict\s+[^.\n]{0,20}\bburn\b", re.IGNORECASE)),
    ("chill", re.compile(r"\binflict\s+[^.\n]{0,20}\b(?:chill|frost)\b", re.IGNORECASE)),
    ("seal", re.compile(r"\binflict\s+[^.\n]{0,20}\bseal\b|\bgain\s+[^.\n]{0,20}\bseal\b", re.IGNORECASE)),
    ("lifesteal", re.compile(r"\bgain\s+[^.\n]{0,20}\blifesteal\b", re.IGNORECASE)),
    ("regeneration", re.compile(r"\bgain\s+[^.\n]{0,20}\bregeneration\b", re.IGNORECASE)),
    ("max_health", re.compile(r"\b(?:gain|steal)\s+\d+\s+max\s+health\b", re.IGNORECASE)),
    ("steal_buff", re.compile(r"\bsteal\s+\d+\s+buff\b|\bremove\s+\d+\s+buff\b", re.IGNORECASE)),
    ("luck", re.compile(r"\bgain\s+[^.\n]{0,20}\bluck\b", re.IGNORECASE)),
    ("haste", re.compile(r"\bgain\s+[^.\n]{0,20}\bhaste\b|\+\d+%\s+faster\b", re.IGNORECASE)),
    ("empower", re.compile(r"\bgain\s+[^.\n]{0,20}\bempower\b", re.IGNORECASE)),
    ("thorns", re.compile(r"\bgain\s+[^.\n]{0,20}\bthorns\b", re.IGNORECASE)),
    ("armor", re.compile(r"\bgain\s+\d+\s+armor\b", re.IGNORECASE)),
    (
        "mana",
        re.compile(
            r"\bgain\s+[^.\n]{0,24}\bmana\b|\bsteal\s+\d+\s+mana\b|\+\d+\s+mana\b",
            re.IGNORECASE,
        ),
    ),
)

_MECH_CONSUME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("soul_trapper", re.compile(r"\btrap(?:s)?\s+a\s+soul\b|\bper\s+soul\b", re.IGNORECASE)),
    ("curse", re.compile(r"\bper\s+[^.\n]{0,16}\bcurse\b|\bif\s+[^.\n]{0,24}\bcurse\b", re.IGNORECASE)),
    ("blind", re.compile(r"\bper\s+[^.\n]{0,16}\bblind\b", re.IGNORECASE)),
    ("poison", re.compile(r"\bper\s+[^.\n]{0,16}\bpoison\b|\bevery\s+\d+\s+poison\b|\bactivate\s+poison\b", re.IGNORECASE)),
    ("lifesteal", re.compile(r"\bper\s+[^.\n]{0,16}\blifesteal\b(?!\s+on\s+opponent)", re.IGNORECASE)),
    ("regeneration", re.compile(r"\bper\s+[^.\n]{0,16}\bregeneration\b(?!\s+on\s+opponent)", re.IGNORECASE)),
    ("luck", re.compile(r"\bper\s+[^.\n]{0,16}\bluck\b(?!\s+on\s+opponent)", re.IGNORECASE)),
    ("thorns", re.compile(r"\bper\s+[^.\n]{0,16}\bthorns\b(?!\s+on\s+opponent)", re.IGNORECASE)),
    ("bleed", re.compile(r"\bper\s+[^.\n]{0,16}\bbleed\b", re.IGNORECASE)),
    ("burn", re.compile(r"\bper\s+[^.\n]{0,16}\bburn\b", re.IGNORECASE)),
    ("seal", re.compile(r"\b(?:per|spend|consume)\s+[^.\n]{0,16}\bseal\b", re.IGNORECASE)),
    (
        "mana",
        re.compile(
            r"\b(?:spend|use|consume)\s+(?:\d+\s+)?mana\b(?!\s+from\s+opponent)"
            r"|\bper\s+[^.\n]{0,16}\bmana\b(?!\s+on\s+opponent)"
            r"|\bevery\s+\d+\s+mana\b"
            r"|\bif\s+you\s+have\s+\d+\+?\s+mana\b"
            r"|\bmana\s+used\b",
            re.IGNORECASE,
        ),
    ),
)

HARD_UNUSED_PENALTY_THRESHOLD: float = -9.0

_NARROW_STAR_GATED_TAGS: frozenset[str] = frozenset(
    {"food", "ingredient", "plant", "fungus", "pet", "fish", "ranged", "melee", "skull", "potion"}
)
_PURE_STAR_EXEMPT_IDS: frozenset[str] = frozenset({"whetstone"})
_HYBRID_MANA_KEEP_IDS: frozenset[str] = frozenset(
    {"speed_essence", "cleansing_crown", "celestial_teapot", "tainted_soulstone"}
)
_PRIMARY_MANA_EXACT_IDS: frozenset[str] = frozenset(
    {
        "arcane_crystal",
        "holy_libram",
        "hooded_cowl",
        "hag_s_hat",
        "traveler_s_hat",
        "amethyst_pendant",
        "night_dahlia",
        "magic_belt",
        "magic_dagger",
        "starbloom",
        "willow_wand",
        "staff_of_wisdom",
        "rod_of_memories",
        "wooden_stick",
        "filled_chocolate_moon",
        "bargain_of_shared_sorcery",
        "mystic_rat",
        "rat_lich",
        "sorcerat",
        "plaguebringer_s_pendant",
    }
)
_PRIMARY_MANA_NAME_AFFIXES: tuple[str, ...] = (
    "essence",
    "mana_",
    "_mana",
    "wizard_",
)
_BRACKET_TAG_RX = re.compile(r"\[(?:Type\s+)?([^\]]+)\]", re.IGNORECASE)
_SMALL_HTML_RX = re.compile(r"<small>.*?</small>", re.IGNORECASE | re.DOTALL)
_FOOD_SPEED_FOOTER_RX = re.compile(
    r"\+10%\s+faster\s+for\s+every\s+star\s+food\s+of\s+another\s+type", re.IGNORECASE
)
_STAR_WORD_RX = re.compile(r"\bstar\b", re.IGNORECASE)
_HIGH_ARMOR_OR_BLOCK_RX = re.compile(
    r"\bgain\s+(?:4[5-9]|[5-9]\d|\d{3,})\s+armor\b|\bblock\s+\d+\s+damage\b|\bcleanse\s+(?:[5-9]|\d{2,})\s+debuff\b",
    re.IGNORECASE,
)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _expand_item_types(raw_types: list[str] | tuple[str, ...]) -> frozenset[str]:
    out: set[str] = set()
    for t in raw_types:
        low = str(t).strip().lower()
        if not low:
            continue
        out.add(_slug(low))
        if "melee" in low:
            out.update(("melee", "weapon"))
        if "ranged" in low:
            out.update(("ranged", "weapon"))
        if "weapon" in low:
            out.add("weapon")
        if "jelly bean" in low or "candy" in low:
            out.update(("candy", "food"))
    return frozenset(out)


@dataclass(frozen=True)
class ItemSynergyProfile:
    """Wiki-derived synergy profile for an item (hero, types, stars, mechanics)."""

    item_id: str
    hero: str
    rarity: str
    types: frozenset[str]
    star_target_tags: frozenset[str]
    mechanics_produced: frozenset[str]
    mechanics_consumed: frozenset[str]
    cooldown: float
    star_count: int
    pure_star_target_tags: frozenset[str] = frozenset()
    has_non_mana_combat_value: bool = True


@dataclass(frozen=True)
class HeroCapabilityProfile:
    """Catalog-derived class capability profile for a single playable hero."""

    hero_id: str
    class_mechanics_produced: frozenset[str]
    class_mechanics_consumed: frozenset[str]
    class_mana_producer_count: int
    class_mana_consumer_count: int
    class_item_types: frozenset[str]

    @property
    def uses_mana(self) -> bool:
        return self.class_mana_consumer_count > 0

    @property
    def produces_mana(self) -> bool:
        return self.class_mana_producer_count > 0


@dataclass(frozen=True)
class ItemSynergyEval:
    """Explainable breakdown of hero-to-item and item-to-item synergy for a shop offer."""

    total: float
    hero_delta: float
    star_delta: float
    mechanic_delta: float
    arc_delta: float
    matched_stars: tuple[str, ...]
    matched_mechanics: tuple[str, ...]
    reasons: tuple[str, ...]


_SYNERGY_INDEX_CACHE: dict[str, ItemSynergyProfile] | None = None
_HERO_CAPABILITY_CACHE: dict[str, HeroCapabilityProfile] | None = None
_HERO_START_STAT_CACHE: dict[str, str] | None = None
_RECIPE_BY_ING_CACHE: dict[tuple[int, int, int], dict[str, tuple[str, ...]]] = {}


def _load_hero_start_stats() -> dict[str, str]:
    global _HERO_START_STAT_CACHE
    if _HERO_START_STAT_CACHE is not None:
        return _HERO_START_STAT_CACHE
    out: dict[str, str] = {}
    if _WIKIGG_HEROES_PATH.is_file():
        try:
            raw = json.loads(_WIKIGG_HEROES_PATH.read_text(encoding="utf-8"))
            heroes = raw.get("heroes", {})
            if isinstance(heroes, dict):
                for h_id, h_data in heroes.items():
                    if isinstance(h_data, dict):
                        stat = str(h_data.get("start_of_combat_stat") or "").strip().lower()
                        if stat:
                            out[_norm_hero_key(str(h_id))] = _slug(stat)
        except (OSError, ValueError, TypeError):
            pass
    _HERO_START_STAT_CACHE = out
    return out


def _detect_pure_star_target_tags(
    iid: str,
    abilities: list[dict[str, Any]],
    ab_text: str,
    types: frozenset[str],
    has_direct_damage: bool,
) -> frozenset[str]:
    """Return narrow star tags for items with zero standalone combat/econ/spawner value."""
    if (
        not abilities
        or has_direct_damage
        or iid in _PURE_STAR_EXEMPT_IDS
        or bool(types & {"bag", "weapon", "pet"})
    ):
        return frozenset()

    effect_chunks: list[str] = []
    for ab in abilities:
        trig_clean = _BRACKET_TAG_RX.sub(r"\1", str(ab.get("trigger") or "")).strip()
        trig_low = trig_clean.lower()
        if "shop entered" in trig_low or "while equipped" in trig_low:
            return frozenset()
        trig_uses_star = bool(_STAR_WORD_RX.search(trig_low))
        eff_raw = ab.get("effects")
        eff_items: list[str] = (
            [str(e) for e in eff_raw]
            if isinstance(eff_raw, list)
            else ([str(eff_raw)] if eff_raw else [])
        )
        if ab.get("text"):
            eff_items.append(str(ab["text"]))
        for raw_eff in eff_items:
            eff_clean = _FOOD_SPEED_FOOTER_RX.sub(
                "", _SMALL_HTML_RX.sub("", _BRACKET_TAG_RX.sub(r"\1", raw_eff))
            ).strip()
            if not eff_clean:
                continue
            if not trig_uses_star and not _STAR_WORD_RX.search(eff_clean):
                return frozenset()
            effect_chunks.append(eff_clean)

    # Prefer star tags named in effects (e.g. Pet Trainer's Whistle only buffs Star Pet even when
    # triggered by Star Weapon hits), falling back to full ability text if effects omit the tag.
    # Join with ". " so `[^.\n]{0,40}` patterns cannot bleed across separate ability effects.
    eff_text = ". ".join(effect_chunks)
    eff_tags = {tag_name for tag_name, rx in _STAR_TYPE_PATTERNS if rx.search(eff_text)}
    if eff_tags:
        core_all_tags = eff_tags
    else:
        core_text = _FOOD_SPEED_FOOTER_RX.sub("", _SMALL_HTML_RX.sub("", ab_text))
        core_all_tags = {tag_name for tag_name, rx in _STAR_TYPE_PATTERNS if rx.search(core_text)}

    # Universal star targets (Armor/Accessory/Tool) can be satisfied by every hero.
    if core_all_tags & {"armor", "accessory", "tool"}:
        return frozenset()
    return frozenset(core_all_tags & _NARROW_STAR_GATED_TAGS)


def _has_non_mana_combat_value(
    iid: str,
    rarity: str,
    types: frozenset[str],
    ab_text: str,
    produced: set[str],
    consumed: set[str],
) -> bool:
    """Distinguish hybrid Mana items with strong standalone value from primary Mana batteries/spenders."""
    if "mana" not in produced and "mana" not in consumed:
        return True
    if iid in _HYBRID_MANA_KEEP_IDS:
        return True
    if iid in _PRIMARY_MANA_EXACT_IDS or any(aff in iid for aff in _PRIMARY_MANA_NAME_AFFIXES):
        return False
    non_mana_mechs = (produced | consumed) - {"mana"}
    ab_low = ab_text.lower()
    is_mythic_carry = rarity == "mythic" and bool(types & {"weapon", "pet"})
    has_heavy_defense = bool(_HIGH_ARMOR_OR_BLOCK_RX.search(ab_text))
    has_shop_econ = (
        "on shop entered" in ab_low or "while equipped" in ab_low
    ) and "essence" not in ab_low
    is_utility_food = "food" in types and bool(
        non_mana_mechs or "cleanse" in ab_low or "heal" in ab_low
    )
    return (
        is_mythic_carry
        or has_heavy_defense
        or has_shop_econ
        or is_utility_food
        or len(non_mana_mechs) >= 2
    )


def _build_synergy_profile_from_row(
    row: dict[str, Any],
    enr_items: dict[str, dict[str, Any]],
    *,
    hero_override: str | None = None,
) -> ItemSynergyProfile | None:
    """Parse one `wikigg_items.json` or `official_encyclopedia.json` row into `ItemSynergyProfile`."""
    iid = _slug(str(row.get("id") or row.get("name") or ""))
    if not iid:
        return None
    raw_hero = str(row.get("hero") or "").strip().lower()
    if raw_hero in ("", "shared", "none", "debuff mechanics", "unique selection"):
        hero = (hero_override or "shared").strip().lower()
    else:
        hero = raw_hero
    rarity = str(row.get("rarity") or "common").strip().lower()
    types = _expand_item_types(row.get("types") or ())
    enr = enr_items.get(iid, {})
    star_tags: set[str] = {
        _slug(str(t)) for t in (enr.get("star_tags") or ()) if str(t).strip()
    }
    ab_chunks: list[str] = []
    abilities = [ab for ab in (row.get("abilities") or ()) if isinstance(ab, dict)]
    for ab in abilities:
        ab_chunks.append(str(ab.get("trigger") or ""))
        eff = ab.get("effects")
        if isinstance(eff, list):
            ab_chunks.extend(str(e) for e in eff)
        elif eff:
            ab_chunks.append(str(eff))
        if ab.get("text"):
            ab_chunks.append(str(ab["text"]))
    # Strip encyclopedia brackets (`[Mana]`, `[Type Food]`) and separate clauses with ". " so
    # Season 6-8 items parse cleanly without cross-effect regex bleed.
    ab_text = _BRACKET_TAG_RX.sub(r"\1", ". ".join(ab_chunks))

    for tag_name, rx in _STAR_TYPE_PATTERNS:
        if rx.search(ab_text):
            star_tags.add(tag_name)

    produced: set[str] = set()
    consumed: set[str] = set()
    for m_name, rx in _MECH_PRODUCE_PATTERNS:
        if rx.search(ab_text):
            produced.add(m_name)
    for m_name, rx in _MECH_CONSUME_PATTERNS:
        if rx.search(ab_text):
            consumed.add(m_name)

    b_wiki, d_wiki = lookup_item_buffs_debuffs(iid)
    # `wiki_buffs_debuffs.json` maps consumer-only items (Speed Essence, Death Essence,
    # Plaguebringer's Pendant) under referenced mechanics; never pollute `produced` with
    # `mana` or any consumer-only mechanic when explicit ability text is present.
    if ab_text.strip():
        produced.update(b for b in b_wiki if b != "mana" and b not in consumed)
        produced.update(d for d in d_wiki if d not in consumed)
    else:
        produced.update(b_wiki)
        produced.update(d_wiki)
    if "soul_trapper" in produced:
        types = types | frozenset({"soul_trapper"})

    has_direct_damage = bool(row.get("damage_max") or row.get("damage_min"))
    pure_star_tags = _detect_pure_star_target_tags(
        iid, abilities, ab_text, types, has_direct_damage
    )
    has_non_mana_combat_value = _has_non_mana_combat_value(
        iid, rarity, types, ab_text, produced, consumed
    )

    cd_raw = row.get("cooldown")
    try:
        cd = float(cd_raw) if cd_raw is not None else 0.0
    except (TypeError, ValueError):
        cd = 0.0
    stars = row.get("stars") or enr.get("stars") or ()
    return ItemSynergyProfile(
        item_id=iid,
        hero=hero,
        rarity=rarity,
        types=types,
        star_target_tags=frozenset(star_tags),
        mechanics_produced=frozenset(produced),
        mechanics_consumed=frozenset(consumed),
        cooldown=cd,
        star_count=len(stars) if isinstance(stars, list) else 0,
        pure_star_target_tags=pure_star_tags,
        has_non_mana_combat_value=has_non_mana_combat_value,
    )


def load_wiki_synergy_index() -> dict[str, ItemSynergyProfile]:
    """Load and cache item synergy profiles from `wikigg_items.json`, `official_encyclopedia.json`, and enrichment."""
    global _SYNERGY_INDEX_CACHE
    if _SYNERGY_INDEX_CACHE is not None:
        return _SYNERGY_INDEX_CACHE

    enr_items: dict[str, dict[str, Any]] = {}
    if _WIKI_ENRICHMENT_PATH.is_file():
        try:
            raw_enr = json.loads(_WIKI_ENRICHMENT_PATH.read_text(encoding="utf-8"))
            if isinstance(raw_enr.get("items"), dict):
                enr_items = raw_enr["items"]
        except (OSError, ValueError, TypeError):
            pass

    index: dict[str, ItemSynergyProfile] = {}
    if _WIKIGG_ITEMS_PATH.is_file():
        try:
            raw_wi = json.loads(_WIKIGG_ITEMS_PATH.read_text(encoding="utf-8"))
            wi_items = raw_wi.get("items", {})
            rows = list(wi_items.values()) if isinstance(wi_items, dict) else list(wi_items)
            for row in rows:
                if not isinstance(row, dict):
                    continue
                prof = _build_synergy_profile_from_row(row, enr_items)
                if prof is not None:
                    index[prof.item_id] = prof
        except (OSError, ValueError, TypeError):
            pass

    # Backfill Season 6-8 heroes & items missing from wikigg_items.json (Skara, Maximus, Mycella, Zahir, Sage, etc.).
    if _OFFICIAL_ENCYCLOPEDIA_PATH.is_file():
        try:
            from backpack_brawl_bot.models.catalog_builder import _build_official_hero_map

            raw_off = json.loads(_OFFICIAL_ENCYCLOPEDIA_PATH.read_text(encoding="utf-8"))
            off_hero_map = _build_official_hero_map(raw_off)
            off_items = raw_off.get("items", {})
            if isinstance(off_items, dict):
                for off_id, row in off_items.items():
                    if not isinstance(row, dict):
                        continue
                    slug_id = _slug(str(row.get("id") or off_id))
                    if not slug_id or slug_id in index:
                        continue
                    prof = _build_synergy_profile_from_row(
                        row,
                        enr_items,
                        hero_override=off_hero_map.get(str(off_id)),
                    )
                    if prof is not None:
                        index[prof.item_id] = prof
        except (OSError, ValueError, TypeError):
            pass

    _SYNERGY_INDEX_CACHE = index
    return index


def lookup_item_synergy_profile(item_id: str, label: str = "") -> ItemSynergyProfile | None:
    """Resolve an item's cached `ItemSynergyProfile` by slug or display label."""
    idx = load_wiki_synergy_index()
    for cand in (item_id, label):
        s = _slug(cand)
        if s and s in idx:
            return idx[s]
    return None


def _norm_hero_key(hero: str) -> str:
    return hero.strip().lower().replace("_", " ")


def get_hero_capability_profile(hero: str) -> HeroCapabilityProfile:
    """Return catalog-derived class mechanics and item types for a hero (cached across all 19 heroes)."""
    global _HERO_CAPABILITY_CACHE
    if _HERO_CAPABILITY_CACHE is None:
        idx = load_wiki_synergy_index()
        prod_by_hero: dict[str, set[str]] = {}
        cons_by_hero: dict[str, set[str]] = {}
        types_by_hero: dict[str, set[str]] = {}
        mana_p_cnt: dict[str, int] = {}
        mana_c_cnt: dict[str, int] = {}
        for prof in idx.values():
            hk = _norm_hero_key(prof.hero)
            if hk in ("", "shared", "none"):
                continue
            prod_by_hero.setdefault(hk, set()).update(prof.mechanics_produced)
            cons_by_hero.setdefault(hk, set()).update(prof.mechanics_consumed)
            types_by_hero.setdefault(hk, set()).update(prof.types)
            if "mana" in prof.mechanics_produced:
                mana_p_cnt[hk] = mana_p_cnt.get(hk, 0) + 1
            if "mana" in prof.mechanics_consumed:
                mana_c_cnt[hk] = mana_c_cnt.get(hk, 0) + 1
        cache: dict[str, HeroCapabilityProfile] = {}
        for hk in sorted(set(prod_by_hero) | set(cons_by_hero) | set(types_by_hero)):
            cache[hk] = HeroCapabilityProfile(
                hero_id=hk,
                class_mechanics_produced=frozenset(prod_by_hero.get(hk, ())),
                class_mechanics_consumed=frozenset(cons_by_hero.get(hk, ())),
                class_mana_producer_count=mana_p_cnt.get(hk, 0),
                class_mana_consumer_count=mana_c_cnt.get(hk, 0),
                class_item_types=frozenset(types_by_hero.get(hk, ())),
            )
        _HERO_CAPABILITY_CACHE = cache

    hk = _norm_hero_key(hero)
    found = _HERO_CAPABILITY_CACHE.get(hk)
    if found is not None:
        return found
    # Unknown / default hero: fail open with no false penalties.
    return HeroCapabilityProfile(
        hero_id=hk or "default",
        class_mechanics_produced=frozenset(),
        class_mechanics_consumed=frozenset(),
        class_mana_producer_count=0,
        class_mana_consumer_count=0,
        class_item_types=frozenset(),
    )


def evaluate_unused_benefit_penalty(
    item_id: str,
    label: str,
    board_item_ids: Iterable[str] | None,
    *,
    hero: str,
) -> tuple[float, tuple[str, ...]]:
    """Penalize Shared items whose core benefits this hero and current board cannot use."""
    hk = _norm_hero_key(hero)
    if not hk or hk in ("shared", "default"):
        return 0.0, ()
    prof = lookup_item_synergy_profile(item_id, label)
    if prof is None:
        return 0.0, ()
    # Never penalize hero-native items or bags.
    if _norm_hero_key(prof.hero) == hk or "bag" in prof.types:
        return 0.0, ()

    cap = get_hero_capability_profile(hk)
    if not cap.class_item_types and not cap.class_mechanics_produced and not cap.class_mechanics_consumed:
        return 0.0, ()

    board_produced: set[str] = set()
    board_consumed: set[str] = set()
    board_types: set[str] = set()
    for raw_bid in board_item_ids or ():
        bp = lookup_item_synergy_profile(str(raw_bid))
        if bp is None:
            continue
        board_produced.update(bp.mechanics_produced)
        board_consumed.update(bp.mechanics_consumed)
        board_types.update(bp.types)

    penalty = 0.0
    reasons: list[str] = []

    prod_mana = "mana" in prof.mechanics_produced
    cons_mana = "mana" in prof.mechanics_consumed

    # 1. Pure Mana producer on a hero/board with no Mana sink.
    if prod_mana and not cons_mana and "mana" not in board_consumed:
        if not cap.uses_mana:
            if not prof.has_non_mana_combat_value:
                penalty -= 14.0
                reasons.append("unused_mana_prod(-14.0)")
            else:
                penalty -= 3.5
                reasons.append("minor_unused_mana(-3.5)")
        elif cap.class_mana_consumer_count <= 3 and not prof.has_non_mana_combat_value:
            penalty -= 5.0
            reasons.append("no_board_mana_sink(-5.0)")

    # 2. Mana consumer on a hero/board with no Mana supply.
    if cons_mana and not cap.produces_mana and "mana" not in board_produced:
        if not prod_mana:
            if not prof.has_non_mana_combat_value:
                penalty -= 14.0
                reasons.append("unused_mana_cons(-14.0)")
            else:
                penalty -= 5.0
                reasons.append("partial_unused_mana(-5.0)")
        elif not prof.has_non_mana_combat_value:
            # Crosses HARD_UNUSED_PENALTY_THRESHOLD (-9.0) so pure Mana casters (Willow Wand,
            # Staff of Wisdom, Holy Libram, Arcane Crystal, Magic Essence) lose Tier-A/filler boosts.
            penalty -= 10.0
            reasons.append("off_archetype_mana(-10.0)")

    # 3. Non-Mana mechanic payoff when neither hero class pool nor board produces it.
    unmet_mechs = sorted(
        m
        for m in (prof.mechanics_consumed - {"mana"} - prof.mechanics_produced)
        if m not in cap.class_mechanics_produced and m not in board_produced
    )
    if unmet_mechs:
        penalty -= 9.0
        reasons.append(f"unused_mech_cons({unmet_mechs[0]},-9.0)")

    # 4. Pure star-target-gated utility item when neither class pool nor board has a target tag.
    if prof.pure_star_target_tags and not (
        prof.pure_star_target_tags & (cap.class_item_types | board_types)
    ):
        tag_name = min(prof.pure_star_target_tags)
        penalty -= 12.0
        reasons.append(f"unused_star_tag({tag_name},-12.0)")

    penalty = max(penalty, -20.0)
    return round(penalty, 1), tuple(reasons)

_STAMINA_SUPPLY_KEYWORDS = (
    "banana",
    "apple",
    "stamina",
    "tenacity",
    "wrath potion",
    "heroic potion",
    "heavenly skull",
    "eggnog",
)
_BELT_IDS = ("vanguard_belt", "potion_belt")
_STAMINA_POTION_IDS = (
    "stamina_potion",
    "tenacity_potion",
    "wrath_potion",
    "heroic_potion",
)


@dataclass(frozen=True)
class CraftPathEval:
    """Valuation of how a shop item advances the 391-recipe craft graph."""

    score_delta: float
    direct_results: tuple[str, ...]
    two_step_targets: tuple[str, ...]
    partner_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class BuildArcSummary:
    """Detected archetype and live stamina economy of the current board."""

    arc: str
    buff_counts: dict[str, int]
    debuff_counts: dict[str, int]
    effective_stamina_regen: float
    stamina_demand_per_sec: float


def detect_build_arc(
    board_item_ids: list[str] | set[str],
    catalog: Catalog | None = None,
    *,
    hero: str = "ronan",
    hero_stamina_regen: float = 1.05,
    round_num: int = 1,
) -> BuildArcSummary:
    """Classify the board's active archetype and compute live stamina supply vs demand."""
    buff_counts: dict[str, int] = {}
    debuff_counts: dict[str, int] = {}
    demand = 0.0
    extra_regen = 0.0
    armor_items = 0
    weapon_items = 0
    soul_items = 0
    pumpkin_food_items = 0
    pet_items = 0
    board_lower = [iid.lower() for iid in board_item_ids]
    has_belt = any(b in iid or "belt" in iid for iid in board_lower for b in _BELT_IDS)
    has_stam_pot = any(p in iid for iid in board_lower for p in _STAMINA_POTION_IDS)
    if has_belt and has_stam_pot:
        # Belted Stamina/Tenacity Potion provides 5 charges, covering heavy endgame weapon lines.
        extra_regen += 0.85
    elif has_stam_pot:
        extra_regen += 0.25
    if any("heavenly_skull" in iid for iid in board_lower):
        extra_regen += 0.35

    for item_id in board_item_ids:
        buffs, debuffs = lookup_item_buffs_debuffs(item_id)
        for b in buffs:
            buff_counts[b] = buff_counts.get(b, 0) + 1
        for d in debuffs:
            debuff_counts[d] = debuff_counts.get(d, 0) + 1

        prof = lookup_item_synergy_profile(item_id)
        if prof is not None:
            if "soul_trapper" in prof.mechanics_produced or "soul_trapper" in prof.mechanics_consumed:
                soul_items += 1
                buff_counts["soul_trapper"] = buff_counts.get("soul_trapper", 0) + 1
            if "pumpkin" in prof.types or ("food" in prof.types and prof.hero == "enoch"):
                pumpkin_food_items += 1
            if "pet" in prof.types or "cat" in prof.types:
                pet_items += 1
            for mech in prof.mechanics_produced:
                if mech in ("curse", "blind", "poison", "bleed", "burn", "chill"):
                    debuff_counts[mech] = max(debuff_counts.get(mech, 0), 1)
                else:
                    buff_counts[mech] = max(buff_counts.get(mech, 0), 1)

        absorb = lookup_absorb_effect(item_id)
        if absorb is not None and absorb.get("stamina_gain", 0.0) > 0.0:
            # Food/ingredients trigger roughly every 3.5-4.5s on board.
            extra_regen += float(absorb["stamina_gain"]) / 4.0

        item_def: ItemDef | None = catalog.items.get(item_id) if catalog is not None else None
        if item_def is not None:
            tags_low = {t.lower() for t in item_def.tags}
            if "armor" in tags_low or item_def.armor_gain > 0:
                armor_items += 1
            if "weapon" in tags_low:
                weapon_items += 1
            if item_def.thorns_gain > 0:
                buff_counts["thorns"] = buff_counts.get("thorns", 0) + 1
            if item_def.bleed_apply > 0:
                debuff_counts["bleed"] = debuff_counts.get("bleed", 0) + 1
            if item_def.stamina_cost > 0:
                cd = item_def.cooldown if item_def.cooldown > 0 else 2.2
                demand += item_def.stamina_cost / cd

    if round_num <= 2 or len(board_item_ids) < 3:
        arc = "balanced"
    elif hero.strip().lower() == "enoch":
        soul_pts = (
            soul_items * 2.6
            + buff_counts.get("lifesteal", 0) * 1.4
            + buff_counts.get("max_health", 0) * 1.0
        )
        curse_pts = (
            debuff_counts.get("curse", 0) * 2.2
            + debuff_counts.get("blind", 0) * 1.8
            + debuff_counts.get("poison", 0) * 1.2
        )
        pumpkin_pts = pumpkin_food_items * 2.2 + buff_counts.get("regeneration", 0) * 1.2
        pet_pts = pet_items * 2.5 + buff_counts.get("steal_buff", 0) * 1.5
        best_enoch = max(
            (soul_pts, "soul_scythe"),
            (curse_pts, "curse_drain"),
            (pumpkin_pts, "pumpkin_feast"),
            (pet_pts, "pet_swarm"),
            key=lambda kv: kv[0],
        )
        arc = best_enoch[1] if best_enoch[0] >= 2.5 else "balanced"
    else:
        thorns_pts = buff_counts.get("thorns", 0) * 2.0 + armor_items * 1.5
        bleed_pts = (
            debuff_counts.get("bleed", 0) * 2.2
            + buff_counts.get("empower", 0) * 1.6
            + buff_counts.get("luck", 0) * 1.2
            + weapon_items * 0.6
        )
        haste_pts = (
            buff_counts.get("haste", 0) * 2.0
            + buff_counts.get("regeneration", 0) * 1.5
            + buff_counts.get("lifesteal", 0) * 1.5
        )
        best_score = max(thorns_pts, bleed_pts, haste_pts)
        if best_score < 2.5:
            arc = "balanced"
        elif thorns_pts >= bleed_pts and thorns_pts >= haste_pts:
            arc = "thorns_fortress"
        elif bleed_pts >= haste_pts:
            arc = "crit_bleed"
        else:
            arc = "haste_sustain"

    return BuildArcSummary(
        arc=arc,
        buff_counts=buff_counts,
        debuff_counts=debuff_counts,
        effective_stamina_regen=round(hero_stamina_regen + extra_regen, 4),
        stamina_demand_per_sec=round(demand, 4),
    )


def score_arc_and_wiki_synergy(
    item_id: str,
    label: str,
    arc_summary: BuildArcSummary,
    *,
    catalog: Catalog | None = None,
    hero: str | None = None,
) -> tuple[float, list[str]]:
    """Score how an offer amplifies the board's buff/debuff archetype and absorb economy."""
    delta = 0.0
    reasons: list[str] = []

    if is_season_2_present(item_id) or is_season_2_present(label):
        return -12.0, ["season2_present(-12)"]

    # Speed Essence starred on Shields procs Haste on every block.
    if (
        "speed_essence" in item_id.lower() or "speed essence" in label.lower()
    ) and (
        arc_summary.buff_counts.get("armor", 0) > 0
        or arc_summary.buff_counts.get("shield", 0) > 0
        or arc_summary.buff_counts.get("thorns", 0) > 0
    ):
        delta += 4.5
        reasons.append("speed_essence_shield(+4.5)")

    buffs, debuffs = lookup_item_buffs_debuffs(item_id)
    if not buffs and not debuffs and label:
        buffs, debuffs = lookup_item_buffs_debuffs(label)

    # Archetype buff/debuff synergy from wiki_buffs_debuffs.json
    if arc_summary.arc in _ARC_AFFINITIES:
        aff = _ARC_AFFINITIES[arc_summary.arc]
        arc_gain = 0.0
        for key in (*buffs, *debuffs):
            if key in aff:
                arc_gain += aff[key] * 0.75
        if arc_gain > 0.0:
            capped = min(8.0, round(arc_gain, 1))
            delta += capped
            reasons.append(f"arc_{arc_summary.arc}(+{capped:.1f})")

    # General Ronan buff value even before arc lock (Thorns/Empower/Haste/Luck)
    elif buffs or debuffs:
        gen_gain = 0.0
        for b in buffs:
            if b in ("thorns", "empower", "haste", "luck", "regeneration"):
                gen_gain += 2.0
        for d in debuffs:
            if d in ("bleed",):
                gen_gain += 2.0
        if gen_gain > 0.0:
            capped = min(5.0, gen_gain)
            delta += capped
            reasons.append(f"wiki_buffs(+{capped:.1f})")

    # Absorb effect stamina/heal value from wiki_absorb_effects.json
    absorb = lookup_absorb_effect(item_id) or (lookup_absorb_effect(label) if label else None)
    if absorb is not None:
        stam_gain = float(absorb.get("stamina_gain", 0.0))
        if stam_gain > 0.0:
            ratio = (
                arc_summary.stamina_demand_per_sec / max(0.3, arc_summary.effective_stamina_regen)
            )
            if ratio >= 0.85:
                bonus = min(8.0, round(stam_gain * 10.0, 1))
                delta += bonus
                reasons.append(f"stamina_supply(+{bonus:.1f})")
            else:
                delta += 2.0
                reasons.append("absorb_stam(+2.0)")

    # Empirical live-telemetry calibration delta (only when round-normalized to prevent Simpson's paradox).
    # Prefer hero-specific deltas when available in by_hero, falling back to combined all-hero deltas.
    feedback = load_live_calibration_feedback()
    if feedback.get("round_normalized") is True:
        hero_key = (hero or "").strip().lower()
        by_hero = feedback.get("by_hero") if isinstance(feedback.get("by_hero"), dict) else {}
        hero_fb = by_hero.get(hero_key) if hero_key and isinstance(by_hero.get(hero_key), dict) else None
        hero_deltas = hero_fb.get("item_score_deltas", {}) if hero_fb else {}
        global_deltas = feedback.get("item_score_deltas", {})
        emp = None
        if isinstance(hero_deltas, dict) and item_id in hero_deltas:
            emp = hero_deltas.get(item_id)
        elif isinstance(global_deltas, dict):
            emp = global_deltas.get(item_id)
        if isinstance(emp, (int, float)) and abs(float(emp)) >= 0.5:
            clamped = max(-4.0, min(4.0, float(emp)))
            delta += clamped
            reasons.append(f"live_cal({clamped:+.1f})")

    del catalog
    return round(delta, 2), reasons


def evaluate_stamina_curve(
    *,
    offer_stamina_cost: float,
    offer_cooldown: float,
    offer_label: str,
    arc_summary: BuildArcSummary,
    max_stamina_ratio: float = 1.25,
    overdraft_penalty: float = 8.0,
    weapons_count: int = 0,
) -> tuple[float, str | None]:
    """Evaluate dynamic stamina-curve fit of an offer against actual board demand/regen."""
    regen = max(0.4, arc_summary.effective_stamina_regen)
    if offer_stamina_cost <= 0.0:
        # Boost stamina food/potions when board is running tight on stamina.
        if (
            arc_summary.stamina_demand_per_sec / regen >= 0.90
            and any(k in offer_label.lower() for k in _STAMINA_SUPPLY_KEYWORDS)
        ):
            return 6.0, "need_stamina_regen(+6)"
        return 0.0, None

    eff_cd = offer_cooldown if offer_cooldown > 0.0 else 2.2
    projected = arc_summary.stamina_demand_per_sec + (offer_stamina_cost / eff_cd)
    ratio = projected / regen
    if weapons_count >= 2 and ratio > max_stamina_ratio:
        excess = min(2.0, ratio - max_stamina_ratio)
        pen = round(overdraft_penalty * (0.65 + 0.7 * excess), 1)
        return -pen, f"stamina_curve({projected:.2f}/{regen:.2f},-{pen:.1f})"
    if ratio <= max_stamina_ratio * 0.95 and weapons_count < 3:
        return 3.0, "stamina_headroom(+3)"
    return 0.0, None


def _get_recipe_by_ing(catalog: Catalog) -> dict[str, tuple[str, ...]]:
    """Return cached reverse index `{ingredient_id: (result_id, ...)}` for `catalog`."""
    multi = getattr(catalog, "multi_recipes", ())
    cache_key = (id(catalog), len(catalog.recipes), len(multi))
    cached = _RECIPE_BY_ING_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raw: dict[str, list[str]] = {}
    for rec in catalog.recipes.values():
        for ing in rec.ingredients:
            raw.setdefault(ing, []).append(rec.result_id)
    for m_ings, m_res in multi:
        for ing in m_ings:
            raw.setdefault(ing, []).append(m_res)
    built = {k: tuple(v) for k, v in raw.items()}
    _RECIPE_BY_ING_CACHE[cache_key] = built
    return built


def score_craft_path(
    item_id: str,
    board_item_ids: Iterable[str],
    catalog: Catalog,
    *,
    hero: str = "ronan",
) -> CraftPathEval:
    """Value 1-step completions, 2-step endgame chains, and partial 3+/4-ing multi-recipes."""
    if not item_id or not board_item_ids:
        return CraftPathEval(0.0, (), (), (), "")

    board_counts = Counter(board_item_ids)
    if not board_counts:
        return CraftPathEval(0.0, (), (), (), "")

    direct_results: list[str] = []
    partial_results: list[str] = []
    two_step_targets: list[str] = []
    partner_ids: set[str] = set()

    by_ing = _get_recipe_by_ing(catalog)

    best_direct_val = 0.0
    best_partial_val = 0.0
    best_two_step_val = 0.0

    def _hero_ok(item_def: ItemDef | None) -> bool:
        if item_def is None:
            return True
        return _norm_hero_key(item_def.hero) in ("shared", _norm_hero_key(hero), "")

    def _is_unused_shared_result(res_id: str, res_def: ItemDef | None) -> bool:
        if res_def is not None and _norm_hero_key(res_def.hero) not in ("shared", ""):
            return False
        pen, _ = evaluate_unused_benefit_penalty(res_id, "", board_counts.keys(), hero=hero)
        return pen <= HARD_UNUSED_PENALTY_THRESHOLD

    def _leads_to_hero_native(res_id: str) -> bool:
        hk = _norm_hero_key(hero)
        for nxt in by_ing.get(res_id, ()):
            nxt_def = catalog.items.get(nxt)
            if nxt_def is not None and _norm_hero_key(nxt_def.hero) == hk:
                return True
        return False

    def _register_direct(res_id: str, partners: tuple[str, ...]) -> None:
        nonlocal best_direct_val, best_two_step_val
        res_def = catalog.items.get(res_id)
        if not _hero_ok(res_def):
            return
        if _is_unused_shared_result(res_id, res_def) and not _leads_to_hero_native(res_id):
            return
        partner_ids.update(partners)
        direct_results.append(res_id)
        res_tier = _RARITY_TIER.get(res_def.rarity.lower(), 2) if res_def is not None else 2
        val = 12.0 + 2.2 * res_tier
        if res_def is not None and "weapon" in {t.lower() for t in res_def.tags}:
            val += 3.0
        best_direct_val = max(best_direct_val, val)

        # Check 2-step chain: does `res_id` build into an Epic/Legendary/Mythic upgrade?
        for next_res_id in by_ing.get(res_id, ()):
            next_def = catalog.items.get(next_res_id)
            if next_def is None or not _hero_ok(next_def):
                continue
            if _is_unused_shared_result(next_res_id, next_def):
                continue
            next_tier = _RARITY_TIER.get(next_def.rarity.lower(), 2)
            if next_tier >= 4:
                two_step_targets.append(next_res_id)
                best_two_step_val = max(best_two_step_val, 4.0 + 1.5 * (next_tier - 3))

    for rec in catalog.recipes.values():
        ings = rec.ingredients
        if item_id not in ings:
            continue
        other = ings[1] if ings[0] == item_id else ings[0]
        if board_counts[other] < 1:
            continue
        _register_direct(rec.result_id, (other,))

    # Support 3+-ingredient recipes with exact multiset counts (e.g. 3x rock -> boulder,
    # Steel Pickaxe + Emerald + Adamantite Ore -> Adamantite Axepick) plus N-1 partial progress.
    for m_ings, m_res in getattr(catalog, "multi_recipes", ()):
        if item_id not in m_ings:
            continue
        req_counts = Counter(m_ings)
        # Only credit if the offered item actually fills a deficit in this recipe.
        if board_counts[item_id] >= req_counts[item_id]:
            continue
        rem_counts = Counter(req_counts)
        rem_counts[item_id] -= 1
        if rem_counts[item_id] <= 0:
            del rem_counts[item_id]
        missing_after = sum(max(0, cnt - board_counts[k]) for k, cnt in rem_counts.items())
        if missing_after == 0:
            _register_direct(m_res, tuple(rem_counts.keys()))
        elif missing_after == 1 and len(m_ings) >= 3:
            res_def = catalog.items.get(m_res)
            if res_def is not None and _hero_ok(res_def) and not _is_unused_shared_result(m_res, res_def):
                res_tier = _RARITY_TIER.get(res_def.rarity.lower(), 2)
                is_hero_res = _norm_hero_key(res_def.hero) == _norm_hero_key(hero)
                if res_tier >= 3 or is_hero_res:
                    have_now = sum(min(cnt, board_counts[k]) for k, cnt in rem_counts.items())
                    if have_now >= 1:
                        partial_val = min(13.0, 6.5 + 1.2 * res_tier + (1.5 if is_hero_res else 0.0))
                        best_partial_val = max(best_partial_val, partial_val)
                        partial_results.append(m_res)
                        partner_ids.update(k for k in rem_counts if board_counts[k] >= 1)

    if not direct_results and not partial_results:
        return CraftPathEval(0.0, (), (), (), "")

    if direct_results:
        total = round(min(26.0, best_direct_val + best_two_step_val), 1)
        parts = [f"craft_1step({direct_results[0]},+{best_direct_val:.1f})"]
        if two_step_targets:
            parts.append(f"craft_2step({two_step_targets[0]},+{best_two_step_val:.1f})")
    else:
        total = round(best_partial_val, 1)
        parts = [f"craft_partial({partial_results[0]},+{best_partial_val:.1f})"]
    return CraftPathEval(
        score_delta=total,
        direct_results=tuple(dict.fromkeys(direct_results)),
        two_step_targets=tuple(dict.fromkeys(two_step_targets)),
        partner_ids=tuple(sorted(partner_ids)),
        reason=" ".join(parts),
    )


def get_dynamic_craft_partners(item_id: str, catalog: Catalog) -> set[str]:
    """Return all partner item IDs that combine with `item_id` across 2-ing and 3+-ing recipes."""
    partners: set[str] = set()
    for rec in catalog.recipes.values():
        if item_id == rec.ingredients[0]:
            partners.add(rec.ingredients[1])
        elif item_id == rec.ingredients[1]:
            partners.add(rec.ingredients[0])
    for m_ings, _ in getattr(catalog, "multi_recipes", ()):
        if item_id in m_ings:
            for ing in m_ings:
                if ing != item_id:
                    partners.add(ing)
    return partners


def _hero_mechanic_weights(hero: str) -> dict[str, float]:
    hk = _norm_hero_key(hero)
    underscored = hk.replace(" ", "_")
    if underscored in _HERO_CORE_MECHANICS:
        return _HERO_CORE_MECHANICS[underscored]
    if hk in _HERO_CORE_MECHANICS:
        return _HERO_CORE_MECHANICS[hk]
    start_stat = _load_hero_start_stats().get(hk)
    weights: dict[str, float] = {}
    if start_stat:
        weights[start_stat] = 4.5
    return weights


def has_hero_aligned_future_craft(
    item_id: str,
    catalog: Catalog | None,
    *,
    hero: str = "enoch",
) -> tuple[bool, str]:
    """Return `(True, target_id)` only if `item_id` crafts into a hero-exclusive or hero-aligned upgrade.

    Prevents blind `craft(+12)` spam on random off-class filler (Sash, Traveler's Hat, Nightshade).
    """
    slug = _slug(item_id)
    if not slug:
        return False, ""
    hk = _norm_hero_key(hero)
    hero_mechs = _hero_mechanic_weights(hk)
    candidate_results: list[str] = []

    if catalog is not None:
        candidate_results.extend(_get_recipe_by_ing(catalog).get(slug, ()))

    best_target = ""
    best_rank = 0
    for res_id in candidate_results:
        prof = lookup_item_synergy_profile(res_id)
        if prof is None:
            continue
        prof_hk = _norm_hero_key(prof.hero)
        if prof_hk == hk:
            tier = _RARITY_TIER.get(prof.rarity, 2)
            rank = 10 + tier
            if rank > best_rank:
                best_rank = rank
                best_target = res_id
        elif prof_hk in ("shared", ""):
            res_pen, _ = evaluate_unused_benefit_penalty(res_id, "", None, hero=hk)
            if res_pen <= HARD_UNUSED_PENALTY_THRESHOLD:
                continue
            tier = _RARITY_TIER.get(prof.rarity, 2)
            aligned_mechs = sum(
                hero_mechs.get(m, 0.0)
                for m in (prof.mechanics_produced | prof.mechanics_consumed)
            )
            if tier >= 4 and aligned_mechs >= 4.0:
                rank = tier
                if rank > best_rank:
                    best_rank = rank
                    best_target = res_id

    return (bool(best_target), best_target)


def score_item_synergy(
    item_id: str,
    label: str,
    board_item_ids: list[str] | set[str] | tuple[str, ...] | None,
    *,
    hero: str = "enoch",
    catalog: Catalog | None = None,
    round_num: int = 1,
    arc_summary: BuildArcSummary | None = None,
) -> ItemSynergyEval:
    """Evaluate data-driven hero-to-item and item-to-item synergy for a shop offer.

    Combines four grounded signals from `wikigg_items.json`, `wikigg_heroes.json`,
    `wiki_catalog_enrichment.json`, and `wiki_buffs_debuffs.json`:
      1. Hero-to-item fit (hero-exclusive kit, hero core mechanics, Bag of Lost Souls cadence).
      2. Bidirectional star-tag compatibility with items currently on the board.
      3. Item-to-item producer/consumer mechanic amplification with current board items.
      4. Active build-arc alignment (e.g., Enoch `soul_scythe`, `curse_drain`, `pumpkin_feast`, `pet_swarm`).
    """
    prof = lookup_item_synergy_profile(item_id, label)
    if prof is None:
        return ItemSynergyEval(0.0, 0.0, 0.0, 0.0, 0.0, (), (), ())

    h = _norm_hero_key(hero)
    prof_hk = _norm_hero_key(prof.hero)
    reasons: list[str] = []
    hero_delta = 0.0
    star_delta = 0.0
    mechanic_delta = 0.0
    arc_delta = 0.0
    matched_stars: list[str] = []
    matched_mechs: list[str] = []

    # 1. Hero-to-item synergy (native kit + core mechanics + Hero Bag fast cadence)
    if prof_hk == h:
        hero_delta += 6.0
        reasons.append(f"hero_{h}(+6.0)")
    elif prof_hk not in ("shared", ""):
        hero_delta -= 6.0
        reasons.append(f"other_hero_{prof.hero}(-6.0)")

    hero_mechs = _hero_mechanic_weights(h)
    mech_pts = 0.0
    mech_hits: list[str] = []
    for m in sorted(prof.mechanics_produced | prof.mechanics_consumed):
        w = hero_mechs.get(m, 0.0)
        if w > 0.0:
            mech_pts += w * 0.7
            mech_hits.append(m)
    if mech_pts > 0.0:
        capped_hm = round(min(7.5, mech_pts), 1)
        hero_delta += capped_hm
        reasons.append(f"hero_mech({','.join(mech_hits[:2])},+{capped_hm:.1f})")

    # Enoch's Bag of Lost Souls grants +3 Max Health on every activation inside the bag.
    if (
        h == "enoch"
        and "bag" not in prof.types
        and 0.0 < prof.cooldown <= 3.5
        and (prof.hero == "enoch" or mech_pts > 0.0 or "weapon" in prof.types or "pet" in prof.types)
    ):
        hero_delta += 2.0
        reasons.append("soul_bag_fast(+2.0)")

    # 2. Item-to-item star-tag & mechanic synergy against current board items
    board_profiles: list[ItemSynergyProfile] = []
    seen_board: set[str] = set()
    for raw_bid in board_item_ids or ():
        bp = lookup_item_synergy_profile(str(raw_bid))
        if bp is not None and bp.item_id not in seen_board:
            seen_board.add(bp.item_id)
            board_profiles.append(bp)

    if board_profiles and "bag" not in prof.types:
        inbound_hits: list[str] = []
        outbound_hits: list[str] = []
        for bp in board_profiles:
            if bp.star_target_tags and (bp.star_target_tags & prof.types):
                inbound_hits.append(bp.item_id)
            if prof.star_target_tags and (prof.star_target_tags & bp.types):
                outbound_hits.append(bp.item_id)

        if inbound_hits:
            in_pts = round(min(9.0, 3.5 * len(inbound_hits)), 1)
            if prof_hk != h:
                in_pts = round(in_pts * 0.55, 1)
            star_delta += in_pts
            matched_stars.extend(inbound_hits[:3])
            reasons.append(f"star_fit_board({','.join(inbound_hits[:2])},+{in_pts:.1f})")
        if outbound_hits:
            out_pts = round(min(8.0, 3.0 * len(outbound_hits)), 1)
            if prof_hk != h:
                out_pts = round(out_pts * 0.55, 1)
            star_delta += out_pts
            for bid in outbound_hits[:3]:
                if bid not in matched_stars:
                    matched_stars.append(bid)
            reasons.append(f"stars_want_board({','.join(outbound_hits[:2])},+{out_pts:.1f})")

        # Producer <-> Consumer mechanic pairing + shared archetype mechanic stacking
        board_produced: set[str] = set()
        board_consumed: set[str] = set()
        for bp in board_profiles:
            board_produced.update(bp.mechanics_produced)
            board_consumed.update(bp.mechanics_consumed)

        direct_pairs = (prof.mechanics_produced & board_consumed) | (
            prof.mechanics_consumed & board_produced
        )
        cap = get_hero_capability_profile(h)
        stack_allowed = set(hero_mechs.keys())
        if not cap.uses_mana:
            stack_allowed.discard("mana")
        stack_pairs = (prof.mechanics_produced & board_produced) & stack_allowed
        pair_pts = 0.0
        for m in sorted(direct_pairs):
            pair_pts += 3.5
            matched_mechs.append(m)
        for m in sorted(stack_pairs - direct_pairs):
            pair_pts += 1.8
            matched_mechs.append(m)
        if pair_pts > 0.0:
            capped_mp = round(min(7.5, pair_pts), 1)
            mechanic_delta += capped_mp
            reasons.append(f"mech_pair({','.join(matched_mechs[:2])},+{capped_mp:.1f})")

    # 3. Active build-arc amplification
    if arc_summary is None and board_item_ids:
        arc_summary = detect_build_arc(
            list(board_item_ids),
            catalog=catalog,
            hero=h,
            round_num=round_num,
        )
    if arc_summary is not None and arc_summary.arc in _ARC_AFFINITIES:
        aff = _ARC_AFFINITIES[arc_summary.arc]
        arc_pts = sum(
            aff[m] * 0.65
            for m in (prof.mechanics_produced | prof.mechanics_consumed)
            if m in aff
        )
        if arc_pts > 0.0:
            arc_delta = round(min(6.0, arc_pts), 1)
            reasons.append(f"arc_{arc_summary.arc}(+{arc_delta:.1f})")

    raw_total = hero_delta + star_delta + mechanic_delta + arc_delta
    # Common/Uncommon generic Shared items give tiny raw stats (e.g., Sash +1 Luck, Nightshade 2 Poison);
    # scale down their passive synergy so they never beat hero-native or Epic+ synergy cards.
    if prof_hk != h and prof.rarity in ("common", "uncommon") and raw_total > 0.0:
        raw_total *= 0.45
    total = round(raw_total, 1)
    return ItemSynergyEval(
        total=total,
        hero_delta=round(hero_delta, 1),
        star_delta=round(star_delta, 1),
        mechanic_delta=round(mechanic_delta, 1),
        arc_delta=round(arc_delta, 1),
        matched_stars=tuple(matched_stars),
        matched_mechanics=tuple(matched_mechs),
        reasons=tuple(reasons),
    )
