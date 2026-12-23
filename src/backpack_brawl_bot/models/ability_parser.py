"""Structured Season 8 ability, taxonomy, star-clause, and bag parser.

Single source of truth for parsing ``data/official_encyclopedia.json`` item
abilities, canonical item types & subtypes (all 41 official types), canonical
``[Bracket]`` tokens (all 58 official tokens plus Season 8 mechanics), star
clauses, quantitative mechanic rates, and all 34 Bags.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Default path to the official Backpack Brawl encyclopedia dataset.
_DEFAULT_ENCYCLOPEDIA_PATH: Path = (
    Path(__file__).resolve().parents[3] / "data" / "official_encyclopedia.json"
)

# Typical mid/late-game combat horizon (seconds) used to amortize one-shot
# battle-start, time-phase, and HP-threshold triggers into per-second rates.
COMBAT_WINDOW_S: float = 15.0

# Time-of-day transition timestamps in Backpack Brawl combat (seconds).
TIME_PHASE_START_S: dict[str, float] = {
    "dawn": 0.0,
    "day": 10.0,
    "dusk": 20.0,
    "night": 30.0,
}

# ---------------------------------------------------------------------------
# 1. Canonical Item Type & Subtype Taxonomy (All 41 official types)
# ---------------------------------------------------------------------------

OFFICIAL_ITEM_TYPES: frozenset[str] = frozenset(
    {
        "abyssal",
        "accessory",
        "armor",
        "bag",
        "bargain",
        "bee",
        "bell",
        "bloomer",
        "bolt",
        "bomb",
        "bramble",
        "butterfly",
        "cat",
        "charm",
        "crab",
        "dart",
        "deep",
        "fish",
        "fly",
        "food",
        "fungus",
        "golem",
        "honey",
        "ingredient",
        "jelly_bean",
        "katana",
        "lobster",
        "melee_weapon",
        "mineral",
        "part",
        "pet",
        "plant",
        "potion",
        "pumpkin",
        "ranged_weapon",
        "rat",
        "rune",
        "scroll",
        "shallow",
        "skull",
        "tool",
    }
)

# Subtype -> direct parent types. `expand_item_types` computes transitive closure.
SUBTYPE_PARENTS: dict[str, tuple[str, ...]] = {
    "melee_weapon": ("melee", "weapon"),
    "ranged_weapon": ("ranged", "weapon"),
    "melee": ("weapon",),
    "ranged": ("weapon",),
    "katana": ("melee", "weapon"),
    "dagger": ("melee", "weapon"),
    "bolt": ("ranged", "weapon"),
    "dart": ("ranged", "weapon"),
    "fish": ("food",),
    "honey": ("food", "ingredient"),
    "jelly_bean": ("food", "ingredient"),
    "candy": ("food",),
    "bee": ("pet",),
    "fly": ("pet",),
    "butterfly": ("pet",),
    "rat": ("pet",),
    "crab": ("pet",),
    "lobster": ("pet",),
    "golem": ("pet", "mineral"),
    "cat": ("pet",),
    "bramble": ("plant",),
    "bloomer": ("plant",),
    "plant": ("nature",),
    "herb": ("nature",),
    "fungus": ("nature",),
    "bomb": ("accessory", "tool"),
    "part": ("accessory", "tool"),
    "bargain": ("accessory",),
    "bell": ("accessory",),
    "charm": ("accessory",),
    "rune": ("accessory",),
    "scroll": ("accessory",),
    "shallow": ("fishing",),
    "deep": ("fishing",),
    "abyssal": ("fishing",),
}

# Broad top-level combat item tags used by universal "item inside" bags so
# `placement._tags_match(bag_bonus_tags, item.tags)` matches all combat items.
UNIVERSAL_BAG_ITEM_TAGS: tuple[str, ...] = (
    "weapon",
    "melee",
    "ranged",
    "armor",
    "accessory",
    "food",
    "pet",
    "potion",
    "tool",
    "plant",
    "fungus",
    "mineral",
)

# Plural / display-name / legacy aliases normalized by `normalize_item_type`.
ITEM_TYPE_ALIASES: dict[str, str] = {
    "accessories": "accessory",
    "armors": "armor",
    "bags": "bag",
    "bargains": "bargain",
    "bees": "bee",
    "bells": "bell",
    "bloomers": "bloomer",
    "bolts": "bolt",
    "bombs": "bomb",
    "brambles": "bramble",
    "butterflies": "butterfly",
    "candies": "candy",
    "cats": "cat",
    "charms": "charm",
    "crabs": "crab",
    "daggers": "dagger",
    "darts": "dart",
    "dragonleaves": "dragonleaf",
    "fishes": "fish",
    "flies": "fly",
    "foods": "food",
    "fungi": "fungus",
    "golems": "golem",
    "herbs": "herb",
    "honeys": "honey",
    "ingredients": "ingredient",
    "insects": "insect",
    "jelly_beans": "jelly_bean",
    "jellybean": "jelly_bean",
    "jellybeans": "jelly_bean",
    "katanas": "katana",
    "lights": "light",
    "lobsters": "lobster",
    "melee_weapons": "melee_weapon",
    "minerals": "mineral",
    "mushroom": "fungus",
    "mushrooms": "fungus",
    "parts": "part",
    "pets": "pet",
    "plants": "plant",
    "potions": "potion",
    "pumpkins": "pumpkin",
    "ranged_weapons": "ranged_weapon",
    "rats": "rat",
    "runes": "rune",
    "scrolls": "scroll",
    "skulls": "skull",
    "tools": "tool",
    "treats": "treat",
    "weapons": "weapon",
}

# Root official types that are NOT subtypes of another official type.
_ROOT_ITEM_TYPES: frozenset[str] = frozenset(
    {
        "accessory",
        "armor",
        "bag",
        "food",
        "fungus",
        "ingredient",
        "melee_weapon",
        "mineral",
        "pet",
        "plant",
        "potion",
        "ranged_weapon",
        "skull",
        "tool",
    }
)

# ---------------------------------------------------------------------------
# 2. Canonical [Bracket] Token Registry (All 58 official tokens)
# ---------------------------------------------------------------------------

OFFICIAL_BRACKET_TOKENS: dict[str, str] = {
    "Accuracy": "accuracy",
    "Armor": "armor",
    "Bleed": "bleed",
    "Blind": "blind",
    "Buff": "buff",
    "Burn": "burn",
    "Chill": "chill",
    "Cooldown": "cooldown",
    "Crit Chance": "crit_chance",
    "Crit Damage": "crit_damage",
    "Curse": "curse",
    "Damage": "damage",
    "Dawn": "dawn",
    "Day": "day",
    "Debuff": "debuff",
    "Disable": "disable",
    "Dodge": "dodge",
    "Dusk": "dusk",
    "Empower": "empower",
    "Fatigue": "fatigue",
    "Gold": "gold",
    "Haste": "haste",
    "Health": "health",
    "Insanity": "insanity",
    "Lifesteal": "lifesteal",
    "Luck": "luck",
    "Mana": "mana",
    "Max Health": "max_health",
    "Melee": "melee",
    "Night": "night",
    "Pet": "pet",
    "Poison": "poison",
    "Ranged": "ranged",
    "Regeneration": "regeneration",
    "Resist": "resist",
    "Seal": "seal",
    "Slow": "slow",
    "Soul": "soul",
    "Stamina": "stamina",
    "Stamina Recovery": "stamina_recovery",
    "Star": "star",
    "Static": "static",
    "Stun": "stun",
    "Thorns": "thorns",
    "Type Accessory": "type_accessory",
    "Type Armor": "type_armor",
    "Type Bag": "type_bag",
    "Type Charm": "type_charm",
    "Type Fish": "type_fish",
    "Type Food": "type_food",
    "Type Fungus": "type_fungus",
    "Type Ingredient": "type_ingredient",
    "Type Mineral": "type_mineral",
    "Type Plant": "type_plant",
    "Type Potion": "type_potion",
    "Type Rat": "type_rat",
    "Type Skull": "type_skull",
    "Type Tool": "type_tool",
}

# Lowercase lookup table for official tokens + aliases (including Frost -> chill
# and unbracketed Season 8 mechanics like Light, Bloom, Cleanse, Steal, Invulnerable).
BRACKET_TOKEN_ALIASES: dict[str, str] = {
    **{k.lower(): v for k, v in OFFICIAL_BRACKET_TOKENS.items()},
    **{v: v for v in OFFICIAL_BRACKET_TOKENS.values()},
    "frost": "chill",
    "regen": "regeneration",
    "soul_trapper": "soul",
    "soul trapper": "soul",
    "crit": "crit_chance",
    "critical chance": "crit_chance",
    "critical damage": "crit_damage",
    "max hp": "max_health",
    "hp": "health",
    "light": "light",
    "bloom": "bloom",
    "cleanse": "cleanse",
    "steal": "steal",
    "invulnerable": "invulnerable",
}

BRACKET_TOKEN_CATEGORIES: dict[str, str] = {
    # Buffs
    "armor": "buff",
    "dodge": "buff",
    "empower": "buff",
    "haste": "buff",
    "invulnerable": "buff",
    "lifesteal": "buff",
    "luck": "buff",
    "regeneration": "buff",
    "resist": "buff",
    "thorns": "buff",
    # Debuffs
    "bleed": "debuff",
    "blind": "debuff",
    "burn": "debuff",
    "chill": "debuff",
    "curse": "debuff",
    "insanity": "debuff",
    "poison": "debuff",
    "seal": "debuff",
    "slow": "debuff",
    # Control
    "disable": "control",
    "stun": "control",
    # Time phases
    "dawn": "time_phase",
    "day": "time_phase",
    "dusk": "time_phase",
    "night": "time_phase",
    # Resources
    "health": "resource",
    "mana": "resource",
    "max_health": "resource",
    "stamina": "resource",
    # Stats
    "accuracy": "stat",
    "cooldown": "stat",
    "crit_chance": "stat",
    "crit_damage": "stat",
    "damage": "stat",
    "stamina_recovery": "stat",
    # Mechanics
    "bloom": "mechanic",
    "cleanse": "mechanic",
    "fatigue": "mechanic",
    "light": "mechanic",
    "soul": "mechanic",
    "static": "mechanic",
    "steal": "mechanic",
    # Economy / Positioning / Meta
    "gold": "economy",
    "star": "positioning",
    "buff": "meta",
    "debuff": "meta",
    # Item types
    "melee": "item_type",
    "pet": "item_type",
    "ranged": "item_type",
    "type_accessory": "item_type",
    "type_armor": "item_type",
    "type_bag": "item_type",
    "type_charm": "item_type",
    "type_fish": "item_type",
    "type_food": "item_type",
    "type_fungus": "item_type",
    "type_ingredient": "item_type",
    "type_mineral": "item_type",
    "type_plant": "item_type",
    "type_potion": "item_type",
    "type_rat": "item_type",
    "type_skull": "item_type",
    "type_tool": "item_type",
}

# Mapping from `[Type X]` or `[Melee]`/`[Ranged]`/`[Pet]` bracket tokens to item type tags.
_BRACKET_TO_ITEM_TYPE: dict[str, str] = {
    "melee": "melee",
    "ranged": "ranged",
    "pet": "pet",
    "type_accessory": "accessory",
    "type_armor": "armor",
    "type_bag": "bag",
    "type_charm": "charm",
    "type_fish": "fish",
    "type_food": "food",
    "type_fungus": "fungus",
    "type_ingredient": "ingredient",
    "type_mineral": "mineral",
    "type_plant": "plant",
    "type_potion": "potion",
    "type_rat": "rat",
    "type_skull": "skull",
    "type_tool": "tool",
}

# Mechanics tracked in `mechanics_produced*` / `mechanics_consumed*`.
_BUFF_MECHANICS: frozenset[str] = frozenset(
    {
        "armor",
        "dodge",
        "empower",
        "haste",
        "health",
        "invulnerable",
        "lifesteal",
        "luck",
        "mana",
        "max_health",
        "regeneration",
        "resist",
        "stamina",
        "stamina_recovery",
        "thorns",
        "buff",
        "cleanse",
        "steal",
        "soul",
        "static",
        "bloom",
        "light",
    }
)

_DEBUFF_MECHANICS: frozenset[str] = frozenset(
    {
        "bleed",
        "blind",
        "burn",
        "chill",
        "curse",
        "debuff",
        "disable",
        "fatigue",
        "insanity",
        "poison",
        "seal",
        "slow",
        "stun",
    }
)

_ALL_TRACKED_MECHANICS: frozenset[str] = _BUFF_MECHANICS | _DEBUFF_MECHANICS | frozenset(
    {"dawn", "day", "dusk", "night"}
)

_RARITY_MULTIPLIER: dict[str, float] = {
    "common": 0.90,
    "uncommon": 1.00,
    "rare": 1.10,
    "epic": 1.20,
    "legendary": 1.30,
    "mythic": 1.40,
    "unique": 1.35,
    "relic": 1.35,
    "special": 1.15,
}

# ---------------------------------------------------------------------------
# 3. Frozen Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StarClause:
    """Structured star-positioning rule extracted from an item's abilities."""

    target_types: tuple[str, ...] = ()
    requires_distinct_type: bool = False
    requires_empty_star: bool = False
    effect_kind: str = "other"
    magnitude: float = 0.0
    cadence_s: float = 0.0
    is_self_buff: bool = False
    buffs_star_target: bool = False
    raw_text: str = ""


@dataclass(frozen=True)
class AbilityClause:
    """Single parsed ability block (trigger + effects + extracted metadata)."""

    trigger_kind: str
    raw_trigger: str = ""
    effects: tuple[str, ...] = ()
    cadence_s: float = 0.0
    time_phases: tuple[str, ...] = ()
    hp_threshold_pct: float | None = None
    probability: float = 1.0
    bracket_tokens: tuple[str, ...] = ()
    star_clauses: tuple[StarClause, ...] = ()


@dataclass(frozen=True)
class BagSpec:
    """Parsed placement & passive rule specification for a Backpack Brawl Bag."""

    item_id: str
    name: str
    rarity: str
    hero: str = "shared"
    is_starting_hero_bag: bool = False
    is_round8_unique_bag: bool = False
    cell_count: int = 0
    eligible_tags: tuple[str, ...] = ()
    combat_tags: tuple[str, ...] = ()
    shop_condition_tags: tuple[str, ...] = ()
    applies_to_all_items: bool = False
    bonus_kind: str = "none"
    bonus_value: float = 0.0
    requires_cooldown: bool = False
    special_rules: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedItemAbilities:
    """Complete structured ability profile for one encyclopedia item."""

    item_id: str
    name: str
    hero: str
    rarity: str
    raw_types: tuple[str, ...] = ()
    expanded_types: frozenset[str] = frozenset()
    subtypes: tuple[str, ...] = ()
    counts_as: dict[str, int] = field(default_factory=dict)
    clauses: tuple[AbilityClause, ...] = ()
    star_clauses: tuple[StarClause, ...] = ()
    star_target_tags: tuple[str, ...] = ()
    requires_distinct_star_types: bool = False
    requires_empty_star: bool = False
    bracket_tokens: frozenset[str] = frozenset()
    mechanics_produced_rate: dict[str, float] = field(default_factory=dict)
    mechanics_consumed_rate: dict[str, float] = field(default_factory=dict)
    mechanics_produced: frozenset[str] = frozenset()
    mechanics_consumed: frozenset[str] = frozenset()
    stamina_per_sec: float = 0.0
    mana_net_per_sec: float = 0.0
    ramp_seconds: float = 0.0
    self_downsides: tuple[str, ...] = ()
    absorbs_tags: tuple[str, ...] = ()
    generates_items: tuple[str, ...] = ()
    star_count: int = 0
    bag_spec: BagSpec | None = None


# ---------------------------------------------------------------------------
# 4. Compiled Regexes
# ---------------------------------------------------------------------------

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_NUM_EXPR = r"(\d+(?:\.\d+)?)(?:\s*-\s*(\d+(?:\.\d+)?))?"

_EVERY_SEC_RE = re.compile(r"\bevery\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?\b", re.IGNORECASE)
_AFTER_SEC_RE = re.compile(r"\bafter\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?\b", re.IGNORECASE)
_EVERY_N_HITS_RE = re.compile(r"\bevery\s+(\d+)\s+hits?\b", re.IGNORECASE)
_HP_BELOW_RE = re.compile(r"\bhealth\s+below\s+(\d+(?:\.\d+)?)%", re.IGNORECASE)
_CHANCE_RE = re.compile(r"(\d+(?:\.\d+)?)%(?:\s*→\s*(\d+(?:\.\d+)?)%)?\s*(?:chance|to\b)", re.IGNORECASE)
_DISCHARGE_RE = re.compile(r"\bdischarge\s*\(\s*(\d+(?:\.\d+)?)\s*\[?static\]?\s*\)", re.IGNORECASE)
_COUNTS_AS_RE = re.compile(r"\bthis\s+counts\s+as\s+(?:(\d+)|an?)\s+([A-Za-z][A-Za-z0-9' -]{1,28})", re.IGNORECASE)

_DISTINCT_STAR_RE = re.compile(
    r"\b(?:of\s+another\s+type|different\s+(?:\[star\]\s+)?(?:\[type\s+)?\w+|unique\s+type|distinct)\b",
    re.IGNORECASE,
)
_EMPTY_STAR_RE = re.compile(r"\[star\]\s+empty\s+bag\s+slot|\bempty\s+\[star\]\s+bag\s+slot|\bempty\s+bag\s+slot", re.IGNORECASE)
_STAR_WILDCARD_RE = re.compile(r"\[star\]\s+items?\b", re.IGNORECASE)

# Explicit named item / unbracketed subtype tokens that appear directly after `[Star]`
# or inside bag abilities (`[Star] Dragonleaf`, `[Star] Bloomers`, `Katana inside`, etc.).
_UNBRACKETED_TARGET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bloomer", re.compile(r"\bbloomers?\b", re.IGNORECASE)),
    ("bramble", re.compile(r"\bbrambles?\b", re.IGNORECASE)),
    ("dragonleaf", re.compile(r"\bdragonlea(?:f|ves)\b", re.IGNORECASE)),
    ("light", re.compile(r"\blights?\b", re.IGNORECASE)),
    ("part", re.compile(r"\bparts?\b", re.IGNORECASE)),
    ("bolt", re.compile(r"\bbolts?\b", re.IGNORECASE)),
    ("dart", re.compile(r"\bdarts?\b", re.IGNORECASE)),
    ("katana", re.compile(r"\bkatanas?\b", re.IGNORECASE)),
    ("bomb", re.compile(r"\bbombs?\b", re.IGNORECASE)),
    ("bee", re.compile(r"\bbees?\b", re.IGNORECASE)),
    ("fly", re.compile(r"\b(?:fly|flies)\b(?!\s+agaric)", re.IGNORECASE)),
    ("butterfly", re.compile(r"\bbutterfl(?:y|ies)\b", re.IGNORECASE)),
    ("crab", re.compile(r"\bcrabs?\b", re.IGNORECASE)),
    ("lobster", re.compile(r"\blobsters?\b", re.IGNORECASE)),
    ("jelly_bean", re.compile(r"\bjelly\s+beans?\b", re.IGNORECASE)),
    ("honey", re.compile(r"\bhoney\b", re.IGNORECASE)),
    ("bell", re.compile(r"\bbells?\b", re.IGNORECASE)),
    ("golem", re.compile(r"\bgolems?\b", re.IGNORECASE)),
    ("pumpkin", re.compile(r"\bpumpkins?\b", re.IGNORECASE)),
    ("cat", re.compile(r"\bcats?\b", re.IGNORECASE)),
    ("bargain", re.compile(r"\bbargains?\b", re.IGNORECASE)),
    ("scroll", re.compile(r"\bscrolls?\b", re.IGNORECASE)),
    ("rune", re.compile(r"\brunes?\b", re.IGNORECASE)),
    ("heist", re.compile(r"\bheists?\b", re.IGNORECASE)),
    ("bandage", re.compile(r"\bbandages?\b", re.IGNORECASE)),
    ("cactus", re.compile(r"\bcactus\b", re.IGNORECASE)),
    ("starbloom", re.compile(r"\bstarbloom\b", re.IGNORECASE)),
    ("oakheart_tree", re.compile(r"\boakheart\s+tree\b", re.IGNORECASE)),
    ("reef_knot", re.compile(r"\breef\s+knot\b", re.IGNORECASE)),
    ("lava_rock", re.compile(r"\blava\s+rock\b", re.IGNORECASE)),
    ("lava_boulder", re.compile(r"\blava\s+boulder\b", re.IGNORECASE)),
    ("molten_core_creeper", re.compile(r"\bmolten\s+core\s+creeper\b", re.IGNORECASE)),
    ("lumps_of_coal", re.compile(r"\blumps\s+of\s+coal\b", re.IGNORECASE)),
    ("rock", re.compile(r"(?<!lava\s)\brock\b", re.IGNORECASE)),
    ("ore", re.compile(r"\bore\b", re.IGNORECASE)),
    ("apple", re.compile(r"\bapple\b", re.IGNORECASE)),
    ("banana", re.compile(r"\bbanana\b", re.IGNORECASE)),
    ("grapes", re.compile(r"\bgrapes\b", re.IGNORECASE)),
    ("cheese", re.compile(r"\bcheese\b", re.IGNORECASE)),
    ("tender_sausage", re.compile(r"\btender\s+sausage\b", re.IGNORECASE)),
    ("weathered_skull", re.compile(r"\bweathered\s+skull\b", re.IGNORECASE)),
    ("fly_agaric", re.compile(r"\bfly\s+agaric\b", re.IGNORECASE)),
    ("ginseng_root", re.compile(r"\bginseng\s+root\b", re.IGNORECASE)),
    ("succulent", re.compile(r"\bsucculent\b", re.IGNORECASE)),
    ("golden_tail", re.compile(r"\bgolden\s+tail\b", re.IGNORECASE)),
    ("golden_egg", re.compile(r"\bgolden\s+egg\b", re.IGNORECASE)),
    ("tidal_clam", re.compile(r"\btidal\s+clam\b", re.IGNORECASE)),
    ("fleshcap", re.compile(r"\bfleshcap\b", re.IGNORECASE)),
    ("forge_hammer", re.compile(r"\bforge\s+hammer\b", re.IGNORECASE)),
    ("quartz_sprite", re.compile(r"\bquartz\s+sprite\b", re.IGNORECASE)),
    ("essence", re.compile(r"\bessence\b", re.IGNORECASE)),
    ("plague_ichor", re.compile(r"\bplague\s+ichor\b", re.IGNORECASE)),
    ("brown_rat", re.compile(r"\bbrown\s+rat\b", re.IGNORECASE)),
    ("bag_of_flour", re.compile(r"\bbag\s+of\s+flour\b", re.IGNORECASE)),
    ("blind_bake_pie", re.compile(r"\bblind\s+bake\s+pie\b", re.IGNORECASE)),
    ("improvised_smokebomb", re.compile(r"\bimprovised\s+smokebombs?\b", re.IGNORECASE)),
    ("premeditated_stinkbomb", re.compile(r"\bpremeditated\s+stinkbombs?\b", re.IGNORECASE)),
    ("moon_scarab", re.compile(r"\bmoon\s+scarab\b", re.IGNORECASE)),
    ("sun_scarab", re.compile(r"\bsun\s+scarab\b", re.IGNORECASE)),
    ("spiderweb", re.compile(r"\bspiderweb\b", re.IGNORECASE)),
)

# Star magnitude / effect regexes
_FASTER_RE = re.compile(rf"\+?{_NUM_EXPR}%\s*faster", re.IGNORECASE)
_PLUS_DMG_RE = re.compile(rf"\+{_NUM_EXPR}\s*\[?damage\]?", re.IGNORECASE)
_CRIT_CHANCE_RE = re.compile(rf"\+?{_NUM_EXPR}%\s*\[?crit\s*chance\]?", re.IGNORECASE)
_CRIT_DMG_RE = re.compile(rf"\+?{_NUM_EXPR}%\s*\[?crit\s*damage\]?", re.IGNORECASE)
_ACCURACY_RE = re.compile(rf"\+?{_NUM_EXPR}%\s*\[?accuracy\]?", re.IGNORECASE)
_STATIC_AMT_RE = re.compile(rf"(?:gain|add)\s+\+?{_NUM_EXPR}\s*\[?static\]?", re.IGNORECASE)
_BLOOM_SEC_RE = re.compile(rf"\bbloom\s+for\s+{_NUM_EXPR}\s*s(?:ec(?:ond)?s?)?", re.IGNORECASE)
_MORE_USE_RE = re.compile(rf"\+?{_NUM_EXPR}\s*(?:more\s+use|quantity|more\s+throw)", re.IGNORECASE)
_DISABLE_SEC_RE = re.compile(rf"\[?disable\]?\s+[^.\n]{{0,35}}for\s+{_NUM_EXPR}\s*s", re.IGNORECASE)
_REDUCE_DISABLE_RE = re.compile(r"reduces?\s+\[?disable\]?\s+duration\s+by\s+(\d+(?:\.\d+)?)%", re.IGNORECASE)
_INVULN_SEC_RE = re.compile(rf"\binvulnerable\s+for\s+{_NUM_EXPR}\s*s", re.IGNORECASE)
_MAX_STAMINA_RE = re.compile(rf"increase\s+your\s+maximum\s+\[?stamina\]?\s+by\s+{_NUM_EXPR}", re.IGNORECASE)

# Produce / consume regexes for quantitative rates
_PRODUCE_BRACKET_RE = re.compile(
    rf"\b(?:gain|gains|add|adds|grant|grants|recover|restore|inflict|inflicts|apply|applies|trap|traps|steal|steals)\s+"
    rf"(?:up\s+to\s+|another\s+)?\+?{_NUM_EXPR}\s*(?:more\s+|random\s+)?\[([^\]]+)\]",
    re.IGNORECASE,
)
_PRODUCE_AND_BRACKET_RE = re.compile(
    rf"(?:,|and)\s+\+?{_NUM_EXPR}\s*\[([^\]]+)\]",
    re.IGNORECASE,
)
_HEAL_AMT_RE = re.compile(rf"\bheal(?:\s+(?:for|another))?\s+\+?{_NUM_EXPR}\s*(?:\[?health\]?)?", re.IGNORECASE)
_CLEANSE_AMT_RE = re.compile(rf"\bcleanse\s+(?:up\s+to\s+)?{_NUM_EXPR}\s*(?:\[?debuff\]?|\[?[a-z]+\]?)?", re.IGNORECASE)
_STEAL_BUFF_RE = re.compile(rf"\bsteal\s+{_NUM_EXPR}\s*\[?buff\]?", re.IGNORECASE)
_CONSUME_SPEND_RE = re.compile(
    rf"\b(?:spend|use|consume|remove)\s+(?:up\s+to\s+)?{_NUM_EXPR}\s*\[([^\]]+)\]",
    re.IGNORECASE,
)
_CONSUME_PER_RE = re.compile(
    r"\b(?:per|every)\s+(?:(\d+(?:\.\d+)?)\s+)?\[([^\]]+)\]",
    re.IGNORECASE,
)
_CONSUME_IF_RE = re.compile(
    r"\bif\s+(?:you|opponent)\s+(?:have|has)\s+(?:at\s+least\s+)?(\d+(?:\.\d+)?)?\+?\s*\[([^\]]+)\]",
    re.IGNORECASE,
)
_ACTIVATE_MECH_RE = re.compile(r"\bactivate\s+\[([^\]]+)\]", re.IGNORECASE)

# Absorb & item generation patterns
_ABSORB_LINE_RE = re.compile(r"\babsorb\s+(?:\d+\s+)?(.+)", re.IGNORECASE)
_NO_ABSORBED_RE = re.compile(r"\bno\s+\[([^\]]+)\]\s+absorbed\s+yet\b", re.IGNORECASE)
_GET_ITEM_RE = re.compile(
    r"\b(?:get|collect|catch)\s+(?:a\s+|an\s+|\d+(?:-\d+)?\s+)(?:common\s+|simple\s+|random\s+\([^)]+\)\s+)?(.+)",
    re.IGNORECASE,
)
_GO_FISH_MINE_RE = re.compile(r"\bgo\s+(fishing|mining)\s*\(([^)]+)\)", re.IGNORECASE)
_TRANSFORM_INTO_RE = re.compile(r"\b(?:turn|transform)\s+[^.\n]+?\s+into\s+(?:\d+\s+|an?\s+)?(.+)", re.IGNORECASE)

# Self-downside patterns
_SELF_INFLICT_RE = re.compile(r"\binflict\s+(?:\d+(?:\.\d+)?\s+)?\[([^\]]+)\]\s+on\s+yourself\b", re.IGNORECASE)
_BOTH_INFLICT_RE = re.compile(r"\binflict\s+(?:\d+(?:\.\d+)?\s+)?\[([^\]]+)\]\s+on\s+both\s+players\b", re.IGNORECASE)
_BOTH_GAIN_RE = re.compile(r"\bboth\s+players\s+gain\s+(?:\d+(?:\.\d+)?\s+)?\[([^\]]+)\]", re.IGNORECASE)
_LOSE_STAT_RE = re.compile(r"\blose\s+\d+(?:\.\d+)?%?\s*(?:of\s+your\s+)?\[([^\]]+)\]", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 5. Taxonomy & Bracket Normalizers
# ---------------------------------------------------------------------------


def _slug(text: str) -> str:
    """Convert raw text to a normalized lowercase underscore slug."""
    return _SLUG_RE.sub("_", text.strip().lower()).strip("_")


def normalize_item_type(raw_type: str) -> str:
    """Normalize any official item type, subtype, or plural alias into canonical slug form."""
    cleaned = str(raw_type or "").strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if cleaned.lower().startswith("type "):
        cleaned = cleaned[5:].strip()
    slug = _slug(cleaned)
    if not slug:
        return ""
    slug = slug.removeprefix("type_")
    return ITEM_TYPE_ALIASES.get(slug, slug)


def expand_item_types(raw_types: Iterable[str]) -> frozenset[str]:
    """Return normalized item types plus all transitive parent types via ``SUBTYPE_PARENTS``."""
    expanded: set[str] = set()
    queue: list[str] = []
    for raw in raw_types:
        norm = normalize_item_type(raw)
        if norm and norm not in expanded:
            expanded.add(norm)
            queue.append(norm)
    while queue:
        cur = queue.pop()
        for parent in SUBTYPE_PARENTS.get(cur, ()):
            if parent not in expanded:
                expanded.add(parent)
                queue.append(parent)
    return frozenset(expanded)


def extract_subtypes(raw_types: Iterable[str]) -> tuple[str, ...]:
    """Return canonical subtype tags (preserving order) from an item's raw type list."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_types:
        norm = normalize_item_type(raw)
        if not norm or norm in seen:
            continue
        if norm in SUBTYPE_PARENTS or (norm in OFFICIAL_ITEM_TYPES and norm not in _ROOT_ITEM_TYPES):
            seen.add(norm)
            out.append(norm)
    return tuple(out)


def normalize_bracket_token(token: str) -> str:
    """Normalize a ``[Bracket]`` token (with or without brackets) to its canonical key."""
    inner = str(token or "").strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1].strip()
    low = " ".join(inner.lower().split())
    if not low:
        return ""
    if low in BRACKET_TOKEN_ALIASES:
        return BRACKET_TOKEN_ALIASES[low]
    slug = _slug(low)
    return BRACKET_TOKEN_ALIASES.get(slug, slug)


def extract_bracket_tokens(text: str) -> tuple[str, ...]:
    """Extract unique normalized ``[Bracket]`` tokens in order of first appearance."""
    seen: set[str] = set()
    out: list[str] = []
    for raw_tok in _BRACKET_RE.findall(text or ""):
        norm = normalize_bracket_token(raw_tok)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return tuple(out)


# ---------------------------------------------------------------------------
# 6. Internal Parsing Helpers
# ---------------------------------------------------------------------------


def _mid_num(lo_str: str | None, hi_str: str | None = None) -> float:
    if not lo_str:
        return 0.0
    lo = float(lo_str)
    if hi_str:
        return 0.5 * (lo + float(hi_str))
    return lo


def _clean_text(text: str) -> str:
    cleaned = _HTML_TAG_RE.sub(" ", text or "")
    return " ".join(cleaned.split())


def _extract_probability(text: str) -> float:
    m = _CHANCE_RE.search(text)
    if not m:
        return 1.0
    base = float(m.group(1))
    return max(0.05, min(1.0, base / 100.0))


def _extract_time_phases(text: str) -> tuple[str, ...]:
    low = text.lower()
    if "time of day changes" in low:
        return ("day", "dusk", "night")
    found: list[str] = []
    for phase in ("dawn", "day", "dusk", "night"):
        if re.search(rf"\[{phase}\]|\b{phase}\b", low):
            found.append(phase)
    return tuple(found)


def _classify_trigger(
    raw_trigger: str,
    effects: tuple[str, ...],
) -> tuple[str, float, tuple[str, ...], float | None]:
    """Classify an ability trigger into `(trigger_kind, cadence_s, time_phases, hp_threshold_pct)`."""
    trig = _clean_text(raw_trigger)
    low = trig.lower()
    joined_eff = " ".join(effects).lower()

    phases = _extract_time_phases(trig)
    if not phases:
        phases = _extract_time_phases(joined_eff)

    # 1. Shop / out-of-combat economy triggers
    if any(
        kw in low
        for kw in (
            "on shop",
            "shops entered",
            "when chosen",
            "while equipped",
            "if you won",
            "if you don't have",
            "on purchase",
        )
    ):
        # Shop-entered absorb lines still count as absorb if effects say "Absorb ..."
        if re.search(r"\babsorb\b", joined_eff):
            return ("absorb", 0.0, phases, None)
        return ("on_shop_entered", 0.0, phases, None)

    # 2. Absorb triggers
    if "absorb" in low or (not low and re.search(r"\babsorb\b", joined_eff)):
        return ("absorb", 0.0, phases, None)

    # 3. HP / Stamina threshold triggers
    m_hp = _HP_BELOW_RE.search(low)
    if m_hp:
        return ("hp_threshold", 0.0, phases, float(m_hp.group(1)))
    if "stamina below" in low or "out of stamina" in low or "insufficient mana" in low:
        return ("hp_threshold", 0.0, phases, None)

    # 4. Star-activated triggers
    if "[star]" in low or (
        "star" in low and any(w in low for w in ("activat", "hit", "consum", "gained", "explod", "critical"))
    ):
        return ("star_activated", 0.0, phases, None)

    # 5. Periodic ("Every Xs" or "Start of [Dawn] and every Xs")
    m_ev = _EVERY_SEC_RE.search(low)
    if m_ev:
        return ("periodic", float(m_ev.group(1)), phases, None)

    # 6. Critical hit triggers (before general on-hit)
    if "critical hit" in low or "critically hit" in low:
        if "when critically hit" in low:
            return ("passive", 0.0, phases, None)
        return ("on_crit", 0.0, phases, None)

    # 7. On-hit / on-attack triggers
    if (
        low.startswith(("on hit", "on attack"))
        or (low.startswith("every ") and "hit" in low)
        or "when this shoots" in low
    ):
        return ("on_hit", 0.0, phases, None)

    # 8. Battle start vs time-phase triggers
    if low in ("start of [dawn]", "start of combat", "start of battle"):
        return ("on_battle_start", 0.0, ("dawn",), None)

    m_after = _AFTER_SEC_RE.search(low)
    if m_after:
        return ("time_phase", float(m_after.group(1)), phases, None)

    if (
        "time of day changes" in low
        or low.startswith(("start of [", "during ["))
        or ("start of " in low and bool(phases))
    ):
        return ("time_phase", 0.0, phases, None)

    # 9. Everything else (empty trigger, "When hit", "Per [X]", "Discharge", "While this blooms", etc.)
    return ("passive", 0.0, phases, None)


def _extract_target_tags_from_star_snippet(snippet: str) -> tuple[str, ...]:
    """Extract canonical target item-type/item tags from text immediately following ``[Star]``."""
    tags: list[str] = []
    seen: set[str] = set()

    def _add(tag: str) -> None:
        norm = normalize_item_type(tag)
        if norm and norm not in seen:
            seen.add(norm)
            tags.append(norm)

    # 1. Bracketed type tokens (`[Type Food]`, `[Melee]`, `[Ranged]`, `[Pet]`, etc.)
    for raw_tok in _BRACKET_RE.findall(snippet):
        norm_tok = normalize_bracket_token(raw_tok)
        mapped = _BRACKET_TO_ITEM_TYPE.get(norm_tok)
        if mapped:
            _add(mapped)

    # 2. Unbracketed official subtypes & named items (`Bloomers`, `Dragonleaf`, `Part`, `Katana`, etc.)
    # Strip bracket tokens so `[Blind]` / `[Burn]` don't confuse word matching.
    plain = _BRACKET_RE.sub(" ", snippet)
    for tag, rx in _UNBRACKETED_TARGET_PATTERNS:
        if rx.search(plain):
            _add(tag)

    return tuple(tags)


def _infer_star_effect_kind_and_magnitude(text: str) -> tuple[str, float]:
    """Classify the effect kind and numeric magnitude of a star clause."""
    low = text.lower()
    if m := _FASTER_RE.search(low):
        return ("speed", _mid_num(m.group(1), m.group(2)))
    if m := _PLUS_DMG_RE.search(text):
        return ("damage", _mid_num(m.group(1), m.group(2)))
    if m := _CRIT_CHANCE_RE.search(text):
        return ("crit_chance", _mid_num(m.group(1), m.group(2)))
    if m := _CRIT_DMG_RE.search(text):
        return ("crit_damage", _mid_num(m.group(1), m.group(2)))
    if m := _ACCURACY_RE.search(text):
        return ("accuracy", _mid_num(m.group(1), m.group(2)))
    if m := _STATIC_AMT_RE.search(text):
        return ("static", _mid_num(m.group(1), m.group(2)))
    if "bloom" in low:
        if m := _BLOOM_SEC_RE.search(low):
            return ("bloom", _mid_num(m.group(1), m.group(2)))
        if "until the fight ends" in low:
            return ("bloom", 10.0)
        return ("bloom", 3.0)
    if m := _MORE_USE_RE.search(low):
        kind = "uses" if "use" in low else "quantity"
        return (kind, _mid_num(m.group(1), m.group(2)))
    if "absorb" in low:
        return ("absorb", 1.0)
    if " into " in low and ("turn" in low or "transform" in low or "[star]" in low):
        return ("transform", 1.0)
    if m := _DISABLE_SEC_RE.search(text):
        return ("disable", _mid_num(m.group(1), m.group(2)))
    if m := _CLEANSE_AMT_RE.search(text):
        return ("cleanse", _mid_num(m.group(1), m.group(2)))
    if m := _HEAL_AMT_RE.search(text):
        return ("heal", _mid_num(m.group(1), m.group(2)))
    if m := _PRODUCE_BRACKET_RE.search(text):
        amt = _mid_num(m.group(1), m.group(2))
        tok = normalize_bracket_token(m.group(3))
        if tok == "mana":
            return ("mana", amt)
        if tok == "stamina":
            return ("stamina", amt)
        if tok == "armor":
            return ("armor", amt)
        if tok == "resist":
            return ("resist", amt)
        if tok in _DEBUFF_MECHANICS:
            return ("debuff", amt)
        if tok in _BUFF_MECHANICS:
            return ("buff", amt)
    if "[gold]" in low or "get " in low or "find " in low or "make a " in low:
        return ("economy", 1.0)
    if any(w in low for w in ("activat", "hit", "consum", "explod")):
        return ("trigger", 1.0)
    return ("other", 1.0)


def _parse_star_clauses_from_ability(
    raw_trigger: str,
    effects: tuple[str, ...],
    trigger_kind: str,
    cadence_s: float,
    item_cooldown: float,
) -> tuple[StarClause, ...]:
    """Extract all ``StarClause`` entries from one ability's trigger and effects."""
    trig_clean = _clean_text(raw_trigger)
    trig_has_star = "[star]" in trig_clean.lower()
    eff_cadence = cadence_s if cadence_s > 0.0 else item_cooldown

    # Extract star target tags mentioned in the trigger (e.g. `On [Star] [Melee] [Ranged] hit`).
    trig_targets: tuple[str, ...] = ()
    trig_distinct = False
    trig_empty = False
    if trig_has_star:
        trig_distinct = bool(_DISTINCT_STAR_RE.search(trig_clean))
        trig_empty = bool(_EMPTY_STAR_RE.search(trig_clean))
        for m in re.finditer(r"\[star\]([^,.\n]{0,55})", trig_clean, re.IGNORECASE):
            seg = m.group(1)
            if not _EMPTY_STAR_RE.search("[Star]" + seg):
                trig_targets = tuple(
                    dict.fromkeys((*trig_targets, *_extract_target_tags_from_star_snippet(seg)))
                )

    clauses: list[StarClause] = []
    combined_eff = "; ".join(_clean_text(e) for e in effects if _clean_text(e))

    # Process each effect line that mentions `[Star]`.
    matched_effect_star = False
    for raw_eff in effects:
        eff = _clean_text(raw_eff)
        if not eff or "[star]" not in eff.lower():
            continue
        matched_effect_star = True
        is_empty = bool(_EMPTY_STAR_RE.search(eff))
        is_distinct = bool(_DISTINCT_STAR_RE.search(eff)) or trig_distinct

        # Extract targets from every `[Star] ...` occurrence in this effect line.
        # Stop scanning a snippet before verbs that introduce the effect rather than the target.
        targets: list[str] = []
        for m in re.finditer(r"\[star\]([^,.\n]{0,60})", eff, re.IGNORECASE):
            seg = m.group(1)
            if _EMPTY_STAR_RE.search("[Star]" + seg):
                continue
            # Truncate snippet at effect verb boundary so e.g. "[Star] Bees gain +2 [Damage]"
            # or "[Star] Apple into Rotten Apple" parses only the target noun phrase.
            target_part = re.split(
                r"\b(?:gains?|gets?|into|to\s+(?:find|make|get)|can\s+now|require|goes?|have|activate|benefits?|bloom\s+for|bloom\s+until|for\s+\d)\b",
                seg,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            # Strip trailing numeric counters like `(0/2)` or `:`
            target_part = re.sub(r"\(\d+/\d+\)|:", "", target_part).strip()
            for t in _extract_target_tags_from_star_snippet(target_part):
                if t not in targets:
                    targets.append(t)

        # Fall back to trigger targets if this effect didn't specify its own target
        # (unless it's explicitly an empty-bag-slot clause or wildcard `[Star] item`).
        if not targets and not is_empty and not _STAR_WILDCARD_RE.search(eff) and trig_targets:
            targets = list(trig_targets)

        # Determine direction: does this clause buff the star target, or buff self/player?
        eff_low = eff.lower()
        is_per_star = any(
            kw in eff_low
            for kw in ("per [star]", "for every [star]", "for each [star]", "if there is")
        )
        buffs_target = (
            not is_per_star
            and not is_empty
            and (
                eff_low.startswith(("[star]", "restore ", "add "))
                or bool(
                    re.search(
                        r"\[star\][^.\n]{0,35}\b(?:gains?|gets?|bloom|goes?|can\s+now|require|activate|have\s+an|restore|add\s+\+?\d)",
                        eff_low,
                    )
                )
            )
        )
        is_self = is_per_star or is_empty or not buffs_target or trig_has_star

        effect_kind, magnitude = _infer_star_effect_kind_and_magnitude(eff)
        clauses.append(
            StarClause(
                target_types=tuple(targets),
                requires_distinct_type=is_distinct,
                requires_empty_star=is_empty,
                effect_kind=effect_kind,
                magnitude=magnitude,
                cadence_s=eff_cadence,
                is_self_buff=is_self,
                buffs_star_target=buffs_target,
                raw_text=f"{trig_clean}: {eff}" if trig_clean else eff,
            )
        )

    # If `[Star]` appeared ONLY in the trigger (e.g. `On [Star] [Melee] hit` -> `Gain 2 [Armor]`),
    # emit a StarClause capturing the trigger targets + effect magnitude.
    if trig_has_star and not matched_effect_star:
        effect_kind, magnitude = _infer_star_effect_kind_and_magnitude(combined_eff or trig_clean)
        clauses.append(
            StarClause(
                target_types=trig_targets,
                requires_distinct_type=trig_distinct,
                requires_empty_star=trig_empty,
                effect_kind=effect_kind,
                magnitude=magnitude,
                cadence_s=eff_cadence,
                is_self_buff=True,
                buffs_star_target=False,
                raw_text=f"{trig_clean}: {combined_eff}" if combined_eff else trig_clean,
            )
        )

    return tuple(clauses)


def _estimate_trigger_rate(
    trigger_kind: str,
    raw_trigger: str,
    cadence_s: float,
    time_phases: tuple[str, ...],
    probability: float,
    item_cooldown: float,
    item_accuracy: float,
    item_crit_chance: float,
) -> float:
    """Estimate combat triggers per second for one `AbilityClause`."""
    low = raw_trigger.lower()
    if trigger_kind in ("on_shop_entered", "absorb"):
        return 0.0

    rate = 0.0
    if trigger_kind == "periodic":
        rate = 1.0 / max(cadence_s, 0.5)
        if "start of [dawn]" in low:
            rate += 1.0 / COMBAT_WINDOW_S
    elif trigger_kind == "on_hit":
        cd = item_cooldown if item_cooldown > 0.0 else 3.0
        rate = max(0.2, min(1.2, item_accuracy)) / max(cd, 0.5)
        if m := _EVERY_N_HITS_RE.search(low):
            rate /= max(1, int(m.group(1)))
    elif trigger_kind == "on_crit":
        cd = item_cooldown if item_cooldown > 0.0 else 3.0
        cc = max(0.05, min(1.0, item_crit_chance))
        rate = (max(0.2, min(1.2, item_accuracy)) * cc) / max(cd, 0.5)
    elif trigger_kind == "on_battle_start":
        rate = 1.0 / COMBAT_WINDOW_S
    elif trigger_kind == "time_phase":
        if "time of day changes" in low:
            rate = 3.0 / 30.0
        elif len(time_phases) > 1:
            rate = len(time_phases) / 30.0
        elif cadence_s > 0.0:
            # "After Xs" -> activates once after ramp delay
            rate = 1.0 / max(COMBAT_WINDOW_S, cadence_s)
        else:
            rate = 1.0 / COMBAT_WINDOW_S
    elif trigger_kind == "hp_threshold":
        rate = 1.0 / COMBAT_WINDOW_S
    elif trigger_kind == "star_activated":
        rate = 0.35
    else:
        # Passive combat hooks ("When hit", "Discharge", "While this blooms", etc.)
        if "when hit" in low:
            rate = 0.45
        elif "when critically hit" in low:
            rate = 0.12
        elif _DISCHARGE_RE.search(low):
            rate = 0.25
        elif "every " in low:
            rate = 0.20
        elif "per " in low or "while " in low or "on [stun]" in low:
            rate = 0.25
        elif not low:
            rate = 1.0 / COMBAT_WINDOW_S
        else:
            rate = 0.20

    return rate * max(0.05, min(1.0, probability))


def _extract_clause_mechanics(
    trigger_kind: str,
    raw_trigger: str,
    effects: tuple[str, ...],
    trig_rate: float,
    produced_rate: dict[str, float],
    consumed_rate: dict[str, float],
    self_downsides: list[str],
    absorbs_tags: list[str],
    generates_items: list[str],
    counts_as: dict[str, int],
) -> None:
    """Update mechanic production/consumption rates, downsides, absorbs, and item spawns."""
    trig_clean = _clean_text(raw_trigger)
    trig_low = trig_clean.lower()

    def _add_prod(mech: str, rate_delta: float) -> None:
        if mech in _ALL_TRACKED_MECHANICS:
            produced_rate[mech] = round(produced_rate.get(mech, 0.0) + max(0.0, rate_delta), 4)

    def _add_cons(mech: str, rate_delta: float) -> None:
        if mech in _ALL_TRACKED_MECHANICS:
            consumed_rate[mech] = round(consumed_rate.get(mech, 0.0) + max(0.0, rate_delta), 4)

    def _add_unique(lst: list[str], val: str) -> None:
        if val and val not in lst:
            lst.append(val)

    # Trigger-level consumption/scaling hooks
    if m_dis := _DISCHARGE_RE.search(trig_clean):
        _add_cons("static", float(m_dis.group(1)) * max(trig_rate, 0.15))

    if "while this blooms" in trig_low:
        _add_cons("bloom", max(trig_rate, 0.20))

    if "on [stun]" in trig_low:
        _add_cons("stun", max(trig_rate, 0.15))

    if "call of the void" in trig_low:
        _add_cons("insanity", max(trig_rate, 0.15))

    for m_per in _CONSUME_PER_RE.finditer(trig_clean):
        tok = normalize_bracket_token(m_per.group(2))
        if tok in _ALL_TRACKED_MECHANICS:
            _add_cons(tok, max(trig_rate, 0.15))

    for m_if in _CONSUME_IF_RE.finditer(trig_clean):
        tok = normalize_bracket_token(m_if.group(2))
        if tok in _ALL_TRACKED_MECHANICS:
            _add_cons(tok, max(trig_rate, 0.10))

    if "activates on you" in trig_low or "activation" in trig_low:
        for tok in extract_bracket_tokens(trig_clean):
            if tok in _ALL_TRACKED_MECHANICS:
                _add_cons(tok, max(trig_rate, 0.15))

    # Time-phase triggers link the item to those phase windows
    for phase in _extract_time_phases(trig_clean):
        if trigger_kind == "time_phase":
            _add_cons(phase, max(trig_rate, 0.05))

    # Effect lines
    for raw_eff in effects:
        eff = _clean_text(raw_eff)
        if not eff:
            continue
        eff_low = eff.lower()
        eff_prob = _extract_probability(eff)
        eff_rate = trig_rate * eff_prob

        # 1. "This counts as N <Tag>" (Light, Dragonleaf, Cactus, Bandage, Starbloom)
        if m_ca := _COUNTS_AS_RE.search(eff):
            cnt = int(m_ca.group(1)) if m_ca.group(1) else 1
            tag = normalize_item_type(m_ca.group(2).rstrip("."))
            if tag:
                counts_as[tag] = max(counts_as.get(tag, 0), cnt)
                if tag == "light":
                    _add_prod("light", float(cnt) / COMBAT_WINDOW_S)

        # 2. Absorb rules
        if m_no_abs := _NO_ABSORBED_RE.search(eff):
            tok = normalize_bracket_token(m_no_abs.group(1))
            mapped = _BRACKET_TO_ITEM_TYPE.get(tok, normalize_item_type(m_no_abs.group(1)))
            _add_unique(absorbs_tags, mapped)
        if m_abs := _ABSORB_LINE_RE.search(eff):
            rest = m_abs.group(1)
            # Clean "[Star]" prefix and "(0/2)" counter
            rest_clean = re.sub(r"\[star\]|\(\d+/\d+\)", "", rest, flags=re.IGNORECASE).strip()
            found_tags = _extract_target_tags_from_star_snippet(rest_clean)
            if found_tags:
                for ft in found_tags:
                    _add_unique(absorbs_tags, ft)
            elif rest_clean and rest_clean.lower() not in ("both", "it", "them"):
                _add_unique(absorbs_tags, _slug(rest_clean))

        # 3. Item generation / fishing / mining / transformations
        if m_fm := _GO_FISH_MINE_RE.search(eff):
            _add_unique(generates_items, f"{m_fm.group(1).lower()}_{_slug(m_fm.group(2))}")
        elif m_tr := _TRANSFORM_INTO_RE.search(eff):
            target_str = re.sub(r"\[[^\]]+\]", "", m_tr.group(1)).strip(" .")
            slug_t = _slug(target_str)
            if slug_t and slug_t not in ("gold", "rerolls", "free_rerolls"):
                _add_unique(generates_items, slug_t)
        elif m_get := _GET_ITEM_RE.search(eff):
            raw_gen = m_get.group(1).strip(" .")
            if "[gold]" not in raw_gen.lower() and "reroll" not in raw_gen.lower() and "of those" not in raw_gen.lower():
                # Split "Guppy or Length of Rope" / "1 Gold Elixir or 1 Manuka Honey"
                for part in re.split(r"\s+or\s+", raw_gen, flags=re.IGNORECASE):
                    part_clean = re.sub(r"^\d+(?:-\d+)?\s+", "", part).strip()
                    part_clean = re.sub(r"\s+from\s+.+$", "", part_clean, flags=re.IGNORECASE).strip()
                    part_clean = re.sub(r"\s+instead$", "", part_clean, flags=re.IGNORECASE).strip()
                    bracket_t = extract_bracket_tokens(part_clean)
                    if bracket_t:
                        for bt in bracket_t:
                            mapped = _BRACKET_TO_ITEM_TYPE.get(bt, bt)
                            if mapped != "gold":
                                _add_unique(generates_items, mapped)
                    else:
                        s = _slug(part_clean)
                        if s and s not in ("gold", "item", "a_duplicate_of_the_first_item_that_you_purchase_each_round"):
                            _add_unique(generates_items, s)

        # 4. Self-downsides
        if m_si := _SELF_INFLICT_RE.search(eff):
            deb = normalize_bracket_token(m_si.group(1))
            _add_unique(self_downsides, f"self_{deb}")
        if m_bi := _BOTH_INFLICT_RE.search(eff):
            deb = normalize_bracket_token(m_bi.group(1))
            _add_unique(self_downsides, f"both_{deb}")
        if m_bg := _BOTH_GAIN_RE.search(eff):
            buf = normalize_bracket_token(m_bg.group(1))
            _add_unique(self_downsides, f"both_{buf}")
        if "call of the void on both players" in eff_low:
            _add_unique(self_downsides, "both_call_of_the_void")
        if m_ls := _LOSE_STAT_RE.search(eff):
            stat = normalize_bracket_token(m_ls.group(1))
            _add_unique(self_downsides, f"lose_{stat}")
        if "your [fatigue] starts" in eff_low and ("sooner" in eff_low or "earlier" in eff_low):
            _add_unique(self_downsides, "self_fatigue_earlier")
        if eff_low.startswith("destroy this"):
            _add_unique(self_downsides, "self_destroy")
        elif eff_low.startswith("destroy [star]"):
            _add_unique(self_downsides, "destroy_star_item")
        if "distribute all" in eff_low and "evenly on both players" in eff_low:
            _add_unique(self_downsides, "symmetric_equalize")

        # Skip pure shop-only lines for combat mechanic rates
        if trigger_kind in ("on_shop_entered", "absorb"):
            continue

        # 5. Combat mechanic CONSUMPTION (spend / use / consume / per-stack / activate)
        is_spend_line = False
        for m_sp in _CONSUME_SPEND_RE.finditer(eff):
            if "from opponent" in eff_low[m_sp.end() : m_sp.end() + 20]:
                continue
            amt = _mid_num(m_sp.group(1), m_sp.group(2))
            tok = normalize_bracket_token(m_sp.group(3))
            if tok in _ALL_TRACKED_MECHANICS:
                _add_cons(tok, amt * max(eff_rate, 0.05))
                is_spend_line = True

        for m_per in _CONSUME_PER_RE.finditer(eff):
            tok = normalize_bracket_token(m_per.group(2))
            if tok in _ALL_TRACKED_MECHANICS:
                _add_cons(tok, max(eff_rate, 0.10))

        for m_if in _CONSUME_IF_RE.finditer(eff):
            tok = normalize_bracket_token(m_if.group(2))
            if tok in _ALL_TRACKED_MECHANICS:
                _add_cons(tok, max(eff_rate, 0.08))

        for m_act in _ACTIVATE_MECH_RE.finditer(eff):
            tok = normalize_bracket_token(m_act.group(1))
            if tok in _ALL_TRACKED_MECHANICS:
                _add_cons(tok, max(eff_rate, 0.15))

        # 6. Combat mechanic PRODUCTION
        # Guard: skip self-only inflictions ("Inflict 1 [Burn] on yourself") from offensive production.
        is_self_only_inflict = "on yourself" in eff_low

        # Handle "Use N [Mana] to <rest>" by only attributing production to `<rest>`.
        prod_text = eff
        if is_spend_line and " to " in eff_low:
            prod_text = eff.split(" to ", 1)[1]

        matched_prod = False
        for m_pr in _PRODUCE_BRACKET_RE.finditer(prod_text):
            amt = _mid_num(m_pr.group(1), m_pr.group(2))
            tok = normalize_bracket_token(m_pr.group(3))
            if is_self_only_inflict and tok in _DEBUFF_MECHANICS:
                continue
            if tok in _ALL_TRACKED_MECHANICS:
                _add_prod(tok, amt * max(eff_rate, 0.05))
                matched_prod = True

        # Handle chained "Gain 2 [Armor] and 1 [Thorns]" or "Inflict 1 [Blind] and 3 [Burn]"
        if matched_prod:
            for m_and in _PRODUCE_AND_BRACKET_RE.finditer(prod_text):
                amt = _mid_num(m_and.group(1), m_and.group(2))
                tok = normalize_bracket_token(m_and.group(3))
                if is_self_only_inflict and tok in _DEBUFF_MECHANICS:
                    continue
                if tok in _ALL_TRACKED_MECHANICS:
                    _add_prod(tok, amt * max(eff_rate, 0.05))

        # Specialized unbracketed or keyword mechanics
        if m_hl := _HEAL_AMT_RE.search(prod_text):
            _add_prod("health", _mid_num(m_hl.group(1), m_hl.group(2)) * max(eff_rate, 0.05))
        if m_cl := _CLEANSE_AMT_RE.search(prod_text):
            _add_prod("cleanse", _mid_num(m_cl.group(1), m_cl.group(2)) * max(eff_rate, 0.05))
        if m_sb := _STEAL_BUFF_RE.search(prod_text):
            _add_prod("steal", _mid_num(m_sb.group(1), m_sb.group(2)) * max(eff_rate, 0.05))
        elif "steal " in prod_text.lower() and not is_self_only_inflict:
            _add_prod("steal", max(eff_rate, 0.05))
        if "invulnerable" in prod_text.lower():
            m_inv = _INVULN_SEC_RE.search(prod_text)
            dur = _mid_num(m_inv.group(1), m_inv.group(2)) if m_inv else 1.0
            _add_prod("invulnerable", dur * max(eff_rate, 0.05))
        if "bloom" in prod_text.lower() and "while this blooms" not in prod_text.lower():
            _add_prod("bloom", max(eff_rate, 0.15))
        if (
            ("[disable]" in prod_text.lower() or "disable " in prod_text.lower())
            and "reduces [disable]" not in prod_text.lower()
        ):
            m_dis_s = _DISABLE_SEC_RE.search(prod_text)
            dur = _mid_num(m_dis_s.group(1), m_dis_s.group(2)) if m_dis_s else 1.0
            _add_prod("disable", dur * max(eff_rate, 0.05))
        if "[stun]" in prod_text.lower() and "on [stun]" not in trig_low:
            _add_prod("stun", max(eff_rate, 0.05))
        if "[fatigue]" in prod_text.lower():
            if "opponent" in prod_text.lower() and ("earlier" in prod_text.lower() or "sooner" in prod_text.lower()):
                _add_prod("fatigue", max(eff_rate, 0.10))
            elif "later" in prod_text.lower():
                _add_prod("resist", max(eff_rate, 0.05))
        if "[stamina recovery]" in prod_text.lower() or _MAX_STAMINA_RE.search(prod_text):
            _add_prod("stamina_recovery", max(eff_rate, 0.10))
        if "[dodge]" in prod_text.lower() and not matched_prod:
            _add_prod("dodge", max(eff_rate, 0.05))
        if "[resist]" in prod_text.lower() and not matched_prod:
            _add_prod("resist", max(eff_rate, 0.05))
        if "[static]" in prod_text.lower() and "gain" in prod_text.lower() and not matched_prod:
            _add_prod("static", max(eff_rate, 0.10))
        if "faster" in prod_text.lower() and "haste" not in produced_rate:
            m_f = _FASTER_RE.search(prod_text)
            if m_f:
                _add_prod("haste", (_mid_num(m_f.group(1), m_f.group(2)) / 10.0) * max(eff_rate, 0.05))


def _compute_ramp_seconds(clauses: tuple[AbilityClause, ...]) -> float:
    """Estimate ramp-up latency (seconds) before an item's primary payoff activates."""
    combat_clauses = [c for c in clauses if c.trigger_kind not in ("on_shop_entered", "absorb")]
    if not combat_clauses:
        return 0.0

    # Immediate combat triggers (battle start, on-hit, fast periodic <= 5s, star-activated)
    # mean the item has low or zero ramp latency.
    ramps: list[float] = []
    for c in combat_clauses:
        low = c.raw_trigger.lower()
        if c.trigger_kind in ("on_battle_start", "on_hit", "on_crit", "star_activated"):
            ramps.append(0.0)
        elif c.trigger_kind == "periodic":
            ramps.append(c.cadence_s if c.cadence_s >= 6.0 else 0.0)
        elif c.trigger_kind == "time_phase":
            if c.cadence_s > 0.0:
                ramps.append(c.cadence_s)
            elif c.time_phases:
                ramps.append(min(TIME_PHASE_START_S.get(p, 0.0) for p in c.time_phases))
            else:
                ramps.append(10.0)
        elif c.trigger_kind == "hp_threshold":
            ramps.append(12.0)
        elif m_dis := _DISCHARGE_RE.search(low):
            stacks = float(m_dis.group(1))
            ramps.append(round(min(20.0, max(3.0, stacks * 0.8)), 2))
        else:
            ramps.append(0.0)
    return min(ramps) if ramps else 0.0


# ---------------------------------------------------------------------------
# 7. Public Star Tag-Filter & Bonus Derivation
# ---------------------------------------------------------------------------


def derive_star_tag_filter_and_bonus(parsed: ParsedItemAbilities) -> tuple[tuple[str, ...], float]:
    """Derive ``(tag_filter, bonus)`` for ``StarOffset`` population from ``ParsedItemAbilities``.

    - Returns concrete canonical target tags whenever any star clause specifies an
      explicit item type, subtype, or named item (eliminating wildcard leaks).
    - Returns ``()`` ONLY for genuine wildcard star items (e.g. ``[Star] item``).
    - Returns ``("empty_bag_slot",)`` for items whose star clauses ONLY target
      empty bag slots (e.g. ``nutmeg``, ``bag_of_maggots``) so placement solvers
      never reward covering empty stars with items.
    - Computes a data-driven ``bonus`` in ``[0.5, 6.0]`` from clause effect kinds,
      magnitudes, cadence, and rarity instead of a flat ``2.0``.
    """
    if not parsed.star_clauses:
        return ((), 0.0)

    explicit_targets: list[str] = []
    has_wildcard = False
    has_empty_only = True

    clause_scores: list[float] = []
    for sc in parsed.star_clauses:
        if sc.target_types:
            has_empty_only = False
            for t in sc.target_types:
                if t not in explicit_targets:
                    explicit_targets.append(t)
        elif not sc.requires_empty_star:
            has_empty_only = False
            has_wildcard = True

        # Estimate single-clause per-star value on a ~0.5..5.0 scale
        mag = max(sc.magnitude, 1.0)
        kind = sc.effect_kind
        if kind == "speed":
            score = 0.15 * mag
        elif kind == "damage":
            score = 0.65 * mag
        elif kind in ("crit_chance", "crit_damage"):
            score = 0.08 * mag
        elif kind == "accuracy":
            score = 0.06 * mag
        elif kind == "static":
            score = 1.35 * mag
        elif kind == "bloom":
            score = min(4.0, 0.45 * mag)
        elif kind in ("uses", "quantity"):
            score = 1.80 * mag
        elif kind == "absorb":
            score = 3.00
        elif kind == "transform":
            score = 2.80
        elif kind == "disable":
            score = 1.60 * mag
        elif kind in ("mana", "stamina"):
            score = 1.50 * mag
        elif kind in ("buff", "debuff", "resist", "cleanse"):
            score = 1.15 * min(mag, 4.0)
        elif kind in ("armor", "heal"):
            score = 0.40 * min(mag, 12.0)
        elif kind == "economy":
            score = 2.10
        elif kind == "trigger":
            score = 2.20
        else:
            score = 2.10

        # Faster cadence raises per-star combat impact modestly
        if 0.0 < sc.cadence_s <= 2.5:
            score *= 1.15
        elif sc.cadence_s >= 6.0:
            score *= 0.85

        # Distinct-type clauses are slightly harder to satisfy per extra star
        if sc.requires_distinct_type and kind == "speed":
            score *= 0.95

        clause_scores.append(max(0.5, min(score, 5.0)))

    # Determine tag_filter
    if explicit_targets:
        tag_filter: tuple[str, ...] = tuple(explicit_targets)
    elif has_empty_only:
        tag_filter = ("empty_bag_slot",)
    elif has_wildcard:
        tag_filter = ()
    else:
        tag_filter = ()

    # Aggregate clause scores with diminishing returns for secondary clauses
    clause_scores.sort(reverse=True)
    total = clause_scores[0]
    for extra in clause_scores[1:]:
        total += 0.45 * extra

    rarity_mult = _RARITY_MULTIPLIER.get(parsed.rarity.lower(), 1.0)
    bonus = round(max(0.5, min(total * rarity_mult, 6.0)), 2)
    return (tag_filter, bonus)


# ---------------------------------------------------------------------------
# 8. Bag Parser (All 34 Bags)
# ---------------------------------------------------------------------------


def parse_bag_spec(
    item_id: str,
    raw_entry: dict[str, Any],
    *,
    starting_hero: str | None = None,
) -> BagSpec:
    """Parse one Bag entry from ``official_encyclopedia.json`` into a typed ``BagSpec``.

    Parses all 34 Bags (22 Starting Hero Bags, 1 Round-8 Unique Bag ``retiarius_net``,
    and 11 Shop Bags) strictly from ability text:
    - Passive-only bags (``medium_bag``, ``armor_pack``, ``stamina_sack``) have
      ``eligible_tags = ()`` and ``bonus_value = 0.0``.
    - Item-inside bags extract exact combat & shop-condition target tags plus
      ability-calibrated ``bonus_kind`` and ``bonus_value``.
    """
    iid = _slug(str(raw_entry.get("id") or item_id))
    name = str(raw_entry.get("name") or iid.replace("_", " ").title())
    rarity = str(raw_entry.get("rarity") or "common").strip().lower()
    cells = raw_entry.get("cells") or ()
    cell_count = len(cells) if isinstance(cells, list) else 0

    raw_hero = str(raw_entry.get("hero") or "shared").strip().lower()
    if starting_hero:
        hero = _slug(starting_hero)
    elif raw_hero not in ("", "shared", "none"):
        hero = _slug(raw_hero)
    else:
        hero = "shared"

    is_starting_hero_bag = bool(starting_hero) and rarity == "unique"
    is_round8_unique_bag = rarity == "unique" and not is_starting_hero_bag

    abilities = [a for a in (raw_entry.get("abilities") or ()) if isinstance(a, dict)]

    combat_tags: list[str] = []
    shop_tags: list[str] = []
    special_rules: list[str] = []
    applies_to_all_items = False
    requires_cooldown = False
    bonus_kinds: list[str] = []
    bonus_score = 0.0

    def _add_tag(target_list: list[str], tag: str) -> None:
        norm = normalize_item_type(tag)
        if norm and norm not in target_list:
            target_list.append(norm)

    for ab in abilities:
        trig = _clean_text(str(ab.get("trigger") or ""))
        effs = [_clean_text(str(e)) for e in (ab.get("effects") or ()) if _clean_text(str(e))]
        trig_low = trig.lower()
        joined = " ".join([trig, *effs])
        joined_low = joined.lower()

        is_shop = "on shop" in trig_low or "shops entered" in trig_low
        mentions_inside = "inside" in joined_low or "in this bag" in joined_low

        if not mentions_inside:
            # Passive hero-level bag bonus (medium_bag, armor_pack, stamina_sack, etc.)
            if "time of day changes" in trig_low and "heal" in joined_low:
                special_rules.append("time_of_day_heal")
            elif "gain" in joined_low and "[armor]" in joined_low:
                special_rules.append("dawn_armor")
            elif _MAX_STAMINA_RE.search(joined_low):
                special_rules.append("max_stamina")
            elif "empty slot" in joined_low and (m_fm := _GO_FISH_MINE_RE.search(joined)):
                special_rules.append(f"empty_slot_{m_fm.group(1).lower()}_{_slug(m_fm.group(2))}")
                bonus_score += 0.5
            elif is_shop:
                special_rules.append("shop_generator")
            continue

        # Check if this ability applies to ANY item inside the bag
        if re.search(
            r"\b(?:when\s+item\s+inside|on\s+item\s+inside|items?\s+in\s+this\s+bag|per\s+item\s+inside|on\s+items\s+inside)\b",
            joined_low,
        ):
            applies_to_all_items = True

        # Extract tags mentioned before `inside` / in the condition
        inside_segments: list[str] = []
        for segment in (trig, *effs):
            seg_low = segment.lower()
            if "inside" in seg_low or "in this bag" in seg_low:
                # Focus on the phrase specifying WHICH items are inside
                before_inside = re.split(r"\binside\b|\bin\s+this\s+bag\b", segment, maxsplit=1, flags=re.IGNORECASE)[0]
                inside_segments.append(before_inside)
                # Also capture "per X inside" where X is right before "inside"
                for m_per_in in re.finditer(r"per\s+([^,.\n]{1,35}?)\s+inside", segment, re.IGNORECASE):
                    inside_segments.append(m_per_in.group(1))
            elif is_shop and re.search(r"\bget\s+\d+\s+part\b", seg_low):
                # Toolbox (`+50% chance per [Type Tool] inside to: Get 1 Part`) links tools & parts
                inside_segments.append("Part")

        extracted_tags: list[str] = []
        for seg in inside_segments:
            for t in _extract_target_tags_from_star_snippet(seg):
                if t not in extracted_tags:
                    extracted_tags.append(t)

        # Special phrase: "item from another hero inside" (Hob Gang's Grab Bag)
        if "item from another hero" in joined_low:
            special_rules.append("cross_hero_item_inside")

        # Assign extracted tags to combat vs shop condition buckets
        if is_shop:
            for t in extracted_tags:
                _add_tag(shop_tags, t)
            special_rules.append("shop_inside_proc")
            bonus_score += 1.25
            if "shop_proc" not in bonus_kinds:
                bonus_kinds.append("shop_proc")
        else:
            for t in extracted_tags:
                _add_tag(combat_tags, t)
            # Score the combat inside-bag effect
            prob = _extract_probability(joined)
            if m_f := _FASTER_RE.search(joined_low):
                pct = _mid_num(m_f.group(1), m_f.group(2))
                bonus_score += max(1.0, 0.25 * pct)
                requires_cooldown = True
                if "speed" not in bonus_kinds:
                    bonus_kinds.append("speed")
            elif m_cc := _CRIT_CHANCE_RE.search(joined):
                pct = _mid_num(m_cc.group(1), m_cc.group(2))
                bonus_score += max(1.5, 0.15 * pct)
                if "crit_chance" not in bonus_kinds:
                    bonus_kinds.append("crit_chance")
            elif m_rd := _REDUCE_DISABLE_RE.search(joined):
                pct = float(m_rd.group(1))
                bonus_score += max(1.5, 0.04 * pct)
                if "anti_disable" not in bonus_kinds:
                    bonus_kinds.append("anti_disable")
            elif m_inv := _INVULN_SEC_RE.search(joined):
                bonus_score += max(2.0, 4.0 * _mid_num(m_inv.group(1), m_inv.group(2)))
                if "invulnerable" not in bonus_kinds:
                    bonus_kinds.append("invulnerable")
            elif "quantity" in joined_low or "more use" in joined_low or "more throw" in joined_low:
                bonus_score += 2.6
                if "quantity" not in bonus_kinds:
                    bonus_kinds.append("quantity")
            elif "less hit to trigger" in joined_low:
                bonus_score += 3.0
                if "trigger_accel" not in bonus_kinds:
                    bonus_kinds.append("trigger_accel")
            else:
                # On-hit / on-activation buff/debuff/resource proc
                bonus_score += max(1.4, 3.2 * prob)
                if "on_activate_proc" not in bonus_kinds:
                    bonus_kinds.append("on_activate_proc")
                if "activating" in trig_low or "activates" in trig_low:
                    requires_cooldown = True

    # Build final `eligible_tags` for `ItemDef.bag_bonus_tags`
    eligible_list: list[str] = []
    if bonus_score > 0.0:
        if applies_to_all_items:
            for t in UNIVERSAL_BAG_ITEM_TAGS:
                _add_tag(eligible_list, t)
            if "speed" in bonus_kinds:
                _add_tag(eligible_list, "speed")
            for t in (*combat_tags, *shop_tags):
                _add_tag(eligible_list, t)
        else:
            for t in (*combat_tags, *shop_tags):
                _add_tag(eligible_list, t)

    # Guarantee passive-only bags (medium_bag, armor_pack, stamina_sack) get empty tags & 0.0 bonus
    if not eligible_list:
        final_bonus = 0.0
        bonus_kind = "passive_hero" if special_rules else "none"
    else:
        final_bonus = round(max(1.0, min(bonus_score, 6.0)), 2)
        bonus_kind = bonus_kinds[0] if bonus_kinds else "inside_bonus"

    return BagSpec(
        item_id=iid,
        name=name,
        rarity=rarity,
        hero=hero,
        is_starting_hero_bag=is_starting_hero_bag,
        is_round8_unique_bag=is_round8_unique_bag,
        cell_count=cell_count,
        eligible_tags=tuple(eligible_list),
        combat_tags=tuple(combat_tags),
        shop_condition_tags=tuple(shop_tags),
        applies_to_all_items=applies_to_all_items,
        bonus_kind=bonus_kind,
        bonus_value=final_bonus,
        requires_cooldown=requires_cooldown,
        special_rules=tuple(dict.fromkeys(special_rules)),
    )


# ---------------------------------------------------------------------------
# 9. Main Item Parser & Cached Encyclopedia Loader
# ---------------------------------------------------------------------------


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def parse_encyclopedia_item(
    item_id: str,
    raw_entry: dict[str, Any],
    *,
    starting_hero_bags: dict[str, str] | None = None,
    hero_override: str | None = None,
) -> ParsedItemAbilities:
    """Parse one raw ``official_encyclopedia.json`` item entry into ``ParsedItemAbilities``."""
    iid = _slug(str(raw_entry.get("id") or item_id))
    name = str(raw_entry.get("name") or iid.replace("_", " ").title())
    rarity = str(raw_entry.get("rarity") or "common").strip().lower()

    raw_hero = str(raw_entry.get("hero") or "").strip()
    if hero_override:
        hero = _slug(hero_override)
    elif raw_hero.lower() in ("", "shared", "none", "debuff mechanics", "unique selection"):
        hero = "shared"
    else:
        hero = _slug(raw_hero)

    raw_types_list = tuple(str(t).strip() for t in (raw_entry.get("types") or ()) if str(t).strip())
    expanded = set(expand_item_types(raw_types_list))
    subtypes = extract_subtypes(raw_types_list)

    cooldown = max(0.0, _safe_float(raw_entry.get("cooldown"), 0.0))
    stamina_cost = max(0.0, _safe_float(raw_entry.get("stamina_cost"), 0.0))
    raw_acc = _safe_float(raw_entry.get("accuracy"), 100.0)
    accuracy = raw_acc / 100.0 if raw_acc > 2.0 else raw_acc
    raw_cc = _safe_float(raw_entry.get("crit_chance"), 5.0)
    crit_chance = raw_cc / 100.0 if raw_cc > 1.0 else raw_cc

    abilities_raw = [a for a in (raw_entry.get("abilities") or ()) if isinstance(a, dict)]

    clauses: list[AbilityClause] = []
    all_star_clauses: list[StarClause] = []
    all_brackets: set[str] = set()
    produced_rate: dict[str, float] = {}
    consumed_rate: dict[str, float] = {}
    self_downsides: list[str] = []
    absorbs_tags: list[str] = []
    generates_items: list[str] = []
    counts_as: dict[str, int] = {}

    for ab in abilities_raw:
        raw_trig = str(ab.get("trigger") or "")
        eff_raw = ab.get("effects")
        if isinstance(eff_raw, list):
            eff_tuple = tuple(str(e).strip() for e in eff_raw if str(e).strip())
        elif eff_raw:
            eff_tuple = (str(eff_raw).strip(),)
        else:
            eff_tuple = ()
        if ab.get("text"):
            eff_tuple = (*eff_tuple, str(ab["text"]).strip())

        trig_kind, cadence_s, phases, hp_pct = _classify_trigger(raw_trig, eff_tuple)
        joined_ab = " ".join([raw_trig, *eff_tuple])
        prob = _extract_probability(joined_ab)
        brackets = extract_bracket_tokens(joined_ab)
        all_brackets.update(brackets)

        star_clauses = _parse_star_clauses_from_ability(
            raw_trig, eff_tuple, trig_kind, cadence_s, cooldown
        )
        all_star_clauses.extend(star_clauses)

        trig_rate = _estimate_trigger_rate(
            trig_kind,
            raw_trig,
            cadence_s,
            phases,
            prob,
            cooldown,
            accuracy,
            crit_chance,
        )

        _extract_clause_mechanics(
            trig_kind,
            raw_trig,
            eff_tuple,
            trig_rate,
            produced_rate,
            consumed_rate,
            self_downsides,
            absorbs_tags,
            generates_items,
            counts_as,
        )

        clauses.append(
            AbilityClause(
                trigger_kind=trig_kind,
                raw_trigger=_clean_text(raw_trig),
                effects=tuple(_clean_text(e) for e in eff_tuple),
                cadence_s=cadence_s,
                time_phases=phases,
                hp_threshold_pct=hp_pct,
                probability=prob,
                bracket_tokens=brackets,
                star_clauses=star_clauses,
            )
        )

    # Fallback: if an item has stars on its grid (e.g. Relic `cursed_idol`) whose
    # star trigger lives solely in `level_bonus`, parse that text for star clauses.
    stars_raw = raw_entry.get("stars") or ()
    star_count = len(stars_raw) if isinstance(stars_raw, list) else 0
    if star_count > 0 and not all_star_clauses:
        raw_lb = _clean_text(str(raw_entry.get("level_bonus") or ""))
        if "[star]" in raw_lb.lower():
            lb_body = re.sub(r"^Lv\s*\d+\s*[–-]\s*\d+\s*", "", raw_lb, flags=re.IGNORECASE)
            if ":" in lb_body:
                lb_trig, lb_eff = lb_body.split(":", 1)
            else:
                lb_trig, lb_eff = "", lb_body
            lb_effs = (lb_eff.strip(),) if lb_eff.strip() else ()
            lb_kind, lb_cad, _, _ = _classify_trigger(lb_trig, lb_effs)
            all_star_clauses.extend(
                _parse_star_clauses_from_ability(lb_trig, lb_effs, lb_kind, lb_cad, cooldown)
            )
            all_brackets.update(extract_bracket_tokens(lb_body))

    # Fold `counts_as` tags (e.g. `light`, `dragonleaf`, `cactus`, `bandage`, `starbloom`)
    # into expanded_types so star and bag matchers connect automatically.
    for ca_tag in counts_as:
        expanded.add(ca_tag)

    # Star summary fields
    star_target_tags = tuple(
        dict.fromkeys(t for sc in all_star_clauses for t in sc.target_types)
    )
    requires_distinct = any(sc.requires_distinct_type for sc in all_star_clauses)
    requires_empty = any(sc.requires_empty_star for sc in all_star_clauses)

    # Quantitative stamina / mana / ramp
    stamina_per_sec = round(stamina_cost / cooldown, 4) if cooldown > 0.0 and stamina_cost > 0.0 else 0.0
    mana_net_per_sec = round(
        produced_rate.get("mana", 0.0) - consumed_rate.get("mana", 0.0), 4
    )
    ramp_seconds = _compute_ramp_seconds(tuple(clauses))

    is_bag = "bag" in expanded
    bag_spec: BagSpec | None = None
    if is_bag:
        starting_hero = (starting_hero_bags or {}).get(iid)
        bag_spec = parse_bag_spec(iid, raw_entry, starting_hero=starting_hero)

    return ParsedItemAbilities(
        item_id=iid,
        name=name,
        hero=hero,
        rarity=rarity,
        raw_types=raw_types_list,
        expanded_types=frozenset(expanded),
        subtypes=subtypes,
        counts_as=counts_as,
        clauses=tuple(clauses),
        star_clauses=tuple(all_star_clauses),
        star_target_tags=star_target_tags,
        requires_distinct_star_types=requires_distinct,
        requires_empty_star=requires_empty,
        bracket_tokens=frozenset(all_brackets),
        mechanics_produced_rate=produced_rate,
        mechanics_consumed_rate=consumed_rate,
        mechanics_produced=frozenset(produced_rate.keys()),
        mechanics_consumed=frozenset(consumed_rate.keys()),
        stamina_per_sec=stamina_per_sec,
        mana_net_per_sec=mana_net_per_sec,
        ramp_seconds=ramp_seconds,
        self_downsides=tuple(self_downsides),
        absorbs_tags=tuple(absorbs_tags),
        generates_items=tuple(generates_items),
        star_count=star_count,
        bag_spec=bag_spec,
    )


def _extract_starting_hero_bags(payload: dict[str, Any]) -> dict[str, str]:
    """Map every Starting Hero Bag ID (`rarity == 'Unique'` in `starting_backpack`) -> hero ID."""
    items_raw = payload.get("items") or {}
    heroes_raw = payload.get("heroes") or {}
    result: dict[str, str] = {}
    if not isinstance(items_raw, dict) or not isinstance(heroes_raw, dict):
        return result
    for hero_key, hero_data in heroes_raw.items():
        if not isinstance(hero_data, dict):
            continue
        hero_slug = _slug(str(hero_key))
        for raw_iid in hero_data.get("starting_backpack") or ():
            iid = _slug(str(raw_iid))
            entry = items_raw.get(iid) or items_raw.get(str(raw_iid))
            if not isinstance(entry, dict):
                continue
            types_l = {str(t).strip().lower() for t in (entry.get("types") or ())}
            rar_l = str(entry.get("rarity") or "").strip().lower()
            if "bag" in types_l and rar_l == "unique":
                result[iid] = hero_slug
    return result


def _extract_exclusive_hero_map(payload: dict[str, Any]) -> dict[str, str]:
    """Infer hero attribution from ``payload['heroes']`` for single-owner items."""
    heroes_raw = payload.get("heroes") or {}
    if not isinstance(heroes_raw, dict):
        return {}
    owners: dict[str, set[str]] = {}
    for hero_key, hero_data in heroes_raw.items():
        if not isinstance(hero_data, dict):
            continue
        hero_slug = _slug(str(hero_key))
        for bucket in ("starting_backpack", "unique_items", "craftable_items", "shop_items", "other_items"):
            for raw_iid in hero_data.get(bucket) or ():
                iid = _slug(str(raw_iid))
                if iid:
                    owners.setdefault(iid, set()).add(hero_slug)
    return {iid: next(iter(hs)) for iid, hs in owners.items() if len(hs) == 1}


# Cache keyed by `(resolved_path, mtime_ns)` so disk refreshes invalidate automatically.
_PARSED_CACHE: dict[tuple[Path, int], dict[str, ParsedItemAbilities]] = {}


def clear_ability_parser_cache() -> None:
    """Clear the module-level parsed encyclopedia cache."""
    _PARSED_CACHE.clear()


def load_official_parsed_abilities(
    path: Path | str | None = None,
) -> dict[str, ParsedItemAbilities]:
    """Load and parse all items from ``data/official_encyclopedia.json`` (mtime-cached)."""
    resolved = Path(path) if path is not None else _DEFAULT_ENCYCLOPEDIA_PATH
    if not resolved.is_file():
        return {}
    try:
        mtime_ns = resolved.stat().st_mtime_ns
    except OSError:
        return {}

    cache_key = (resolved, mtime_ns)
    cached = _PARSED_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    items_raw = payload.get("items")
    if not isinstance(items_raw, dict):
        return {}

    starting_hero_bags = _extract_starting_hero_bags(payload)
    exclusive_hero_map = _extract_exclusive_hero_map(payload)

    parsed_map: dict[str, ParsedItemAbilities] = {}
    for raw_id, entry in items_raw.items():
        if not isinstance(entry, dict):
            continue
        iid = _slug(str(entry.get("id") or raw_id))
        if not iid:
            continue
        # Only pass hero_override if raw_entry hero is missing/Shared and item is exclusive to 1 hero.
        raw_h = str(entry.get("hero") or "").strip().lower()
        h_override: str | None = None
        if (
            raw_h in ("", "shared", "none", "debuff mechanics", "unique selection")
            and str(entry.get("rarity") or "").strip().lower() != "relic"
        ):
            # Do not override Shared Relics onto their unlock hero.
            h_override = exclusive_hero_map.get(iid)
        parsed_map[iid] = parse_encyclopedia_item(
            iid,
            entry,
            starting_hero_bags=starting_hero_bags,
            hero_override=h_override,
        )

    _PARSED_CACHE.clear()
    _PARSED_CACHE[cache_key] = parsed_map
    return parsed_map


def load_official_bag_specs(path: Path | str | None = None) -> dict[str, BagSpec]:
    """Return parsed ``BagSpec`` records for every Bag in ``official_encyclopedia.json``."""
    parsed = load_official_parsed_abilities(path)
    return {iid: p.bag_spec for iid, p in parsed.items() if p.bag_spec is not None}


__all__ = [
    "BRACKET_TOKEN_ALIASES",
    "BRACKET_TOKEN_CATEGORIES",
    "COMBAT_WINDOW_S",
    "ITEM_TYPE_ALIASES",
    "OFFICIAL_BRACKET_TOKENS",
    "OFFICIAL_ITEM_TYPES",
    "SUBTYPE_PARENTS",
    "TIME_PHASE_START_S",
    "UNIVERSAL_BAG_ITEM_TAGS",
    "AbilityClause",
    "BagSpec",
    "ParsedItemAbilities",
    "StarClause",
    "clear_ability_parser_cache",
    "derive_star_tag_filter_and_bonus",
    "expand_item_types",
    "extract_bracket_tokens",
    "extract_subtypes",
    "load_official_bag_specs",
    "load_official_parsed_abilities",
    "normalize_bracket_token",
    "normalize_item_type",
    "parse_bag_spec",
    "parse_encyclopedia_item",
]
