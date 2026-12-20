"""Unified HeroStrategy seam: single deep module for all 19 playable heroes.

Seeds `HERO_PROFILES` from `data/wikigg_heroes.json`, `data/unlocked_heroes.json`,
and `data/wiki_guides.json`, layered with explicit hand-tuned profiles for Ronan
and Enoch. Exposes a small interface:
  - `HeroProfile`
  - `HERO_PROFILES`
  - `get_hero_profile(hero)`
  - `score_hero_offer(...)`
  - `score_hero_boon(...)`
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backpack_brawl_bot.solver.hero_policy import RONAN_POLICY
from backpack_brawl_bot.solver.synergy import (
    HARD_UNUSED_PENALTY_THRESHOLD,
    CraftPathEval,
    ItemSynergyEval,
    detect_build_arc,
    evaluate_stamina_curve,
    evaluate_unused_benefit_penalty,
    get_hero_capability_profile,
    has_hero_aligned_future_craft,
    load_wiki_synergy_index,
    lookup_item_synergy_profile,
    score_arc_and_wiki_synergy,
    score_craft_path,
    score_item_synergy,
)
from backpack_brawl_bot.vision.tooltip import ItemTooltip

if TYPE_CHECKING:
    from backpack_brawl_bot.models.catalog import Catalog

_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
_WIKIGG_HEROES_PATH = _DATA_DIR / "wikigg_heroes.json"
_UNLOCKED_HEROES_PATH = _DATA_DIR / "unlocked_heroes.json"
_WIKI_GUIDES_PATH = _DATA_DIR / "wiki_guides.json"
_OFFICIAL_ENCYCLOPEDIA_PATH = _DATA_DIR / "official_encyclopedia.json"

_DEFAULT_BAG_KEYWORDS: tuple[str, ...] = (
    "bag",
    "pack",
    "sack",
    "pouch",
    "satchel",
    "quiver",
    "belt",
)
_RONAN_BAG_KEYWORDS: tuple[str, ...] = (
    "bag",
    "pack",
    "sack",
    "pouch",
    "satchel",
    "quiver",
)
_ENOCH_BAG_KEYWORDS: tuple[str, ...] = _DEFAULT_BAG_KEYWORDS

_DEFAULT_RARITY_BONUS: dict[str, float] = {
    "mythic": 14.0,
    "legendary": 11.0,
    "unique": 11.0,
    "relic": 11.0,
    "epic": 8.0,
    "rare": 5.0,
    "uncommon": 2.0,
    "common": 0.0,
}

_RONAN_RARITY_BONUS: dict[str, float] = {
    "mythic": 14.0,
    "legendary": 11.0,
    "epic": 8.0,
    "rare": 5.0,
    "uncommon": 2.0,
    "common": 0.0,
}

_ENOCH_RARITY_BONUS: dict[str, float] = {
    "mythic": 15.0,
    "legendary": 12.0,
    "unique": 12.0,
    "relic": 12.0,
    "epic": 8.5,
    "rare": 5.0,
    "uncommon": 2.0,
    "common": 0.0,
}

_UNIVERSAL_JUNK_WORDS: tuple[str, ...] = (
    "pebble",
    "rock",
    "coal",
    "stinkbug",
    "wooden stick",
    "present",
    "snowball",
    "boulder",
    "when time",
    "start of",
    "rare, level",
    "common, level",
    "epic, level",
    "ksg",
    "gains +",
    ")》",
    "jin)",
)

_UNIVERSAL_TIER_S: tuple[str, ...] = (
    "lucky clover",
    "clover",
    "cleansing crown",
    "speed essence",
    "vanguard belt",
    "heavenly skull",
    "ethereal cloak",
    "man-o-lorian",
    "wing clipper",
    "hag's cauldron",
    "rune of r'lyeh",
    "unique",
)

_UNIVERSAL_TIER_A: tuple[str, ...] = (
    "shield",
    "buckler",
    "armor",
    "helm",
    "helmet",
    "boots",
    "gloves",
    "ring",
    "amulet",
    "stamina potion",
    "health potion",
    "mana potion",
    "heroic potion",
    "sword",
    "axe",
    "spear",
    "bow",
    "wand",
    "staff",
    "dagger",
    "wing clipper",
    "searing shears",
    "donut",
    "cauldron",
    "ruby",
    "emerald",
    "sapphire",
    "topaz",
    "amethyst",
)

_UNIVERSAL_BOON_KEYWORDS: dict[str, float] = {
    "spirit of heistmas": 6.0,
    "heistmas": 6.0,
    "sticky fingers": 5.0,
    "enhanced endurance": 5.5,
    "faunakinesis": 5.0,
    "transmutation": 4.5,
    "whirling momentum": 5.0,
    "sturdy roots": 4.5,
    "mealtime metabolism": 4.5,
    "mealtime matchmaker": 4.5,
    "rich flavour": 4.0,
    "rich flavor": 4.0,
    "two is better than one": 4.0,
    "upcycling": 4.0,
    "bottomless stocking": 4.0,
    "folded steel": 4.0,
    "blightbringer": 4.0,
    "silent knight": 3.5,
    "keen edges": 4.0,
    "flash freeze": 4.0,
    "expiry discount": 3.5,
    "animal affinity": 3.5,
    "blossoming friendship": 3.5,
    "kill command": 3.0,
    "gambler's fortitude": 1.0,
    "stamina": 4.0,
    "haste": 3.5,
    "speed": 3.5,
    "armor": 3.0,
    "health": 3.0,
    "regen": 3.0,
    "gold": 3.0,
    "bargain": 3.0,
    "crit": 2.5,
    "wrap it up": -3.0,
    "thoughtful thrift": -3.0,
    "boulder": -5.0,
    "rock": -5.0,
    "snowball": -5.0,
}

# Maps wiki `start_of_combat_stat` / `hero_playstyles.focus` tokens -> Boon OCR keyword weights.
_FOCUS_BOON_KEYWORDS: dict[str, dict[str, float]] = {
    "burn": {"burn": 6.0, "fire": 5.0, "flame": 4.5, "mana": 4.0},
    "chill": {"chill": 6.0, "frost": 5.0, "freeze": 4.5, "mana": 3.5},
    "mana": {"mana": 5.5, "spell": 4.5, "magic": 4.0},
    "thorns": {"thorn": 5.5, "armor": 4.5, "block": 4.0, "shield": 4.0},
    "armor": {"armor": 5.0, "block": 4.5, "shield": 4.5},
    "defense": {"armor": 4.5, "block": 4.5, "shield": 4.5, "thorn": 4.0},
    "block": {"block": 5.5, "armor": 4.5, "shield": 4.5},
    "bleed": {"bleed": 5.5, "crit": 4.5, "weapon": 4.0, "dagger": 3.5},
    "poison": {"poison": 6.0, "toxin": 4.5, "venom": 4.5},
    "curse": {"curse": 5.5, "blind": 5.0, "soul": 5.0},
    "lifesteal": {"lifesteal": 5.5, "vampir": 5.0, "regen": 4.5},
    "regeneration": {"regen": 5.0, "heal": 4.0, "health": 4.0},
    "sustain": {"regen": 4.5, "health": 4.0, "lifesteal": 4.5},
    "healing": {"heal": 5.0, "regen": 5.0, "health": 4.0, "food": 4.0},
    "haste": {"haste": 5.5, "speed": 5.0, "crit": 4.5},
    "burst": {"crit": 5.0, "haste": 4.5, "ranged": 4.0, "bow": 4.0, "arrow": 4.0},
    "crit": {"crit": 5.5, "luck": 4.5},
    "empower": {"empower": 5.5, "weapon": 4.5, "melee": 4.0, "damage": 4.0},
    "luck": {"luck": 5.5, "crit": 4.0, "gold": 4.0, "gem": 4.0},
    "bees": {"bee": 6.0, "pet": 5.5, "sting": 4.5, "poison": 4.5, "thorn": 4.5},
    "pets": {"pet": 5.5, "animal": 4.5, "haste": 4.0},
    "multi_hit": {"haste": 4.5, "speed": 4.5, "weapon": 4.0, "on hit": 4.0},
    "on_hit": {"on hit": 4.5, "armor": 4.0, "block": 4.5},
    "crafting": {"craft": 5.5, "tool": 5.0, "gear": 5.0, "clockwork": 5.0, "part": 4.5, "hammer": 4.0},
    "combos": {"craft": 5.0, "haste": 4.5, "tool": 4.5, "part": 4.0},
    "lightning": {"lightning": 6.0, "shock": 5.0, "overload": 5.5, "static": 5.0, "empower": 4.5},
    "energy": {"overload": 5.0, "lightning": 5.0, "mana": 4.5, "haste": 4.0},
    "late_scaling": {"gold": 4.0, "sale": 4.0, "empower": 4.0},
    "fishing": {"fish": 6.0, "sea": 5.0, "deep": 4.5, "net": 4.5, "insanity": 5.0, "chill": 4.5},
    "rng": {"luck": 5.0, "gold": 4.0, "fish": 4.5},
    "mining": {"ore": 5.0, "gem": 5.5, "mine": 5.0, "lava": 4.5, "golem": 4.5, "craft": 4.5},
    "resource_scaling": {"gold": 4.5, "gem": 5.0, "luck": 4.5},
    "food": {"food": 5.5, "cook": 5.0, "spice": 4.5, "ingredient": 4.5, "regen": 4.5},
    "stealing": {"steal": 5.5, "buff": 4.5, "gold": 5.0, "potion": 5.0, "poison": 4.5},
    "potions": {"potion": 5.5, "belt": 4.5, "poison": 4.5},
    "economy": {"gold": 5.0, "sale": 4.5, "bargain": 4.5, "shop": 4.0},
    "plants": {"plant": 5.5, "thorn": 5.0, "regen": 4.5, "heal": 4.5, "wood": 4.0},
    "buffs": {"buff": 5.0, "empower": 4.5, "haste": 4.5, "regen": 4.5},
    "fungus": {"fungus": 6.0, "mushroom": 5.5, "pet": 5.0, "poison": 4.5, "regen": 4.5},
    "bargains": {"gold": 5.0, "sale": 5.0, "charm": 5.0, "haste": 4.5, "burn": 4.0},
    "pit_fighter": {"empower": 5.5, "melee": 5.0, "weapon": 5.0, "bleed": 4.5, "crit": 4.5, "armor": 4.0},
    "templar": {"armor": 5.5, "light": 5.5, "blind": 5.0, "burn": 4.5, "crit": 4.5, "resist": 4.5},
    "light": {"light": 5.5, "seal": 5.0, "armor": 5.0, "blind": 4.5, "burn": 4.5},
}

# Supplementary focus tags for heroes missing from `wiki_guides.json` or needing extra mechanical tags.
_EXTRA_HERO_FOCUS: dict[str, tuple[str, ...]] = {
    "chana": ("mana", "burn", "chill"),
    "tink": ("crafting", "combos", "part", "tool", "regeneration"),
    "buzz": ("plants", "pets", "haste", "poison", "thorns"),
    "morrow": ("fishing", "chill", "haste", "insanity", "rng"),
    "mycella": ("fungus", "pets", "plants", "poison", "regeneration"),
    "zahir": ("bargains", "regeneration", "haste", "burn", "poison", "chill"),
    "skara": ("pit_fighter", "empower", "bleed", "crit", "armor"),
    "maximus": ("templar", "light", "armor", "blind", "burn", "crit"),
}

# Explicit Enoch constants & tier lists (single source of truth; re-exported by `enoch_strategy.py`).
ENOCH_TARGET_BAG_CELLS: int = 52
ENOCH_BAG_PRIORITY_UNTIL_ROUND: int = 14
ENOCH_MAX_STAMINA_RATIO: float = 1.35
ENOCH_STAMINA_OVERDRAFT_PENALTY: float = 8.0
ENOCH_MAX_REROLLS_PER_ROUND: int = 1
ENOCH_ENABLE_SELL_WEAK: bool = True
ENOCH_CPSAT_MAX_ITEMS: int = 12
ENOCH_CPSAT_EVERY_N_ROUNDS: int = 2
ENOCH_CPSAT_MAX_SOLVES_PER_MATCH: int = 8

_ENOCH_SCYTHE_LINE: tuple[str, ...] = (
    "reaper's judgment",
    "soulharvester",
    "duskreaver",
    "grim scythe",
    "simple sickle",
    "scythe",
    "sickle",
)

_ENOCH_TIER_S: tuple[str, ...] = (
    "bag of lost souls",
    "reaper's judgment",
    "soulharvester",
    "duskreaver",
    "grim scythe",
    "simple sickle",
    "scythe",
    "sickle",
    "werewolf paw",
    "hag's hatred",
    "hag's hat",
    "cat-o-lantern",
    "black cat",
    "scarecrow",
    "crowbane",
    "purrfect mask",
    "bucket of nightmares",
    "pet trainer's whistle",
    "ethereal cloak",
    "man-o-lorian",
    "jack-o-lantern",
    "haunted bat",
    "all-seeing bat",
    "ancient soul",
    "flying broomstick",
    "cemetery sweeper",
    "bloodsucker",
    "rebirth mask",
    "bat visor",
    "unblinking overwatch",
    "trick-or-treat",
    "jelly jar",
    "candy swirl",
    "cursed candy",
    "harvest skull",
    "weathered skull",
    "heavenly skull",
    "skull",
    "spiderweb",
    "lantern",
    "graveyard soil",
    "eyeball",
    "lucky clover",
    "poison apple",
    "spiked shield",
    "tower shield",
    "knight's shield",
    "plate armor",
    "chainmail",
    "leather armor",
    "wooden buckler",
    "whetstone",
    "cactus",
)

_ENOCH_TIER_A: tuple[str, ...] = (
    "harvest pumpkin",
    "pumpkin patch",
    "ginseng root",
    "succulent",
    # SB-01 (2026-12-19): Traveler's Hat removed to match hero_policy._ENOCH_TIER_A and Nick's off-class filler rule.
    "celestial teapot",
    "shield",
    "buckler",
    "armor",
    "helm",
    "clover",
    "apple",
    "stamina potion",
    "health potion",
    "mana potion",
    "heroic potion",
    "sword",
    "axe",
    "spear",
    "bow",
    "ruby",
    "emerald",
    "sapphire",
    "topaz",
    "amethyst",
    "boots",
    "gloves",
    "ring",
    "amulet",
    "herb",
    "candy",
    "bat",
    "soul",
)

_ENOCH_JUNK: tuple[str, ...] = (
    "banana",
    "witd rose",
    "rock",
    "pebble",
    "coal",
    "fisherman",
    "hook",
    "wooden stick",
    "brown rat",
    "rat",
    "carp",
    "fish",
    "sausage",
    "cheese",
    "garlic",
    "coconut",
    "bow tie",
    "bowtie",
    "when time",
    "start of",
    "rare, level",
    "common, level",
    "epic, level",
    "stinkbug",
    "wooden club",
    "club",
    "tusk",
    "wild rose",
    "watermelon",
    "torch",
    "ksg",
    "gains +",
    ")》",
    "night dahlia",
    "jin)",
    "longing begonia",
    "fly agaric",
    "seeds",
)

_ENOCH_HEROIC_CORE: tuple[str, ...] = (
    "harvest skull",
    "weathered skull",
    "heavenly skull",
    "skull",
    "lantern",
    "black cat",
    "ancient soul",
    "rebirth mask",
    "cactus",
    "iron bar",
    "wooden buckler",
    "spiked shield",
    "leather armor",
    "chainmail",
    "plate armor",
    "trick-or-treat",
    "health potion",
)

_ENOCH_BOON_KEYWORDS: dict[str, float] = {
    **_UNIVERSAL_BOON_KEYWORDS,
    "curse": 5.5,
    "blind": 5.0,
    "soul": 5.0,
    "regen": 4.5,
    "lifesteal": 5.0,
    "vampir": 5.0,
    "armor": 4.5,
    "health": 4.0,
    "pumpkin": 4.5,
    "treat": 4.0,
    "candy": 4.0,
    "haste": 4.0,
    "speed": 4.0,
    "stamina": 4.0,
    "gold": 3.5,
    "thorn": 3.5,
    "poison": 3.5,
    "crit": 3.0,
}

_RONAN_BOON_KEYWORDS: dict[str, float] = {
    **_UNIVERSAL_BOON_KEYWORDS,
    "heistmas": 8.0,
    "sticky fingers": 6.5,
    "thorn": 5.0,
    "armor": 4.5,
    "block": 4.5,
    "shield": 4.5,
    "stamina": 5.0,
    "weapon": 4.0,
    "melee": 4.0,
    "crit": 3.5,
    "health": 2.5,
    "regen": 3.0,
    "gold": 3.0,
    "haste": 3.5,
    "speed": 3.5,
    "bleed": 3.0,
    "folded steel": 5.0,
    "endurance": 4.5,
    "transmutation": -3.0,
    "fortitude": 1.0,
    "bargain": 3.5,
    "stocking": 3.0,
    "wrap it up": -3.0,
    "thoughtful thrift": -3.0,
    "gambler": -2.5,
    "boulder": -5.0,
    "rock": -5.0,
    "snowball": -5.0,
}

_RONAN_CARRY_NAMES: tuple[str, ...] = (
    "fanged axe",
    "jagged blade",
    "hooked blade",
    "fanged blade",
    "iron sword",
    "fine sword",
    "hero sword",
    "excalibur",
    "rhongomiant",
    "errant lance",
    "tournament lance",
    "twinblade",
    "twinmaw",
    "bloodletter",
    "abraxas",
    "knight's razor",
    "champion's ripper",
    "double axe",
    "battle axe",
    "great axe",
    "wing clipper",
    "wingclipper",
    "soulstealer",
    "frost cleaver",
    "polyphemus' bane",
    "polyphemus bane",
    "sunforged",
    "frostbite",
    "celestial",
)

_RONAN_FANGED_AXE_RETIRE_ROUND = 7

_RONAN_BOARD_CARRY_NAMES: tuple[str, ...] = (
    "jagged blade",
    "hooked blade",
    "fanged blade",
    "iron sword",
    "fine sword",
    "hero sword",
    "excalibur",
    "rhongomiant",
    "errant lance",
    "tournament lance",
    "twinblade",
    "twinmaw",
    "bloodletter",
    "abraxas",
    "knight s razor",
    "knights razor",
    "champion s ripper",
    "champions ripper",
    "double axe",
    "battle axe",
    "great axe",
    "wing clipper",
    "wingclipper",
    "soulstealer",
    "frost cleaver",
    "polyphemus bane",
    "sunforged",
    "frostbite",
    "celestial",
)


def normalize_hero_id(hero: str) -> str:
    """Normalize any hero name or slug (e.g. 'Hob Gang', 'Ronan') into canonical snake_case."""
    return re.sub(r"[^a-z0-9]+", "_", str(hero).strip().lower()).strip("_")


def _parse_stamina_regen(raw: Any, default: float = 1.05) -> float:
    if raw is None:
        return default
    m = re.search(r"(\d+(?:\.\d+)?)", str(raw))
    if not m:
        return default
    try:
        val = float(m.group(1))
        return val if 0.5 <= val <= 3.0 else default
    except ValueError:
        return default


def _matches_junk(low: str, junk_words: tuple[str, ...]) -> bool:
    """Match junk tokens using word boundaries for pure alphabetic tokens."""
    return any(
        (re.search(rf"\b{re.escape(k)}\b", low) is not None if k.isalpha() else k in low)
        for k in junk_words
    )


@dataclass(frozen=True)
class HeroProfile:
    """Canonical strategy profile for a playable hero."""

    hero_id: str
    display_name: str
    item_hero_key: str
    archetype: str
    start_of_combat_stat: str
    start_of_combat_value: int
    focus_tags: tuple[str, ...]
    stamina_regen: float
    target_bag_cells: int
    bag_priority_until_round: int
    max_stamina_ratio: float
    stamina_overdraft_penalty: float
    max_rerolls_per_round: int
    enable_sell_weak: bool
    cpsat_max_items: int
    cpsat_every_n_rounds: int
    cpsat_max_solves_per_match: int
    signature_items: tuple[str, ...]
    tier_s: tuple[str, ...]
    tier_a: tuple[str, ...]
    avoid_always: tuple[str, ...]
    avoid_late: tuple[str, ...]
    junk_words: tuple[str, ...]
    bag_keywords: tuple[str, ...]
    rarity_bonus: dict[str, float]
    boon_keywords: dict[str, float]
    sale_bonus: float
    base_score: float
    cost_weight: float
    has_explicit_scorer: bool = False


@dataclass(frozen=True)
class _OfferContext:
    label: str
    low: str
    is_bag: bool
    category: str
    rarity: str
    stamina_cost: float
    has_craft: bool
    resolved_key: str
    has_hard_unused: bool = False
    precomputed_cpath: CraftPathEval | None = None


def _resolve_offer_context(
    tooltip: ItemTooltip | None,
    item_id: str | None,
    profile: HeroProfile,
    *,
    zero_dagger_stamina: bool = False,
) -> _OfferContext:
    label = (tooltip.name if tooltip is not None else None) or item_id or "unknown"
    low = label.lower()
    is_bag = (
        tooltip.is_bag
        if tooltip is not None
        else any(k in low for k in profile.bag_keywords)
    )
    category = tooltip.category if tooltip is not None else ("bag" if is_bag else "accessory")
    rarity = tooltip.rarity if tooltip is not None else "common"
    if zero_dagger_stamina and "dagger" in low:
        stamina_cost = 0.0
    else:
        stamina_cost = tooltip.stamina_cost if tooltip is not None else 0.0
    has_craft = tooltip.has_craft if tooltip is not None else False
    resolved_key = (
        item_id or low.replace(" ", "_").replace("'", "_").replace("-", "_")
    ).lower()
    return _OfferContext(
        label=label,
        low=low,
        is_bag=is_bag,
        category=category,
        rarity=rarity,
        stamina_cost=stamina_cost,
        has_craft=has_craft,
        resolved_key=resolved_key,
    )


def _apply_milestone1_synergy(
    resolved_key: str,
    label: str,
    board_item_ids: list[str] | set[str] | tuple[str, ...] | None,
    *,
    hero_key: str,
    catalog: Catalog | None,
    round_num: int,
    scale: float = 0.75,
    cap_min: float = -8.0,
    cap_max: float = 18.0,
    exclude_arc: bool = False,
) -> tuple[float, ItemSynergyEval, list[str]]:
    """Invoke Milestone 1 `score_item_synergy` and clamp its contribution cleanly."""
    syn_eval = score_item_synergy(
        resolved_key,
        label,
        board_item_ids,
        hero=hero_key,
        catalog=catalog,
        round_num=round_num,
    )
    raw = (
        syn_eval.hero_delta + syn_eval.star_delta + syn_eval.mechanic_delta
        if exclude_arc
        else syn_eval.total
    )
    if raw == 0.0:
        return 0.0, syn_eval, []
    applied = round(max(cap_min, min(cap_max, raw * scale)), 1)
    if applied == 0.0:
        return 0.0, syn_eval, []
    reasons = [
        r for r in syn_eval.reasons if not (exclude_arc and r.startswith("arc_"))
    ][:3]
    return applied, syn_eval, reasons


def _extract_signature_items(hero_row: dict[str, Any]) -> tuple[str, ...]:
    names: list[str] = []
    level_unlocks = hero_row.get("level_unlocks")
    if isinstance(level_unlocks, dict):
        for items in level_unlocks.values():
            if isinstance(items, list):
                for item in items:
                    s = str(item).strip().lower()
                    if s and s not in names:
                        names.append(s)
    rank_unlocks = hero_row.get("rank_unlocks")
    if isinstance(rank_unlocks, dict):
        for item in rank_unlocks.values():
            if item:
                s = str(item).strip().lower()
                if s and s not in names:
                    names.append(s)
    return tuple(names)


def _compose_boon_keywords(
    start_stat: str,
    focus_tags: tuple[str, ...],
) -> dict[str, float]:
    boons = dict(_UNIVERSAL_BOON_KEYWORDS)
    tokens: list[str] = []
    if start_stat:
        tokens.append(start_stat)
    tokens.extend(focus_tags)
    for tok in tokens:
        kw_map = _FOCUS_BOON_KEYWORDS.get(tok)
        if kw_map:
            for kw, w in kw_map.items():
                boons[kw] = max(boons.get(kw, 0.0), w)
        elif tok and len(tok) >= 3:
            boons[tok] = max(boons.get(tok, 0.0), 4.0)
    return boons


def _load_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


# Verified multi-channel YouTube gameplay Tier-S cores (2026-12-18 ingestion: RareCroqs, TwoFacedX, HefRoN, MiniBattlersHQ, ErGrow).
# Every entry is catalog-verified against data/catalog_compiled.json with zero ghost IDs.
_HERO_YOUTUBE_TIER_S: dict[str, tuple[str, ...]] = {
    "mycella": (
        "sentient walkermelon",
        "armed walkermelon",
        "walkermelon",
        "fungus sprite",
        "hivemind snapper",
        "green snapper",
        "spore print scroll",
        "staff of infestation",
        "inkblood infestor",
        "rod of reclamation",
        "sporestalker",
        "rotcap",
        "rotcap colony",
        "mindcap",
        "mindcap colony",
        "fleshcap",
        "spoiled sausage",
        "rotten apple",
        "cultured skull",
        "watermelon",
        "fly agaric",
        "apple fritter critter",
        "fungalmancer focus",
        "veiled sporecap cape",
        "phylactery truffle",
    ),
    "zahir": (
        "twilight scarab",
        "sun scarab",
        "moon scarab",
        "emerald scarab",
        "scorpion king",
        "swift sunrise spear",
        "apophian saif",
        "god-king khopesh",
        "runed scimitar",
        "aeonglass",
        "instant eternity",
        "stolen moment",
        "crystal ball",
        "glass sphere",
        "burning water",
        "tainted soulstone",
        "foul brew",
        "canopic jar",
    ),
    "pepper": (
        "perpetual stew",
        "grandpaw's cookbook",
        "head chef's skewer",
        "rolling pin nunchucks",
        "the tenderizer",
        "full plate splatterguard",
        "succulent",
        "succulent cheese",
        "pitahaya",
        "loaf of bread",
        "butter",
        "croissant",
        "carrot",
        "blue chilly cheese",
        "fuzzy sous-chef",
        "werewolf paw",
        "celestial teapot",
        "royal seax",
        "mimic",
        # 2026-12-19 social ingestion (YT-NEW-02/03): Heroic/Diamond 15T Pepper cores.
        "charcuterie shield",
        "spirit biscuit",
        "ratomelon",
    ),
    "nymphedora": (
        "dragonleaf",
        "dragonleaf sapling",
        "evergreen arc",
        "deathshot",
        "silverbark bow",
        "spirit biscuit",
        "succulent",
        "leafbound striders",
        "ancient vessel",
        "shadow armor",
        "critical sack",
        "strong health potion",
        "health potion",
        # 2026-12-19 social ingestion (YT-NEW-07): Mythic 294 / Epic / Diamond dagger line.
        "stalker's shiv",
        "dragonfang",
    ),
    "chana": (
        "conflagration staff",
        "cryoblaze staff",
        "flaming sword",
        "wand of backdraft",
        "cosmos ward",
        "frost barrier",
        "starbloom",
        "mana crystal",
        "frostbite wand",
        "sigil of eternal frost",
        "wild magic scroll",
        "fire vortex",
        "cauldron",
        # 2026-12-19 social ingestion (YT-NEW-04): Heroic/Diamond 15-20T Frost/Fire scaling.
        "book of everlasting flame",
        "mana strudel",
        "hungry wand",
    ),
    # 2026-12-19 social ingestion (YT-NEW-08): 4 Skara 14-15T runs (TerapyST, Vladimir Buksha, TATUBBER, Alololololol).
    "skara": (
        "main event maul",
        "champion's laurels",
        "blooddrinker",
        "crowdpleaser's crusher",
        "chained twin choppers",
        "performance potion",
    ),
    # 2026-12-19 social ingestion (YT-NEW-09): 20-0 Buzz and Patch 8 late-game showcase.
    "buzz": (
        "starwing",
        "buzzing bungalow",
        "queen bee",
        "champion bee",
        "worker bee",
        "red widow",
        "brainsquasher",
        "stingtrap",
    ),
    # 2026-12-19 social ingestion (YT-NEW-12): Emerald 97 20T Dorf, 0 out-of-stamina.
    "dorf": (
        "dark iron anvil",
        "crystal golem",
        "mining helmet",
    ),
    "maximus": (
        "word of judgment",
        "word of prayer",
        "light's vengeance",
        "light's justice",
        "final verdict",
        "heretic's brand",
        "seraph watcher",
        "codex of sins",
        "exalted ratriarch",
        "templar breastplate",
        "lionheart libram",
        "sungazer greathelm",
        "blinding halo",
        "morningstar",
        "lumen",
        "holy water",
    ),
    "fern": (
        "mature oakheart",
        "young oakheart",
        "oakblood glaive",
        "crownwood lur",
        "nightsong raven",
        "regrowth barrier",
        "pet collar",
        "water potion",
    ),
    "sage": (
        "noxious lantern",
        "timeless hourglass",
        "gleaming kunai",
        "fang the rattleslang",
        "soulpiercer",
        "arcane bolt blaster",
        "astral reaver",
    ),
    "tink": (
        "core reactor",
        "power vacuum",
        "forest mower",
        "rustjaw shredder",
        "deathdart dispenser",
        "welding torch",
        "arcane core",
    ),
    "hob_gang": (
        "concentrated dilution liquid",
        "fingerprintless gloves",
        "hypnodisc deflector",
        "subtle distractor shield",
        "tactical blowgun",
        "poison potion",
        "water potion",
    ),
    "celeste": (
        "hurricane focus",
        "galvanic armor",
        "stormbound tranquility",
        "charged tesseract",
        "rolling thunder tablet",
        "thunderstorm spear",
    ),
    "harkon": (
        "ragnarok",
        "bloodrage axe",
        "royal seax",
        "gloves of power",
        "pet rock",
        "wrath potion",
    ),
    "morrow": (
        "everdrift anchor",
        "bottom trawl",
        "abyssal embrace",
        "the voidcaller",
        "pet collar",
    ),
}

_HERO_EXTRA_BOONS: dict[str, dict[str, float]] = {
    "mycella": {
        "spooky supplies": 5.5,
        "tricky treats": 5.0,
        "sporadic spore": 5.0,
        "spore cloud": 5.0,
        "borrowed vigor": 5.0,  # YT-NEW-06 (d1ZNFFtGyz4, 15T)
    },
    "fern": {
        "photosynthesis": 6.0,
        "sturdy roots": 5.5,
    },
    "buzz": {
        "photosynthesis": 5.0,
        "potent pollen": 5.0,
        "pantry power": 4.5,  # YT-NEW-09 (_kkpZJ_8C84, 20-0)
    },
    "chana": {
        # YT-NEW-04 (Heroic/Diamond 15-20T Frost runs). 10.5 nets +5.5 because "snowball" (-5.0) also substring-matches.
        "snowballer": 10.5,
    },
    "pepper": {
        "pantry power": 5.5,
        "food festival": 5.0,
        "cash flow catering": 4.5,
        "kitchen aides": 4.5,
        "folded steel": 5.0,
    },
    "zahir": {
        "enchanted whetstone": 4.5,
        "parasitic": 4.5,
    },
}


def _build_hero_profiles() -> dict[str, HeroProfile]:
    """Seed `HERO_PROFILES` from wiki.gg + unlocked_heroes + wiki_guides + explicit Ronan/Enoch."""
    wikigg_raw = _load_json_safe(_WIKIGG_HEROES_PATH)
    wikigg_heroes: dict[str, Any] = (
        wikigg_raw.get("heroes", {}) if isinstance(wikigg_raw, dict) else {}
    )

    guides_raw = _load_json_safe(_WIKI_GUIDES_PATH)
    guide_playstyles: dict[str, Any] = (
        guides_raw.get("hero_playstyles", {}) if isinstance(guides_raw, dict) else {}
    )

    unlocked_raw = _load_json_safe(_UNLOCKED_HEROES_PATH)
    unlocked_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(unlocked_raw, list):
        for entry in unlocked_raw:
            if isinstance(entry, dict) and entry.get("name"):
                hid = normalize_hero_id(str(entry["name"]))
                if hid:
                    unlocked_by_id[hid] = entry

    official_raw = _load_json_safe(_OFFICIAL_ENCYCLOPEDIA_PATH)
    official_heroes: dict[str, Any] = (
        official_raw.get("heroes", {}) if isinstance(official_raw, dict) else {}
    )
    official_items: dict[str, Any] = (
        official_raw.get("items", {}) if isinstance(official_raw, dict) else {}
    )

    all_hero_ids: list[str] = sorted(
        {normalize_hero_id(k) for k in wikigg_heroes}
        | {normalize_hero_id(k) for k in official_heroes}
        | set(unlocked_by_id)
        | {"ronan", "enoch", "skara", "maximus"}
    )

    profiles: dict[str, HeroProfile] = {}
    for hid in all_hero_ids:
        w_row = wikigg_heroes.get(hid, {}) if isinstance(wikigg_heroes.get(hid), dict) else {}
        o_row = official_heroes.get(hid, {}) if isinstance(official_heroes.get(hid), dict) else {}
        u_row = unlocked_by_id.get(hid, {})
        g_row = (
            guide_playstyles.get(hid, {})
            if isinstance(guide_playstyles.get(hid), dict)
            else {}
        )

        display_name = str(
            w_row.get("name")
            or o_row.get("name")
            or u_row.get("name")
            or hid.replace("_", " ").title()
        ).strip()
        item_hero_key = display_name.lower()
        start_stat = normalize_hero_id(str(w_row.get("start_of_combat_stat") or ""))
        raw_start_val = w_row.get("start_of_combat_value")
        try:
            start_val = int(raw_start_val) if raw_start_val is not None else 0
        except (TypeError, ValueError):
            start_val = 0

        archetype = str(
            g_row.get("archetype")
            or ("tank" if hid == "maximus" else "balanced")
        ).strip().lower()
        focus_list: list[str] = []
        for f in g_row.get("focus") or ():
            ft = normalize_hero_id(str(f))
            if ft and ft not in focus_list:
                focus_list.append(ft)
        for f in _EXTRA_HERO_FOCUS.get(hid, ()):
            ft = normalize_hero_id(f)
            if ft and ft not in focus_list:
                focus_list.append(ft)
        if start_stat and start_stat not in focus_list:
            focus_list.append(start_stat)
        focus_tags = tuple(focus_list)

        u_stats = u_row.get("stats") if isinstance(u_row.get("stats"), dict) else {}
        stamina_regen = _parse_stamina_regen(u_stats.get("stamina_regen"), default=1.05)
        sig_items = _extract_signature_items(w_row)
        if not sig_items and o_row:
            off_sig: list[str] = []
            for iid in list(o_row.get("unique_items") or []) + list(o_row.get("craftable_items") or [])[:10]:
                it_rec = official_items.get(iid)
                nm = str(it_rec.get("name") or iid.replace("_", " ")).strip().lower() if isinstance(it_rec, dict) else str(iid).replace("_", " ").lower()
                if nm and nm not in off_sig:
                    off_sig.append(nm)
            sig_items = tuple(off_sig)

        if hid == "ronan":
            profiles[hid] = HeroProfile(
                hero_id="ronan",
                display_name="Ronan",
                item_hero_key="ronan",
                archetype=archetype or "tank",
                start_of_combat_stat=start_stat or "armor",
                start_of_combat_value=start_val or 5,
                focus_tags=focus_tags or ("defense", "armor", "thorns", "bleed"),
                stamina_regen=1.05,
                target_bag_cells=38,
                bag_priority_until_round=8,
                max_stamina_ratio=1.25,
                stamina_overdraft_penalty=8.0,
                max_rerolls_per_round=1,
                enable_sell_weak=True,
                cpsat_max_items=12,
                cpsat_every_n_rounds=4,
                cpsat_max_solves_per_match=3,
                signature_items=sig_items,
                tier_s=RONAN_POLICY.tier_s,
                tier_a=RONAN_POLICY.tier_a,
                avoid_always=RONAN_POLICY.avoid_always,
                avoid_late=RONAN_POLICY.avoid_late,
                junk_words=RONAN_POLICY.junk_shop_words,
                bag_keywords=_RONAN_BAG_KEYWORDS,
                rarity_bonus=dict(_RONAN_RARITY_BONUS),
                boon_keywords=dict(_RONAN_BOON_KEYWORDS),
                sale_bonus=4.5,
                base_score=2.0,
                cost_weight=0.9,
                has_explicit_scorer=True,
            )
        elif hid == "enoch":
            profiles[hid] = HeroProfile(
                hero_id="enoch",
                display_name="Enoch",
                item_hero_key="enoch",
                archetype=archetype or "sustain",
                start_of_combat_stat=start_stat or "curse",
                start_of_combat_value=start_val or 2,
                focus_tags=focus_tags or ("curse", "sustain", "lifesteal", "soul_trapper"),
                stamina_regen=1.15,
                target_bag_cells=ENOCH_TARGET_BAG_CELLS,
                bag_priority_until_round=ENOCH_BAG_PRIORITY_UNTIL_ROUND,
                max_stamina_ratio=ENOCH_MAX_STAMINA_RATIO,
                stamina_overdraft_penalty=ENOCH_STAMINA_OVERDRAFT_PENALTY,
                max_rerolls_per_round=ENOCH_MAX_REROLLS_PER_ROUND,
                enable_sell_weak=ENOCH_ENABLE_SELL_WEAK,
                cpsat_max_items=ENOCH_CPSAT_MAX_ITEMS,
                cpsat_every_n_rounds=ENOCH_CPSAT_EVERY_N_ROUNDS,
                cpsat_max_solves_per_match=ENOCH_CPSAT_MAX_SOLVES_PER_MATCH,
                signature_items=tuple(dict.fromkeys((*_ENOCH_SCYTHE_LINE, *sig_items))),
                tier_s=_ENOCH_TIER_S,
                tier_a=_ENOCH_TIER_A,
                avoid_always=("banana", "witd rose", "wild rose"),
                avoid_late=("wooden stick", "rock", "broom"),
                junk_words=_ENOCH_JUNK,
                bag_keywords=_ENOCH_BAG_KEYWORDS,
                rarity_bonus=dict(_ENOCH_RARITY_BONUS),
                boon_keywords=dict(_ENOCH_BOON_KEYWORDS),
                sale_bonus=7.5,
                base_score=2.5,
                cost_weight=0.85,
                has_explicit_scorer=True,
            )
        elif hid == "dorf":
            dorf_junk = tuple(
                w
                for w in _UNIVERSAL_JUNK_WORDS
                if w not in ("pebble", "rock", "coal", "boulder", "snowball")
            )
            dorf_boons = _compose_boon_keywords(start_stat or "luck", focus_tags or ("mining", "resource_scaling", "crafting", "luck"))
            dorf_boons.update(
                {
                    "boulder": 3.5,
                    "rock": 3.0,
                    "snowball": 4.0,
                    "snowballer": 4.5,
                    "folded steel": 5.0,
                    "naughty or nice": 4.0,
                    "blast": 4.0,
                    "pickaxe": 4.5,
                    "hammer": 4.5,
                }
            )
            dorf_core_tier_s = (
                "mining pick",
                "steel pickaxe",
                "adamantite axepick",
                "gemforged warpick",
                "iron forge hammer",
                "steel forge hammer",
                "adamantite forge hammer",
                "gemstone forge hammer",
                "gem-studded forgeplate",
                "plate armor",
                "grandma's dusty blast box",
                "boom barrel",
                "danger candle",
                "diamond",
                "shovel",
                "gold-attuned shovel",
                "darkvision faceguard",
                "power vacuum",
                "cleansing crown",
                "quartz sprite",
                "molten core creeper",
                "heart of the mountain",
                "amethyst",
                "iron ore",
                "adamantite ore",
                "gold ore",
                "lumps of coal",
                "lava rock",
                "crystal cluster",
                "wax candle",
            )
            profiles[hid] = HeroProfile(
                hero_id="dorf",
                display_name=display_name or "Dorf",
                item_hero_key="dorf",
                archetype=archetype or "builder",
                start_of_combat_stat=start_stat or "luck",
                start_of_combat_value=start_val or 2,
                focus_tags=focus_tags or ("mining", "resource_scaling", "crafting", "luck"),
                stamina_regen=stamina_regen or 1.15,
                target_bag_cells=50,
                bag_priority_until_round=12,
                max_stamina_ratio=1.20,
                stamina_overdraft_penalty=10.0,
                max_rerolls_per_round=1,
                enable_sell_weak=True,
                cpsat_max_items=12,
                cpsat_every_n_rounds=4,
                cpsat_max_solves_per_match=3,
                # Dorf has its own branch, so pull the shared YouTube Tier-S table here too (YT-NEW-12).
                signature_items=tuple(
                    dict.fromkeys((*dorf_core_tier_s, *_HERO_YOUTUBE_TIER_S.get("dorf", ()), *sig_items))
                ),
                tier_s=tuple(
                    dict.fromkeys(
                        (*dorf_core_tier_s, *_HERO_YOUTUBE_TIER_S.get("dorf", ()), *sig_items, *_UNIVERSAL_TIER_S)
                    )
                ),
                tier_a=_UNIVERSAL_TIER_A,
                avoid_always=(),
                avoid_late=("wooden stick",),
                junk_words=dorf_junk,
                bag_keywords=_DEFAULT_BAG_KEYWORDS,
                rarity_bonus=dict(_DEFAULT_RARITY_BONUS),
                boon_keywords=dorf_boons,
                sale_bonus=6.0,
                base_score=2.5,
                cost_weight=0.85,
                has_explicit_scorer=False,
            )
        else:
            # Remove Buzz trap Unique frostwing from auto-promoted Tier-S; keep Wildflower/Starwing core.
            if hid == "buzz":
                sig_items = tuple(
                    s for s in sig_items if not any(t in s.lower() for t in ("frostwing", "bombus", "hive"))
                )
                sig_items = tuple(
                    dict.fromkeys(
                        (
                            "wildflower seeds",
                            "wildflower symphony",
                            "caterpillar",
                            "cocoonling",
                            "ruby admiral",
                            "amethyst dancer",
                            "sapphire morpho",
                            "starwing",
                            "pet collar",
                            "lily pad prince",
                            "buzzing bungalow",
                            "mana potion",
                            "wizard robe",
                            *sig_items,
                        )
                    )
                )
            elif hid == "skara":
                sig_items = tuple(
                    dict.fromkeys(
                        (
                            "main event maul",
                            "bonebreaker's bludgeon",
                            "triple flourish flail",
                            "blooddrinker",
                            "rudis",
                            "gladiatrix girdle",
                            "enhanced performance potion",
                            "bloody bandages",
                            "powdered dragonbone",
                            *sig_items,
                        )
                    )
                )
            elif hid == "mycella":
                sig_items = tuple(
                    s for s in sig_items if not any(t in s.lower() for t in ("fleshfeeder slug", "axolotl familiar"))
                )
            elif hid == "maximus":
                sig_items = tuple(
                    s for s in sig_items if not any(t in s.lower() for t in ("scales of justice", "cardinal rat"))
                )
            yt_core = _HERO_YOUTUBE_TIER_S.get(hid, ())
            if yt_core:
                sig_items = tuple(dict.fromkeys((*yt_core, *sig_items)))
            tier_s = tuple(dict.fromkeys((*sig_items, *_UNIVERSAL_TIER_S)))
            hero_junk = (
                tuple(w for w in _UNIVERSAL_JUNK_WORDS if w not in ("rock", "pebble"))
                if hid == "skara"
                else _UNIVERSAL_JUNK_WORDS
            )
            hero_avoid_late = ("wooden stick",) if hid == "skara" else ("wooden stick", "rock")
            hero_boons = _compose_boon_keywords(start_stat, focus_tags)
            if hid in _HERO_EXTRA_BOONS:
                hero_boons.update(_HERO_EXTRA_BOONS[hid])
            hero_tier_a = (
                tuple(t for t in _UNIVERSAL_TIER_A if t != "donut")
                if hid == "mycella"
                else _UNIVERSAL_TIER_A
            )
            profiles[hid] = HeroProfile(
                hero_id=hid,
                display_name=display_name,
                item_hero_key=item_hero_key,
                archetype=archetype,
                start_of_combat_stat=start_stat,
                start_of_combat_value=start_val,
                focus_tags=focus_tags,
                stamina_regen=stamina_regen,
                target_bag_cells=44,
                bag_priority_until_round=10,
                max_stamina_ratio=1.25,
                stamina_overdraft_penalty=8.0,
                max_rerolls_per_round=1,
                enable_sell_weak=True,
                cpsat_max_items=12,
                cpsat_every_n_rounds=4,
                cpsat_max_solves_per_match=3,
                signature_items=sig_items,
                tier_s=tier_s,
                tier_a=hero_tier_a,
                avoid_always=(),
                avoid_late=hero_avoid_late,
                junk_words=hero_junk,
                bag_keywords=_DEFAULT_BAG_KEYWORDS,
                rarity_bonus=dict(_DEFAULT_RARITY_BONUS),
                boon_keywords=hero_boons,
                sale_bonus=5.5,
                base_score=2.0,
                cost_weight=0.85,
                has_explicit_scorer=False,
            )

    # Uniformly strip Mana/spell boon keywords across ALL profiles (including Ronan/Enoch/Dorf)
    # whose catalog class pool has zero Mana consumers.
    for prof in profiles.values():
        if not get_hero_capability_profile(prof.item_hero_key).uses_mana:
            for mk in ("mana", "magic", "spell"):
                prof.boon_keywords.pop(mk, None)

    return profiles


HERO_PROFILES: dict[str, HeroProfile] = _build_hero_profiles()
RONAN_PROFILE: HeroProfile = HERO_PROFILES["ronan"]
ENOCH_PROFILE: HeroProfile = HERO_PROFILES["enoch"]
DEFAULT_HERO_PROFILE: HeroProfile = HeroProfile(
    hero_id="default",
    display_name="Default",
    item_hero_key="shared",
    archetype="balanced",
    start_of_combat_stat="",
    start_of_combat_value=0,
    focus_tags=(),
    stamina_regen=1.05,
    target_bag_cells=44,
    bag_priority_until_round=10,
    max_stamina_ratio=1.25,
    stamina_overdraft_penalty=8.0,
    max_rerolls_per_round=1,
    enable_sell_weak=True,
    cpsat_max_items=12,
    cpsat_every_n_rounds=4,
    cpsat_max_solves_per_match=3,
    signature_items=(),
    tier_s=_UNIVERSAL_TIER_S,
    tier_a=_UNIVERSAL_TIER_A,
    avoid_always=(),
    avoid_late=("wooden stick", "rock"),
    junk_words=_UNIVERSAL_JUNK_WORDS,
    bag_keywords=_DEFAULT_BAG_KEYWORDS,
    rarity_bonus=dict(_DEFAULT_RARITY_BONUS),
    boon_keywords=dict(_UNIVERSAL_BOON_KEYWORDS),
    sale_bonus=5.5,
    base_score=2.0,
    cost_weight=0.85,
    has_explicit_scorer=False,
)


def get_hero_profile(hero: str) -> HeroProfile:
    """Return the canonical `HeroProfile` for `hero` (or `DEFAULT_HERO_PROFILE` if unknown)."""
    hid = normalize_hero_id(hero)
    return HERO_PROFILES.get(hid, DEFAULT_HERO_PROFILE)


def _score_bag_phase(
    profile: HeroProfile,
    ctx: _OfferContext,
    cost: int,
    round_num: int,
    unlocked_cells: int,
    empty_cells: int,
    eff_target_bag: int,
    eff_bag_until: int,
) -> tuple[float | None, float, list[str]]:
    """Score bag offers uniformly; returns `(hard_score, delta, reasons)`."""
    if not ctx.is_bag:
        return None, 0.0, []
    if profile.hero_id == "ronan":
        soft_bag_cap = max(36, eff_target_bag - 4)
        if (
            unlocked_cells >= eff_target_bag
            or (round_num >= eff_bag_until and unlocked_cells >= 46 and empty_cells >= 4)
            or (unlocked_cells >= soft_bag_cap and unlocked_cells >= 46 and empty_cells >= 8)
        ):
            return -15.0, 0.0, ["enough_bag_space(-15)"]
        bag_bonus = 28.0 if (empty_cells < 6 or unlocked_cells < 44) else 16.0
        return None, bag_bonus, [f"bag_expansion(+{bag_bonus:.0f})"]
    if profile.hero_id == "enoch":
        if unlocked_cells < eff_target_bag or empty_cells <= 4:
            bag_bonus = 28.0 if (unlocked_cells < 48 and round_num <= eff_bag_until) else 18.0
            reasons = [f"bag_expansion(+{bag_bonus:.0f})"]
            if "medium bag" in ctx.low:
                bag_bonus += 5.0
                reasons.append("medium_bag_value(+5)")
            return None, bag_bonus, reasons
        return None, 0.0, []
    if unlocked_cells >= eff_target_bag and empty_cells >= 6:
        return -12.0, 0.0, ["enough_bag_space(-12)"]
    if unlocked_cells < eff_target_bag or empty_cells <= 4:
        bag_bonus = 24.0 if (unlocked_cells < eff_target_bag - 6 and round_num <= eff_bag_until) else 14.0
        return None, bag_bonus, [f"bag_expansion(+{bag_bonus:.0f})"]
    return None, 0.0, []


def _score_craft_phase(
    profile: HeroProfile,
    ctx: _OfferContext,
    board_list: list[str] | None,
    catalog: Catalog | None,
    in_tier_s: bool,
    syn_eval: ItemSynergyEval,
) -> tuple[float, list[str]]:
    """Shared craft-path valuation for Enoch and generic heroes (Ronan uses its own arc/craft block)."""
    if ctx.is_bag:
        return 0.0, []
    delta = 0.0
    reasons: list[str] = []
    if catalog is not None and board_list is not None:
        cpath = (
            ctx.precomputed_cpath
            if ctx.precomputed_cpath is not None
            else score_craft_path(ctx.resolved_key, board_list, catalog, hero=profile.item_hero_key)
        )
        if cpath.score_delta > 0.0 and cpath.reason:
            delta += cpath.score_delta
            reasons.append(cpath.reason)
    if delta == 0.0 and ctx.has_craft:
        aligned_craft, target_id = has_hero_aligned_future_craft(
            ctx.resolved_key, catalog, hero=profile.item_hero_key
        )
        if aligned_craft:
            tag = "enoch_craft_path" if profile.hero_id == "enoch" else "hero_craft_path"
            delta += 5.0
            reasons.append(f"{tag}({target_id},+5)")
        elif in_tier_s or syn_eval.hero_delta >= 6.0:
            delta += 4.0
            reasons.append("core_craft(+4)")
    return delta, reasons


def _apply_enoch_tactics(
    profile: HeroProfile,
    ctx: _OfferContext,
    cost: int,
    round_num: int,
    weapons_count: int,
    board_list: list[str] | None,
    catalog: Catalog | None,
    stamina_demand_per_sec: float,
    eff_regen: float,
    in_tier_s: bool,
    in_tier_a: bool,
    syn_eval: ItemSynergyEval,
    score: float,
    reasons: list[str],
) -> tuple[tuple[float, str] | None, float]:
    """Enoch-specific scythe line, clover/poison-apple craft, pumpkin cap, and stamina pacing."""
    is_scythe_line = any(k in ctx.low for k in _ENOCH_SCYTHE_LINE)
    board_norm = {str(b).lower().replace("_", " ") for b in (board_list or ())}

    upgraded_scythe_names = ("grim scythe", "duskreaver", "soulharvester", "reaper's judgment")
    has_upgraded_scythe = any(
        any(us in b for us in upgraded_scythe_names) for b in board_norm
    )
    if is_scythe_line:
        if "simple sickle" in ctx.low and has_upgraded_scythe:
            score -= 15.0
            reasons.append("redundant_sickle(-15)")
        else:
            scythe_cnt = sum(
                1 for b in board_norm if any(sk in b for sk in _ENOCH_SCYTHE_LINE)
            )
            scythe_bonus = 34.0 if scythe_cnt < 2 else 26.0
            score += scythe_bonus
            reasons.append(f"enoch_scythe_line(+{scythe_bonus:.0f})")

    clover_cnt = sum(1 for b in board_norm if "clover" in b)
    if ("clover" in ctx.low and clover_cnt < 2 and any("poison apple" in b for b in board_norm)) or (
        "poison apple" in ctx.low and clover_cnt >= 1
    ):
        score += 18.0
        reasons.append("clover_poison_apple_craft(+18)")

    c_delta, c_reasons = _score_craft_phase(profile, ctx, board_list, catalog, in_tier_s, syn_eval)
    score += c_delta
    reasons.extend(c_reasons)

    weapon_cap = 2 if round_num <= 5 else 3
    if ctx.category == "weapon" or is_scythe_line:
        is_plain_dagger = "dagger" in ctx.low and not any(
            k in ctx.low for k in ("vampir", "blood", "poison", "cursed", "frost", "flame")
        )
        if is_plain_dagger:
            if round_num >= 5:
                score -= 8.0
                reasons.append("late_plain_dagger(-8)")
            elif weapons_count < 2:
                score += 4.0
                reasons.append("early_dagger(+4)")
        elif ctx.stamina_cost == 0.0 and weapons_count < 4:
            score += 12.0
            reasons.append("free_dps_weapon(+12)")
        elif weapons_count < 2:
            score += 28.0
            reasons.append("need_weapons(+28)")
        else:
            if weapons_count < 3 and (
                ctx.rarity in ("rare", "epic", "legendary", "mythic") or round_num >= 4
            ):
                score += 14.0
                reasons.append("need_midgame_weapon(+14)")
            if ctx.stamina_cost > 0:
                projected_ratio = (stamina_demand_per_sec + ctx.stamina_cost / 2.5) / max(
                    0.1, eff_regen
                )
                if weapons_count >= weapon_cap and not is_scythe_line:
                    return (
                        (
                            -15.0,
                            f"{ctx.label} ({cost}g): hard_stamina_cap({weapons_count}/{weapon_cap})",
                        ),
                        score,
                    )
                if projected_ratio > profile.max_stamina_ratio and not is_scythe_line:
                    score -= profile.stamina_overdraft_penalty
                    reasons.append(
                        f"stamina_overdraft({projected_ratio:.2f}x,-{profile.stamina_overdraft_penalty:.0f})"
                    )
    elif not ctx.is_bag and ctx.stamina_cost == 0.0:
        pumpkin_cnt = sum(1 for b in board_norm if "harvest pumpkin" in b)
        if "harvest pumpkin" in ctx.low and (round_num >= 3 or pumpkin_cnt >= 2):
            return (-12.0, f"{ctx.label} ({cost}g): enoch_spawns_free_pumpkins(-12)"), score
        if (
            "apple" in ctx.low and "poison" not in ctx.low and round_num >= 3
        ) or "longing begonia" in ctx.low:
            score -= 5.0
            reasons.append("low_impact_filler(-5)")
        elif not ctx.has_hard_unused and (
            in_tier_s
            or in_tier_a
            or syn_eval.hero_delta >= 5.0
            or syn_eval.star_delta >= 3.0
        ):
            score += 2.5
            reasons.append("zero_stam(+2.5)")

    if any(k in ctx.low for k in _ENOCH_HEROIC_CORE):
        score += 10.0
        reasons.append("heroic_core(+10)")
    return None, score


def _apply_ronan_tactics(
    profile: HeroProfile,
    ctx: _OfferContext,
    item_id: str | None,
    cost: int,
    round_num: int,
    weapons_count: int,
    empty_cells: int,
    board_list: list[str] | None,
    catalog: Catalog | None,
    stamina_demand_per_sec: float,
    eff_regen: float,
    eff_max_stam: float,
    eff_overdraft: float,
    gold: int,
    in_tier_s: bool,
    is_off_class: bool,
    score: float,
    reasons: list[str],
) -> tuple[tuple[float, str] | None, float]:
    """Ronan-specific carry weapons, shields/armor, forge bars, sustain, and dynamic stamina curve."""
    is_stamina_weapon = ctx.category == "weapon" and not is_off_class and ctx.stamina_cost > 0.0
    is_shield_item = (
        "shield spikes" not in ctx.low
        and any(k in ctx.low for k in ("shield", "buckler", "aegis", "unbreakable", "thornwall", "bulwark"))
    )
    if ctx.has_craft and not ctx.has_hard_unused:
        score += 10.0
        reasons.append("craft(+10)")
    if any(k in ctx.low for k in ("health potion", "healing potion")):
        score -= 6.0
        reasons.append("ronan_hp_pot_late(-6)")
    if round_num >= 6 and any(k in ctx.low for k in ("treasure chest", "piggybank", "golden egg")):
        return (-18.0, f"{ctx.label} ({cost}g): late_econ_trap(-18)"), score
    has_ronan_belt = bool(board_list and any("belt" in b.lower() for b in board_list))
    if round_num >= 6 and (
        (any(k in ctx.low for k in ("cactus", "tusk")) and "cactrio" not in ctx.low)
        or ("water potion" in ctx.low and "large water potion" not in ctx.low and not has_ronan_belt)
    ):
        score -= 16.0
        reasons.append("late_small_craft_clutter(-16)")
    if any(
        k in ctx.low
        for k in ("training blade", "wooden sword", "wooden club", "broom", "throwing hatchet")
    ):
        if round_num >= 6:
            return (-20.0, f"{ctx.label} ({cost}g): hard_reject_late_starter_weapon(-20)"), score
        if round_num >= 3 and weapons_count >= 2:
            score -= 20.0
            reasons.append("late_starter_weapon(-20)")
    if round_num >= 8 and ctx.rarity == "common" and "dagger" in ctx.low:
        return (-20.0, f"{ctx.label} ({cost}g): hard_reject_late_common_dagger(-20)"), score

    sustain_count = (
        sum(
            1
            for bid in board_list
            if any(
                sk in bid.lower()
                for sk in (
                    "banana",
                    "stamina",
                    "tenacity",
                    "wrath_potion",
                    "eggnog",
                    "heavenly_skull",
                )
            )
        )
        if board_list is not None
        else 0
    )
    stamina_starved = (
        (stamina_demand_per_sec / max(0.1, eff_regen) > eff_max_stam)
        or (eff_max_stam <= 1.0 + 1e-6)
        or (eff_overdraft > 20.0 + 1e-6)
    )
    weapon_cap = (
        2
        if (round_num <= 4 or stamina_starved or (board_list is not None and sustain_count == 0))
        else (3 if sustain_count <= 1 else 4)
    )
    carry_cap = weapon_cap
    is_high_tier = ctx.rarity in ("rare", "epic", "legendary", "mythic") or in_tier_s
    # PM-043 / Opus R7 C4 & N7 / Opus R9c C3: Resolve catalog stamina & rarity so OCR misses
    # never bypass PM-041 or inflate rarity, retire common Fanged Axe at R7+, and normalize board names.
    _cat_offer = catalog.items.get(ctx.resolved_key) if catalog is not None else None
    eff_offer_stam = max(
        ctx.stamina_cost, float(getattr(_cat_offer, "stamina_cost", 0.0) or 0.0)
    )
    eff_offer_rarity = str(getattr(_cat_offer, "rarity", "") or ctx.rarity).strip().lower()
    active_offer_carries = (
        _RONAN_CARRY_NAMES
        if round_num < _RONAN_FANGED_AXE_RETIRE_ROUND
        else tuple(n for n in _RONAN_CARRY_NAMES if n != "fanged axe")
    )
    is_carry_weapon = (
        ctx.category == "weapon"
        and not is_off_class
        and (eff_offer_stam > 0.0 or any(k in ctx.low for k in active_offer_carries))
        and (
            eff_offer_rarity in ("epic", "legendary", "mythic")
            or any(k in ctx.low for k in active_offer_carries)
        )
    )
    board_norm = [bid.lower().replace("_", " ").replace("'", " ") for bid in (board_list or ())]
    # Opus R8c W2 + R9c W1: Match Ronan carry weapons strictly against verified board weapon
    # items (fail closed on catalog miss & reject explicit non-weapon accessories/consumables even
    # if they deal proc damage) with word boundaries.
    _wpn_tags = {"weapon", "melee", "ranged", "dagger", "sword", "axe", "spear", "hammer", "mace", "bow"}
    _non_wpn_tags = {"accessory", "consumable", "relic", "food", "potion", "bag", "armor", "shield", "helmet", "boots"}
    board_weapon_norm: list[str] = []
    for bid in board_list or ():
        cat_b = catalog.items.get(bid) if catalog is not None else None
        if catalog is not None and cat_b is None:
            continue
        if cat_b is not None:
            b_tags = {str(t).lower() for t in getattr(cat_b, "tags", ())}
            has_wpn_tag = bool(b_tags & _wpn_tags)
            is_known_non_wpn = (
                (not has_wpn_tag and bool(b_tags & _non_wpn_tags))
                or (
                    not has_wpn_tag
                    and float(getattr(cat_b, "stamina_cost", 0.0) or 0.0) <= 0.0
                    and float(getattr(cat_b, "damage_max", 0.0) or 0.0) <= 0.0
                )
            )
            if is_known_non_wpn:
                continue
        board_weapon_norm.append(bid.lower().replace("_", " ").replace("'", " "))
    effective_board_carries = (
        (*_RONAN_BOARD_CARRY_NAMES, "fanged axe")
        if round_num < _RONAN_FANGED_AXE_RETIRE_ROUND
        else _RONAN_BOARD_CARRY_NAMES
    )
    has_carry_weapon = any(
        any(re.search(rf"\b{re.escape(ck)}\b", bn) is not None for ck in effective_board_carries)
        for bn in board_weapon_norm
    )
    starter_wpns = (
        ("wooden_sword", "training_blade", "broom", "torch", "wooden_club", "fanged_axe")
        if round_num >= _RONAN_FANGED_AXE_RETIRE_ROUND
        else ("wooden_sword", "training_blade", "broom", "torch", "wooden_club")
    )
    has_starter_weapon = bool(
        board_list and any(any(sw in bid.lower() for sw in starter_wpns) for bid in board_list)
    )
    has_true_starter_only = bool(
        board_list
        and any(
            any(sw in bid.lower() for sw in ("wooden_sword", "training_blade", "broom", "torch", "wooden_club"))
            for bid in board_list
        )
    )
    is_endgame_carry = is_carry_weapon and (
        eff_offer_rarity in ("legendary", "mythic")
        or (eff_offer_rarity == "epic" and (not has_carry_weapon or has_starter_weapon))
    )
    needs_carry_upgrade = (
        is_carry_weapon
        and round_num >= 4
        and not has_carry_weapon
        and (
            eff_offer_rarity in ("rare", "epic", "legendary", "mythic")
            or round_num < _RONAN_FANGED_AXE_RETIRE_ROUND
        )
        and (
            weapons_count < carry_cap
            or (
                weapons_count <= carry_cap
                and (sustain_count >= 1 or (round_num < _RONAN_FANGED_AXE_RETIRE_ROUND and has_true_starter_only))
            )
        )
    )
    # PM-041: Under active stamina_starvation, never grant endgame-swap/late-carry bonuses to
    # extra heavy stamina weapons when Ronan already holds a real carry weapon.
    wants_endgame_swap = (
        is_carry_weapon
        and not (stamina_starved and has_carry_weapon and eff_offer_stam > 0.0)
        and (
            (is_endgame_carry and round_num >= 8)
            or (
                ctx.rarity in ("rare", "epic", "legendary", "mythic")
                and round_num >= 5
                and has_starter_weapon
            )
        )
        and (
            weapons_count < carry_cap
            or (has_starter_weapon and sustain_count >= 1 and weapons_count <= weapon_cap)
        )
    )
    if is_stamina_weapon and weapons_count < 2:
        score += 26.0
        reasons.append("need_stamina_weapon(+26)")
        if is_carry_weapon:
            score += 12.0
            reasons.append("early_carry_weapon(+12)")
    elif needs_carry_upgrade:
        score += 24.0
        reasons.append("upgrade_to_carry_weapon(+24)")
    elif wants_endgame_swap:
        score += 24.0
        reasons.append("upgrade_endgame_carry(+24)")
    elif (is_carry_weapon and weapons_count < carry_cap) or (
        is_stamina_weapon and is_high_tier and weapons_count < weapon_cap
    ):
        score += 20.0
        reasons.append("high_tier_weapon(+20)")
    elif is_stamina_weapon and weapons_count < weapon_cap and round_num >= 4:
        score += 10.0
        reasons.append("scale_weapon(+10)")
    elif ctx.category == "weapon" and ctx.stamina_cost == 0.0 and weapons_count < 4 and not is_off_class:
        score += 10.0
        reasons.append("free_dps_weapon(+10)")
    elif ctx.category == "weapon" and ctx.stamina_cost > 0 and weapons_count >= weapon_cap:
        return (-16.0, f"{ctx.label} ({cost}g): stamina_cap({weapons_count}/{weapon_cap},-16)"), score
    elif not ctx.is_bag and ctx.stamina_cost == 0.0 and weapons_count >= 2 and not ctx.has_hard_unused:
        score += 3.0
        reasons.append("zero_stam_synergy(+3)")

    if is_carry_weapon and round_num >= 3 and weapons_count < 2:
        score += 15.0
        reasons.append("starved_for_carry_weapon(+15)")
    if is_carry_weapon and round_num >= 6 and (
        weapons_count < carry_cap or not has_carry_weapon or wants_endgame_swap
    ):
        score += 18.0
        reasons.append("late_carry_weapon(+18)")

    shield_count = sum(
        1
        for bn in board_norm
        if "shield spikes" not in bn
        and any(sk in bn for sk in ("shield", "buckler", "aegis", "unbreakable", "thornwall", "bulwark"))
    )
    if round_num >= 1 and not is_off_class and is_shield_item:
        completes_unbreakable = (
            "knight's aegis" in ctx.low and any("defender" in bn for bn in board_norm)
        ) or ("defender's shield" in ctx.low and any("aegis" in bn for bn in board_norm))
        if shield_count == 0:
            score += 26.0
            reasons.append("ronan_shield(+26)")
        elif shield_count == 1 or "unbreakable" in ctx.low or completes_unbreakable:
            score += 14.0
            reasons.append("ronan_shield(+14)")
        else:
            return (-12.0, f"{ctx.label} ({cost}g): enough_shields(-12)"), score
    elif (
        round_num >= 3
        and not is_off_class
        and (
            ctx.category == "armor"
            or any(k in ctx.low for k in ("plate", "chainmail", "scalemail", "armor", "helmet"))
        )
        and "armor kit" not in ctx.low
    ):
        is_chest_piece = any(
            k in ctx.low
            for k in ("platemail", "plate armor", "scalemail", "chainmail", "leather armor", "thornwall")
        )
        has_chest_armor = any(
            any(ak in bn for ak in ("armor", "platemail", "scalemail", "chainmail", "thornwall"))
            and "armor kit" not in bn
            for bn in board_norm
        )
        armor_bonus = (
            16.0 if (is_chest_piece and round_num >= 5 and not has_chest_armor)
            else (10.0 if is_chest_piece else 4.0)
        )
        score += armor_bonus
        reasons.append(f"ronan_armor(+{armor_bonus:.0f})")

    if "amethyst pendant" in ctx.low and not any("fine sword" in bn for bn in board_norm):
        return (-14.0, f"{ctx.label} ({cost}g): orphan_amethyst_pendant(-14)"), score

    if "armor kit" in ctx.low:
        has_kit = any("armor kit" in bn for bn in board_norm)
        has_partner = any(
            any(pk in bn for pk in ("armor", "platemail", "scalemail", "chainmail", "thornwall", "skull cap", "leather belt"))
            and "armor kit" not in bn
            for bn in board_norm
        )
        if board_list is None or not has_partner or has_kit:
            return (-16.0, f"{ctx.label} ({cost}g): orphan_armor_kit(-16)"), score

    if any(bk in ctx.low for bk in ("iron bar", "tron bar", "steel bar")):
        has_bar = any(any(bk in bn for bk in ("iron bar", "steel bar")) for bn in board_norm)
        has_forge = any(
            any(
                fp in bn
                for fp in (
                    "jagged blade", "wooden sword", "iron sword", "fine sword",
                    "leather armor", "chainmail", "heater shield", "leather cap",
                )
            )
            for bn in board_norm
        )
        if board_list is not None and has_forge and not has_bar:
            score += 24.0
            reasons.append("forge_upgrade_bar(+24)")
        else:
            return (-16.0, f"{ctx.label} ({cost}g): orphan_forge_bar(-16)"), score

    if "whetstone" in ctx.low and any(
        any(wp in bn for wp in ("training blade", "iron sword", "wooden sword", "fine sword", "gleaming kunai"))
        for bn in board_norm
    ):
        score += 18.0
        reasons.append("forge_whetstone_upgrade(+18)")

    if ("knight's sigil" in ctx.low or "knights sigil" in ctx.low) and any(
        any(sp in bn for sp in ("champion", "ripper", "errant lance", "jagged blade"))
        for bn in board_norm
    ):
        score += 22.0
        reasons.append("mythic_sigil_craft(+22)")

    if (
        weapons_count >= 1
        and not ctx.is_bag
        and any(
            k in ctx.low
            for k in ("banana", "stamina", "tenacity", "wrath potion", "heavenly skull", "golden eggnog")
        )
    ):
        stam_boost = (
            30.0
            if (sustain_count == 0 and (weapons_count >= 2 or round_num >= 4))
            else (24.0 if (weapons_count >= 2 and sustain_count < 2) else (16.0 if sustain_count == 0 else 10.0))
        )
        score += stam_boost
        reasons.append(f"stamina_sustain(+{stam_boost:.0f})")

    # Context-aware wiki synergy, dynamic stamina curve, and 391-recipe craft-path valuation.
    if board_list is not None and not ctx.is_bag:
        resolved_key = item_id or ctx.low.replace(" ", "_").replace("'", "_")
        arc_summary = detect_build_arc(
            board_list, catalog=catalog, hero="ronan", hero_stamina_regen=eff_regen, round_num=round_num
        )
        syn_delta, syn_reasons = score_arc_and_wiki_synergy(
            resolved_key, ctx.label, arc_summary, catalog=catalog
        )
        if syn_delta != 0.0:
            score += syn_delta
            reasons.extend(syn_reasons)

        cat_it = catalog.items.get(resolved_key) if catalog is not None else None
        eff_cd = float(cat_it.cooldown) if cat_it is not None and cat_it.cooldown > 0 else 2.2
        stam_delta, stam_reason = evaluate_stamina_curve(
            offer_stamina_cost=ctx.stamina_cost,
            offer_cooldown=eff_cd,
            offer_label=ctx.label,
            arc_summary=arc_summary,
            max_stamina_ratio=eff_max_stam,
            overdraft_penalty=eff_overdraft,
            weapons_count=weapons_count,
        )
        cpath_delta = 0.0
        cpath_reason: str | None = None
        if catalog is not None:
            cpath = (
                ctx.precomputed_cpath
                if ctx.precomputed_cpath is not None
                else score_craft_path(resolved_key, board_list, catalog, hero="ronan")
            )
            if cpath.score_delta > 0.0:
                cpath_delta = cpath.score_delta
                cpath_reason = cpath.reason

        board_set = set(board_list)
        has_starter_wpn = bool(board_set & {"wooden_sword", "training_blade", "broadsword", "wooden_club"})
        has_early_wpn = has_starter_wpn or bool(
            board_set & {"fanged_axe", "jagged_blade", "hooked_blade", "iron_sword"}
        )
        is_endgame_carry_upgrade = (
            is_carry_weapon
            and not stamina_starved
            and round_num >= 8
            and sustain_count >= 1
            and weapons_count <= 3
            and (
                ctx.rarity in ("legendary", "mythic")
                or (ctx.rarity in ("rare", "epic") and has_early_wpn and cost >= 6)
            )
        )
        if (
            is_stamina_weapon
            and stam_delta <= -8.0
            and stam_reason is not None
            and weapons_count >= 2
            and sustain_count < 2
            and cpath_delta < 15.0
            and not is_endgame_carry_upgrade
            and not (
                is_carry_weapon
                and has_starter_wpn
                and weapons_count <= 2
                and (sustain_count >= 1 or round_num <= 5)
            )
        ):
            return (-14.0, f"{ctx.label} ({cost}g): stamina_overdraft({stam_reason})"), score

        if (
            stam_delta != 0.0
            and stam_reason is not None
            and not (stam_delta < 0.0 and is_carry_weapon and sustain_count >= 2 and weapons_count <= 3)
        ):
            score += stam_delta
            reasons.append(stam_reason)

        if cpath_delta > 0.0 and cpath_reason is not None:
            score += cpath_delta
            reasons.append(cpath_reason)

    is_essential_non_weapon = (
        ctx.is_bag
        or ctx.category == "weapon"
        or in_tier_s
        or (is_shield_item and shield_count == 0)
        or (sustain_count == 0 and "banana" in ctx.low)
        or any(
            fk in ctx.low
            for fk in (
                "iron bar", "steel bar", "whetstone", "knight's sigil",
                "platemail", "plate armor", "scalemail", "chainmail", "leather armor", "thornwall",
            )
        )
    )
    if 4 <= round_num <= 11 and weapons_count < 2 and not is_essential_non_weapon:
        score -= 14.0
        reasons.append("need_weapons_first(-14)")

    if (
        gold >= 16
        and round_num >= 6
        and not ctx.is_bag
        and not is_off_class
        and empty_cells >= 2
        and (
            ctx.rarity in ("rare", "epic", "legendary", "mythic")
            or in_tier_s
            or (is_shield_item and shield_count == 0)
        )
        and (
            weapons_count >= 2
            or ctx.category == "weapon"
            or (is_shield_item and shield_count == 0)
            or (ctx.has_craft and cost <= 8)
        )
    ):
        score += 8.0
        reasons.append("rich_spend_upgrade(+8)")
    return None, score


def _apply_generic_tactics(
    profile: HeroProfile,
    ctx: _OfferContext,
    cost: int,
    round_num: int,
    weapons_count: int,
    empty_cells: int,
    board_list: list[str] | None,
    catalog: Catalog | None,
    stamina_demand_per_sec: float,
    eff_regen: float,
    eff_max_stam: float,
    eff_overdraft: float,
    in_tier_s: bool,
    in_tier_a: bool,
    syn_eval: ItemSynergyEval,
    score: float,
    reasons: list[str],
) -> tuple[tuple[float, str] | None, float]:
    """Data-driven focus-tag, craft-path, and stamina curve tactics for the other 16 heroes."""
    if not ctx.is_bag:
        item_prof = lookup_item_synergy_profile(ctx.resolved_key, ctx.label)
        focus_hits: list[str] = []
        if item_prof is not None and profile.focus_tags and not ctx.has_hard_unused:
            item_signals = item_prof.mechanics_produced | item_prof.mechanics_consumed | item_prof.types
            focus_hits = [
                ft
                for ft in profile.focus_tags
                if ft in item_signals
                or (ft == "bees" and "bee" in item_signals)
                or (ft == "pets" and "pet" in item_signals)
                or (ft == "plants" and "plant" in item_signals)
            ]
            if focus_hits:
                focus_bonus = round(min(7.5, 2.5 * len(focus_hits)), 1)
                score += focus_bonus
                reasons.append(f"hero_focus({','.join(focus_hits[:2])},+{focus_bonus:.1f})")

        # PM-049: Never penalize items matching the hero's focus_tags as off_class_filler.
        if (
            not in_tier_s
            and not in_tier_a
            and not focus_hits
            and syn_eval.hero_delta <= 0.0
            and ctx.rarity in ("common", "uncommon")
        ):
            score -= 6.0
            reasons.append("off_class_filler(-6)")
        if (
            round_num >= 4
            and ctx.rarity == "common"
            and not in_tier_s
            and len(focus_hits) < 2
            and syn_eval.hero_delta < 4.0
        ):
            score -= 8.0
            reasons.append("late_common_filler(-8)")
        # Exempt hero-native stackers (Pepper Potatoes, Nymphedora Dragonleaf,
        # Mycella Mushrooms/Spores, Buzz Wildflower/Caterpillar — NOT Bees per #1 Buzz guide).
        _hero_stack_exempt: dict[str, frozenset[str]] = {
            "pepper": frozenset({"potato", "watermelon", "banana", "mild_cheese", "donut"}),
            "nymphedora": frozenset({"dragonleaf", "wooden_arrow", "arrow"}),
            "mycella": frozenset({"spore", "fly_agaric", "marsh_mushroom", "fleshcap", "rotcap", "mindcap"}),
            "buzz": frozenset({"wildflower_seeds", "caterpillar", "sunflower", "poppy", "donut"}),
        }
        is_stack_exempt = ctx.resolved_key in _hero_stack_exempt.get(profile.hero_id, frozenset())
        # Early Clover gating: defer Lucky Clover on Skara R1-7 (Common-pool dilution for
        # Rocks/Bones/Clubs/Water/Bandages) and Buzz R1-4 (pre-Caterpillar/Wildflower core).
        if ctx.resolved_key == "lucky_clover" or "lucky clover" in ctx.low:
            if profile.hero_id == "skara" and round_num <= 7:
                score -= 8.0
                reasons.append("skara_defer_early_clover(-8)")
            elif profile.hero_id == "buzz" and round_num <= 4:
                score -= 6.0
                reasons.append("buzz_defer_early_clover(-6)")
        # Hero-specific S6-S8 & V8.1.1 playbook rules (@luilui-br + 5-channel YouTube ingestion):
        if profile.hero_id == "mycella":
            if round_num <= 4 and (ctx.category == "armor" or "traveler" in ctx.low or "hat" in ctx.low):
                score += 6.0
                reasons.append("mycella_spore_green_mushroom_armor(+6)")
            if (
                board_list
                and ("cleansing crown" in ctx.low or ctx.resolved_key == "cleansing_crown")
                and any(
                    any(hk in b.lower() for hk in ("fungal_hat", "sporeweaver_s_hat"))
                    for b in board_list
                )
            ):
                score -= 12.0
                reasons.append("mycella_fungal_hat_anti_cleanse(-12)")
            # RareCroqs Mycella VODs: standalone Donut is a trap (Mycella items lack Food tag) unless crafting Apple Fritter Critter.
            if (ctx.resolved_key == "donut" or ctx.low.strip() == "donut") and not (
                board_list and any("fleshcap_cluster" in b.lower() for b in board_list)
            ):
                score -= 12.0
                reasons.append("mycella_trap_standalone_donut(-12)")
            if ctx.resolved_key in ("fleshfeeder_slug", "axolotl_familiar"):
                score -= 10.0
                reasons.append("mycella_trap_unique(-10)")
        elif profile.hero_id == "maximus":
            # V8.1.1 patch notes (hefron:salYKZbR924): Scales of Justice cap-50 nerf & Cardinal Rat 3-dmg nerf.
            if ctx.resolved_key in ("scales_of_justice", "cardinal_rat") or any(
                tk in ctx.low for tk in ("scales of justice", "cardinal rat")
            ):
                score -= 12.0
                reasons.append("maximus_v811_nerfed_trap(-12)")
        elif profile.hero_id == "pepper":
            if ctx.resolved_key == "scroll_of_replenishment" or "scroll of replenishment" in ctx.low:
                score -= 10.0
                reasons.append("pepper_trap_replenishment(-10)")
            if ctx.resolved_key == "wizard_robe" or "wizard robe" in ctx.low:
                score -= 8.0
                reasons.append("pepper_skip_wizard_robe(-8)")
        elif profile.hero_id == "skara" and "dragonscale cuirass" in ctx.low:
            score -= 14.0
            reasons.append("skara_trap_dragonscale_cuirass(-14)")
        elif profile.hero_id == "buzz":
            if round_num >= 4 and any(
                bk in ctx.low for bk in ("honey bee", "queen bee", "hive", "bombus")
            ):
                score -= 10.0
                reasons.append("buzz_avoid_bee_trap(-10)")
            # RareCroqs Buzz VOD: Butterfly carries burn up to 12 Mana/attack -> prioritize Mana enablers.
            if (
                board_list
                and any(
                    any(bf in b.lower() for bf in ("starwing", "ruby_admiral", "amethyst_dancer", "sapphire_morpho", "arcanefly"))
                    for b in board_list
                )
                and ctx.resolved_key in ("mana_potion", "wizard_robe", "leather_cloak", "amethyst_pendant")
            ):
                score += 8.0
                reasons.append("buzz_butterfly_mana_supply(+8)")
        elif profile.hero_id == "dorf" and round_num >= 6 and ctx.resolved_key in (
            "wild_rose",
            "carp",
            "coconut",
            "succulent",
            "apple",
            "banana",
        ):
            score -= 10.0
            reasons.append("dorf_retire_early_food(-10)")
        if (
            board_list
            and "arcane_crystal" in board_list
            and ("essence" in ctx.low or ctx.resolved_key == "celestial_teapot")
        ):
            score += 10.0
            reasons.append("arcane_crystal_essence(+10)")
        if board_list and ctx.rarity in ("common", "uncommon") and ctx.resolved_key and not is_stack_exempt:
            dup_cnt = sum(1 for bid in board_list if bid == ctx.resolved_key)
            if dup_cnt >= 4:
                score -= 22.0
                reasons.append(f"dup_saturation({dup_cnt}x,-22)")
            elif dup_cnt >= 3:
                score -= 12.0
                reasons.append(f"dup_saturation({dup_cnt}x,-12)")

    c_delta, c_reasons = _score_craft_phase(profile, ctx, board_list, catalog, in_tier_s, syn_eval)
    score += c_delta
    reasons.extend(c_reasons)

    # Critic #3 Dorf anti-clutter guardrail: prevent hoarding >2 raw minerals on active combat
    # cells post-R7 unless the purchase immediately completes a craft recipe.
    if (
        profile.hero_id == "dorf"
        and round_num >= 8
        and ctx.resolved_key in ("rock", "lumps_of_coal", "iron_ore")
        and c_delta < 12.0
        and board_list is not None
    ):
        raw_mat_cnt = sum(
            1 for b in board_list if str(b).strip().lower() in ("rock", "lumps_of_coal", "iron_ore")
        )
        if raw_mat_cnt >= 2:
            score -= 12.0
            reasons.append(f"dorf_raw_mat_cap({raw_mat_cnt},-12)")

    # Dorf runs 2 stamina weapons (Pickaxe + Hammer) + 0-stamina passive/thrown/pet scaling.
    weapon_cap = 2 if (round_num <= 5 or profile.hero_id == "dorf") else 3
    if ctx.category == "weapon":
        # Opus R8c C2 + R9c C3: Resolve catalog stamina AND rarity fallback on generic heroes
        # so dropped OCR stamina or misread rarity never bypasses hard_stamina_cap.
        cat_it = catalog.items.get(ctx.resolved_key) if catalog is not None else None
        eff_offer_stam = max(
            ctx.stamina_cost, float(getattr(cat_it, "stamina_cost", 0.0) or 0.0)
        )
        eff_rarity = str(getattr(cat_it, "rarity", "") or ctx.rarity).strip().lower()
        # PM-063 + Opus R9c W5: Never grant free_dps_weapon(+10) / need_weapons(+24) to common
        # junk pets/throwables, matched by exact resolved_key or exact normalized name (never raw
        # substring like "rock" in "Rocket" / "Bedrock"). Dorf exempts rock/pebble for mining crafts.
        _junk_free_ids = (
            frozenset({"brown_rat", "muck_rat", "stinkbug"})
            if profile.hero_id in ("dorf", "skara")
            else frozenset({"brown_rat", "muck_rat", "stinkbug", "rock", "pebble"})
        )
        _junk_free_names = (
            frozenset({"brown rat", "muck rat", "stinkbug"})
            if profile.hero_id in ("dorf", "skara")
            else frozenset({"brown rat", "muck rat", "stinkbug", "rock", "pebble"})
        )
        is_junk_free_wpn = eff_rarity == "common" and (
            ctx.resolved_key in _junk_free_ids or ctx.low.strip() in _junk_free_names
        )
        generic_stam_starved = (
            (stamina_demand_per_sec / max(0.1, eff_regen) > eff_max_stam)
            or (eff_max_stam <= 1.0 + 1e-6)
            or (eff_overdraft > 20.0 + 1e-6)
        )
        if eff_offer_stam == 0.0 and weapons_count < 4 and not is_junk_free_wpn:
            score += 10.0
            reasons.append("free_dps_weapon(+10)")
        elif weapons_count < 2 and not is_junk_free_wpn:
            score += 24.0
            reasons.append("need_weapons(+24)")
        elif weapons_count < weapon_cap and (eff_rarity in ("rare", "epic", "legendary", "mythic") or in_tier_s):
            score += 12.0
            reasons.append("upgrade_weapon(+12)")
        elif eff_offer_stam > 0.0 and weapons_count >= weapon_cap:
            # Opus R8c C2 + R9c C3 + PM-063: Allow +1 overflow strictly when NOT stamina-starved,
            # and only for Tier-S, craft-path, or catalog-verified Epic+ carry weapons.
            is_core_carry_wpn = not generic_stam_starved and (
                in_tier_s
                or c_delta >= 5.0
                or eff_rarity in ("epic", "legendary", "mythic")
            )
            if weapons_count == weapon_cap and is_core_carry_wpn:
                ovf_pen = -2.0 if eff_rarity in ("epic", "legendary", "mythic") else -4.0
                score += ovf_pen
                reasons.append(f"core_weapon_overflow({weapons_count}/{weapon_cap},{ovf_pen:.0f})")
            else:
                return (-15.0, f"{ctx.label} ({cost}g): hard_stamina_cap({weapons_count}/{weapon_cap})"), score

        if eff_offer_stam > 0.0 and weapons_count >= 2:
            if board_list is not None:
                arc_summary = detect_build_arc(
                    board_list,
                    catalog=catalog,
                    hero=profile.item_hero_key,
                    hero_stamina_regen=eff_regen,
                    round_num=round_num,
                )
                eff_cd = float(cat_it.cooldown) if cat_it is not None and cat_it.cooldown > 0 else 2.2
                stam_delta, stam_reason = evaluate_stamina_curve(
                    offer_stamina_cost=eff_offer_stam,
                    offer_cooldown=eff_cd,
                    offer_label=ctx.label,
                    arc_summary=arc_summary,
                    max_stamina_ratio=eff_max_stam,
                    overdraft_penalty=eff_overdraft,
                    weapons_count=weapons_count,
                )
                if stam_delta != 0.0 and stam_reason is not None:
                    score += stam_delta
                    reasons.append(stam_reason)
            else:
                projected_ratio = (stamina_demand_per_sec + ctx.stamina_cost / 2.5) / max(0.1, eff_regen)
                if projected_ratio > eff_max_stam:
                    score -= eff_overdraft
                    reasons.append(f"stamina_overdraft({projected_ratio:.2f}x,-{eff_overdraft:.0f})")
    elif not ctx.is_bag and ctx.stamina_cost == 0.0:
        if (
            stamina_demand_per_sec > eff_regen * 1.05
            and any(
                sk in ctx.low
                for sk in ("banana", "stamina potion", "tenacity potion", "wrath potion", "golden eggnog")
            )
        ):
            score += 14.0
            reasons.append("generic_stamina_sustain(+14)")
        elif (
            not ctx.has_hard_unused
            and empty_cells >= 4
            and (in_tier_s or in_tier_a or syn_eval.hero_delta >= 5.0 or syn_eval.star_delta >= 3.0)
        ):
            score += 2.5
            reasons.append("zero_stam(+2.5)")
    return None, score


def score_hero_offer(
    hero: str,
    tooltip: ItemTooltip | None,
    item_id: str | None,
    cost: int,
    on_sale: bool,
    round_num: int,
    unlocked_cells: int,
    weapons_count: int,
    empty_cells: int,
    *,
    board_item_ids: list[str] | set[str] | tuple[str, ...] | None = None,
    catalog: Catalog | None = None,
    stamina_demand_per_sec: float = 0.0,
    stamina_regen: float | None = None,
    hero_stamina_regen: float | None = None,
    target_bag_cells: int | None = None,
    bag_priority_until_round: int | None = None,
    max_stamina_ratio: float | None = None,
    stamina_overdraft_penalty: float | None = None,
    gold: int = 12,
) -> tuple[float, str]:
    """Score a shop offer for any playable hero through one unified 6-stage pipeline."""
    profile = get_hero_profile(hero)
    is_ronan = profile.hero_id == "ronan"
    is_enoch = profile.hero_id == "enoch"

    # Stage 1: Resolve context & reject non-ASCII OCR garbage.
    ctx = _resolve_offer_context(tooltip, item_id, profile, zero_dagger_stamina=is_ronan)
    if any(ord(ch) > 127 for ch in ctx.label):
        return -25.0, f"{ctx.label} ({cost}g): hard_reject_non_ascii(-25)"

    eff_regen = (
        stamina_regen
        if stamina_regen is not None
        else (hero_stamina_regen if hero_stamina_regen is not None else profile.stamina_regen)
    )
    eff_target_bag = target_bag_cells if target_bag_cells is not None else profile.target_bag_cells
    eff_bag_until = (
        bag_priority_until_round if bag_priority_until_round is not None else profile.bag_priority_until_round
    )
    eff_max_stam = max_stamina_ratio if max_stamina_ratio is not None else profile.max_stamina_ratio
    eff_overdraft = (
        stamina_overdraft_penalty
        if stamina_overdraft_penalty is not None
        else profile.stamina_overdraft_penalty
    )
    board_list = list(board_item_ids) if board_item_ids is not None else None

    score = profile.base_score
    reasons: list[str] = []

    # Stage 2: Bag expansion & cap discipline.
    bag_hard, bag_delta, bag_reasons = _score_bag_phase(
        profile, ctx, cost, round_num, unlocked_cells, empty_cells, eff_target_bag, eff_bag_until
    )
    if bag_hard is not None:
        return bag_hard, f"{ctx.label} ({cost}g): {', '.join(bag_reasons)}"
    score += bag_delta
    reasons.extend(bag_reasons)

    # Stage 3: Tier lists, avoid/junk guards, filler penalties, rarity, and sale.
    unused_pen = 0.0
    unused_reasons: tuple[str, ...] = ()
    precomputed_cpath: CraftPathEval | None = None
    if not ctx.is_bag:
        unused_pen, unused_reasons = evaluate_unused_benefit_penalty(
            ctx.resolved_key,
            ctx.label,
            board_list,
            hero=profile.item_hero_key,
        )
        # Waive unused-benefit penalty ONLY when this item directly completes a valid non-penalized
        # 1-step craft on the current board (never on partial 3+-ingredient progress).
        if unused_pen < 0.0 and board_list:
            if catalog is not None:
                precomputed_cpath = score_craft_path(
                    ctx.resolved_key, board_list, catalog, hero=profile.item_hero_key
                )
                if precomputed_cpath.direct_results:
                    unused_pen = 0.0
                    unused_reasons = ()
            elif is_ronan and "amethyst pendant" in ctx.low and any(
                "fine sword" in str(b).lower().replace("_", " ") for b in board_list
            ):
                # Keep catalog=None parity with Ronan's Fine Sword -> Amethyst Blade craft rule.
                unused_pen = 0.0
                unused_reasons = ()
    has_hard_unused = unused_pen <= HARD_UNUSED_PENALTY_THRESHOLD
    if has_hard_unused or precomputed_cpath is not None:
        ctx = replace(ctx, has_hard_unused=has_hard_unused, precomputed_cpath=precomputed_cpath)

    in_sig = (not profile.has_explicit_scorer) and any(k in ctx.low for k in profile.signature_items)
    in_tier_s = in_sig or (any(k in ctx.low for k in profile.tier_s) and not has_hard_unused)
    in_tier_a = any(k in ctx.low for k in profile.tier_a) and not has_hard_unused

    if is_ronan:
        if in_tier_s:
            score += 10.0
            reasons.append("tier_s(+10)")
        elif in_tier_a:
            score += 6.0
            reasons.append("tier_a(+6)")
        if any(k in ctx.low for k in profile.avoid_always):
            return -25.0, f"{ctx.label} ({cost}g): hard_reject_off_class(-25)"
        is_off_class = round_num >= 3 and any(k in ctx.low for k in profile.avoid_late)
        if is_off_class:
            score -= 12.0
            reasons.append("off_class(-12)")
        if any(k in ctx.low for k in profile.junk_words):
            return -20.0, f"{ctx.label} ({cost}g): hard_reject_junk(-20)"
        is_stam_wpn_r = ctx.category == "weapon" and not is_off_class and ctx.stamina_cost > 0.0
        is_shield_r = (
            "shield spikes" not in ctx.low
            and any(k in ctx.low for k in ("shield", "buckler", "aegis", "unbreakable", "thornwall", "bulwark"))
        )
        if (
            round_num >= 4
            and ctx.rarity == "common"
            and not ctx.is_bag
            and not in_tier_s
            and not is_shield_r
            and not (is_stam_wpn_r and weapons_count < 2)
        ):
            score -= 10.0
            reasons.append("late_common_filler(-10)")
        if empty_cells >= 4 and not is_off_class and not ctx.is_bag and not has_hard_unused:
            score += 3.5
            reasons.append("fill_board(+3.5)")
    elif is_enoch:
        is_off_class = False
        if in_tier_s:
            score += 15.0
            reasons.append("enoch_s(+15)")
        elif in_tier_a:
            score += 7.5
            reasons.append("enoch_a(+7.5)")
        if not in_tier_s and (
            _matches_junk(ctx.low, profile.junk_words)
            or (round_num > 2 and "broom" in ctx.low and "flying" not in ctx.low)
        ):
            return -20.0, f"{ctx.label} ({cost}g): hard_reject_junk(-20)"
        if not ctx.is_bag and not in_tier_s and not in_tier_a and ctx.rarity in ("common", "uncommon"):
            score -= 8.5
            reasons.append("off_class_filler(-8.5)")
        if round_num >= 4 and ctx.rarity == "common" and not ctx.is_bag and not in_tier_s:
            score -= 10.0
            reasons.append("late_common_filler(-10)")
    else:
        is_off_class = False
        if any(k in ctx.low for k in profile.avoid_always) and not in_tier_s:
            return -25.0, f"{ctx.label} ({cost}g): hard_reject_off_class(-25)"
        if not in_tier_s and _matches_junk(ctx.low, profile.junk_words):
            return -20.0, f"{ctx.label} ({cost}g): hard_reject_junk(-20)"
        if in_tier_s:
            score += 12.0
            reasons.append(f"{profile.hero_id}_s(+12)")
        elif in_tier_a:
            score += 6.0
            reasons.append("tier_a(+6)")

    r_bonus = profile.rarity_bonus.get(ctx.rarity, 0.0)
    if r_bonus > 0:
        score += r_bonus
        reasons.append(f"{ctx.rarity}(+{r_bonus:.0f})")
    if on_sale:
        score += profile.sale_bonus
        reasons.append(f"sale(+{profile.sale_bonus:g})")

    # Stage 4: Milestone 1 data-driven wiki synergy (all 18 heroes).
    syn_eval = ItemSynergyEval(0.0, 0.0, 0.0, 0.0, 0.0, (), (), ())
    if not ctx.is_bag:
        syn_applied, syn_eval, syn_reasons = _apply_milestone1_synergy(
            ctx.resolved_key,
            ctx.label,
            board_list,
            hero_key=profile.item_hero_key,
            catalog=catalog,
            round_num=round_num,
            scale=0.65 if is_ronan else 0.75,
            cap_min=-6.0 if is_ronan else -8.0,
            cap_max=14.0 if is_ronan else 18.0,
            exclude_arc=is_ronan and board_list is not None,
        )
        if syn_applied != 0.0:
            score += syn_applied
            reasons.extend(syn_reasons)

    # Stage 5: Hero tactical rules, crafts, and dynamic stamina curve.
    if is_enoch:
        early_ret, score = _apply_enoch_tactics(
            profile, ctx, cost, round_num, weapons_count, board_list, catalog,
            stamina_demand_per_sec, eff_regen, in_tier_s, in_tier_a, syn_eval, score, reasons,
        )
    elif is_ronan:
        early_ret, score = _apply_ronan_tactics(
            profile, ctx, item_id, cost, round_num, weapons_count, empty_cells, board_list, catalog,
            stamina_demand_per_sec, eff_regen, eff_max_stam, eff_overdraft, gold, in_tier_s, is_off_class, score, reasons,
        )
    else:
        early_ret, score = _apply_generic_tactics(
            profile, ctx, cost, round_num, weapons_count, empty_cells, board_list, catalog,
            stamina_demand_per_sec, eff_regen, eff_max_stam, eff_overdraft,
            in_tier_s, in_tier_a, syn_eval, score, reasons,
        )
    if early_ret is not None:
        return early_ret

    if unused_pen < 0.0:
        score += unused_pen
        reasons.extend(unused_reasons)

    # Stage 6: Gold cost weighting.
    if is_ronan:
        cost_weight = 0.35 if gold >= 24 else (0.55 if (gold >= 16 or round_num >= 10) else profile.cost_weight)
    elif is_enoch:
        cost_weight = profile.cost_weight
    else:
        cost_weight = 0.55 if (gold >= 20 or round_num >= 10) else profile.cost_weight
    net = score - float(cost) * cost_weight
    return net, f"{ctx.label} ({cost}g): " + (", ".join(reasons) if reasons else "base")


def score_hero_boon(hero: str, card_text: str) -> float:
    """Score a Boon card's OCR text for any playable hero."""
    profile = get_hero_profile(hero)
    low = card_text.lower()
    total = sum(weight for kw, weight in profile.boon_keywords.items() if kw in low)
    if (
        profile.hero_id != "default"
        and not get_hero_capability_profile(profile.item_hero_key).uses_mana
        and re.search(r"\bmana\b", low)
    ):
        total -= 6.0
    return round(total, 2)


# S7-S8 & V8.1.1 top Relics verified across 85 high-ELO Ranked runs + 5-channel YouTube ingestion.
_TOP_RELIC_BONUSES: dict[str, float] = {
    "arctic core": 7.0,
    "artic core": 7.0,
    "phylactery truffle": 7.0,
    "grandpaw's pepper mill": 6.5,
    "pepper mill": 6.0,
    "mega strike jewel": 6.5,
    "arcane astrolabe": 6.5,
    "arcane crystal": 6.5,
    "rat king's crown": 6.5,
    "eternal heart": 6.5,
    "hag's hatred": 6.5,
    "spinegrowth signet": 6.0,
    "gambler's dice": 6.0,
    "gamblers dice": 6.0,
    "gladiator's emblem": 6.0,
    "healing seed": 6.0,
    "plaguebringer's pendant": 6.0,
    "velocity ring": 6.0,
    "power stone": 6.0,
    "dormant dragon egg": 6.0,
    "sniper's monocle": 6.0,
    "pet trainer's whistle": 6.0,
    "merman's delight": 5.5,
    "exhaustion stone": 5.5,
    "frostbite ring": 5.5,
    "spirit biscuit": 5.5,
    "temporal stone": 5.0,
    "magic mirror": 5.0,
}

# Hero-specific top Relics/Uniques from RareCroqs, TwoFacedX, and HefRoN (2026-12-18 ingestion).
_HERO_RELIC_UNIQUE_BONUSES: dict[str, dict[str, float]] = {
    "mycella": {
        "phylactery truffle": 4.5,
        "fungalmancer focus": 7.5,
        "veiled sporecap cape": 5.5,
        "sporestalker": 5.5,
    },
    "ronan": {
        "knight's blessing": 8.0,
        "winged thorns": 7.5,
        "spinegrowth signet": 4.0,
        "sniper's monocle": 3.5,
    },
    "pepper": {
        "rolling pin nunchucks": 8.0,
        "the tenderizer": 6.5,
        "velocity ring": 3.0,
        "charcuterie shield": 5.0,  # YT-NEW-02/03 (iIOV9svtGg0, MyRJPnt7pCA)
        "spirit biscuit": 3.5,  # YT-NEW-02 (iIOV9svtGg0 Heroic 77, 15T)
    },
    "enoch": {
        "pet trainer's whistle": 4.0,
        "purrfect mask": 6.5,
        "bloodsucker's visage": 4.0,  # YT-NEW-11 (WBf6FV9jjqo Heroic 239, 18T)
    },
    "nymphedora": {
        "spirit biscuit": 4.0,
        "gambler's dice": 3.0,
        "rat king's crown": 3.0,  # YT-NEW-07 (W4MPFwt_y6Y Mythic 294, 15T)
    },
    "chana": {
        "frostbite ring": 4.0,  # YT-NEW-04 (RH71kzKyJF8, 5GOwaMr4d5o)
        "spirit biscuit": 3.0,  # YT-NEW-04 (0vuyXcvDGc4 Diamond 394, 15T)
    },
    "skara": {
        "champion's laurels": 6.0,  # YT-NEW-08 (So0rmyQNunY, 15T+1)
    },
    "buzz": {
        "buzzing bungalow": 6.5,  # YT-NEW-09 (_kkpZJ_8C84, 20-0)
    },
    "tink": {
        "core reactor": 8.0,
        "five leaf cave clover": 4.0,
    },
    "dorf": {
        "five leaf cave clover": 4.0,
        "dark iron anvil": 6.0,  # YT-NEW-12 (KEOq_KX23l0 Emerald 97, 20T)
    },
    "sage": {
        "noxious lantern": 7.5,
        "timeless hourglass": 6.5,
    },
    "hob_gang": {
        "concentrated dilution liquid": 8.0,
        "fingerprintless gloves": 7.0,
    },
    "maximus": {
        "final verdict": 7.5,
        "exalted ratriarch": 7.0,
    },
}

_TRAP_RELIC_UNIQUE_PENALTIES: dict[str, dict[str, float]] = {
    "dorf": {
        "blast furnace bellows": -10.0,
        "bellows": -6.0,
        "proto-golem": -9.0,
        "proto golem": -9.0,
        "caged songbird": -9.0,
    },
    "buzz": {"frostwing": -9.0, "bombus": -8.0, "hive": -8.0},
    "skara": {"dragonscale cuirass": -9.0},
    "mycella": {
        "fleshfeeder slug": -9.0,
        "axolotl familiar": -8.0,
        "healing seed": -10.0,
    },
    "maximus": {
        "scales of justice": -10.0,
        "cardinal rat": -9.0,
    },
    "ronan": {
        "frostbite ring": -9.0,
        "arcane astrolabe": -9.0,
    },
    "hob_gang": {
        "power stone": -8.0,
        "fortress ring": -8.0,
    },
    "chana": {
        "siphoning chalice": -8.0,  # YT-NEW-05 (5GOwaMr4d5o @ 03:52 skipped for Frost relic)
    },
}


_RELIC_UNIQUE_LOOKUP_CACHE: tuple[tuple[re.Pattern[str], str], ...] | None = None
_NON_ALNUM_RX = re.compile(r"[^a-z0-9]+")


def _norm_relic_text(text: str) -> str:
    return _NON_ALNUM_RX.sub(" ", text.lower()).strip()


def _get_relic_unique_lookup() -> tuple[tuple[re.Pattern[str], str], ...]:
    """Return `(word_boundary_pattern, item_id)` sorted longest-first for catalog Relics/Uniques."""
    global _RELIC_UNIQUE_LOOKUP_CACHE
    if _RELIC_UNIQUE_LOOKUP_CACHE is not None:
        return _RELIC_UNIQUE_LOOKUP_CACHE
    idx = load_wiki_synergy_index()
    top_slugs = {_NON_ALNUM_RX.sub("_", k.lower()).strip("_") for k in _TOP_RELIC_BONUSES}
    entries: dict[str, str] = {}
    for iid, prof in idx.items():
        if prof.rarity in ("relic", "unique") or iid in top_slugs:
            # Normalize underscores/apostrophes/hyphens to spaces so hyphenated items
            # (`Proto-Golem`, `Six-Spoke Ship's Wheel`) match OCR text identically.
            norm_space = _norm_relic_text(iid.replace("_", " "))
            if norm_space:
                entries[norm_space] = iid
            compact_poss = _norm_relic_text(iid.replace("_s_", "s ").replace("_", " "))
            if compact_poss and compact_poss != norm_space:
                entries[compact_poss] = iid
    _RELIC_UNIQUE_LOOKUP_CACHE = tuple(
        (re.compile(rf"\b{re.escape(name)}\b"), iid)
        for name, iid in sorted(entries.items(), key=lambda kv: len(kv[0]), reverse=True)
    )
    return _RELIC_UNIQUE_LOOKUP_CACHE


def score_hero_relic_or_unique(hero: str, card_text: str) -> float:
    """Score a Relic or Unique tooltip without Boon-specific penalties like `gambler: -2.5`."""
    profile = get_hero_profile(hero)
    low = card_text.lower()
    unused_pen = 0.0
    if profile.hero_id != "default":
        norm_low = _norm_relic_text(card_text)
        for pat, relic_id in _get_relic_unique_lookup():
            if pat.search(norm_low):
                unused_pen, _ = evaluate_unused_benefit_penalty(
                    relic_id, "", None, hero=profile.item_hero_key
                )
                break
    # Strip Boon-only penalties (`gambler`, `wrap it up`, `thoughtful thrift`) that mis-score Relics.
    # When a Relic's core benefit is unusable by this hero, ignore positive generic keyword matches
    # (which only describe the un-triggerable effect) and suppress `_TOP_RELIC_BONUSES`.
    is_hard_unused = unused_pen <= HARD_UNUSED_PENALTY_THRESHOLD
    score = sum(
        weight
        for kw, weight in profile.boon_keywords.items()
        if kw not in ("gambler", "wrap it up", "thoughtful thrift")
        and kw in low
        and (not is_hard_unused or weight < 0.0)
    )
    if not is_hard_unused:
        for relic_kw, bonus in _TOP_RELIC_BONUSES.items():
            if relic_kw in low:
                score += bonus
                break
    hero_boosts = _HERO_RELIC_UNIQUE_BONUSES.get(profile.hero_id, {})
    for boost_kw, bonus in hero_boosts.items():
        if boost_kw in low:
            score += bonus
    hero_traps = _TRAP_RELIC_UNIQUE_PENALTIES.get(profile.hero_id, {})
    for trap_kw, pen in hero_traps.items():
        if trap_kw in low:
            score += pen
    if is_hard_unused:
        score += unused_pen
    elif unused_pen < 0.0:
        score += round(unused_pen * 0.6, 2)
    return round(score, 2)


__all__ = [
    "DEFAULT_HERO_PROFILE",
    "ENOCH_PROFILE",
    "HERO_PROFILES",
    "RONAN_PROFILE",
    "HeroProfile",
    "get_hero_profile",
    "normalize_hero_id",
    "score_hero_boon",
    "score_hero_offer",
    "score_hero_relic_or_unique",
]
