"""Unified hero item policy: single source of truth for buy tiers, caps, keeps, and sell-junk rules.

Replaces the 4 duplicated string lists previously scattered across `ronan_strategy.py`,
`actions.py`, `shop_ops.py`, and `storage_ops.py`, and exposes `validate_hero_policy()`
for periodic architecture/data-health audits.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=2048)
def _word_boundary_pattern(token: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(token)}\b")


def _matches_any(low: str, tokens: tuple[str, ...]) -> bool:
    return any(_word_boundary_pattern(k).search(low) is not None for k in tokens)


@dataclass(frozen=True)
class HeroItemPolicy:
    """Canonical buy/keep/sell/cap rules for a playable hero."""

    hero: str
    tier_s: tuple[str, ...]
    tier_a: tuple[str, ...]
    avoid_always: tuple[str, ...]
    avoid_late: tuple[str, ...]
    junk_shop_words: tuple[str, ...]
    junk_board_words: tuple[str, ...]
    junk_storage_words: tuple[str, ...]
    protected_board_words: tuple[str, ...]
    protected_storage_words: tuple[str, ...]
    disposable_starter_weapons: tuple[str, ...]
    item_caps: dict[str, int]
    permanent_cap_ids: frozenset[str]

    @staticmethod
    def _norm(text: str) -> str:
        return text.lower().replace("_", " ").strip()

    @staticmethod
    def _is_seasonal_token_exempt(low: str) -> bool:
        """Seasonal items whose names contain gear/item tokens (e.g. Axe-shaped Present, Filled Chocolate Clover/Shield)."""
        return "present" in low or "filled chocolate" in low

    def is_tier_s(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        if self._is_seasonal_token_exempt(low):
            return False
        return _matches_any(low, self.tier_s)

    def is_tier_a(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        if self._is_seasonal_token_exempt(low):
            return False
        return _matches_any(low, self.tier_a)

    def is_avoid_always(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        if not self._is_seasonal_token_exempt(low) and _matches_any(low, self.tier_s):
            return False
        return _matches_any(low, self.avoid_always)

    def is_avoid_late(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        if not self._is_seasonal_token_exempt(low) and _matches_any(low, self.tier_s):
            return False
        return _matches_any(low, self.avoid_late)

    def is_junk_shop(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        if not self._is_seasonal_token_exempt(low) and _matches_any(low, self.tier_s):
            return False
        return _matches_any(low, self.junk_shop_words)

    def is_junk_board(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        if not self._is_seasonal_token_exempt(low) and (
            _matches_any(low, self.tier_s)
            or _matches_any(low, self.tier_a)
            or _matches_any(low, self.protected_board_words)
        ):
            return False
        return _matches_any(low, self.junk_board_words)

    def is_junk_storage(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        if not self._is_seasonal_token_exempt(low) and (
            _matches_any(low, self.tier_s)
            or _matches_any(low, self.tier_a)
            or _matches_any(low, self.protected_storage_words)
        ):
            return False
        return _matches_any(low, self.junk_storage_words)

    def is_protected_board(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        if self._is_seasonal_token_exempt(low):
            return False
        return _matches_any(low, self.protected_board_words)

    def is_protected_storage(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        # Seasonal Presents/Filled Chocolates and Bag of Flour (common ingredient, not a Bag) must not match shared gear/bag tokens.
        if self._is_seasonal_token_exempt(low) or low == "bag of flour":
            return False
        return _matches_any(low, self.protected_storage_words)

    def is_purgeable_storage(
        self,
        name_or_id: str,
        category: str = "",
        *,
        severe_overflow: bool = False,
    ) -> bool:
        """Allowlist-only saturation-purge check for Storage overflow (>=8 non-bag blobs).

        Never approves Tier-S/A, protected board/storage gear, Dorf mining minerals,
        weapons/armor/shields/bags, or empty/unknown categories. When ``severe_overflow``
        is True (>=10 non-bag Storage blobs), hero-specific soft protections on spawned
        consumables/plants (e.g. Buzz Sunflowers, Chana Starblooms, Nymphedora Dragonleaf)
        yield so Storage drains instead of choking.
        """
        low = self._norm(name_or_id)
        if not low:
            return False
        if self.is_protected_storage(low):
            return False
        hero_soft_words = _HERO_PROTECTED_PURGE_WORDS.get(self.hero, ())
        slug = re.sub(r"[^a-z0-9]+", "_", low).strip("_")
        is_hero_soft_spawner = bool(
            (hero_soft_words and _matches_any(low, hero_soft_words))
            or slug in self.item_caps
        )
        if not (severe_overflow and is_hero_soft_spawner) and (
            self.is_tier_s(low)
            or self.is_tier_a(low)
            or self.is_protected_board(low)
        ):
            return False
        if self.hero == "dorf" and _matches_any(low, _DORF_MINERAL_PROTECTED_WORDS):
            return False
        if (
            not severe_overflow
            and self.hero == "dorf"
            and _matches_any(low, _DORF_RAW_COMMON_MINERAL_WORDS)
        ):
            return False
        # Protect hero-native stacking/food-matrix/econ engines at normal Storage levels,
        # but let severe Storage overload (>=10 items) liquidate excess spawned clutter.
        if not severe_overflow and hero_soft_words and _matches_any(low, hero_soft_words):
            return False
        # Opus R8c C1: Always reject empty/unknown and gear/weapon/bag categories BEFORE any
        # junk short-circuit so an irreversible Storage purge can never destroy weapons or gear.
        # Under severe Dorf overflow, raw common minerals (tagged ranged_weapon in catalog) may purge.
        cat = category.lower().strip()
        is_crowded_dorf_raw_mineral = (
            severe_overflow
            and self.hero == "dorf"
            and low in _DORF_RAW_COMMON_MINERAL_EXACT
        )
        if cat in ("", "armor", "shield", "helmet", "boots", "bag"):
            return False
        if cat == "weapon" and not is_crowded_dorf_raw_mineral:
            return False
        if is_crowded_dorf_raw_mineral:
            return True
        if self.is_junk_storage(low):
            return True
        return _matches_any(low, _SATURATION_PURGE_ALLOWLIST)

    def is_disposable_starter_weapon(self, name_or_id: str) -> bool:
        low = self._norm(name_or_id)
        return _matches_any(low, self.disposable_starter_weapons)

    def cap_for_item(self, item_id: str) -> tuple[int | None, bool]:
        """Return `(max_copies, is_permanent_match_cap)` for `item_id`."""
        cap = self.item_caps.get(item_id)
        if cap is None:
            return None, False
        return cap, item_id in self.permanent_cap_ids


_SHARED_DISPOSABLE_STARTER_WEAPONS: tuple[str, ...] = (
    "wooden sword",
    "training blade",
    "wooden club",
    "throwing hatchet",
    "broom",
    "torch",
    "dagger",
)

_SHARED_PROTECTED_BOARD_WORDS: tuple[str, ...] = (
    "shield",
    "buckler",
    "aegis",
    "thornwall",
    "unbreakable",
    "bulwark",
    "armor",
    "platemail",
    "scalemail",
    "chainmail",
    "forgeplate",
    "helmet",
    "helm",
    "faceguard",
    "sigil",
    "cactrio",
    "excalibur",
    "champion",
    "knight",
    "fanged",
    "jagged",
    "hooked",
    "axe",
    "lance",
    "clipper",
    "ripper",
    "razor",
    "twinblade",
    "twinmaw",
    "rhongomiant",
    "bloodletter",
    "abraxas",
    "spear",
    "hammer",
    "mace",
    "iron sword",
    "fine sword",
    "hero sword",
    "banner",
    "clover",
    "banana",
    "belt",
    "crown",
    "vanguard",
    "boots",
)

_SHARED_PROTECTED_STORAGE_WORDS: tuple[str, ...] = (
    "sword",
    "axe",
    "blade",
    "lance",
    "shield",
    "buckler",
    "aegis",
    "thornwall",
    "unbreakable",
    "bulwark",
    "armor",
    "platemail",
    "scalemail",
    "chainmail",
    "forgeplate",
    "helmet",
    "helm",
    "faceguard",
    "sigil",
    "cactrio",
    "boots",
    "belt",
    "clover",
    "banana",
    "harp",
    "hammer",
    "mace",
    "spear",
    "tusk",
    "whetstone",
    "bag",
    "sack",
    "pack",
    "pouch",
    "satchel",
    "quiver",
)

_FORGE_PROTECTED_STORAGE_WORDS: tuple[str, ...] = (
    "iron bar",
    "steel bar",
)

_RONAN_TIER_S: tuple[str, ...] = (
    "whetstone",
    "steel bar",
    "iron bar",
    "hero sword",
    "iron sword",
    "fine sword",
    "knight's razor",
    "knight",
    "aegis",
    "champion",
    "excalibur",
    "rhongomiant",
    "errant lance",
    "piercing lance",
    "twinblade",
    "twinmaw",
    "fanged blade",
    "abraxas",
    "bloodletter",
    "fanged axe",
    "double axe",
    "battle axe",
    "great axe",
    "hooked blade",
    "wing clipper",
    "wingclipper",
    "shovel",
    "tournament lance",
    "armor kit",
    "spiked shield",
    "heater shield",
    "reinforced shield",
    "defender's shield",
    "thornwall",
    "unbreakable wall",
    "spinegrowth",
    "sniper's monocle",
    "winged thorns",
    "knight's blessing",
    "shield spikes",
    "weapons rack",
    "ironwill banner",
    "hungering ward",
    "young squire",
    "tower shield",
    "plate armor",
    "platemail",
    "scalemail",
    "chainmail",
    "bolstered helmet",
    "steadfast boots",
    "iron helmet",
    "berserker helmet",
    "gloves of power",
    "man-o-lorian",
    "hag's cauldron",
    "spinegrowth signet",
    "prickly potion",
    "large water potion",
    "blood siphon potion",
    "vanguard belt",
    "potion belt",
    "heavenly skull",
    "cactrio",
    "endurance potion",
    "stamina potion",
    "tenacity potion",
    "potion of botulinum",
    "wrath potion",
    "heroic potion",
    "golden eggnog",
    "indomitable snowman",
    "banana",
    "clover",
    "cleansing crown",
    "speed essence",
    "unique",
)

_RONAN_TIER_A: tuple[str, ...] = (
    "wooden sword",
    "sword",
    "blade",
    "claymore",
    "greatsword",
    "katana",
    "halberd",
    "cleaver",
    "flail",
    "buckler",
    "shield",
    "armor",
    "helm",
    "dagger",
    "gloves",
    "boots",
    "axe",
    "spear",
    "lance",
    "hammer",
    "mace",
    "crown",
    "vampiric gloves",
    "ethereal cloak",
    "spiked collar",
)

_RONAN_AVOID_ALWAYS: tuple[str, ...] = (
    "wand",
    "staff",
    "spellbook",
    "dusty book",
    "book",
    "mana orb",
    "mana essence",
    "holy essence",
    "magic essence",
    "death essence",
    "cave bat",
    "werewolf",
    "quiver",
    "pet collar",
    "bite trap",
    "discordant harp",
    "ancient vessel",
    "emerald scarab",
    "serpent's tongue",
    "serpents tongue",
    "fishing harpoon",
    "torch",
    "burning water",
    "rune of r'lyeh",
)

_RONAN_AVOID_LATE: tuple[str, ...] = (
    "wooden stick",
    "broom",
    "rock",
)

_RONAN_JUNK_SHOP: tuple[str, ...] = (
    "pebble",
    "rock",
    "coal",
    "fisherman",
    "fisherman's hook",
    "night dahlia",
    "dahlia",
    "longing begonia",
    "begonia",
    "wild rose",
    "witd rose",
    "rose",
    "tulip",
    "lavender",
    "carp",
    "fish",
    "brown rat",
    "muck rat",
    "wooden stick",
    "wooden club",
    "broom",
    "stinkbug",
    "bow tie",
    "bowtie",
    "potato",
    "sash",
    "paring knife",
    "fly agaric",
    "lava rock",
    "traveler's hat",
    "present",
    "frost emblem",
    "flytrap",
    "mars flytrap",
    "nightshade",
    "brain",
    "branch",
    "feather",
    "weathered skull",
    "creepy doll",
    "seeds",
    "jellybeans",
    "wooden spoon",
    "cheese",
    "mild cheese",
    "succulent cheese",
    "coconut",
    "watermelon",
    "tender sausage",
    "spicy sausage",
    "succulent",
    "ginseng root",
    "poison apple",
    "pitahaya",
    "spice",
)

_RONAN_JUNK_BOARD: tuple[str, ...] = (
    "snowball",
    "boulder",
    "rat",
    "brown rat",
    "muck rat",
    "rock",
    "pebble",
    "coal",
    "torch",
    "wooden stick",
    "broom",
    "weathered skull",
    "fish",
    "carp",
    "flytrap",
    "nightshade",
    "leaf",
    "feather",
    "jellybeans",
    "bone",
    "slime",
    "mushroom",
    "flower",
    "herb",
    "petal",
    "seeds",
    "branch",
    "mana essence",
    "scarab",
    "pendant",
    "creepy doll",
    "quiver",
    "present",
    "gift",
    "pet collar",
    "fence",
    "spiked fence",
    "soul",
    "ghost",
    "bite trap",
    "discordant harp",
    "ancient vessel",
    "emerald scarab",
    "serpent's tongue",
    "serpents tongue",
    "carrot",
    "potato",
    "stinkbug",
    "wild rose",
    "witd rose",
    "ore",
    "wing",
    "winged",
    "lava rock",
    "cheese",
    "mild cheese",
    "succulent cheese",
    "donut",
    "coconut",
    "watermelon",
    "tender sausage",
    "spicy sausage",
    "succulent",
    "ginseng root",
    "poison apple",
    "pitahaya",
    "spice",
)

_RONAN_JUNK_STORAGE: tuple[str, ...] = (
    "rock",
    "lava rock",
    "ore",
    "pebble",
    "coal",
    "feather",
    "wing",
    "winged",
    "snowball",
    "boulder",
    "rat",
    "brown rat",
    "muck rat",
    "stinkbug",
    "wild rose",
    "witd rose",
    "dahlia",
    "begonia",
    "carrot",
    "potato",
    "carp",
    "fish",
    "fly agaric",
    "seeds",
    "wooden spoon",
    "wooden stick",
    "wooden club",
    "broom",
    "torch",
    "paring knife",
    "sash",
    "bow tie",
    "bowtie",
    "traveler's hat",
    "creepy doll",
    "cactus",
    "tusk",
    "weathered skull",
    "poison apple",
    "wooden sword",
    "training blade",
    "throwing hatchet",
    "frost emblem",
    "present",
    "cheese",
    "mild cheese",
    "succulent cheese",
    "donut",
    "coconut",
    "watermelon",
    "tender sausage",
    "spicy sausage",
    "succulent",
    "ginseng root",
    "spice",
)

_RONAN_ITEM_CAPS: dict[str, int] = {
    "wooden_sword": 2,
    "training_blade": 1,
    "fanged_axe": 2,
    "jagged_blade": 2,
    "tournament_lance": 1,
    "woodsmans_axe": 2,
    "woodsman_s_axe": 2,
    "iron_bar": 2,
    "bronze_bar": 1,
    "whetstone": 1,
    "armor_kit": 2,
    "knight_s_sigil": 1,
    "leather_belt": 1,
    "leather_boots": 1,
    "steadfast_boots": 1,
    "skull_cap": 1,
    "leather_armor": 1,
    "leather_cloak": 1,
    "ethereal_cloak": 1,
    "gloves_of_power": 1,
    "berserker_helmet": 1,
    "wooden_buckler": 2,
    "tusk": 1,
    "torch": 1,
    "broom": 2,
    "shovel": 1,
    "rock": 1,
    "water_potion": 1,
    "poison_potion": 1,
    "speed_essence": 1,
    "sausage": 1,
    "nightshade": 1,
    "weathered_skull": 1,
    "wing_clipper": 1,
    "cactus": 3,
    "banana": 2,
    "apple": 1,
    "red_apple": 1,
    "poison_apple": 1,
    "travelers_hat": 1,
    "lucky_clover": 2,
    "dagger": 2,
}

_RONAN_PERMANENT_CAPS: frozenset[str] = frozenset(
    {
        "wooden_sword",
        "training_blade",
        "leather_boots",
        "steadfast_boots",
        "skull_cap",
        "berserker_helmet",
        "leather_cloak",
        "ethereal_cloak",
        "tusk",
        "torch",
        "broom",
        "shovel",
        "rock",
        "travelers_hat",
        "weathered_skull",
        "sausage",
        "nightshade",
        "banana",
        "lucky_clover",
        "wooden_buckler",
        "cactus",
        "dagger",
    }
)

RONAN_POLICY = HeroItemPolicy(
    hero="ronan",
    tier_s=_RONAN_TIER_S,
    tier_a=_RONAN_TIER_A,
    avoid_always=_RONAN_AVOID_ALWAYS,
    avoid_late=_RONAN_AVOID_LATE,
    junk_shop_words=_RONAN_JUNK_SHOP,
    junk_board_words=_RONAN_JUNK_BOARD,
    junk_storage_words=_RONAN_JUNK_STORAGE,
    protected_board_words=_SHARED_PROTECTED_BOARD_WORDS,
    protected_storage_words=(*_SHARED_PROTECTED_STORAGE_WORDS, *_FORGE_PROTECTED_STORAGE_WORDS),
    disposable_starter_weapons=_SHARED_DISPOSABLE_STARTER_WEAPONS,
    item_caps=_RONAN_ITEM_CAPS,
    permanent_cap_ids=_RONAN_PERMANENT_CAPS,
)

DEFAULT_POLICY = HeroItemPolicy(
    hero="default",
    tier_s=(
        "banana",
        "clover",
        "cleansing crown",
        "speed essence",
        "vanguard belt",
        "ethereal cloak",
        "man-o-lorian",
        "wing clipper",
        "hag's cauldron",
        "unique",
    ),
    tier_a=("sword", "axe", "shield", "armor", "helmet", "boots", "gloves", "dagger"),
    avoid_always=(),
    avoid_late=("wooden stick", "rock"),
    junk_shop_words=("pebble", "rock", "coal", "stinkbug", "wooden stick", "present"),
    junk_board_words=("snowball", "boulder", "pebble", "rock", "coal", "wooden stick", "present"),
    junk_storage_words=("snowball", "boulder", "pebble", "rock", "coal", "wooden stick", "present"),
    protected_board_words=_SHARED_PROTECTED_BOARD_WORDS,
    protected_storage_words=(*_SHARED_PROTECTED_STORAGE_WORDS, *_FORGE_PROTECTED_STORAGE_WORDS),
    disposable_starter_weapons=_SHARED_DISPOSABLE_STARTER_WEAPONS,
    item_caps={"rock": 1, "wooden_stick": 1},
    permanent_cap_ids=frozenset({"rock", "wooden_stick"}),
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
    "harvest skull",
    "weathered skull",
    "heavenly skull",
    "skull",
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
    "spiderweb",
    "lantern",
    "graveyard soil",
    "eyeball",
    "lucky clover",
    "poison apple",
    "spiked shield",
    "tower shield",
    "knight's shield",
    "knight's aegis",
    "plate armor",
    "chainmail",
    "leather armor",
    "wooden buckler",
)

_ENOCH_TIER_A: tuple[str, ...] = (
    "harvest pumpkin",
    "pumpkin patch",
    "ginseng root",
    "succulent",
    # SB-01 (2026-12-19): Traveler's Hat removed; Nick's live rules reject it as off-class filler on Enoch.
    "celestial teapot",
    "shield",
    "buckler",
    "armor",
    "helm",
    "clover",
    "health potion",
    "mana potion",
    "heroic potion",
    "ruby",
    "emerald",
    "sapphire",
    "topaz",
    "amethyst",
    "boots",
    "gloves",
    "ring",
    "amulet",
    "candy",
    "bat",
    "soul",
)

_ENOCH_JUNK_WORDS: tuple[str, ...] = (
    # SB-01 (2026-12-19): mirrors hero_strategy._ENOCH_JUNK so shop, board and Storage agree ("Enoch does not need bananas").
    "banana",
    "witd rose",
    "wild rose",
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
    "stinkbug",
    "wooden club",
    "club",
    "tusk",
    "torch",
    "night dahlia",
    "longing begonia",
    "fly agaric",
    "seeds",
    "present",
    "snowball",
    "boulder",
)

_ENOCH_PROTECTED_BOARD_WORDS: tuple[str, ...] = tuple(
    w for w in _SHARED_PROTECTED_BOARD_WORDS if w != "banana"
) + (
    "scythe",
    "sickle",
    "reaper's judgment",
    "soulharvester",
    "duskreaver",
    "werewolf paw",
    "hag's hatred",
    "hag's hat",
    "cemetery sweeper",
    "flying broomstick",
    "rebirth mask",
    "lantern",
    "skull",
    "black cat",
    "scarecrow",
    "trick-or-treat",
    "candy swirl",
    "cursed candy",
    "poison apple",
    "graveyard soil",
)

_ENOCH_PROTECTED_STORAGE_WORDS: tuple[str, ...] = tuple(
    w for w in _SHARED_PROTECTED_STORAGE_WORDS if w != "banana"
) + (
    "scythe",
    "sickle",
    "reaper's judgment",
    "soulharvester",
    "duskreaver",
    "werewolf paw",
    "hag's hatred",
    "hag's hat",
    "cemetery sweeper",
    "flying broomstick",
    "rebirth mask",
    "lantern",
    "skull",
    "black cat",
    "scarecrow",
    "trick-or-treat",
    "candy swirl",
    "cursed candy",
    "poison apple",
    "graveyard soil",
)

_ENOCH_ITEM_CAPS: dict[str, int] = {
    "harvest_pumpkin": 2,
    "eyeball": 2,
    "ginseng_root": 1,
    "lucky_clover": 2,
    "golden_egg": 1,
    "simple_sickle": 2,
    "succulent": 1,
    "traveler_s_hat": 1,
    "sash": 1,
    "whetstone": 1,
    "dagger": 1,
    "throwing_hatchet": 1,
    "wooden_sword": 1,
    "nightshade": 1,
    "fly_agaric": 0,
    "seeds": 0,
    "banana": 0,
    "rock": 0,
    "wooden_stick": 0,
}

ENOCH_POLICY = HeroItemPolicy(
    hero="enoch",
    tier_s=_ENOCH_TIER_S,
    tier_a=_ENOCH_TIER_A,
    avoid_always=("witd rose", "wild rose"),
    avoid_late=("wooden stick", "rock", "broom", "throwing hatchet", "wooden sword"),
    junk_shop_words=_ENOCH_JUNK_WORDS,
    junk_board_words=_ENOCH_JUNK_WORDS + ("throwing hatchet", "wooden sword", "sash", "whetstone"),
    junk_storage_words=_ENOCH_JUNK_WORDS + ("throwing hatchet", "wooden sword"),
    protected_board_words=_ENOCH_PROTECTED_BOARD_WORDS,
    protected_storage_words=_ENOCH_PROTECTED_STORAGE_WORDS,
    disposable_starter_weapons=_SHARED_DISPOSABLE_STARTER_WEAPONS,
    item_caps=_ENOCH_ITEM_CAPS,
    permanent_cap_ids=frozenset(
        {"rock", "wooden_stick", "dagger", "throwing_hatchet", "sash", "whetstone", "wooden_sword"}
    ),
)

_POLICIES: dict[str, HeroItemPolicy] = {
    "ronan": RONAN_POLICY,
    "enoch": ENOCH_POLICY,
    "default": DEFAULT_POLICY,
}

_SYNTH_POLICY_CACHE: dict[str, HeroItemPolicy] = {}

_DORF_MINERAL_PROTECTED_WORDS: tuple[str, ...] = (
    "silver sand",
    "sheet metal",
    "scrap metal",
    "boulder",
    "stone",
    "crystal",
    "gem",
    "mineral",
    "ingot",
)

_DORF_RAW_COMMON_MINERAL_WORDS: tuple[str, ...] = (
    "iron ore",
    "adamantite ore",
    "gold ore",
    "copper ore",
    "ore",
    "lumps of coal",
    "coal",
    "rock",
    "pebble",
    "lava rock",
)

_DORF_RAW_COMMON_MINERAL_EXACT: frozenset[str] = frozenset(
    {
        "iron ore",
        "adamantite ore",
        "gold ore",
        "copper ore",
        "lumps of coal",
        "coal",
        "rock",
        "pebble",
        "lava rock",
    }
)

_HERO_PROTECTED_PURGE_WORDS: dict[str, tuple[str, ...]] = {
    "pepper": ("potato", "watermelon", "mild cheese", "donut", "carrot", "apple", "spice", "succulent", "butter", "bag of flour", "grapes"),
    "nymphedora": ("dragonleaf", "donut", "watermelon", "succulent"),
    "mycella": ("fly agaric", "fleshcap", "rotcap", "mindcap", "watermelon", "spoiled sausage", "rotten apple", "succulent"),
    "buzz": ("wildflower", "caterpillar", "poppy", "donut"),
    "ronan": ("donut", "mild cheese", "watermelon", "cactus", "water potion"),
    "zahir": ("emerald scarab", "sun scarab", "moon scarab", "twilight scarab", "glass sphere", "crystal ball", "burning water", "fly agaric", "silver sand"),
    "chana": ("starbloom", "mana crystal", "water potion"),
    "skara": ("bandage", "bloody bandages", "powdered dragonbone", "rock", "wooden club"),
    "celeste": ("spark", "water potion"),
    "fern": ("heartleaf", "oakheart acorn", "water potion"),
    "harkon": ("fury fungus",),
    "maximus": ("lumen", "water potion"),
    "morrow": ("guppy", "length of rope", "flotsam", "tidal clam"),
    "tink": ("gear", "spring", "scrap metal", "steel bolts"),
}

# Per-hero item caps for round-spawning / stacker items across all synthesized heroes
# (Ronan and Enoch keep their explicit hand-tuned cap tables above).
_HERO_SPAWNER_ITEM_CAPS: dict[str, dict[str, int]] = {
    "buzz": {
        "caterpillar": 2,
        "sunflower": 3,
        "wildflower_seeds": 3,
        "poppy": 3,
        "honey_bee": 2,
        "manuka_honey": 2,
        "water_potion": 2,
    },
    "celeste": {
        "spark": 3,
        "water_potion": 2,
    },
    "chana": {
        "starbloom": 3,
        "water_potion": 2,
        "frost_emblem": 2,
        "lava_rock": 2,
    },
    "dorf": {
        "rock": 3,
        "lumps_of_coal": 3,
        "iron_ore": 3,
        "lava_rock": 2,
        "wax_candle": 2,
        "iron_bar": 2,
        "steel_bar": 2,
    },
    "fern": {
        "heartleaf": 3,
        "oakheart_acorn": 2,
        "water_potion": 2,
    },
    "harkon": {
        "fury_fungus": 3,
        "rock": 2,
    },
    "hob_gang": {
        "water_potion": 2,
        "finely_ground_gravel": 2,
        "ball_of_thread": 2,
    },
    "kragg": {
        "sturdy_stick": 3,
    },
    "maximus": {
        "lumen": 3,
        "water_potion": 2,
        "spiked_mace": 2,
        "brown_rat": 2,
        "boulder": 1,
    },
    "morrow": {
        "guppy": 3,
        "length_of_rope": 3,
        "flotsam": 2,
        "tidal_clam": 2,
    },
    "mycella": {
        "spore": 3,
        "fleshcap": 3,
        "mindcap": 3,
        "rotcap": 3,
        "fly_agaric": 3,
        "watermelon": 2,
        "succulent": 2,
        "rotten_apple": 2,
        "spoiled_sausage": 2,
    },
    "nymphedora": {
        "dragonleaf": 4,
        "succulent": 2,
        "water_potion": 2,
    },
    "pepper": {
        "potato": 3,
        "butter": 3,
        "carrot": 3,
        "bag_of_flour": 2,
        "mild_cheese": 3,
        "apple": 2,
        "watermelon": 3,
        "grapes": 2,
        "succulent": 2,
        "brown_rat": 2,
        "muck_rat": 2,
    },
    "sage": {
        "iron_bolt": 3,
        "jade_stone": 2,
    },
    "skara": {
        "bandage": 3,
        "wild_rose": 1,
        "water_potion": 2,
    },
    "tink": {
        "gear": 3,
        "spring": 3,
        "scrap_metal": 3,
        "steel_bolts": 3,
        "iron_bar": 2,
    },
    "zahir": {
        "glass_sphere": 2,
        "emerald_scarab": 3,
        "silver_sand": 2,
        "water_potion": 2,
    },
}

_SATURATION_PURGE_ALLOWLIST: tuple[str, ...] = (
    "manuka honey",
    "honey",
    "honey bee",
    "worker bee",
    "succulent",
    "carp",
    "caterpillar",
    "sunflower",
    "wildflower seeds",
    "poppy",
    "dragonleaf",
    "potato",
    "butter",
    "grapes",
    "bag of flour",
    "water potion",
    "starbloom",
    "cactus",
    "brown rat",
    "muck rat",
    "ginseng root",
    "coconut",
    "tulip",
    "tender sausage",
    "wild rose",
    "wooden stick",
    "stinkbug",
    "snowball",
    "present",
    "carrot",
    "apple",
    "rotten apple",
    "spoiled sausage",
    "donut",
    "mild cheese",
    "corny corn",
    "spice",
    "watermelon",
    "fly agaric",
    "marsh mushroom",
    "spore",
    "fleshcap",
    "mindcap",
    "rotcap",
    "spark",
    "heartleaf",
    "oakheart acorn",
    "fury fungus",
    "lumen",
    "guppy",
    "length of rope",
    "flotsam",
    "tidal clam",
    "bandage",
    "gear",
    "spring",
    "steel bolts",
    "wax candle",
    "iron bar",
    "steel bar",
    "silver sand",
    "sheet metal",
    "scrap metal",
    "iron ore",
    "adamantite ore",
    "gold ore",
    "lumps of coal",
    "coal",
    "rock",
    "pebble",
    "lava rock",
)

_GEAR_STORAGE_TYPES: frozenset[str] = frozenset(
    {"weapon", "melee", "ranged", "armor", "shield", "helmet", "boots", "bag"}
)

_UNIVERSAL_STORAGE_JUNK: tuple[str, ...] = (
    "snowball",
    "boulder",
    "pebble",
    "rock",
    "coal",
    "wooden stick",
    "present",
    "stinkbug",
    "wild rose",
    "witd rose",
    "brown rat",
)


def _synthesize_policy_from_profile(hero_key: str) -> HeroItemPolicy | None:
    """Build a contradiction-free HeroItemPolicy from HERO_PROFILES for non-Ronan/Enoch heroes."""
    from backpack_brawl_bot.solver.hero_strategy import HERO_PROFILES
    from backpack_brawl_bot.solver.synergy import lookup_item_synergy_profile

    profile = HERO_PROFILES.get(hero_key)
    if profile is None:
        return None

    tier_s = tuple(dict.fromkeys((*DEFAULT_POLICY.tier_s, *(t.lower().strip() for t in profile.tier_s if t.strip()))))
    tier_s_set = set(tier_s)
    tier_a = tuple(
        dict.fromkeys(
            t
            for t in (*DEFAULT_POLICY.tier_a, *(x.lower().strip() for x in profile.tier_a if x.strip()))
            if t and t not in tier_s_set
        )
    )
    tier_a_set = set(tier_a)

    hero_caps = _HERO_SPAWNER_ITEM_CAPS.get(hero_key, {})

    def _skip_storage_auto_protect(tok: str) -> bool:
        slug = re.sub(r"[^a-z0-9]+", "_", tok.lower()).strip("_")
        if slug in hero_caps:
            return True
        syn_prof = lookup_item_synergy_profile(slug, tok)
        return (
            syn_prof is not None
            and syn_prof.rarity in ("common", "uncommon")
            and not (syn_prof.types & _GEAR_STORAGE_TYPES)
        )

    # Protect hero's own Tier-S signature items on board; in Storage, skip common/uncommon
    # non-gear stackers/spawners and capped round-producers so overflow drains cleanly.
    hero_prot_board = tuple(t for t in tier_s if len(t) >= 4 and t != "unique")
    hero_prot_storage = tuple(t for t in hero_prot_board if not _skip_storage_auto_protect(t))
    forge_storage = _FORGE_PROTECTED_STORAGE_WORDS if hero_key == "dorf" else ()
    prot_board = tuple(dict.fromkeys((*_SHARED_PROTECTED_BOARD_WORDS, *hero_prot_board)))
    prot_storage = tuple(
        dict.fromkeys((*_SHARED_PROTECTED_STORAGE_WORDS, *forge_storage, *hero_prot_storage))
    )
    protected_all = tier_s_set | tier_a_set | set(prot_board) | set(prot_storage)

    # Keep mining/ore/coal safe for Dorf, rock/pebble safe for Skara (Bonebreaker's Bludgeon -> Main Event Maul),
    # and brown rat/boulder safe for Maximus (Church Rat -> Exalted Ratriarch; Light Golem -> Seraph Watcher).
    mining_safe = (
        {"rock", "pebble", "coal", "boulder"}
        if hero_key == "dorf"
        else (
            {"rock", "pebble"}
            if hero_key == "skara"
            else ({"brown rat", "boulder"} if hero_key == "maximus" else set())
        )
    )
    raw_junk = (
        *DEFAULT_POLICY.junk_storage_words,
        *_UNIVERSAL_STORAGE_JUNK,
        *(x.lower().strip() for x in profile.junk_words if x.strip()),
    )
    clean_junk = tuple(
        dict.fromkeys(
            w
            for w in raw_junk
            if w
            and len(w) >= 3
            and w not in protected_all
            and w not in mining_safe
            and not any(_word_boundary_pattern(w).search(t) for t in tier_s)
            and not any(_word_boundary_pattern(w).search(t) for t in tier_a)
            and not any(_word_boundary_pattern(w).search(t) for t in prot_board)
        )
    )
    avoid_always = tuple(w for w in DEFAULT_POLICY.avoid_always if w not in protected_all)
    avoid_late = tuple(w for w in DEFAULT_POLICY.avoid_late if w not in protected_all and w not in mining_safe)
    item_caps = {k: v for k, v in DEFAULT_POLICY.item_caps.items() if k not in mining_safe}
    item_caps.update(hero_caps)
    perm_caps = frozenset(k for k in DEFAULT_POLICY.permanent_cap_ids if k not in mining_safe)

    disp_starters = (
        tuple(w for w in _SHARED_DISPOSABLE_STARTER_WEAPONS if w != "wooden club")
        if hero_key == "skara"
        else _SHARED_DISPOSABLE_STARTER_WEAPONS
    )
    synth = HeroItemPolicy(
        hero=hero_key,
        tier_s=tier_s,
        tier_a=tier_a,
        avoid_always=avoid_always,
        avoid_late=avoid_late,
        junk_shop_words=clean_junk,
        junk_board_words=clean_junk,
        junk_storage_words=clean_junk,
        protected_board_words=prot_board,
        protected_storage_words=prot_storage,
        disposable_starter_weapons=disp_starters,
        item_caps=item_caps,
        permanent_cap_ids=perm_caps,
    )
    contradictions = validate_hero_policy(synth)
    if contradictions:
        logging.getLogger(__name__).warning(
            "Synthesized hero policy invalid for '%s'; falling back to DEFAULT_POLICY: %s",
            hero_key,
            contradictions,
        )
        return None
    return synth


def get_hero_policy(hero: str) -> HeroItemPolicy:
    """Return canonical `HeroItemPolicy` for `hero` (synthesizing from HERO_PROFILES when available)."""
    key = hero.strip().lower()
    if key in _POLICIES:
        return _POLICIES[key]
    cached = _SYNTH_POLICY_CACHE.get(key)
    if cached is not None:
        return cached
    synth = _synthesize_policy_from_profile(key)
    resolved = synth if synth is not None else DEFAULT_POLICY
    # Opus R8c W3: Cache fallback too so failed synthesis never re-runs and floods warnings.
    _SYNTH_POLICY_CACHE[key] = resolved
    return resolved


def validate_hero_policy(policy: HeroItemPolicy, catalog: Any | None = None) -> list[str]:
    """Return any internal policy contradictions (e.g., Tier S item also marked junk/avoid)."""
    issues: list[str] = []
    avoid_set = set(policy.avoid_always)
    junk_shop_set = set(policy.junk_shop_words)
    junk_board_set = set(policy.junk_board_words)
    prot_board_set = set(policy.protected_board_words)

    for tok in policy.tier_s:
        if tok in avoid_set:
            issues.append(f"{policy.hero}: '{tok}' in both tier_s and avoid_always")
        if tok in junk_shop_set:
            issues.append(f"{policy.hero}: '{tok}' in both tier_s and junk_shop_words")
        if tok in junk_board_set:
            issues.append(f"{policy.hero}: '{tok}' in both tier_s and junk_board_words")

    for tok in prot_board_set:
        if tok in junk_board_set:
            issues.append(f"{policy.hero}: '{tok}' in both protected_board_words and junk_board_words")
        if tok in avoid_set:
            issues.append(f"{policy.hero}: '{tok}' in both protected_board_words and avoid_always")

    if catalog is not None:
        for item in catalog.items.values():
            name = getattr(item, "name", "") or getattr(item, "id", "")
            if policy.is_tier_s(name) and (
                policy.is_avoid_always(name)
                or policy.is_junk_shop(name)
                or policy.is_junk_board(name)
                or policy.is_junk_storage(name)
            ):
                issues.append(f"{policy.hero}: Tier-S catalog item '{name}' triggered avoid/junk")
            if policy.is_protected_board(name) and policy.is_junk_board(name):
                issues.append(f"{policy.hero}: protected board item '{name}' triggered junk_board")
            if policy.is_protected_storage(name) and policy.is_junk_storage(name):
                issues.append(f"{policy.hero}: protected storage item '{name}' triggered junk_storage")

    return issues
