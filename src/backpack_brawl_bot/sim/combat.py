"""Deterministic tick-based combat simulator for Backpack Brawl."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backpack_brawl_bot.models.ability_parser import (
    TIME_PHASE_START_S,
    BagSpec,
    ParsedItemAbilities,
    expand_item_types,
    load_official_bag_specs,
    load_official_parsed_abilities,
)
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    GridState,
    ItemDef,
    Rotation,
    rotate_cells,
    rotate_stars,
)

DEFAULT_DT: float = 0.25
MAX_COMBAT_SECONDS: float = 60.0
FATIGUE_START_SECONDS: float = 30.0
STATUS_TICK_INTERVAL: float = 2.0
BURN_TICK_INTERVAL: float = 1.0
BLEED_TICK_INTERVAL: float = 3.0

# Season 8 time-of-day transition timestamps (seconds).
TIME_PHASE_ORDER: tuple[str, ...] = ("dawn", "day", "dusk", "night")
TIME_PHASE_DAWN_S: float = TIME_PHASE_START_S.get("dawn", 0.0)
TIME_PHASE_DAY_S: float = TIME_PHASE_START_S.get("day", 10.0)
TIME_PHASE_DUSK_S: float = TIME_PHASE_START_S.get("dusk", 20.0)
TIME_PHASE_NIGHT_S: float = TIME_PHASE_START_S.get("night", 30.0)

# Wiki-accurate combat mechanic constants (data/wiki_buffs_debuffs.json & Season 8)
MAX_HASTE_SPEED_MULT: float = 3.0
MIN_CHILL_SPEED_MULT: float = 0.20
LUCK_ACCURACY_PER_STACK: float = 0.03
LUCK_CRIT_CHANCE_PER_STACK: float = 0.01
BLIND_ACCURACY_PER_STACK: float = 0.03
INSANITY_ACCURACY_PENALTY_PER_STACK: float = 0.01
MAX_INSANITY_ACCURACY_PENALTY: float = 0.35
INSANITY_TICK_DMG_PER_STACK: float = 0.75
INSANITY_DEBUFF_PROC_THRESHOLD: float = 10.0
SEAL_DMG_SUPPRESSION_PER_STACK: float = 0.01
MAX_SEAL_DMG_SUPPRESSION: float = 0.20
CURSE_CRIT_REDUCTION_PER_STACK: float = 0.01
BLEED_CRIT_DAMAGE_PER_STACK: float = 0.01
FOOD_STAR_SPEED_PER_TYPE: float = 0.10
BLOOM_DEFAULT_SPEED_BONUS: float = 0.15

_RANDOM_BUFF_POOL: tuple[str, ...] = (
    "haste",
    "luck",
    "empower",
    "regen",
    "mana",
    "thorns",
    "lifesteal",
    "resist",
)
_RANDOM_DEBUFF_POOL: tuple[str, ...] = (
    "burn",
    "poison",
    "bleed",
    "chill",
    "blind",
    "curse",
    "insanity",
)

# Precompiled regexes for one-time ability parsing.
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_TYPE_BRACKET_RE = re.compile(r"\[Type\s+([^\]]+)\]", re.IGNORECASE)
_BRACKET_RE = re.compile(r"[\[\]]")
_EVERY_SEC_RE = re.compile(r"every\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?", re.IGNORECASE)
_AFTER_SEC_RE = re.compile(r"after\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?", re.IGNORECASE)
_CHANCE_RE = re.compile(r"(\d+(?:\.\d+)?)%(?:\s*[→-]\s*\d+(?:\.\d+)?%)?\s*(?:chance|to\b)", re.IGNORECASE)
_USE_MANA_RE = re.compile(r"use\s+(\d+(?:\.\d+)?)\s*mana\s+to\s*:?\s*(.*)", re.IGNORECASE)
_USE_LUCK_RE = re.compile(r"use\s+(\d+(?:\.\d+)?)\s*luck\s+to\s*:?\s*(.*)", re.IGNORECASE)
_USE_ALL_SEAL_RE = re.compile(r"use\s+all\s+seal\s+(?:on\s+this\s+)?to\s*:?\s*(.*)", re.IGNORECASE)
_HP_BELOW_RE = re.compile(r"health\s+below\s+(\d+(?:\.\d+)?)%", re.IGNORECASE)
_DISCHARGE_RE = re.compile(r"discharge\s*\(\s*(\d+(?:\.\d+)?)\s*static\s*\)", re.IGNORECASE)
_EVERY_N_SOUL_RE = re.compile(r"every\s+(\d+)\s+soul\s+trapped", re.IGNORECASE)
_EVERY_N_BLIND_RE = re.compile(r"every\s+(\d+)\s+blind\s+inflicted", re.IGNORECASE)
_EVERY_N_RESIST_RE = re.compile(r"every\s+(\d+)\s+resist\s+you\s+use", re.IGNORECASE)
_NUM_EXPR = r"(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?"

_GAIN_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("mana", "mana", re.compile(rf"(?:gain|gains|for|and|,)\s+\+?{_NUM_EXPR}\s*mana\b", re.IGNORECASE)),
    ("haste", "haste", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*haste\b", re.IGNORECASE)),
    ("luck", "luck", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*luck\b", re.IGNORECASE)),
    ("empower", "empower", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*empower\b", re.IGNORECASE)),
    ("regen", "regeneration", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*regeneration\b", re.IGNORECASE)),
    ("thorns", "thorns", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*thorns\b", re.IGNORECASE)),
    ("lifesteal", "lifesteal", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*lifesteal\b", re.IGNORECASE)),
    ("armor", "armor", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*armor\b", re.IGNORECASE)),
    ("stamina", "stamina", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*stamina\b", re.IGNORECASE)),
    ("max_hp", "max health", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*max\s*health\b", re.IGNORECASE)),
    ("resist", "resist", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*resist\b", re.IGNORECASE)),
    ("dodge", "dodge", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*dodge\b", re.IGNORECASE)),
    ("heal", "heal", re.compile(rf"heal(?:\s+(?:for|another))?\s+\+?{_NUM_EXPR}\s*(?:health)?\b", re.IGNORECASE)),
    ("cleanse", "cleanse", re.compile(rf"cleanse\s+(?:up\s+to\s+)?\+?{_NUM_EXPR}\s*(?:debuff|burn|poison|bleed|chill|slow|blind|curse|insanity)\b", re.IGNORECASE)),
    ("random_buff", "buff", re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*buff\b", re.IGNORECASE)),
)
_INFLICT_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("burn", "burn", re.compile(rf"(?:inflict|inflicts|and|,)\s+\+?{_NUM_EXPR}\s*burn\b", re.IGNORECASE)),
    ("chill", "chill", re.compile(rf"(?:inflict|inflicts|and|,)\s+\+?{_NUM_EXPR}\s*chill\b", re.IGNORECASE)),
    ("slow", "slow", re.compile(rf"(?:inflict|inflicts|and|,)\s+\+?{_NUM_EXPR}\s*slow\b", re.IGNORECASE)),
    ("poison", "poison", re.compile(rf"(?:inflict|inflicts|and|,)\s+\+?{_NUM_EXPR}\s*poison\b", re.IGNORECASE)),
    ("bleed", "bleed", re.compile(rf"(?:inflict|inflicts|and|,)\s+\+?{_NUM_EXPR}\s*bleed\b", re.IGNORECASE)),
    ("curse", "curse", re.compile(rf"(?:inflict|inflicts|and|,)\s+\+?{_NUM_EXPR}\s*curse\b", re.IGNORECASE)),
    ("blind", "blind", re.compile(rf"(?:inflict|inflicts|and|,)\s+\+?{_NUM_EXPR}\s*blind\b", re.IGNORECASE)),
    ("insanity", "insanity", re.compile(rf"(?:inflict|inflicts|suffer|and|,)\s+\+?{_NUM_EXPR}\s*insanity\b", re.IGNORECASE)),
    ("random_debuff", "debuff", re.compile(rf"(?:inflict|inflicts|and|,)\s+\+?{_NUM_EXPR}\s*debuff\b", re.IGNORECASE)),
)
_GAIN_SEAL_RE = re.compile(rf"(?:gain|gains|and|,)\s+\+?{_NUM_EXPR}\s*seal\b", re.IGNORECASE)
_GAIN_STATIC_RE = re.compile(rf"(?:gain|gains|add|adds|and|,)\s+\+?{_NUM_EXPR}\s*static\b", re.IGNORECASE)
_TRAP_SOUL_RE = re.compile(rf"trap\s+\+?{_NUM_EXPR}\s*soul\b", re.IGNORECASE)
_STUN_SEC_RE = re.compile(rf"stun\s+for\s+{_NUM_EXPR}\s*s(?:ec(?:ond)?s?)?", re.IGNORECASE)
_DISABLE_RE = re.compile(
    rf"disable\s+(?:(\d+)|an?)\s+(?:enemy|opponent)?[^.\n]{{0,35}}?for\s+{_NUM_EXPR}\s*s(?:ec(?:ond)?s?)?",
    re.IGNORECASE,
)
_INVULN_SEC_RE = re.compile(rf"invulnerable\s+for\s+{_NUM_EXPR}\s*s(?:ec(?:ond)?s?)?", re.IGNORECASE)
_BLOOM_SEC_RE = re.compile(rf"bloom\s+for\s+{_NUM_EXPR}\s*s(?:ec(?:ond)?s?)?", re.IGNORECASE)
_REDUCE_DMG_RE = re.compile(r"reduce\s+damage\s+taken\s+by\s+(\d+(?:\.\d+)?)%", re.IGNORECASE)
_REDUCE_STUN_RE = re.compile(r"reduce\s+stun\s+duration\s+by\s+(\d+(?:\.\d+)?)%", re.IGNORECASE)
_REDUCE_DISABLE_RE = re.compile(r"reduces?\s+disable\s+duration\s+by\s+(\d+(?:\.\d+)?)%", re.IGNORECASE)
_BLOCK_DMG_RE = re.compile(rf"block\s+{_NUM_EXPR}\s*damage\b", re.IGNORECASE)
_REMOVE_BUFF_RE = re.compile(rf"remove\s+{_NUM_EXPR}\s*buff\b", re.IGNORECASE)
_REMOVE_MAX_HP_RE = re.compile(rf"remove\s+{_NUM_EXPR}\s*max\s*health\b", re.IGNORECASE)
_STEAL_MANA_RE = re.compile(rf"steal\s+{_NUM_EXPR}\s*mana\b", re.IGNORECASE)
_STEAL_HEALTH_RE = re.compile(rf"steal\s+{_NUM_EXPR}\s*(?:max\s*)?health\b", re.IGNORECASE)
_STEAL_STAMINA_RE = re.compile(rf"steal\s+{_NUM_EXPR}\s*stamina\b", re.IGNORECASE)
_STEAL_EMPOWER_RE = re.compile(rf"steal\s+{_NUM_EXPR}\s*empower\b", re.IGNORECASE)
_DEAL_DMG_RE = re.compile(rf"deal\s+\+?{_NUM_EXPR}\s*damage\b", re.IGNORECASE)
_GAIN_DMG_RE = re.compile(rf"(?:gains?|gets?)\s+\+{_NUM_EXPR}\s*(?:max\s+)?damage\b", re.IGNORECASE)
_GAIN_CRIT_CHANCE_RE = re.compile(rf"\+?{_NUM_EXPR}%\s*crit\s*chance\b", re.IGNORECASE)
_GAIN_CRIT_DMG_RE = re.compile(rf"\+?{_NUM_EXPR}%\s*crit\s*damage\b", re.IGNORECASE)
_GAIN_FASTER_RE = re.compile(rf"\+?{_NUM_EXPR}%\s*faster\b", re.IGNORECASE)
_GAIN_ACC_RE = re.compile(rf"\+?{_NUM_EXPR}%\s*accuracy\b", re.IGNORECASE)
_FOOD_STAR_SPEED_RE = re.compile(
    r"\+?(\d+(?:\.\d+)?)%\s*faster\s+for\s+every\s+star\s+food",
    re.IGNORECASE,
)
_HUNTERS_MARK_RE = re.compile(r"hunter'?s\s+mark", re.IGNORECASE)
_MAX_STAMINA_RE = re.compile(rf"increase\s+your\s+maximum\s+stamina\s+by\s+{_NUM_EXPR}", re.IGNORECASE)
_BLEED_INTERVAL_RE = re.compile(
    r"bleed\s+on\s+your\s+opponent\s+triggers\s+every\s+(?:(\d+(?:\.\d+)?)\s+)?second",
    re.IGNORECASE,
)
_PER_SEC_FOR_RE = re.compile(
    rf"{_NUM_EXPR}\s*(haste|slow|chill|burn|bleed|poison)\s+per\s+second\s+for\s+(\d+(?:\.\d+)?)\s*s",
    re.IGNORECASE,
)


class CombatEvent(BaseModel):
    """Single notable event recorded when combat tracing is enabled."""

    time_s: float
    actor: str
    item_id: str
    kind: str
    value: float = 0.0
    detail: str = ""


class CombatResult(BaseModel):
    """Summary outcome of a single deterministic combat simulation."""

    won: bool
    duration_s: float
    player_hp_remaining: float
    opponent_hp_remaining: float
    player_armor_remaining: float
    opponent_armor_remaining: float
    player_damage_dealt: float
    opponent_damage_dealt: float
    player_stamina_starved_ticks: int
    opponent_stamina_starved_ticks: int
    player_star_hits: int = 0
    opponent_star_hits: int = 0
    fatigue_damage_total: float = 0.0
    player_mana_generated: float = 0.0
    player_mana_spent: float = 0.0
    player_haste_end: float = 0.0
    player_chill_applied: float = 0.0
    player_luck_end: float = 0.0
    opponent_chill_end: float = 0.0
    # Season 8 mechanics telemetry (backward-compatible defaults)
    player_light_count: int = 0
    player_seal_end: float = 0.0
    player_resist_end: float = 0.0
    player_debuffs_resisted: float = 0.0
    player_slow_applied: float = 0.0
    opponent_slow_end: float = 0.0
    player_stun_applied_s: float = 0.0
    player_disable_applied_s: float = 0.0
    player_static_gained: float = 0.0
    player_discharges: int = 0
    player_insanity_applied: float = 0.0
    opponent_insanity_end: float = 0.0
    player_dodges_triggered: int = 0
    player_invulnerable_blocked_dmg: float = 0.0
    player_souls_trapped: int = 0
    player_bloom_activations: int = 0
    phases_reached: list[str] = Field(default_factory=list)
    events: list[CombatEvent] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _EffectBundle:
    """Parsed bundle of combat effects executed on a trigger."""

    probability: float = 1.0
    per_star: bool = False
    per_distinct_star_food: bool = False
    per_star_light: bool = False
    per_empty_star: bool = False
    per_seal: bool = False
    damage: float = 0.0
    armor: float = 0.0
    heal: float = 0.0
    max_hp: float = 0.0
    stamina: float = 0.0
    mana: float = 0.0
    mana_steal: float = 0.0
    haste: float = 0.0
    chill: float = 0.0
    slow: float = 0.0
    luck: float = 0.0
    blind: float = 0.0
    empower: float = 0.0
    regen: float = 0.0
    thorns: float = 0.0
    lifesteal: float = 0.0
    poison: float = 0.0
    burn: float = 0.0
    bleed: float = 0.0
    both_bleed: float = 0.0
    curse: float = 0.0
    cleanse: float = 0.0
    random_buff: float = 0.0
    random_debuff: float = 0.0
    steal_health: float = 0.0
    steal_stamina: float = 0.0
    steal_empower: float = 0.0
    remove_buff: float = 0.0
    remove_max_hp: float = 0.0
    # Season 8 mechanics
    resist: float = 0.0
    seal: float = 0.0
    star_seal_buff: float = 0.0
    stun_s: float = 0.0
    disable_s: float = 0.0
    disable_count: int = 0
    static: float = 0.0
    star_static_buff: float = 0.0
    insanity: float = 0.0
    self_insanity: float = 0.0
    dodge: float = 0.0
    invulnerable_s: float = 0.0
    soul: int = 0
    bloom_s: float = 0.0
    block_damage: float = 0.0
    activate_bleed: bool = False
    activate_burn: bool = False
    activate_regen: bool = False
    double_bleed: bool = False
    bleed_interval_s: float = 0.0
    # Scaling buffs
    self_damage_growth: float = 0.0
    self_crit_chance_growth: float = 0.0
    self_crit_damage_growth: float = 0.0
    self_speed_growth: float = 0.0
    star_damage_buff: float = 0.0
    star_speed_buff: float = 0.0
    star_crit_chance_buff: float = 0.0
    star_crit_damage_buff: float = 0.0
    star_accuracy_buff: float = 0.0

    def has_any_effect(self) -> bool:
        return (
            self.activate_bleed
            or self.activate_burn
            or self.activate_regen
            or self.double_bleed
            or self.bleed_interval_s > 0.0
            or self.soul > 0
            or self.disable_count > 0
            or any(
                v > 0.0
                for v in (
                    self.damage,
                    self.armor,
                    self.heal,
                    self.max_hp,
                    self.stamina,
                    self.mana,
                    self.mana_steal,
                    self.haste,
                    self.chill,
                    self.slow,
                    self.luck,
                    self.blind,
                    self.empower,
                    self.regen,
                    self.thorns,
                    self.lifesteal,
                    self.poison,
                    self.burn,
                    self.bleed,
                    self.both_bleed,
                    self.curse,
                    self.cleanse,
                    self.random_buff,
                    self.random_debuff,
                    self.steal_health,
                    self.steal_stamina,
                    self.steal_empower,
                    self.remove_buff,
                    self.remove_max_hp,
                    self.resist,
                    self.seal,
                    self.star_seal_buff,
                    self.stun_s,
                    self.disable_s,
                    self.static,
                    self.star_static_buff,
                    self.insanity,
                    self.self_insanity,
                    self.dodge,
                    self.invulnerable_s,
                    self.bloom_s,
                    self.block_damage,
                    self.self_damage_growth,
                    self.self_crit_chance_growth,
                    self.self_crit_damage_growth,
                    self.self_speed_growth,
                    self.star_damage_buff,
                    self.star_speed_buff,
                    self.star_crit_chance_buff,
                    self.star_crit_damage_buff,
                    self.star_accuracy_buff,
                )
            )
        )


@dataclass(frozen=True, slots=True)
class _WikiCombatSpec:
    """Cached parsed combat mechanics for a single catalog item."""

    start_effects: tuple[_EffectBundle, ...] = ()
    active_effects: tuple[_EffectBundle, ...] = ()
    crit_effects: tuple[_EffectBundle, ...] = ()
    mana_cost: float = 0.0
    mana_spend_effect: _EffectBundle | None = None
    mana_spend_on_attack: bool = False
    luck_cost: float = 0.0
    luck_spend_effect: _EffectBundle | None = None
    star_trigger_effects: tuple[_EffectBundle, ...] = ()
    # Season 8 structured trigger buckets
    phase_effects: tuple[tuple[tuple[str, ...], _EffectBundle], ...] = ()
    after_delay_effects: tuple[tuple[float, _EffectBundle], ...] = ()
    during_phase_effects: tuple[tuple[tuple[str, ...], _EffectBundle], ...] = ()
    hp_threshold_effects: tuple[_EffectBundle, ...] = ()
    hp_threshold_consumes_seal: bool = False
    on_hit_taken_effects: tuple[_EffectBundle, ...] = ()
    on_crit_taken_effects: tuple[_EffectBundle, ...] = ()
    discharge_threshold: float = 0.0
    discharge_effects: tuple[_EffectBundle, ...] = ()
    discharge_scales_per_count: bool = False
    bloom_active_crit_chance: float = 0.0
    bloom_active_speed_bonus: float = 0.0
    bloom_active_crit_effects: tuple[_EffectBundle, ...] = ()
    bloom_active_on_thorns_effects: tuple[_EffectBundle, ...] = ()
    light_value: int = 0
    damage_per_soul: float = 0.0
    soul_milestone_n: int = 0
    soul_milestone_effects: tuple[_EffectBundle, ...] = ()
    blind_milestone_n: int = 0
    blind_milestone_effects: tuple[_EffectBundle, ...] = ()
    resist_milestone_n: int = 0
    resist_milestone_effects: tuple[_EffectBundle, ...] = ()
    crit_chance_per_target_bleed: float = 0.0
    accuracy_per_target_bleed: float = 0.0
    crit_chance_per_insanity: float = 0.0
    speed_per_insanity: float = 0.0
    damage_reduction_pct: float = 0.0
    stun_reduction_pct: float = 0.0
    on_stun_extra_attack: bool = False
    # Existing scaling fields
    food_star_speed_bonus: float = 0.0
    crit_chance_per_target_chill: float = 0.0
    crit_damage_per_target_chill: float = 0.0
    damage_per_target_burn: float = 0.0
    crit_chance_per_actor_luck: float = 0.0
    star_speed_per_target_burn: float = 0.0
    haste_per_star_burn_10: float = 0.0
    immune_to_chill: bool = False
    max_triggers: int = 0  # 0 = unlimited
    trigger_hp_below: float = 0.0
    trigger_out_of_stamina: bool = False
    trigger_low_mana: bool = False
    parsed_cooldown: float = 0.0
    has_active_trigger: bool = False
    has_any_wiki_ability: bool = False


@dataclass(frozen=True, slots=True)
class _BagCombatSpec:
    """Cached parsed combat mechanics for a single Bag item (all 34 Bags)."""

    bag_spec: BagSpec
    start_effects: tuple[_EffectBundle, ...] = ()
    phase_effects: tuple[tuple[tuple[str, ...], _EffectBundle], ...] = ()
    hp_threshold_pct: float = 0.0
    invuln_s_per_item_inside: float = 0.0
    inside_on_activate_effects: tuple[_EffectBundle, ...] = ()
    inside_on_hit_effects: tuple[_EffectBundle, ...] = ()
    inside_on_crit_effects: tuple[_EffectBundle, ...] = ()
    inside_speed_bonus: float = 0.0
    inside_crit_chance_bonus: float = 0.0
    inside_disable_reduction: float = 0.0
    max_stamina_bonus: float = 0.0
    static_heal_per_10: float = 0.0
    inside_trigger_tags: tuple[str, ...] = ()


def _mid_number(match: re.Match[str]) -> float:
    lo = float(match.group(1))
    hi = float(match.group(2)) if match.group(2) is not None else lo
    return 0.5 * (lo + hi)


def _clean_wiki_text(text: str) -> str:
    cleaned = _HTML_TAG_RE.sub(" ", text)
    cleaned = _TYPE_BRACKET_RE.sub(r"\1", cleaned)
    cleaned = _BRACKET_RE.sub("", cleaned)
    return " ".join(cleaned.split())


def _merge_colon_effects(effects: tuple[str, ...] | list[str]) -> list[str]:
    """Flatten multi-line colon-prefixed effect blocks (`'20% chance to:'`, `'Use 5 Mana to:'`)."""
    merged: list[str] = []
    prefix = ""
    for raw in effects:
        cleaned = _clean_wiki_text(str(raw)).lstrip("* ").strip()
        if not cleaned:
            continue
        if cleaned.endswith(":"):
            prefix = cleaned[:-1].strip()
            continue
        if prefix:
            merged.append(f"{prefix} {cleaned}")
        else:
            merged.append(cleaned)
    return merged


def _parse_effect_clause(raw_text: str, *, default_prob: float = 1.0) -> _EffectBundle | None:
    """Parse one cleaned ability effect line into an `_EffectBundle`."""
    text = _clean_wiki_text(raw_text).lstrip("* ").strip()
    if not text:
        return None
    lower = text.lower()

    # Skip shop-only or out-of-combat economy lines.
    if any(
        skip in lower
        for skip in (
            "on shop",
            "shop item",
            "go fishing",
            "go mining",
            "catch ",
            "turn into ",
            "transform",
            "absorb ",
            "use 4 gold",
            "reroll",
            "get 1 ",
            "gold",
            "this counts as",
            "next activation requires",
        )
    ):
        return None

    prob = default_prob
    m_prob = _CHANCE_RE.search(lower)
    if m_prob:
        prob = max(0.05, min(1.0, float(m_prob.group(1)) / 100.0))

    per_empty_star = "per star empty bag slot" in lower or "empty star bag slot" in lower
    per_star_light = "per star light" in lower or "for every star light" in lower
    per_distinct_food = "per different star food" in lower or "star food of another type" in lower
    per_seal = "per seal" in lower
    per_star = (
        not per_empty_star
        and not per_star_light
        and (
            per_distinct_food
            or "per star" in lower
            or "for every star" in lower
            or "for each star" in lower
        )
    )

    vals: dict[str, Any] = {}
    targets_star = (
        (lower.startswith("star ") or (" star " in lower and "gains" in lower) or "star items gain" in lower)
        and not per_star
        and not per_star_light
        and not per_empty_star
    )
    this_and_star = "this and star" in lower

    # Handle "X <mech> per second for Y seconds" (e.g. Cyclone Gem discharge).
    for m_ps in _PER_SEC_FOR_RE.finditer(lower):
        amt = _mid_number(m_ps)
        kind = m_ps.group(3).lower()
        dur = float(m_ps.group(4))
        total = round(amt * dur * 0.6, 2)
        if kind in ("haste", "slow", "chill", "burn", "bleed", "poison"):
            vals[kind] = vals.get(kind, 0.0) + total

    # Split multi-verb clauses on " and " when switching verbs (e.g. "Gain 2 Haste and inflict 2 Poison").
    # Guard against "inflict ..." clauses bleeding into comma-matched gain patterns.
    gain_part = lower
    inflict_part = lower
    if "inflict" in lower and "gain" in lower:
        # Separate gain vs inflict segments cleanly.
        gain_segs: list[str] = []
        inflict_segs: list[str] = []
        cur_mode = "gain" if lower.find("gain") < lower.find("inflict") else "inflict"
        for seg in re.split(r"\band\b", lower):
            s = seg.strip()
            if "inflict" in s or "suffer" in s:
                cur_mode = "inflict"
            elif "gain" in s or "heal" in s or "cleanse" in s:
                cur_mode = "gain"
            if cur_mode == "gain":
                gain_segs.append(s)
            else:
                inflict_segs.append(s)
        gain_part = " and ".join(gain_segs)
        inflict_part = " and ".join(inflict_segs)
    elif "inflict" in lower and "gain" not in lower and "heal" not in lower and "cleanse" not in lower:
        gain_part = ""
    elif "gain" in lower and "inflict" not in lower and "suffer" not in lower:
        inflict_part = ""

    # Gain buffs / defense / healing / mana / stamina / resist / dodge.
    if gain_part:
        for field_name, kw, pat in _GAIN_PATTERNS:
            if kw in gain_part:
                for m in pat.finditer(gain_part):
                    vals[field_name] = vals.get(field_name, 0.0) + _mid_number(m)

    # Hunter's mark grants temporary Luck (wiki: Gain 5 Luck for 3s -> ~2.5 persistent-equiv Luck).
    if "hunter" in lower and "gain" in lower and _HUNTERS_MARK_RE.search(lower):
        vals["luck"] = vals.get("luck", 0.0) + 2.5

    # Seal gain (self and/or star targets).
    if "seal" in lower and "use all seal" not in lower and "per seal" not in lower:
        m_seal = _GAIN_SEAL_RE.search(lower)
        if m_seal:
            amt = _mid_number(m_seal)
            if this_and_star:
                vals["seal"] = vals.get("seal", 0.0) + amt
                vals["star_seal_buff"] = vals.get("star_seal_buff", 0.0) + amt
            elif targets_star:
                vals["star_seal_buff"] = vals.get("star_seal_buff", 0.0) + amt
            else:
                vals["seal"] = vals.get("seal", 0.0) + amt

    # Static gain (self and/or star targets).
    if "static" in lower and "discharge" not in lower:
        m_st = _GAIN_STATIC_RE.search(lower)
        if m_st:
            amt = _mid_number(m_st)
            if this_and_star or "all items inside" in lower:
                vals["static"] = vals.get("static", 0.0) + amt
                vals["star_static_buff"] = vals.get("star_static_buff", 0.0) + amt
            elif targets_star:
                vals["star_static_buff"] = vals.get("star_static_buff", 0.0) + amt
            else:
                vals["static"] = vals.get("static", 0.0) + amt

    # Trap Soul (Enoch).
    if "soul" in lower:
        m_soul = _TRAP_SOUL_RE.search(lower)
        if m_soul:
            vals["soul"] = vals.get("soul", 0) + max(1, round(_mid_number(m_soul)))

    # Bloom duration (Fern / Mycella).
    if "bloom" in lower and "while this blooms" not in lower:
        m_bl = _BLOOM_SEC_RE.search(lower)
        if m_bl:
            vals["bloom_s"] = max(vals.get("bloom_s", 0.0), _mid_number(m_bl))
        elif "until the fight ends" in lower:
            vals["bloom_s"] = max(vals.get("bloom_s", 0.0), 30.0)

    # Invulnerability window.
    if "invulnerable" in lower:
        m_inv = _INVULN_SEC_RE.search(lower)
        if m_inv:
            vals["invulnerable_s"] = max(vals.get("invulnerable_s", 0.0), _mid_number(m_inv))

    # Stun duration.
    if "stun" in lower and "reduce stun" not in lower:
        m_stun = _STUN_SEC_RE.search(lower)
        if m_stun:
            vals["stun_s"] = max(vals.get("stun_s", 0.0), _mid_number(m_stun))

    # Disable enemy items.
    if "disable" in lower and "reduces disable" not in lower and "star " not in lower:
        m_dis = _DISABLE_RE.search(lower)
        if m_dis:
            cnt = int(m_dis.group(1)) if m_dis.group(1) else 1
            dur_lo = float(m_dis.group(2))
            dur_hi = float(m_dis.group(3)) if m_dis.group(3) else dur_lo
            vals["disable_count"] = max(vals.get("disable_count", 0), cnt)
            vals["disable_s"] = max(vals.get("disable_s", 0.0), 0.5 * (dur_lo + dur_hi))

    # Inflict debuffs (handle "on both players" vs "on yourself").
    if inflict_part:
        if "on both players" in lower:
            for field_name, kw, pat in _INFLICT_PATTERNS:
                if kw in inflict_part:
                    m = pat.search(inflict_part)
                    if m:
                        amt = _mid_number(m)
                        if field_name == "insanity":
                            vals["insanity"] = vals.get("insanity", 0.0) + amt
                            vals["self_insanity"] = vals.get("self_insanity", 0.0) + amt
                        elif field_name == "bleed":
                            vals["both_bleed"] = vals.get("both_bleed", 0.0) + amt
                        else:
                            vals[field_name] = vals.get(field_name, 0.0) + amt
        elif "on yourself" not in lower:
            for field_name, kw, pat in _INFLICT_PATTERNS:
                if kw in inflict_part and field_name not in vals:
                    m = pat.search(inflict_part)
                    if m:
                        vals[field_name] = vals.get(field_name, 0.0) + _mid_number(m)

    if "steal" in lower:
        m_sm = _STEAL_MANA_RE.search(lower)
        if m_sm:
            vals["mana_steal"] = _mid_number(m_sm)
        m_sh = _STEAL_HEALTH_RE.search(lower)
        if m_sh:
            vals["steal_health"] = _mid_number(m_sh)
        m_ss = _STEAL_STAMINA_RE.search(lower)
        if m_ss:
            vals["steal_stamina"] = _mid_number(m_ss)
        m_se = _STEAL_EMPOWER_RE.search(lower)
        if m_se:
            vals["steal_empower"] = _mid_number(m_se)

    if "remove" in lower:
        m_rb = _REMOVE_BUFF_RE.search(lower)
        if m_rb:
            vals["remove_buff"] = _mid_number(m_rb)
        m_rmh = _REMOVE_MAX_HP_RE.search(lower)
        if m_rmh:
            vals["remove_max_hp"] = _mid_number(m_rmh)

    if "block" in lower and "damage" in lower:
        m_bd = _BLOCK_DMG_RE.search(lower)
        if m_bd:
            vals["block_damage"] = _mid_number(m_bd)

    if "activate" in lower:
        if "bleed" in lower:
            vals["activate_bleed"] = True
        if "burn" in lower:
            vals["activate_burn"] = True
        if "regeneration" in lower:
            vals["activate_regen"] = True
    if "double bleed" in lower:
        vals["double_bleed"] = True

    m_bi = _BLEED_INTERVAL_RE.search(lower)
    if m_bi:
        vals["bleed_interval_s"] = float(m_bi.group(1)) if m_bi.group(1) else 1.0

    if "deal" in lower and "damage" in lower and "per " not in lower:
        m_dd = _DEAL_DMG_RE.search(lower)
        if m_dd:
            vals["damage"] = _mid_number(m_dd)

    # Scaling buffs (either to self or to Star neighbors).
    if "damage" in lower and "+" in lower and "deal" not in lower:
        m_gd = _GAIN_DMG_RE.search(lower)
        if m_gd:
            amt = _mid_number(m_gd)
            if this_and_star:
                vals["self_damage_growth"] = amt
                vals["star_damage_buff"] = amt
            elif targets_star:
                vals["star_damage_buff"] = amt
            else:
                vals["self_damage_growth"] = amt

    if "crit" in lower:
        m_cc = _GAIN_CRIT_CHANCE_RE.search(lower)
        if m_cc:
            amt = _mid_number(m_cc) / 100.0
            if this_and_star:
                vals["self_crit_chance_growth"] = amt
                vals["star_crit_chance_buff"] = amt
            elif targets_star:
                vals["star_crit_chance_buff"] = amt
            else:
                vals["self_crit_chance_growth"] = amt

        m_cd = _GAIN_CRIT_DMG_RE.search(lower)
        if m_cd:
            amt = _mid_number(m_cd) / 100.0
            if this_and_star:
                vals["self_crit_damage_growth"] = amt
                vals["star_crit_damage_buff"] = amt
            elif targets_star:
                vals["star_crit_damage_buff"] = amt
            else:
                vals["self_crit_damage_growth"] = amt

    if "faster" in lower and not _FOOD_STAR_SPEED_RE.search(lower):
        m_fs = _GAIN_FASTER_RE.search(lower)
        if m_fs:
            amt = _mid_number(m_fs) / 100.0
            if this_and_star:
                vals["self_speed_growth"] = amt
                vals["star_speed_buff"] = amt
            elif targets_star:
                vals["star_speed_buff"] = amt
            else:
                vals["self_speed_growth"] = amt

    if "accuracy" in lower and targets_star:
        m_acc = _GAIN_ACC_RE.search(lower)
        if m_acc:
            vals["star_accuracy_buff"] = _mid_number(m_acc) / 100.0

    bundle = _EffectBundle(
        probability=prob,
        per_star=per_star,
        per_distinct_star_food=per_distinct_food,
        per_star_light=per_star_light,
        per_empty_star=per_empty_star,
        per_seal=per_seal,
        **vals,
    )
    return bundle if bundle.has_any_effect() else None


def _parse_official_item_spec(parsed: ParsedItemAbilities) -> _WikiCombatSpec:
    """Compile one `ParsedItemAbilities` from `ability_parser.py` into a `_WikiCombatSpec`."""
    start_effects: list[_EffectBundle] = []
    active_effects: list[_EffectBundle] = []
    crit_effects: list[_EffectBundle] = []
    star_trigger_effects: list[_EffectBundle] = []
    phase_effects: list[tuple[tuple[str, ...], _EffectBundle]] = []
    after_delay_effects: list[tuple[float, _EffectBundle]] = []
    during_phase_effects: list[tuple[tuple[str, ...], _EffectBundle]] = []
    hp_threshold_effects: list[_EffectBundle] = []
    on_hit_taken_effects: list[_EffectBundle] = []
    on_crit_taken_effects: list[_EffectBundle] = []
    discharge_effects: list[_EffectBundle] = []
    bloom_active_crit_effects: list[_EffectBundle] = []
    bloom_active_on_thorns_effects: list[_EffectBundle] = []
    soul_milestone_effects: list[_EffectBundle] = []
    blind_milestone_effects: list[_EffectBundle] = []
    resist_milestone_effects: list[_EffectBundle] = []

    mana_cost = 0.0
    mana_spend_effect: _EffectBundle | None = None
    mana_spend_on_attack = False
    luck_cost = 0.0
    luck_spend_effect: _EffectBundle | None = None
    hp_threshold_consumes_seal = False
    discharge_threshold = 0.0
    discharge_scales_per_count = False
    bloom_active_crit_chance = 0.0
    bloom_active_speed_bonus = 0.0
    damage_per_soul = 0.0
    soul_milestone_n = 0
    blind_milestone_n = 0
    resist_milestone_n = 0
    crit_chance_per_target_bleed = 0.0
    accuracy_per_target_bleed = 0.0
    crit_chance_per_insanity = 0.0
    speed_per_insanity = 0.0
    damage_reduction_pct = 0.0
    stun_reduction_pct = 0.0
    on_stun_extra_attack = False
    food_star_speed_bonus = 0.0
    crit_chance_per_target_chill = 0.0
    crit_damage_per_target_chill = 0.0
    damage_per_target_burn = 0.0
    crit_chance_per_actor_luck = 0.0
    star_speed_per_target_burn = 0.0
    haste_per_star_burn_10 = 0.0
    immune_to_chill = False
    max_triggers = 0
    trigger_hp_below = 0.0
    trigger_out_of_stamina = False
    trigger_low_mana = False
    parsed_cooldown = 0.0
    has_active_trigger = False

    is_potion = "potion" in parsed.expanded_types
    if is_potion:
        max_triggers = 1

    light_value = int(parsed.counts_as.get("light", 0))

    for clause in parsed.clauses:
        tk = clause.trigger_kind
        if tk in ("on_shop_entered", "absorb"):
            continue

        trig = _clean_wiki_text(clause.raw_trigger).lower()
        merged_effs = _merge_colon_effects(clause.effects)

        # Scan passive flags across all effects in this clause.
        for eff_clean in merged_effs:
            el = eff_clean.lower()
            m_fsp = _FOOD_STAR_SPEED_RE.search(el)
            if m_fsp:
                food_star_speed_bonus = max(food_star_speed_bonus, float(m_fsp.group(1)) / 100.0)
            if "one use left" in el or "1 use left" in el:
                max_triggers = 1
            if "not affected by chill" in el or "not affected by slow" in el:
                immune_to_chill = True
            m_rd = _REDUCE_DMG_RE.search(el)
            if m_rd and "for " not in el:
                damage_reduction_pct = min(0.50, damage_reduction_pct + float(m_rd.group(1)) / 100.0)
            m_rs = _REDUCE_STUN_RE.search(el)
            if m_rs:
                stun_reduction_pct = min(0.80, stun_reduction_pct + float(m_rs.group(1)) / 100.0)

        # Discharge (Celeste Static).
        m_dis = _DISCHARGE_RE.search(trig)
        if m_dis:
            discharge_threshold = max(discharge_threshold, float(m_dis.group(1)))
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    discharge_effects.append(b)
            continue

        if "per time this has discharged" in trig:
            discharge_scales_per_count = True
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    discharge_effects.append(b)
            continue

        # While this blooms (Fern / Mycella).
        if "while this blooms" in trig:
            for eff_clean in merged_effs:
                el = eff_clean.lower()
                if "on critical hit" in el:
                    b = _parse_effect_clause(eff_clean)
                    if b is not None:
                        bloom_active_crit_effects.append(b)
                elif "when this gains thorns" in el:
                    b = _parse_effect_clause(eff_clean)
                    if b is not None:
                        bloom_active_on_thorns_effects.append(b)
                else:
                    m_cc = _GAIN_CRIT_CHANCE_RE.search(el)
                    if m_cc:
                        bloom_active_crit_chance += _mid_number(m_cc) / 100.0
                    m_fs = _GAIN_FASTER_RE.search(el)
                    if m_fs:
                        bloom_active_speed_bonus += _mid_number(m_fs) / 100.0
            continue

        # Soul scaling & milestones (Enoch).
        if trig.startswith("per soul trapped"):
            for eff_clean in merged_effs:
                el = eff_clean.lower()
                m_dmg = _GAIN_DMG_RE.search(el)
                if m_dmg:
                    damage_per_soul += _mid_number(m_dmg)
            continue

        m_esoul = _EVERY_N_SOUL_RE.search(trig)
        if m_esoul:
            soul_milestone_n = max(1, int(m_esoul.group(1)))
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    soul_milestone_effects.append(b)
            continue

        # Blind & Resist milestone triggers (Maximus Blinding Halo / Atonement Grail).
        m_eblind = _EVERY_N_BLIND_RE.search(trig)
        if m_eblind:
            blind_milestone_n = max(1, int(m_eblind.group(1)))
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    blind_milestone_effects.append(b)
            continue

        m_eres = _EVERY_N_RESIST_RE.search(trig)
        if m_eres:
            resist_milestone_n = max(1, int(m_eres.group(1)))
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    resist_milestone_effects.append(b)
            continue

        # On [Stun] extra attack (Frost Dagger).
        if "on stun" in trig:
            if any("extra attack" in e.lower() or "trigger an attack" in e.lower() for e in merged_effs):
                on_stun_extra_attack = True
            continue

        # Per-stack passive scaling triggers.
        if trig.startswith(("per chill on opponent", "per slow on opponent")):
            for eff_clean in merged_effs:
                el = eff_clean.lower()
                m_cc = _GAIN_CRIT_CHANCE_RE.search(el)
                if m_cc:
                    crit_chance_per_target_chill += _mid_number(m_cc) / 100.0
                m_cd = _GAIN_CRIT_DMG_RE.search(el)
                if m_cd:
                    crit_damage_per_target_chill += _mid_number(m_cd) / 100.0
            continue

        if trig.startswith("per burn on opponent"):
            for eff_clean in merged_effs:
                el = eff_clean.lower()
                if "star" in el and "faster" in el:
                    m_fs = _GAIN_FASTER_RE.search(el)
                    if m_fs:
                        star_speed_per_target_burn += _mid_number(m_fs) / 100.0
                else:
                    m_dmg = re.search(rf"gain\s+\+?{_NUM_EXPR}\s*damage", el)
                    if m_dmg:
                        damage_per_target_burn += _mid_number(m_dmg)
            continue

        if trig.startswith("per 10 burn inflicted"):
            for eff_clean in merged_effs:
                el = eff_clean.lower()
                m_h = re.search(rf"gain\s+\+?{_NUM_EXPR}\s*haste", el)
                if m_h:
                    haste_per_star_burn_10 += _mid_number(m_h)
            continue

        if trig.startswith("per luck on you"):
            for eff_clean in merged_effs:
                el = eff_clean.lower()
                m_cc = _GAIN_CRIT_CHANCE_RE.search(el)
                if m_cc:
                    crit_chance_per_actor_luck += _mid_number(m_cc) / 100.0
            continue

        if trig.startswith("per bleed on opponent"):
            for eff_clean in merged_effs:
                el = eff_clean.lower()
                m_cc = _GAIN_CRIT_CHANCE_RE.search(el)
                if m_cc:
                    crit_chance_per_target_bleed += _mid_number(m_cc) / 100.0
                m_acc = _GAIN_ACC_RE.search(el)
                if m_acc:
                    accuracy_per_target_bleed += _mid_number(m_acc) / 100.0
            continue

        if trig.startswith("per insanity"):
            for eff_clean in merged_effs:
                el = eff_clean.lower()
                m_cc = _GAIN_CRIT_CHANCE_RE.search(el)
                if m_cc:
                    crit_chance_per_insanity += _mid_number(m_cc) / 100.0
                m_fs = _GAIN_FASTER_RE.search(el)
                if m_fs:
                    speed_per_insanity += _mid_number(m_fs) / 100.0
            continue

        # When hit / When critically hit defensive reactive hooks.
        if trig.startswith("when critically hit"):
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    on_crit_taken_effects.append(b)
            continue

        if trig.startswith("when hit"):
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    on_hit_taken_effects.append(b)
            continue

        # Call of the Void (Morrow): map onto crit_effects when present alongside "On critical hit"
        if trig == "call of the void":
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    crit_effects.append(b)
            continue

        # HP / Stamina / Mana threshold triggers.
        if tk == "hp_threshold":
            if clause.hp_threshold_pct is not None:
                trigger_hp_below = max(trigger_hp_below, float(clause.hp_threshold_pct) / 100.0)
            if "stamina below" in trig or "out of stamina" in trig:
                trigger_out_of_stamina = True
            if "insufficient mana" in trig:
                trigger_low_mana = True

            for eff_clean in merged_effs:
                m_seal_use = _USE_ALL_SEAL_RE.search(eff_clean)
                if m_seal_use:
                    hp_threshold_consumes_seal = True
                    rest = m_seal_use.group(1).strip()
                    if rest:
                        b = _parse_effect_clause(rest)
                        if b is not None:
                            hp_threshold_effects.append(b)
                    continue
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    if b.per_seal:
                        hp_threshold_consumes_seal = True
                    if is_potion:
                        active_effects.append(b)
                    else:
                        hp_threshold_effects.append(b)

            if is_potion:
                has_active_trigger = True
            continue

        # Time-phase triggers (`Start of [Day]`, `When time of day changes`, `After Xs`, `During [Dusk] and [Night]`).
        if tk == "time_phase":
            if clause.cadence_s > 0.0 and "after " in trig:
                for eff_clean in merged_effs:
                    b = _parse_effect_clause(eff_clean)
                    if b is not None:
                        after_delay_effects.append((float(clause.cadence_s), b))
                continue
            phases = clause.time_phases or ("day", "dusk", "night")
            if trig.startswith("during "):
                for eff_clean in merged_effs:
                    b = _parse_effect_clause(eff_clean)
                    if b is not None:
                        during_phase_effects.append((phases, b))
                continue
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    phase_effects.append((phases, b))
            continue

        # Battle start triggers (`Start of [Dawn]`).
        if tk == "on_battle_start":
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    start_effects.append(b)
            continue

        # Star-activated triggers.
        if tk == "star_activated":
            for eff_clean in merged_effs:
                b = _parse_effect_clause(eff_clean)
                if b is not None:
                    star_trigger_effects.append(b)
            continue

        # Periodic, On-hit, On-crit triggers.
        is_periodic = tk == "periodic"
        is_on_hit = tk == "on_hit"
        is_crit = tk == "on_crit"
        also_dawn = is_periodic and "start of dawn" in trig

        if is_periodic and clause.cadence_s > 0.0 and parsed_cooldown <= 0.0:
            parsed_cooldown = float(clause.cadence_s)
        if is_periodic or is_on_hit:
            has_active_trigger = True

        if not (is_periodic or is_on_hit or is_crit):
            # Handle unlabeled passive effects like Electric Crown's Cleanse +8 line.
            if not trig and discharge_scales_per_count:
                for eff_clean in merged_effs:
                    b = _parse_effect_clause(eff_clean)
                    if b is not None:
                        discharge_effects.append(b)
            continue

        for eff_clean in merged_effs:
            m_um = _USE_MANA_RE.search(eff_clean)
            if m_um:
                cost = float(m_um.group(1))
                rest = m_um.group(2).strip()
                b = _parse_effect_clause(rest) if rest else None
                if b is not None and cost > 0.0:
                    mana_cost = cost
                    mana_spend_effect = b
                    mana_spend_on_attack = trig.startswith("on attack")
                continue

            m_ul = _USE_LUCK_RE.search(eff_clean)
            if m_ul:
                cost = float(m_ul.group(1))
                rest = m_ul.group(2).strip()
                b = _parse_effect_clause(rest) if rest else None
                if b is not None and cost > 0.0:
                    luck_cost = cost
                    luck_spend_effect = b
                continue

            b = _parse_effect_clause(eff_clean)
            if b is None:
                continue

            if is_crit:
                crit_effects.append(b)
            else:
                active_effects.append(b)
                if also_dawn:
                    start_effects.append(b)

    has_any = bool(
        start_effects
        or active_effects
        or crit_effects
        or mana_spend_effect is not None
        or luck_spend_effect is not None
        or star_trigger_effects
        or phase_effects
        or after_delay_effects
        or during_phase_effects
        or hp_threshold_effects
        or on_hit_taken_effects
        or on_crit_taken_effects
        or discharge_effects
        or discharge_threshold > 0.0
        or bloom_active_crit_chance > 0.0
        or bloom_active_speed_bonus > 0.0
        or bloom_active_crit_effects
        or bloom_active_on_thorns_effects
        or light_value > 0
        or damage_per_soul > 0.0
        or soul_milestone_effects
        or blind_milestone_effects
        or resist_milestone_effects
        or crit_chance_per_target_bleed > 0.0
        or accuracy_per_target_bleed > 0.0
        or crit_chance_per_insanity > 0.0
        or speed_per_insanity > 0.0
        or damage_reduction_pct > 0.0
        or stun_reduction_pct > 0.0
        or on_stun_extra_attack
        or food_star_speed_bonus > 0.0
        or crit_chance_per_target_chill > 0.0
        or crit_damage_per_target_chill > 0.0
        or damage_per_target_burn > 0.0
        or crit_chance_per_actor_luck > 0.0
        or star_speed_per_target_burn > 0.0
        or haste_per_star_burn_10 > 0.0
        or immune_to_chill
    )

    return _WikiCombatSpec(
        start_effects=tuple(start_effects),
        active_effects=tuple(active_effects),
        crit_effects=tuple(crit_effects),
        mana_cost=mana_cost,
        mana_spend_effect=mana_spend_effect,
        mana_spend_on_attack=mana_spend_on_attack,
        luck_cost=luck_cost,
        luck_spend_effect=luck_spend_effect,
        star_trigger_effects=tuple(star_trigger_effects),
        phase_effects=tuple(phase_effects),
        after_delay_effects=tuple(after_delay_effects),
        during_phase_effects=tuple(during_phase_effects),
        hp_threshold_effects=tuple(hp_threshold_effects),
        hp_threshold_consumes_seal=hp_threshold_consumes_seal,
        on_hit_taken_effects=tuple(on_hit_taken_effects),
        on_crit_taken_effects=tuple(on_crit_taken_effects),
        discharge_threshold=discharge_threshold,
        discharge_effects=tuple(discharge_effects),
        discharge_scales_per_count=discharge_scales_per_count,
        bloom_active_crit_chance=bloom_active_crit_chance,
        bloom_active_speed_bonus=bloom_active_speed_bonus,
        bloom_active_crit_effects=tuple(bloom_active_crit_effects),
        bloom_active_on_thorns_effects=tuple(bloom_active_on_thorns_effects),
        light_value=light_value,
        damage_per_soul=damage_per_soul,
        soul_milestone_n=soul_milestone_n,
        soul_milestone_effects=tuple(soul_milestone_effects),
        blind_milestone_n=blind_milestone_n,
        blind_milestone_effects=tuple(blind_milestone_effects),
        resist_milestone_n=resist_milestone_n,
        resist_milestone_effects=tuple(resist_milestone_effects),
        crit_chance_per_target_bleed=crit_chance_per_target_bleed,
        accuracy_per_target_bleed=accuracy_per_target_bleed,
        crit_chance_per_insanity=crit_chance_per_insanity,
        speed_per_insanity=speed_per_insanity,
        damage_reduction_pct=damage_reduction_pct,
        stun_reduction_pct=stun_reduction_pct,
        on_stun_extra_attack=on_stun_extra_attack,
        food_star_speed_bonus=food_star_speed_bonus,
        crit_chance_per_target_chill=crit_chance_per_target_chill,
        crit_damage_per_target_chill=crit_damage_per_target_chill,
        damage_per_target_burn=damage_per_target_burn,
        crit_chance_per_actor_luck=crit_chance_per_actor_luck,
        star_speed_per_target_burn=star_speed_per_target_burn,
        haste_per_star_burn_10=haste_per_star_burn_10,
        immune_to_chill=immune_to_chill,
        max_triggers=max_triggers,
        trigger_hp_below=trigger_hp_below,
        trigger_out_of_stamina=trigger_out_of_stamina,
        trigger_low_mana=trigger_low_mana,
        parsed_cooldown=parsed_cooldown,
        has_active_trigger=has_active_trigger,
        has_any_wiki_ability=has_any,
    )


def _parse_bag_combat_spec(parsed: ParsedItemAbilities) -> _BagCombatSpec | None:
    """Compile a Bag's `ParsedItemAbilities` + `BagSpec` into runtime combat hooks."""
    bs = parsed.bag_spec
    if bs is None:
        return None

    start_effects: list[_EffectBundle] = []
    phase_effects: list[tuple[tuple[str, ...], _EffectBundle]] = []
    inside_on_activate: list[_EffectBundle] = []
    inside_on_hit: list[_EffectBundle] = []
    inside_on_crit: list[_EffectBundle] = []
    inside_speed = 0.0
    inside_crit = 0.0
    inside_disable_red = 0.0
    max_stam = 0.0
    hp_thresh_pct = 0.0
    invuln_per_item = 0.0
    static_heal_10 = 0.0

    for clause in parsed.clauses:
        if clause.trigger_kind in ("on_shop_entered", "absorb"):
            continue
        trig = _clean_wiki_text(clause.raw_trigger).lower()
        merged_effs = _merge_colon_effects(clause.effects)

        # Recharge Rucksack: Per 10 Static gained by items inside -> Heal for 7 Health
        if "per 10 static" in trig:
            for eff in merged_effs:
                b = _parse_effect_clause(eff)
                if b is not None and b.heal > 0.0:
                    static_heal_10 += b.heal
            continue

        # Berserker Sack: Health below 20% -> Become invulnerable for 0.3s per item inside
        if clause.trigger_kind == "hp_threshold" and clause.hp_threshold_pct is not None:
            hp_thresh_pct = max(hp_thresh_pct, float(clause.hp_threshold_pct) / 100.0)
            for eff in merged_effs:
                m_inv = _INVULN_SEC_RE.search(eff)
                if m_inv and "per item inside" in eff.lower():
                    invuln_per_item = max(invuln_per_item, _mid_number(m_inv))
            continue

        for eff in merged_effs:
            el = eff.lower()
            m_ms = _MAX_STAMINA_RE.search(el)
            if m_ms:
                max_stam += _mid_number(m_ms)
                continue
            m_rd = _REDUCE_DISABLE_RE.search(el)
            if m_rd:
                inside_disable_red = max(inside_disable_red, float(m_rd.group(1)) / 100.0)
                continue
            if "inside" in el or "in this bag" in el:
                m_fs = _GAIN_FASTER_RE.search(el)
                if m_fs:
                    inside_speed = max(inside_speed, _mid_number(m_fs) / 100.0)
                m_cc = _GAIN_CRIT_CHANCE_RE.search(el)
                if m_cc:
                    inside_crit = max(inside_crit, _mid_number(m_cc) / 100.0)

            b = _parse_effect_clause(eff)
            if b is None:
                continue

            if clause.trigger_kind == "on_crit" or "inside critical hit" in trig:
                inside_on_crit.append(b)
            elif "inside hit" in trig:
                inside_on_hit.append(b)
            elif "inside activat" in trig or "inside activating" in trig:
                inside_on_activate.append(b)
            elif clause.trigger_kind == "time_phase":
                phases = clause.time_phases or ("day", "dusk", "night")
                phase_effects.append((phases, b))
            elif clause.trigger_kind == "on_battle_start" and ("inside" not in el or "per " in el):
                start_effects.append(b)

    trigger_tags = () if bs.applies_to_all_items else bs.combat_tags
    return _BagCombatSpec(
        bag_spec=bs,
        start_effects=tuple(start_effects),
        phase_effects=tuple(phase_effects),
        hp_threshold_pct=hp_thresh_pct,
        invuln_s_per_item_inside=invuln_per_item,
        inside_on_activate_effects=tuple(inside_on_activate),
        inside_on_hit_effects=tuple(inside_on_hit),
        inside_on_crit_effects=tuple(inside_on_crit),
        inside_speed_bonus=inside_speed,
        inside_crit_chance_bonus=inside_crit,
        inside_disable_reduction=inside_disable_red,
        max_stamina_bonus=max_stam,
        static_heal_per_10=static_heal_10,
        inside_trigger_tags=trigger_tags,
    )


@lru_cache(maxsize=1)
def _load_official_bag_combat_specs() -> dict[str, _BagCombatSpec]:
    """Load and compile combat specs for all 34 official Bags from `ability_parser.py`."""
    parsed_map = load_official_parsed_abilities()
    bag_specs = load_official_bag_specs()
    out: dict[str, _BagCombatSpec] = {}
    for bid in bag_specs:
        parsed = parsed_map.get(bid)
        if parsed is None:
            continue
        spec = _parse_bag_combat_spec(parsed)
        if spec is not None:
            out[bid] = spec
    return out


def _parse_wikigg_item_spec(entry: dict[str, Any]) -> _WikiCombatSpec:
    """Compile one `data/wikigg_items.json` item entry into a `_WikiCombatSpec`."""
    abilities = entry.get("abilities") or []
    start_effects: list[_EffectBundle] = []
    active_effects: list[_EffectBundle] = []
    crit_effects: list[_EffectBundle] = []
    star_trigger_effects: list[_EffectBundle] = []

    mana_cost = 0.0
    mana_spend_effect: _EffectBundle | None = None
    mana_spend_on_attack = False
    luck_cost = 0.0
    luck_spend_effect: _EffectBundle | None = None
    food_star_speed_bonus = 0.0
    crit_chance_per_target_chill = 0.0
    crit_damage_per_target_chill = 0.0
    damage_per_target_burn = 0.0
    crit_chance_per_actor_luck = 0.0
    star_speed_per_target_burn = 0.0
    haste_per_star_burn_10 = 0.0
    immune_to_chill = False
    max_triggers = 0
    trigger_hp_below = 0.0
    trigger_out_of_stamina = False
    trigger_low_mana = False
    parsed_cooldown = 0.0
    has_active_trigger = False

    types_lower = {str(t).lower() for t in (entry.get("types") or ())}
    raw_cd = entry.get("cooldown")
    cd_val = float(raw_cd) if raw_cd is not None else 0.0
    if "potion" in types_lower and 0.0 < cd_val <= 0.5:
        max_triggers = 1

    for ab in abilities:
        if not isinstance(ab, dict):
            continue
        trig = _clean_wiki_text(str(ab.get("trigger") or "")).lower()
        effects = [str(e) for e in (ab.get("effects") or []) if e]
        if not effects:
            continue

        if "on shop" in trig or "while equipped" in trig:
            continue

        # Check passive flags in effects.
        for eff in effects:
            eff_clean = _clean_wiki_text(eff).lower()
            m_fsp = _FOOD_STAR_SPEED_RE.search(eff_clean)
            if m_fsp:
                food_star_speed_bonus = max(food_star_speed_bonus, float(m_fsp.group(1)) / 100.0)
            if "one use left" in eff_clean or "1 use left" in eff_clean:
                max_triggers = 1
            if "not affected by chill" in eff_clean:
                immune_to_chill = True

        # Threshold triggers (potions).
        m_hp = _HP_BELOW_RE.search(trig)
        if m_hp:
            trigger_hp_below = max(trigger_hp_below, float(m_hp.group(1)) / 100.0)
            max_triggers = max(1, max_triggers)
            has_active_trigger = True
        if "out of stamina" in trig:
            trigger_out_of_stamina = True
            max_triggers = max(1, max_triggers)
            has_active_trigger = True
        if "insufficient mana" in trig:
            trigger_low_mana = True
            max_triggers = max(1, max_triggers)
            has_active_trigger = True

        # Per-stack passive scaling triggers.
        if trig.startswith("per chill on opponent"):
            for eff in effects:
                el = _clean_wiki_text(eff).lower()
                m_cc = _GAIN_CRIT_CHANCE_RE.search(el)
                if m_cc:
                    crit_chance_per_target_chill += _mid_number(m_cc) / 100.0
                m_cd = _GAIN_CRIT_DMG_RE.search(el)
                if m_cd:
                    crit_damage_per_target_chill += _mid_number(m_cd) / 100.0
            continue

        if trig.startswith("per burn on opponent"):
            for eff in effects:
                el = _clean_wiki_text(eff).lower()
                if "star" in el and "faster" in el:
                    m_fs = _GAIN_FASTER_RE.search(el)
                    if m_fs:
                        star_speed_per_target_burn += _mid_number(m_fs) / 100.0
                else:
                    m_dmg = re.search(rf"gain\s+\+?{_NUM_EXPR}\s*damage", el)
                    if m_dmg:
                        damage_per_target_burn += _mid_number(m_dmg)
            continue

        if trig.startswith("per 10 burn inflicted"):
            for eff in effects:
                el = _clean_wiki_text(eff).lower()
                m_h = re.search(rf"gain\s+\+?{_NUM_EXPR}\s*haste", el)
                if m_h:
                    haste_per_star_burn_10 += _mid_number(m_h)
            continue

        if trig.startswith("per luck on you"):
            for eff in effects:
                el = _clean_wiki_text(eff).lower()
                m_cc = _GAIN_CRIT_CHANCE_RE.search(el)
                if m_cc:
                    crit_chance_per_actor_luck += _mid_number(m_cc) / 100.0
            continue

        # Classify trigger bucket.
        is_start = "start of dawn" in trig or "start of combat" in trig
        is_crit = "on critical hit" in trig or "when you critically hit" in trig
        is_star_trig = (
            ("star" in trig and ("activat" in trig or "hit" in trig))
            or trig.startswith("on star ")
        )
        m_ev = _EVERY_SEC_RE.search(trig)
        is_periodic = m_ev is not None
        is_on_hit = ("on hit" in trig or "on hi t" in trig) and not is_star_trig
        is_potion_trig = bool(m_hp or "out of stamina" in trig or "insufficient mana" in trig)

        if m_ev and parsed_cooldown <= 0.0:
            parsed_cooldown = float(m_ev.group(1))
        if is_periodic or is_on_hit or is_potion_trig:
            has_active_trigger = True

        if not (is_start or is_crit or is_star_trig or is_periodic or is_on_hit or is_potion_trig):
            continue

        for eff in effects:
            eff_clean = _clean_wiki_text(eff)

            # Check "Use N Mana to ..." or "Use N Luck to ..." clauses.
            m_um = _USE_MANA_RE.search(eff_clean)
            if m_um and (is_periodic or is_on_hit or is_crit):
                cost = float(m_um.group(1))
                rest = m_um.group(2)
                b = _parse_effect_clause(rest)
                if b is not None and cost > 0.0:
                    mana_cost = cost
                    mana_spend_effect = b
                    mana_spend_on_attack = trig.startswith("on attack")
                continue

            m_ul = _USE_LUCK_RE.search(eff_clean)
            if m_ul and (is_periodic or is_on_hit or is_crit):
                cost = float(m_ul.group(1))
                rest = m_ul.group(2)
                b = _parse_effect_clause(rest)
                if b is not None and cost > 0.0:
                    luck_cost = cost
                    luck_spend_effect = b
                continue

            b = _parse_effect_clause(eff_clean)
            if b is None:
                continue

            if is_start:
                start_effects.append(b)
            elif is_star_trig:
                star_trigger_effects.append(b)
            elif is_crit:
                crit_effects.append(b)
            else:
                active_effects.append(b)

    has_any = bool(
        start_effects
        or active_effects
        or crit_effects
        or mana_spend_effect is not None
        or luck_spend_effect is not None
        or star_trigger_effects
        or food_star_speed_bonus > 0.0
        or crit_chance_per_target_chill > 0.0
        or crit_damage_per_target_chill > 0.0
        or damage_per_target_burn > 0.0
        or crit_chance_per_actor_luck > 0.0
        or star_speed_per_target_burn > 0.0
        or haste_per_star_burn_10 > 0.0
    )

    return _WikiCombatSpec(
        start_effects=tuple(start_effects),
        active_effects=tuple(active_effects),
        crit_effects=tuple(crit_effects),
        mana_cost=mana_cost,
        mana_spend_effect=mana_spend_effect,
        mana_spend_on_attack=mana_spend_on_attack,
        luck_cost=luck_cost,
        luck_spend_effect=luck_spend_effect,
        star_trigger_effects=tuple(star_trigger_effects),
        food_star_speed_bonus=food_star_speed_bonus,
        crit_chance_per_target_chill=crit_chance_per_target_chill,
        crit_damage_per_target_chill=crit_damage_per_target_chill,
        damage_per_target_burn=damage_per_target_burn,
        crit_chance_per_actor_luck=crit_chance_per_actor_luck,
        star_speed_per_target_burn=star_speed_per_target_burn,
        haste_per_star_burn_10=haste_per_star_burn_10,
        immune_to_chill=immune_to_chill,
        max_triggers=max_triggers,
        trigger_hp_below=trigger_hp_below,
        trigger_out_of_stamina=trigger_out_of_stamina,
        trigger_low_mana=trigger_low_mana,
        parsed_cooldown=parsed_cooldown,
        has_active_trigger=has_active_trigger,
        has_any_wiki_ability=has_any,
    )


@lru_cache(maxsize=1)
def _load_wiki_combat_specs() -> dict[str, _WikiCombatSpec]:
    """Load combat specs from `ability_parser.py` (primary) with `wikigg_items.json` fallback."""
    specs: dict[str, _WikiCombatSpec] = {}

    # 1. Primary source: official Season 8 encyclopedia via `models/ability_parser.py`.
    official_map = load_official_parsed_abilities()
    for iid, parsed in official_map.items():
        spec = _parse_official_item_spec(parsed)
        if spec.has_any_wiki_ability or spec.max_triggers > 0 or spec.light_value > 0:
            specs[str(iid)] = spec

    # 2. Fallback: legacy `data/wikigg_items.json` only for items missing from official data.
    data_path = Path(__file__).resolve().parents[3] / "data" / "wikigg_items.json"
    if data_path.exists():
        try:
            payload = json.loads(data_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        items_raw = payload.get("items") if isinstance(payload, dict) else None
        if isinstance(items_raw, dict):
            for iid, entry in items_raw.items():
                key = str(iid)
                if key in specs or not isinstance(entry, dict):
                    continue
                spec = _parse_wikigg_item_spec(entry)
                if spec.has_any_wiki_ability or spec.max_triggers > 0:
                    specs[key] = spec

    return specs


@lru_cache(maxsize=1)
def _load_catalog_mechanics_index() -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Load `mechanics_produced`/`mechanics_consumed` fallback from `catalog_compiled.json`."""
    data_path = Path(__file__).resolve().parents[3] / "data" / "catalog_compiled.json"
    if not data_path.exists():
        return {}
    try:
        payload = json.loads(data_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    items_raw = payload.get("items")
    if not isinstance(items_raw, dict):
        return {}
    result: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for iid, entry in items_raw.items():
        if not isinstance(entry, dict):
            continue
        prod = tuple(str(m).lower() for m in (entry.get("mechanics_produced") or ()))
        cons = tuple(str(m).lower() for m in (entry.get("mechanics_consumed") or ()))
        if prod or cons:
            result[str(iid)] = (prod, cons)
    return result


@dataclass(slots=True)
class _ActiveBag:
    """Runtime combat state for a Bag placed on the board."""

    item_id: str
    spec: _BagCombatSpec
    inside_item_indices: tuple[int, ...] = ()
    hp_threshold_triggered: bool = False
    static_accum: float = 0.0


@dataclass(slots=True)
class _ActiveItem:
    """Precomputed combat parameters and runtime state for a single placed item."""

    item_id: str
    cooldown: float
    cd_progress: float
    stamina_cost: float
    damage_min: float
    damage_max: float
    accuracy: float
    crit_chance: float
    crit_damage: float
    armor_gain: float
    thorns_gain: float
    heal_amount: float
    poison_apply: float
    burn_apply: float
    curse_apply: float
    bleed_apply: float
    lifesteal_gain: float
    is_weapon: bool
    is_food: bool = False
    is_passive_only: bool = False
    match_tags: frozenset[str] = frozenset()
    # Core mechanics
    mana_gain: float = 0.0
    mana_steal: float = 0.0
    mana_cost: float = 0.0
    mana_spend_effect: _EffectBundle | None = None
    mana_spend_on_attack: bool = False
    luck_cost: float = 0.0
    luck_spend_effect: _EffectBundle | None = None
    haste_gain: float = 0.0
    chill_apply: float = 0.0
    luck_gain: float = 0.0
    blind_apply: float = 0.0
    empower_gain: float = 0.0
    regen_gain: float = 0.0
    stamina_gain: float = 0.0
    max_hp_gain: float = 0.0
    cleanse_amount: float = 0.0
    # Structured bundles & dynamic scaling
    start_effects: tuple[_EffectBundle, ...] = ()
    active_effects: tuple[_EffectBundle, ...] = ()
    crit_effects: tuple[_EffectBundle, ...] = ()
    star_trigger_effects: tuple[_EffectBundle, ...] = ()
    star_target_indices: tuple[int, ...] = ()
    star_listeners: tuple[int, ...] = ()
    star_target_count: int = 0
    distinct_star_food_count: int = 0
    star_light_count: int = 0
    empty_star_count: int = 0
    # Season 8 structured bundles & state
    phase_effects: tuple[tuple[tuple[str, ...], _EffectBundle], ...] = ()
    after_delay_effects: tuple[tuple[float, _EffectBundle], ...] = ()
    after_delay_fired: int = 0  # bitmask of fired after_delay_effects
    during_phase_effects: tuple[tuple[tuple[str, ...], _EffectBundle], ...] = ()
    hp_threshold_effects: tuple[_EffectBundle, ...] = ()
    hp_threshold_consumes_seal: bool = False
    hp_threshold_fired: bool = False
    on_hit_taken_effects: tuple[_EffectBundle, ...] = ()
    on_crit_taken_effects: tuple[_EffectBundle, ...] = ()
    discharge_threshold: float = 0.0
    discharge_effects: tuple[_EffectBundle, ...] = ()
    discharge_scales_per_count: bool = False
    discharge_count: int = 0
    static_stacks: float = 0.0
    seal_stacks: float = 0.0
    light_value: int = 0
    souls_trapped: int = 0
    damage_per_soul: float = 0.0
    soul_milestone_n: int = 0
    soul_milestone_next: int = 0
    soul_milestone_effects: tuple[_EffectBundle, ...] = ()
    blind_milestone_n: int = 0
    blind_milestone_next: int = 0
    blind_milestone_effects: tuple[_EffectBundle, ...] = ()
    resist_milestone_n: int = 0
    resist_milestone_next: int = 0
    resist_milestone_effects: tuple[_EffectBundle, ...] = ()
    bloom_remaining_s: float = 0.0
    bloom_active_crit_chance: float = 0.0
    bloom_active_speed_bonus: float = 0.0
    bloom_active_crit_effects: tuple[_EffectBundle, ...] = ()
    bloom_active_on_thorns_effects: tuple[_EffectBundle, ...] = ()
    disabled_remaining_s: float = 0.0
    disable_reduction_pct: float = 0.0
    crit_chance_per_target_bleed: float = 0.0
    accuracy_per_target_bleed: float = 0.0
    crit_chance_per_insanity: float = 0.0
    speed_per_insanity: float = 0.0
    damage_reduction_pct: float = 0.0
    stun_reduction_pct: float = 0.0
    on_stun_extra_attack: bool = False
    # Bag combat hooks attached when item sits inside a placed Bag
    bag_on_activate_effects: tuple[_EffectBundle, ...] = ()
    bag_on_hit_effects: tuple[_EffectBundle, ...] = ()
    bag_on_crit_effects: tuple[_EffectBundle, ...] = ()
    # Existing scaling fields
    crit_chance_per_target_chill: float = 0.0
    crit_damage_per_target_chill: float = 0.0
    damage_per_target_burn: float = 0.0
    crit_chance_per_actor_luck: float = 0.0
    star_speed_per_target_burn: float = 0.0
    haste_per_star_burn_10: float = 0.0
    immune_to_chill: bool = False
    # Single-use potion gating
    max_triggers: int = 0
    triggers_used: int = 0
    trigger_hp_below: float = 0.0
    trigger_out_of_stamina: bool = False
    trigger_low_mana: bool = False
    # Mutable combat-time scaling accumulators
    bonus_damage: float = 0.0
    bonus_crit_chance: float = 0.0
    bonus_crit_damage: float = 0.0
    bonus_accuracy: float = 0.0
    bonus_speed_mult: float = 0.0
    burn_aura_rate: float = 0.0  # Extra speed per opponent Burn granted by starred auras
    star_burn_accum: float = 0.0


@dataclass(slots=True)
class _CombatantState:
    """Mutable per-tick state of one combatant."""

    name: str
    max_hp: float
    hp: float
    armor: float
    max_stamina: float
    stamina: float
    stamina_regen: float
    crit_damage_bonus: float
    items: list[_ActiveItem]
    bags: list[_ActiveBag] = field(default_factory=list)
    star_hits: int = 0
    mana: float = 0.0
    mana_generated: float = 0.0
    mana_spent: float = 0.0
    haste: float = 0.0
    chill: float = 0.0
    chill_applied: float = 0.0
    slow_applied: float = 0.0
    luck: float = 0.0
    blind: float = 0.0
    blind_inflicted_total: float = 0.0
    empower: float = 0.0
    thorns: float = 0.0
    poison: float = 0.0
    burn: float = 0.0
    bleed: float = 0.0
    curse: float = 0.0
    regen: float = 0.0
    lifesteal: float = 0.0
    # Season 8 state & telemetry
    light_count: int = 0
    seal: float = 0.0
    resist: float = 0.0
    debuffs_resisted: float = 0.0
    stun_remaining_s: float = 0.0
    stun_applied_s: float = 0.0
    disable_applied_s: float = 0.0
    static_gained: float = 0.0
    discharges: int = 0
    insanity: float = 0.0
    insanity_applied: float = 0.0
    dodge: float = 0.0
    dodges_triggered: int = 0
    invulnerable_remaining_s: float = 0.0
    invulnerable_blocked_dmg: float = 0.0
    souls: int = 0
    bloom_activations: int = 0
    damage_reduction_pct: float = 0.0
    stun_reduction_pct: float = 0.0
    opponent_bleed_interval_s: float = BLEED_TICK_INTERVAL
    damage_dealt: float = 0.0
    stamina_starved_ticks: int = 0
    extra_events: list[CombatEvent] = field(default_factory=list)


def _tags_match(required: tuple[str, ...], item_tags: tuple[str, ...]) -> bool:
    """Return True if `required` is empty or overlaps `item_tags`."""
    if not required:
        return True
    lower_tags = {t.lower() for t in item_tags}
    return any(req.lower() in lower_tags for req in required)


def _extract_hero_stats(hero: Any | None, round_num: int = 1) -> tuple[float, float, float, float, float]:
    """Extract (max_hp, starting_armor, max_stamina, stamina_regen, crit_dmg_bonus) from HeroDef."""
    if hero is None:
        base_hp = 100.0 + (round_num - 1) * 6.0
        return base_hp, 10.0, 5.5, 1.1, 0.5

    raw_hp = float(getattr(hero, "health", getattr(hero, "max_hp", getattr(hero, "base_hp", 100.0))))
    hp_scale = (round_num - 1) * 5.0
    max_hp = max(40.0, raw_hp + hp_scale)
    starting_armor = float(getattr(hero, "armor", getattr(hero, "starting_armor", 10.0)))
    max_stamina = float(getattr(hero, "stamina", getattr(hero, "max_stamina", 5.5)))
    stamina_regen = float(getattr(hero, "stamina_regen", 1.1))
    crit_dmg = float(getattr(hero, "critical_damage", getattr(hero, "crit_damage", 0.5)))
    if crit_dmg > 3.0:
        crit_dmg = crit_dmg / 100.0
    return max_hp, starting_armor, max_stamina, stamina_regen, crit_dmg


def _synthesize_mechanics_from_tags_or_index(
    item_def: ItemDef,
    tags_lower: set[str],
    bp: float,
    mechanics_index: dict[str, tuple[tuple[str, ...], tuple[str, ...]]],
    *,
    allow_index: bool,
) -> tuple[
    float,  # mana_gain
    float,  # mana_cost
    _EffectBundle | None,  # mana_spend_effect
    float,  # haste_gain
    float,  # chill_apply
    float,  # luck_gain
    float,  # blind_apply
    float,  # empower_gain
    float,  # regen_gain
    tuple[_EffectBundle, ...],  # star_trigger_effects
]:
    """Synthesize core combat mechanics for items lacking wiki ability specs (or synthetic tests)."""
    produced: set[str] = set()
    consumed: set[str] = set()
    if allow_index and item_def.id in mechanics_index:
        p, c = mechanics_index[item_def.id]
        produced.update(p)
        consumed.update(c)

    iid_lower = item_def.id.lower()
    # Explicit optional attributes (if a caller/subclass supplies them)
    mana_gain = float(getattr(item_def, "mana_gain", 0.0))
    mana_cost = float(getattr(item_def, "mana_cost", 0.0))
    haste_gain = float(getattr(item_def, "haste_gain", 0.0))
    chill_apply = float(getattr(item_def, "chill_apply", 0.0))
    luck_gain = float(getattr(item_def, "luck_gain", 0.0))
    blind_apply = float(getattr(item_def, "blind_apply", 0.0))
    empower_gain = float(getattr(item_def, "empower_gain", 0.0))
    regen_gain = float(getattr(item_def, "regen_gain", 0.0))
    mana_spend_effect: _EffectBundle | None = None
    star_triggers: list[_EffectBundle] = []

    scale = max(1.0, min(4.0, bp / 4.0))

    if mana_gain <= 0.0 and (
        "mana_gen" in tags_lower
        or ("mana" in tags_lower and "mana_spend" not in tags_lower)
        or "mana" in produced
        or "mana_crystal" in iid_lower
    ):
        mana_gain = round(max(1.0, scale * 0.75), 2)

    if haste_gain <= 0.0 and ("haste" in tags_lower or "speed" in tags_lower or "haste" in produced):
        haste_gain = round(max(1.0, scale * 0.75), 2)

    if chill_apply <= 0.0 and (
        "frost" in tags_lower or "chill" in tags_lower or "ice" in tags_lower or "chill" in produced
    ):
        chill_apply = round(max(1.5, scale * 1.0), 2)

    if luck_gain <= 0.0 and ("luck" in tags_lower or "clover" in iid_lower or "luck" in produced):
        luck_gain = round(max(1.0, scale * 0.75), 2)

    if blind_apply <= 0.0 and ("blind" in tags_lower or "blind" in produced):
        blind_apply = round(max(1.0, scale * 0.75), 2)

    if empower_gain <= 0.0 and ("empower" in tags_lower or "empower" in produced):
        empower_gain = round(max(1.0, scale * 0.6), 2)

    if regen_gain <= 0.0 and (
        "regen" in tags_lower or "regeneration" in tags_lower or "regeneration" in produced
    ):
        regen_gain = round(max(1.0, scale * 0.6), 2)

    if mana_cost <= 0.0 and (
        "mana_spend" in tags_lower
        or "mana_burn" in tags_lower
        or "mana_frost" in tags_lower
        or "mana" in consumed
    ):
        mana_cost = 3.0
        if "mana_frost" in tags_lower or "frost" in tags_lower or "chill" in produced:
            mana_spend_effect = _EffectBundle(chill=round(2.5 * scale, 2), damage=round(2.0 * scale, 2))
        elif "mana_burn" in tags_lower or "fire" in tags_lower or "burn" in produced:
            mana_spend_effect = _EffectBundle(burn=round(2.5 * scale, 2), damage=round(2.0 * scale, 2))
        else:
            mana_spend_effect = _EffectBundle(damage=round(3.5 * scale, 2), random_buff=1.0)

    if "essence" in tags_lower or "essence" in iid_lower:
        if "haste" in tags_lower or "speed" in iid_lower:
            star_triggers.append(_EffectBundle(probability=0.25, haste=1.0))
        elif "mana" in tags_lower or "magic" in iid_lower:
            star_triggers.append(_EffectBundle(probability=0.25, mana=1.0))
        elif "frost" in tags_lower or "chill" in iid_lower:
            star_triggers.append(_EffectBundle(probability=0.25, chill=1.0))
        elif "luck" in tags_lower or "karmic" in iid_lower:
            star_triggers.append(_EffectBundle(probability=0.25, luck=1.0))
        else:
            star_triggers.append(_EffectBundle(probability=0.25, random_buff=1.0))

    return (
        mana_gain,
        mana_cost,
        mana_spend_effect,
        haste_gain,
        chill_apply,
        luck_gain,
        blind_apply,
        empower_gain,
        regen_gain,
        tuple(star_triggers),
    )


# Fast per-process geometry cache keyed by (id(item_def), rotation) to avoid
# repeated Pydantic Coord/StarOffset tuple hashing inside _compile_board_items.
# Retaining `item_def` prevents Python from reusing its address while cached.
_ITEM_GEOM_CACHE: dict[
    tuple[int, Rotation],
    tuple[
        ItemDef,
        tuple[tuple[int, int], ...],
        tuple[tuple[int, int, tuple[str, ...], float], ...],
        frozenset[str],
    ],
] = {}


def _get_item_rot_geom(
    item_def: ItemDef,
    rotation: Rotation,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int, tuple[str, ...], float], ...],
    frozenset[str],
]:
    key = (id(item_def), rotation)
    cached = _ITEM_GEOM_CACHE.get(key)
    if cached is not None and cached[0] is item_def:
        return cached[1], cached[2], cached[3]
    rcells = tuple((c.row, c.col) for c in rotate_cells(item_def.cells, rotation))
    rstars = tuple(
        (s.row, s.col, tuple(t.lower() for t in s.tag_filter), float(s.bonus))
        for s in rotate_stars(item_def.cells, item_def.stars, rotation)
    )
    raw_tags: list[str] = [t.lower() for t in item_def.tags]
    raw_tags.extend(st.lower() for st in getattr(item_def, "subtypes", ()))
    expanded = set(expand_item_types(raw_tags))
    expanded.update(raw_tags)
    expanded.add(item_def.id.lower())
    tags_lower = frozenset(expanded)
    if len(_ITEM_GEOM_CACHE) > 4096:
        _ITEM_GEOM_CACHE.clear()
    _ITEM_GEOM_CACHE[key] = (item_def, rcells, rstars, tags_lower)
    return rcells, rstars, tags_lower


def _compile_board_full(
    grid: GridState,
    catalog: Catalog,
) -> tuple[list[_ActiveItem], list[_ActiveBag], int]:
    """Compile a GridState into active items, placed Bags, and deduplicated star hits."""
    use_wiki_specs = not catalog.starter_seed
    wiki_specs = _load_wiki_combat_specs() if use_wiki_specs else {}
    bag_combat_specs = _load_official_bag_combat_specs() if use_wiki_specs else {}
    official_parsed = load_official_parsed_abilities() if use_wiki_specs else {}
    mechanics_index = _load_catalog_mechanics_index() if use_wiki_specs else {}

    cell_to_idx: dict[tuple[int, int], int] = {}
    valid_placed: list[
        tuple[
            int,
            ItemDef,
            tuple[tuple[int, int], ...],
            tuple[tuple[int, int, tuple[str, ...], float], ...],
            frozenset[str],
            int,
            int,
        ]
    ] = []
    placed_bag_entries: list[tuple[ItemDef, tuple[tuple[int, int], ...], _BagCombatSpec | None]] = []

    items_map = catalog.items
    for p in grid.placed_items:
        item_def = items_map.get(p.item_id)
        if item_def is None:
            continue
        rcells, rstars, tags_lower = _get_item_rot_geom(item_def, p.rotation)
        orow, ocol = p.origin.row, p.origin.col
        abs_cells = tuple((orow + r, ocol + c) for r, c in rcells)
        if item_def.is_bag:
            placed_bag_entries.append((item_def, abs_cells, bag_combat_specs.get(item_def.id)))
            continue
        # Enrich match tags with official expanded types & counts_as (e.g. "light").
        if use_wiki_specs and item_def.id in official_parsed:
            p_ab = official_parsed[item_def.id]
            if p_ab.expanded_types:
                tags_lower = tags_lower | p_ab.expanded_types
        idx = len(valid_placed)
        valid_placed.append((idx, item_def, abs_cells, rstars, tags_lower, orow, ocol))
        for cell in abs_cells:
            cell_to_idx[cell] = idx

    n_items = len(valid_placed)
    item_light_values: list[int] = []
    for _, item_def, _, _, tags_lower_fs, _, _ in valid_placed:
        spec = wiki_specs.get(item_def.id) if use_wiki_specs else None
        lv = spec.light_value if spec is not None else (1 if "light" in tags_lower_fs else 0)
        item_light_values.append(lv)

    star_bonus_by_idx: list[float] = [0.0] * n_items
    star_targets_by_src: list[list[int]] = [[] for _ in range(n_items)]
    distinct_star_foods_by_src: list[set[str]] = [set() for _ in range(n_items)]
    star_light_count_by_src: list[int] = [0] * n_items
    empty_star_count_by_src: list[int] = [0] * n_items
    total_star_hits = 0

    rows_lim = grid.rows
    cols_lim = grid.cols
    mask = grid.unlocked_mask

    for src_idx, (_, src_def, _, src_stars, src_tags_lower, orow, ocol) in enumerate(valid_placed):
        if not src_stars:
            continue
        seen_targets: set[int] = set()
        seen_distinct_ids: set[str] = set()
        src_requires_distinct = bool(getattr(src_def, "requires_distinct_star_types", False))
        src_requires_empty = bool(getattr(src_def, "requires_empty_star", False))

        for sr, sc, s_filter, s_bonus in src_stars:
            rr = orow + sr
            cc = ocol + sc
            tgt_idx = cell_to_idx.get((rr, cc))

            # Empty-star-only items (e.g. Nutmeg, Bag of Maggots): reward empty unlocked slots, never occupied items.
            if s_filter == ("empty_bag_slot",):
                if (
                    tgt_idx is None
                    and 0 <= rr < rows_lim
                    and 0 <= cc < cols_lim
                    and mask[rr][cc]
                ):
                    empty_star_count_by_src[src_idx] += 1
                    total_star_hits += 1
                    bonus = s_bonus if s_bonus > 0.0 else 0.5
                    star_bonus_by_idx[src_idx] += bonus * 0.4
                continue

            # Hybrid items (e.g. Blood Moon Berry) that count empty star slots alongside typed star items.
            if tgt_idx is None:
                if (
                    src_requires_empty
                    and 0 <= rr < rows_lim
                    and 0 <= cc < cols_lim
                    and mask[rr][cc]
                ):
                    empty_star_count_by_src[src_idx] += 1
                continue

            if tgt_idx == src_idx:
                continue

            # Fix multi-cell star double-counting: each target item is counted at most once per source.
            if tgt_idx in seen_targets:
                continue

            tgt_entry = valid_placed[tgt_idx]
            tgt_def = tgt_entry[1]
            tgt_tags_lower = tgt_entry[4]

            # Honor real StarOffset.tag_filter (no wildcard inflation when tag_filter is non-empty).
            if s_filter and not any(req in tgt_tags_lower for req in s_filter):
                continue

            seen_targets.add(tgt_idx)

            # Enforce requires_distinct_star_types: duplicate item IDs do not stack distinct-type bonuses.
            is_dup_distinct = src_requires_distinct and (
                tgt_def.id in seen_distinct_ids
                or (tgt_def.id == src_def.id and "food" in src_tags_lower and "food" in tgt_tags_lower)
            )
            if not is_dup_distinct:
                seen_distinct_ids.add(tgt_def.id)
                total_star_hits += 1
                bonus = s_bonus if s_bonus > 0.0 else 0.5
                star_bonus_by_idx[tgt_idx] += bonus
                star_bonus_by_idx[src_idx] += bonus * 0.4
                star_targets_by_src[src_idx].append(tgt_idx)
                tgt_light = item_light_values[tgt_idx]
                if tgt_light > 0:
                    star_light_count_by_src[src_idx] += tgt_light

            if "food" in tgt_tags_lower and tgt_def.id != src_def.id:
                distinct_star_foods_by_src[src_idx].add(tgt_def.id)

    # Precompute placed-bag containment (deduplicated per (bag, item)) & bag combat hooks.
    placed_bag_cell_set: set[tuple[int, int]] = set()
    placed_bag_bonus_by_idx: list[float] = [0.0] * n_items
    bag_speed_bonus_by_idx: list[float] = [0.0] * n_items
    bag_crit_bonus_by_idx: list[float] = [0.0] * n_items
    bag_disable_red_by_idx: list[float] = [0.0] * n_items
    bag_on_activate_by_idx: list[list[_EffectBundle]] = [[] for _ in range(n_items)]
    bag_on_hit_by_idx: list[list[_EffectBundle]] = [[] for _ in range(n_items)]
    bag_on_crit_by_idx: list[list[_EffectBundle]] = [[] for _ in range(n_items)]
    active_bags: list[_ActiveBag] = []

    for bag_def, bag_cells, b_cspec in placed_bag_entries:
        placed_bag_cell_set.update(bag_cells)
        inside_indices_set: set[int] = set()
        for rc in bag_cells:
            item_idx = cell_to_idx.get(rc)
            if item_idx is not None:
                inside_indices_set.add(item_idx)
        inside_indices = tuple(sorted(inside_indices_set))

        if b_cspec is not None:
            active_bags.append(
                _ActiveBag(
                    item_id=bag_def.id,
                    spec=b_cspec,
                    inside_item_indices=inside_indices,
                )
            )
            elig_tags = b_cspec.bag_spec.eligible_tags
            b_val = b_cspec.bag_spec.bonus_value
            trig_tags = b_cspec.inside_trigger_tags
            for item_idx in inside_indices:
                item_tags = valid_placed[item_idx][4]
                if b_val > 0.0 and (not elig_tags or any(t in item_tags for t in elig_tags)):
                    placed_bag_bonus_by_idx[item_idx] += b_val
                if not trig_tags or any(t in item_tags for t in trig_tags):
                    if b_cspec.inside_speed_bonus > 0.0:
                        bag_speed_bonus_by_idx[item_idx] += b_cspec.inside_speed_bonus
                    if b_cspec.inside_crit_chance_bonus > 0.0:
                        bag_crit_bonus_by_idx[item_idx] += b_cspec.inside_crit_chance_bonus
                    if b_cspec.inside_disable_reduction > 0.0:
                        bag_disable_red_by_idx[item_idx] = max(
                            bag_disable_red_by_idx[item_idx],
                            b_cspec.inside_disable_reduction,
                        )
                    if b_cspec.inside_on_activate_effects:
                        bag_on_activate_by_idx[item_idx].extend(b_cspec.inside_on_activate_effects)
                    if b_cspec.inside_on_hit_effects:
                        bag_on_hit_by_idx[item_idx].extend(b_cspec.inside_on_hit_effects)
                    if b_cspec.inside_on_crit_effects:
                        bag_on_crit_by_idx[item_idx].extend(b_cspec.inside_on_crit_effects)
        else:
            # Synthetic Bag fallback via ItemDef.bag_bonus_tags / ItemDef.bag_bonus_value.
            elig_tags = tuple(t.lower() for t in bag_def.bag_bonus_tags)
            b_val = float(bag_def.bag_bonus_value)
            if b_val > 0.0:
                for item_idx in inside_indices:
                    item_tags = valid_placed[item_idx][4]
                    if not elig_tags or any(t in item_tags for t in elig_tags):
                        placed_bag_bonus_by_idx[item_idx] += b_val

    compiled: list[_ActiveItem] = []

    for idx, item_def, abs_cells, _, tags_lower_fs, _, _ in valid_placed:
        bag_bonus = placed_bag_bonus_by_idx[idx]
        for rc in abs_cells:
            if rc in placed_bag_cell_set:
                continue
            entry = grid.bag_bonuses.get(rc)
            if entry is not None:
                b_tags, b_val = entry
                if not b_tags or any(bt.lower() in tags_lower_fs for bt in b_tags):
                    bag_bonus += float(b_val)

        tags_lower = set(tags_lower_fs)
        is_weapon = "weapon" in tags_lower_fs or "melee" in tags_lower_fs or "ranged" in tags_lower_fs
        is_food = "food" in tags_lower_fs
        spec = wiki_specs.get(item_def.id) if use_wiki_specs else None

        star_bonus = star_bonus_by_idx[idx]
        distinct_food_cnt = len(distinct_star_foods_by_src[idx])
        food_speed_per_type = (
            spec.food_star_speed_bonus
            if (spec is not None and spec.food_star_speed_bonus > 0.0)
            else (FOOD_STAR_SPEED_PER_TYPE if is_food else 0.0)
        )
        food_speed_bonus = distinct_food_cnt * food_speed_per_type

        speed_mult = 1.0 + min(
            1.50,
            bag_bonus * 0.03 + star_bonus * 0.04 + food_speed_bonus + bag_speed_bonus_by_idx[idx],
        )
        power_scale = 1.0 + min(1.25, bag_bonus * 0.04 + star_bonus * 0.05)

        dmg_min = float(getattr(item_def, "damage_min", 0.0))
        dmg_max = float(getattr(item_def, "damage_max", 0.0))
        cooldown = float(getattr(item_def, "cooldown", 0.0))
        if cooldown <= 0.0 and spec is not None and spec.parsed_cooldown > 0.0:
            cooldown = spec.parsed_cooldown
        stamina_cost = float(getattr(item_def, "stamina_cost", 0.0))
        accuracy = float(getattr(item_def, "accuracy", 1.0))
        if accuracy > 1.5:
            accuracy = accuracy / 100.0
        accuracy = max(0.2, min(1.0, accuracy))
        crit_chance = float(getattr(item_def, "crit_chance", 0.05))
        if crit_chance > 1.0:
            crit_chance = crit_chance / 100.0
        crit_chance = max(0.0, min(0.95, crit_chance + bag_crit_bonus_by_idx[idx]))
        crit_damage = float(getattr(item_def, "crit_damage", 0.5))
        if crit_damage > 3.0:
            crit_damage = crit_damage / 100.0

        # For full-catalog items with parsed official/wiki abilities, trust parsed mechanics
        # over legacy regex fields; preserve all ItemDef fields for synthetic tests.
        if spec is not None and spec.has_any_wiki_ability:
            armor_gain = 0.0
            thorns_gain = 0.0
            heal_amount = 0.0
            poison_apply = 0.0
            burn_apply = 0.0
            curse_apply = 0.0
            bleed_apply = 0.0
            lifesteal_gain = 0.0
            mana_gain = 0.0
            mana_steal = 0.0
            mana_cost = spec.mana_cost
            mana_spend_effect = spec.mana_spend_effect
            mana_spend_on_attack = spec.mana_spend_on_attack
            luck_cost = spec.luck_cost
            luck_spend_effect = spec.luck_spend_effect
            haste_gain = 0.0
            chill_apply = 0.0
            luck_gain = 0.0
            blind_apply = 0.0
            empower_gain = 0.0
            regen_gain = 0.0
            stamina_gain = 0.0
            max_hp_gain = 0.0
            cleanse_amount = 0.0
            start_effects = spec.start_effects
            active_effects = spec.active_effects
            crit_effects = spec.crit_effects
            star_trigger_effects = spec.star_trigger_effects
            phase_effects = spec.phase_effects
            after_delay_effects = spec.after_delay_effects
            during_phase_effects = spec.during_phase_effects
            hp_threshold_effects = spec.hp_threshold_effects
            hp_threshold_consumes_seal = spec.hp_threshold_consumes_seal
            on_hit_taken_effects = spec.on_hit_taken_effects
            on_crit_taken_effects = spec.on_crit_taken_effects
            discharge_threshold = spec.discharge_threshold
            discharge_effects = spec.discharge_effects
            discharge_scales_per_count = spec.discharge_scales_per_count
            bloom_active_crit_chance = spec.bloom_active_crit_chance
            bloom_active_speed_bonus = spec.bloom_active_speed_bonus
            bloom_active_crit_effects = spec.bloom_active_crit_effects
            bloom_active_on_thorns_effects = spec.bloom_active_on_thorns_effects
            light_value = spec.light_value
            damage_per_soul = spec.damage_per_soul
            soul_milestone_n = spec.soul_milestone_n
            soul_milestone_effects = spec.soul_milestone_effects
            blind_milestone_n = spec.blind_milestone_n
            blind_milestone_effects = spec.blind_milestone_effects
            resist_milestone_n = spec.resist_milestone_n
            resist_milestone_effects = spec.resist_milestone_effects
            crit_chance_per_target_bleed = spec.crit_chance_per_target_bleed
            accuracy_per_target_bleed = spec.accuracy_per_target_bleed
            crit_chance_per_insanity = spec.crit_chance_per_insanity
            speed_per_insanity = spec.speed_per_insanity
            damage_reduction_pct = spec.damage_reduction_pct
            stun_reduction_pct = spec.stun_reduction_pct
            on_stun_extra_attack = spec.on_stun_extra_attack
            is_passive_only = (
                dmg_max <= 0.0
                and not spec.has_active_trigger
                and not active_effects
                and mana_spend_effect is None
                and luck_spend_effect is None
                and cooldown <= 0.0
            )
            max_triggers = spec.max_triggers
            trigger_hp_below = spec.trigger_hp_below
            trigger_out_of_stamina = spec.trigger_out_of_stamina
            trigger_low_mana = spec.trigger_low_mana
            crit_chance_per_target_chill = spec.crit_chance_per_target_chill
            crit_damage_per_target_chill = spec.crit_damage_per_target_chill
            damage_per_target_burn = spec.damage_per_target_burn
            crit_chance_per_actor_luck = spec.crit_chance_per_actor_luck
            star_speed_per_target_burn = spec.star_speed_per_target_burn
            haste_per_star_burn_10 = spec.haste_per_star_burn_10
            immune_to_chill = spec.immune_to_chill
        else:
            armor_gain = float(getattr(item_def, "armor_gain", 0.0))
            thorns_gain = float(getattr(item_def, "thorns_gain", 0.0))
            heal_amount = float(getattr(item_def, "heal_amount", 0.0))
            poison_apply = float(getattr(item_def, "poison_apply", 0.0))
            burn_apply = float(getattr(item_def, "burn_apply", 0.0))
            curse_apply = float(getattr(item_def, "curse_apply", 0.0))
            bleed_apply = float(getattr(item_def, "bleed_apply", 0.0))
            lifesteal_gain = float(getattr(item_def, "lifesteal_gain", 0.0))
            stamina_gain = float(getattr(item_def, "stamina_gain", 0.0))
            max_hp_gain = float(getattr(item_def, "max_hp_gain", 0.0))
            cleanse_amount = float(getattr(item_def, "cleanse_amount", 0.0))
            mana_steal = float(getattr(item_def, "mana_steal", 0.0))
            luck_cost = 0.0
            luck_spend_effect = None
            mana_spend_on_attack = False
            start_effects = ()
            active_effects = ()
            crit_effects = ()
            phase_effects = ()
            after_delay_effects = ()
            during_phase_effects = ()
            hp_threshold_effects = ()
            hp_threshold_consumes_seal = False
            on_hit_taken_effects = ()
            on_crit_taken_effects = ()
            discharge_threshold = 0.0
            discharge_effects = ()
            discharge_scales_per_count = False
            bloom_active_crit_chance = 0.0
            bloom_active_speed_bonus = 0.0
            bloom_active_crit_effects = ()
            bloom_active_on_thorns_effects = ()
            light_value = item_light_values[idx]
            damage_per_soul = 0.0
            soul_milestone_n = 0
            soul_milestone_effects = ()
            blind_milestone_n = 0
            blind_milestone_effects = ()
            resist_milestone_n = 0
            resist_milestone_effects = ()
            crit_chance_per_target_bleed = 0.0
            accuracy_per_target_bleed = 0.0
            crit_chance_per_insanity = 0.0
            speed_per_insanity = 0.0
            damage_reduction_pct = 0.0
            stun_reduction_pct = 0.0
            on_stun_extra_attack = False
            is_passive_only = False
            max_triggers = spec.max_triggers if spec is not None else 0
            trigger_hp_below = spec.trigger_hp_below if spec is not None else 0.0
            trigger_out_of_stamina = spec.trigger_out_of_stamina if spec is not None else False
            trigger_low_mana = spec.trigger_low_mana if spec is not None else False
            crit_chance_per_target_chill = 0.0
            crit_damage_per_target_chill = 0.0
            damage_per_target_burn = 0.0
            crit_chance_per_actor_luck = 0.0
            star_speed_per_target_burn = 0.0
            haste_per_star_burn_10 = 0.0
            immune_to_chill = False

            (
                mana_gain,
                mana_cost,
                mana_spend_effect,
                haste_gain,
                chill_apply,
                luck_gain,
                blind_apply,
                empower_gain,
                regen_gain,
                star_trigger_effects,
            ) = _synthesize_mechanics_from_tags_or_index(
                item_def,
                tags_lower,
                max(1.0, float(item_def.base_power)),
                mechanics_index,
                allow_index=use_wiki_specs,
            )

            has_explicit_effect = any(
                v > 0.0
                for v in (
                    dmg_max,
                    armor_gain,
                    thorns_gain,
                    heal_amount,
                    poison_apply,
                    burn_apply,
                    curse_apply,
                    bleed_apply,
                    lifesteal_gain,
                    mana_gain,
                    mana_cost,
                    haste_gain,
                    chill_apply,
                    luck_gain,
                    blind_apply,
                    empower_gain,
                    regen_gain,
                )
            ) or bool(star_trigger_effects)

            if not has_explicit_effect:
                bp = max(1.0, float(item_def.base_power))
                if is_weapon:
                    dmg_min = bp * 0.8
                    dmg_max = bp * 1.25
                    if cooldown <= 0.0:
                        cooldown = 1.6 if ("fast" in tags_lower or "dagger" in tags_lower) else 2.3
                    if stamina_cost <= 0.0:
                        stamina_cost = 0.5 if ("fast" in tags_lower or "dagger" in tags_lower) else 1.0
                elif "armor" in tags_lower or "shield" in tags_lower:
                    armor_gain = bp * 2.0
                    if "spiked" in item_def.id or "thorns" in tags_lower:
                        thorns_gain = max(1.0, bp * 0.35)
                    if cooldown <= 0.0:
                        cooldown = 3.2
                elif is_food or "potion" in tags_lower or "herb" in tags_lower or "fruit" in tags_lower:
                    heal_amount = bp * 1.6
                    if cooldown <= 0.0:
                        cooldown = 3.4
                elif "pet" in tags_lower or "bee" in tags_lower or "skull" in item_def.id:
                    dmg_min = bp * 0.65
                    dmg_max = bp * 1.05
                    if "poison" in tags_lower or "bee" in tags_lower:
                        poison_apply = max(1.0, bp * 0.25)
                    if "curse" in tags_lower or "skull" in item_def.id:
                        curse_apply = max(1.0, bp * 0.25)
                    if cooldown <= 0.0:
                        cooldown = 2.6
                else:
                    armor_gain = bp * 0.8
                    heal_amount = bp * 0.5
                    if cooldown <= 0.0:
                        cooldown = 4.0

        if cooldown <= 0.0:
            cooldown = 2.5 if is_weapon else 3.5
        if max_triggers == 1 and cooldown < 1.0:
            # Potions with 0.4s animation time wait until threshold (or min 2.0s) before firing once.
            cooldown = 2.0

        effective_cd = max(0.5, cooldown / speed_mult)
        flat_bonus = bag_bonus * 0.35 + star_bonus * 0.45

        compiled.append(
            _ActiveItem(
                item_id=item_def.id,
                cooldown=effective_cd,
                cd_progress=0.0,
                stamina_cost=max(0.0, stamina_cost),
                damage_min=(dmg_min * power_scale + (flat_bonus * 0.5 if dmg_max > 0 else 0.0)),
                damage_max=(dmg_max * power_scale + (flat_bonus * 0.7 if dmg_max > 0 else 0.0)),
                accuracy=accuracy,
                crit_chance=crit_chance,
                crit_damage=crit_damage,
                armor_gain=(armor_gain * power_scale + (flat_bonus * 0.5 if armor_gain > 0 else 0.0)),
                thorns_gain=thorns_gain * power_scale,
                heal_amount=(heal_amount * power_scale + (flat_bonus * 0.4 if heal_amount > 0 else 0.0)),
                poison_apply=poison_apply * power_scale,
                burn_apply=burn_apply * power_scale,
                curse_apply=curse_apply * power_scale,
                bleed_apply=bleed_apply * power_scale,
                lifesteal_gain=lifesteal_gain * power_scale,
                is_weapon=is_weapon or (dmg_max > 0.0 and stamina_cost > 0.0),
                is_food=is_food,
                is_passive_only=is_passive_only,
                match_tags=tags_lower_fs,
                mana_gain=mana_gain,
                mana_steal=mana_steal,
                mana_cost=mana_cost,
                mana_spend_effect=mana_spend_effect,
                mana_spend_on_attack=mana_spend_on_attack,
                luck_cost=luck_cost,
                luck_spend_effect=luck_spend_effect,
                haste_gain=haste_gain,
                chill_apply=chill_apply,
                luck_gain=luck_gain,
                blind_apply=blind_apply,
                empower_gain=empower_gain,
                regen_gain=regen_gain,
                stamina_gain=stamina_gain,
                max_hp_gain=max_hp_gain,
                cleanse_amount=cleanse_amount,
                start_effects=start_effects,
                active_effects=active_effects,
                crit_effects=crit_effects,
                star_trigger_effects=star_trigger_effects,
                star_target_indices=tuple(star_targets_by_src[idx]),
                star_target_count=len(star_targets_by_src[idx]),
                distinct_star_food_count=distinct_food_cnt,
                star_light_count=star_light_count_by_src[idx],
                empty_star_count=empty_star_count_by_src[idx],
                phase_effects=phase_effects,
                after_delay_effects=after_delay_effects,
                during_phase_effects=during_phase_effects,
                hp_threshold_effects=hp_threshold_effects,
                hp_threshold_consumes_seal=hp_threshold_consumes_seal,
                on_hit_taken_effects=on_hit_taken_effects,
                on_crit_taken_effects=on_crit_taken_effects,
                discharge_threshold=discharge_threshold,
                discharge_effects=discharge_effects,
                discharge_scales_per_count=discharge_scales_per_count,
                light_value=light_value,
                damage_per_soul=damage_per_soul,
                soul_milestone_n=soul_milestone_n,
                soul_milestone_next=soul_milestone_n,
                soul_milestone_effects=soul_milestone_effects,
                blind_milestone_n=blind_milestone_n,
                blind_milestone_next=blind_milestone_n,
                blind_milestone_effects=blind_milestone_effects,
                resist_milestone_n=resist_milestone_n,
                resist_milestone_next=resist_milestone_n,
                resist_milestone_effects=resist_milestone_effects,
                bloom_active_crit_chance=bloom_active_crit_chance,
                bloom_active_speed_bonus=bloom_active_speed_bonus,
                bloom_active_crit_effects=bloom_active_crit_effects,
                bloom_active_on_thorns_effects=bloom_active_on_thorns_effects,
                disable_reduction_pct=bag_disable_red_by_idx[idx],
                crit_chance_per_target_bleed=crit_chance_per_target_bleed,
                accuracy_per_target_bleed=accuracy_per_target_bleed,
                crit_chance_per_insanity=crit_chance_per_insanity,
                speed_per_insanity=speed_per_insanity,
                damage_reduction_pct=damage_reduction_pct,
                stun_reduction_pct=stun_reduction_pct,
                on_stun_extra_attack=on_stun_extra_attack,
                bag_on_activate_effects=tuple(bag_on_activate_by_idx[idx]),
                bag_on_hit_effects=tuple(bag_on_hit_by_idx[idx]),
                bag_on_crit_effects=tuple(bag_on_crit_by_idx[idx]),
                crit_chance_per_target_chill=crit_chance_per_target_chill,
                crit_damage_per_target_chill=crit_damage_per_target_chill,
                damage_per_target_burn=damage_per_target_burn,
                crit_chance_per_actor_luck=crit_chance_per_actor_luck,
                star_speed_per_target_burn=star_speed_per_target_burn,
                haste_per_star_burn_10=haste_per_star_burn_10,
                immune_to_chill=immune_to_chill,
                max_triggers=max_triggers,
                trigger_hp_below=trigger_hp_below,
                trigger_out_of_stamina=trigger_out_of_stamina,
                trigger_low_mana=trigger_low_mana,
            )
        )

    # Wire reverse star listeners (e.g. Essences / Wildfire Essence watching adjacent Star items)
    # and passive per-Burn speed auras onto targeted items.
    listeners_by_target: list[list[int]] = [[] for _ in range(n_items)]
    for watcher_idx, watcher in enumerate(compiled):
        has_listener = bool(watcher.star_trigger_effects) or watcher.haste_per_star_burn_10 > 0.0
        for tgt_idx in watcher.star_target_indices:
            if has_listener:
                listeners_by_target[tgt_idx].append(watcher_idx)
            if watcher.star_speed_per_target_burn > 0.0:
                compiled[tgt_idx].burn_aura_rate += watcher.star_speed_per_target_burn
            if watcher.crit_chance_per_actor_luck > 0.0:
                compiled[tgt_idx].crit_chance_per_actor_luck += watcher.crit_chance_per_actor_luck

    for idx, listeners in enumerate(listeners_by_target):
        if listeners:
            compiled[idx].star_listeners = tuple(listeners)

    return compiled, active_bags, total_star_hits


def _compile_board_items(
    grid: GridState,
    catalog: Catalog,
) -> tuple[list[_ActiveItem], int]:
    """Compile a GridState into active combat items and deduplicated star hit count."""
    compiled, _, total_star_hits = _compile_board_full(grid, catalog)
    return compiled, total_star_hits


def _gain_haste(actor: _CombatantState, amount: float) -> None:
    """Add Haste stacks; Haste directly negates Chill/Slow 1:1 per wiki."""
    if amount <= 0.0:
        return
    if actor.chill > 0.0:
        cancelled = min(actor.chill, amount)
        actor.chill -= cancelled
        amount -= cancelled
    if amount > 0.0:
        actor.haste += amount


def _consume_resist(
    defender: _CombatantState,
    amount: float,
    attacker: _CombatantState | None = None,
    rng: random.Random | None = None,
    t: float = 0.0,
    record_events: bool = False,
    events: list[CombatEvent] | None = None,
) -> float:
    """Absorb incoming debuff stacks 1:1 with `defender.resist`, returning remaining stacks."""
    if amount <= 0.0 or defender.resist <= 0.0:
        return amount
    blocked = min(defender.resist, amount)
    defender.resist -= blocked
    defender.debuffs_resisted += blocked
    remaining = amount - blocked
    if attacker is not None and rng is not None and events is not None:
        for item in defender.items:
            if item.resist_milestone_n > 0 and defender.debuffs_resisted + 1e-9 >= item.resist_milestone_next:
                while defender.debuffs_resisted + 1e-9 >= item.resist_milestone_next:
                    item.resist_milestone_n += 1
                    item.resist_milestone_next += item.resist_milestone_n
                    for bundle in item.resist_milestone_effects:
                        _apply_effect_bundle(defender, attacker, item, bundle, rng, t, record_events, events)
    return remaining


def _apply_chill(attacker: _CombatantState, defender: _CombatantState, amount: float) -> None:
    """Inflict Chill/Slow stacks; Resist absorbs 1:1, then Chill directly negates Haste 1:1."""
    if amount <= 0.0:
        return
    eff = _consume_resist(defender, amount)
    if eff <= 0.0:
        return
    attacker.chill_applied += eff
    if defender.haste > 0.0:
        cancelled = min(defender.haste, eff)
        defender.haste -= cancelled
        eff -= cancelled
    if eff > 0.0:
        defender.chill += eff


def _apply_slow(
    attacker: _CombatantState,
    defender: _CombatantState,
    amount: float,
    rng: random.Random | None = None,
    t: float = 0.0,
    record_events: bool = False,
    events: list[CombatEvent] | None = None,
) -> None:
    """Inflict Season 8 Slow stacks (unified with Chill speed reduction, blocked by Resist)."""
    if amount <= 0.0:
        return
    eff = _consume_resist(defender, amount, attacker, rng, t, record_events, events)
    if eff <= 0.0:
        return
    attacker.slow_applied += eff
    attacker.chill_applied += eff
    if defender.haste > 0.0:
        cancelled = min(defender.haste, eff)
        defender.haste -= cancelled
        eff -= cancelled
    if eff > 0.0:
        defender.chill += eff


def _apply_debuff(
    attacker: _CombatantState,
    defender: _CombatantState,
    kind: str,
    amount: float,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
    *,
    allow_resist: bool = True,
) -> float:
    """Apply a stackable debuff to `defender` with Resist absorption and milestone hooks."""
    if amount <= 0.0:
        return 0.0
    eff = (
        _consume_resist(defender, amount, attacker, rng, t, record_events, events)
        if allow_resist and attacker is not defender
        else amount
    )
    if eff <= 0.0:
        return 0.0

    if kind == "slow":
        attacker.slow_applied += eff
        attacker.chill_applied += eff
        if defender.haste > 0.0:
            cancelled = min(defender.haste, eff)
            defender.haste -= cancelled
            eff -= cancelled
        if eff > 0.0:
            defender.chill += eff
        return amount
    if kind == "chill":
        attacker.chill_applied += eff
        if defender.haste > 0.0:
            cancelled = min(defender.haste, eff)
            defender.haste -= cancelled
            eff -= cancelled
        if eff > 0.0:
            defender.chill += eff
        return amount
    if kind == "burn":
        defender.burn += eff
        return eff
    if kind == "poison":
        defender.poison += eff
        return eff
    if kind == "bleed":
        defender.bleed += eff
        return eff
    if kind == "curse":
        defender.curse += eff
        return eff
    if kind == "insanity":
        if attacker is not defender:
            attacker.insanity_applied += eff
        defender.insanity += eff
        return eff
    if kind == "blind":
        defender.blind += eff
        if attacker is not defender:
            attacker.blind_inflicted_total += eff
            # Trigger Blind milestone items (e.g. Maximus Blinding Halo: every 5 Blind -> 6 Burn).
            for watcher in attacker.items:
                if watcher.blind_milestone_n > 0 and attacker.blind_inflicted_total + 1e-9 >= watcher.blind_milestone_next:
                    while attacker.blind_inflicted_total + 1e-9 >= watcher.blind_milestone_next:
                        watcher.blind_milestone_n += 1
                        watcher.blind_milestone_next += watcher.blind_milestone_n
                        for b in watcher.blind_milestone_effects:
                            _apply_effect_bundle(attacker, defender, watcher, b, rng, t, record_events, events)
        return eff
    return 0.0


def _apply_stun(
    attacker: _CombatantState,
    defender: _CombatantState,
    duration_s: float,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
) -> None:
    """Stun `defender` for `duration_s` (reduced by helmet stun reduction), freezing all items."""
    if duration_s <= 0.0:
        return
    eff_dur = duration_s * (1.0 - min(0.80, defender.stun_reduction_pct))
    if eff_dur <= 0.0:
        return
    defender.stun_remaining_s += eff_dur
    attacker.stun_applied_s += eff_dur
    if record_events:
        events.append(
            CombatEvent(
                time_s=round(t, 2),
                actor=attacker.name,
                item_id="stun",
                kind="stun",
                value=round(eff_dur, 2),
                detail=f"target={defender.name}",
            )
        )
    # Trigger attacker's On-[Stun] extra attacks (e.g. Frost Dagger).
    for item in attacker.items:
        if item.on_stun_extra_attack and not item.is_passive_only and defender.hp > 0.0 and attacker.hp > 0.0:
            _trigger_item(attacker, defender, item, rng, t, record_events, events, current_phase="dawn")


def _apply_disable(
    attacker: _CombatantState,
    defender: _CombatantState,
    count: int,
    duration_s: float,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
) -> None:
    """Disable up to `count` active items on `defender` for `duration_s` (deterministically)."""
    if count <= 0 or duration_s <= 0.0:
        return
    candidates = [it for it in defender.items if not it.is_passive_only]
    if not candidates:
        return
    # Prefer currently enabled items first, then deterministic selection via rng.
    enabled = [it for it in candidates if it.disabled_remaining_s <= 0.0]
    pool = enabled if len(enabled) >= count else candidates
    if len(pool) <= count:
        chosen = pool
    else:
        chosen = rng.sample(pool, count)
    total_applied = 0.0
    for tgt_item in chosen:
        eff_dur = duration_s * (1.0 - min(0.80, tgt_item.disable_reduction_pct))
        if eff_dur > 0.0:
            tgt_item.disabled_remaining_s = max(tgt_item.disabled_remaining_s, eff_dur)
            total_applied += eff_dur
    if total_applied > 0.0:
        attacker.disable_applied_s += total_applied
        if record_events:
            events.append(
                CombatEvent(
                    time_s=round(t, 2),
                    actor=attacker.name,
                    item_id="disable",
                    kind="disable",
                    value=round(total_applied, 2),
                    detail=f"count={len(chosen)}",
                )
            )


def _gain_seal(actor: _CombatantState, item: _ActiveItem, amount: float) -> None:
    """Add Seal stacks to `item` and `actor`'s holy Seal fortification pool."""
    if amount <= 0.0:
        return
    item.seal_stacks += amount
    actor.seal += amount


def _gain_static(
    actor: _CombatantState,
    target: _CombatantState,
    item: _ActiveItem,
    amount: float,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
) -> None:
    """Add Static charge to `item`, triggering Recharge Rucksack heals and Discharge thresholds."""
    if amount <= 0.0:
        return
    item.static_stacks += amount
    actor.static_gained += amount
    # Check Recharge Rucksack per-10-Static heal hooks.
    for bag in actor.bags:
        if bag.spec.static_heal_per_10 > 0.0:
            bag.static_accum += amount
            while bag.static_accum >= 10.0:
                bag.static_accum -= 10.0
                _apply_heal(actor, bag.spec.static_heal_per_10)

    # Trigger Discharge (Celeste lightning payoff) once static reaches threshold.
    if item.discharge_threshold > 0.0 and item.static_stacks + 1e-9 >= item.discharge_threshold:
        while item.static_stacks + 1e-9 >= item.discharge_threshold and target.hp > 0.0 and actor.hp > 0.0:
            item.static_stacks = max(0.0, item.static_stacks - item.discharge_threshold)
            item.discharge_count += 1
            actor.discharges += 1
            if record_events:
                events.append(
                    CombatEvent(
                        time_s=round(t, 2),
                        actor=actor.name,
                        item_id=item.item_id,
                        kind="discharge",
                        value=float(item.discharge_count),
                    )
                )
            scale_mult = float(item.discharge_count) if item.discharge_scales_per_count else 1.0
            for bundle in item.discharge_effects:
                _apply_effect_bundle(
                    actor,
                    target,
                    item,
                    bundle,
                    rng,
                    t,
                    record_events,
                    events,
                    extra_mult=scale_mult,
                )


def _trap_soul(
    actor: _CombatantState,
    target: _CombatantState,
    item: _ActiveItem,
    count: int,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
) -> None:
    """Trap `count` Souls on `item` and `actor` (Enoch), firing milestone payoffs."""
    if count <= 0:
        return
    item.souls_trapped += count
    actor.souls += count
    if item.soul_milestone_n > 0 and item.souls_trapped >= item.soul_milestone_next:
        while item.souls_trapped >= item.soul_milestone_next and target.hp > 0.0 and actor.hp > 0.0:
            item.soul_milestone_next += item.soul_milestone_n
            for bundle in item.soul_milestone_effects:
                _apply_effect_bundle(actor, target, item, bundle, rng, t, record_events, events)


def _trigger_bloom(
    actor: _CombatantState,
    item: _ActiveItem,
    duration_s: float,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
) -> None:
    """Activate Bloom window on starred Bloomers/Plants/Fungi (Fern / Mycella)."""
    if duration_s <= 0.0:
        return
    targets = [
        actor.items[tgt_idx]
        for tgt_idx in item.star_target_indices
        if "bloomer" in actor.items[tgt_idx].match_tags
        or "plant" in actor.items[tgt_idx].match_tags
        or "fungus" in actor.items[tgt_idx].match_tags
    ]
    if not targets and item.star_target_indices:
        targets = [actor.items[tgt_idx] for tgt_idx in item.star_target_indices]
    if not targets:
        targets = [item]
    for tgt_item in targets:
        tgt_item.bloom_remaining_s = max(tgt_item.bloom_remaining_s, duration_s)
        actor.bloom_activations += 1
        if record_events:
            events.append(
                CombatEvent(
                    time_s=round(t, 2),
                    actor=actor.name,
                    item_id=tgt_item.item_id,
                    kind="bloom",
                    value=round(duration_s, 2),
                )
            )


def _remove_buffs(target: _CombatantState, amount: float) -> float:
    """Remove up to `amount` total buff stacks from `target` (highest stacks first)."""
    remaining = amount
    removed_total = 0.0
    if remaining <= 0.0:
        return 0.0
    buffs = [
        ("haste", target.haste),
        ("luck", target.luck),
        ("empower", target.empower),
        ("regen", target.regen),
        ("thorns", target.thorns),
        ("lifesteal", target.lifesteal),
        ("resist", target.resist),
    ]
    buffs.sort(key=lambda pair: pair[1], reverse=True)
    for name, val in buffs:
        if remaining <= 0.0 or val <= 0.0:
            continue
        removed = min(val, remaining)
        setattr(target, name, val - removed)
        remaining -= removed
        removed_total += removed
    return removed_total


def _gain_mana(actor: _CombatantState, amount: float) -> None:
    """Add Mana to `actor` and record generation telemetry."""
    if amount <= 0.0:
        return
    actor.mana += amount
    actor.mana_generated += amount


def _cleanse_debuffs(actor: _CombatantState, amount: float) -> float:
    """Remove up to `amount` total debuff stacks from `actor` (highest stacks first)."""
    remaining = amount
    cleansed = 0.0
    if remaining <= 0.0:
        return 0.0
    debuffs = [
        ("burn", actor.burn),
        ("poison", actor.poison),
        ("bleed", actor.bleed),
        ("chill", actor.chill),
        ("blind", actor.blind),
        ("curse", actor.curse),
        ("insanity", actor.insanity),
    ]
    debuffs.sort(key=lambda pair: pair[1], reverse=True)
    for name, val in debuffs:
        if remaining <= 0.0 or val <= 0.0:
            continue
        removed = min(val, remaining)
        setattr(actor, name, val - removed)
        remaining -= removed
        cleansed += removed
    return cleansed


def _grant_random_buffs(actor: _CombatantState, count: float, rng: random.Random) -> None:
    """Grant `count` stacks of random Backpack Brawl buffs deterministically."""
    whole = int(count)
    frac = count - whole
    picks = whole + (1 if frac > 0.0 and rng.random() < frac else 0)
    for _ in range(picks):
        buff = rng.choice(_RANDOM_BUFF_POOL)
        if buff == "haste":
            _gain_haste(actor, 1.0)
        elif buff == "mana":
            _gain_mana(actor, 1.0)
        elif buff == "luck":
            actor.luck += 1.0
        elif buff == "empower":
            actor.empower += 1.0
        elif buff == "regen":
            actor.regen += 1.0
        elif buff == "thorns":
            actor.thorns += 1.0
        elif buff == "lifesteal":
            actor.lifesteal += 1.0
        elif buff == "resist":
            actor.resist += 1.0


def _inflict_random_debuffs(
    attacker: _CombatantState,
    defender: _CombatantState,
    count: float,
    rng: random.Random,
    t: float = 0.0,
    record_events: bool = False,
    events: list[CombatEvent] | None = None,
) -> None:
    """Inflict `count` stacks of random Backpack Brawl debuffs deterministically."""
    whole = int(count)
    frac = count - whole
    picks = whole + (1 if frac > 0.0 and rng.random() < frac else 0)
    ev_list = events if events is not None else []
    for _ in range(picks):
        debuff = rng.choice(_RANDOM_DEBUFF_POOL)
        _apply_debuff(attacker, defender, debuff, 1.0, rng, t, record_events, ev_list)


def _apply_damage(
    attacker: _CombatantState | None,
    defender: _CombatantState,
    amount: float,
    bypass_armor: bool = False,
) -> float:
    """Apply damage to `defender`, honoring Invulnerable, Seal suppression, and Curse."""
    if amount <= 0.0:
        return 0.0
    if attacker is not None and defender.invulnerable_remaining_s > 0.0:
        defender.invulnerable_blocked_dmg += amount
        return 0.0
    curse_mult = 1.0 + min(0.40, defender.curse * 0.02)
    dmg = amount * curse_mult
    if attacker is not None:
        if defender.damage_reduction_pct > 0.0:
            dmg *= 1.0 - min(0.50, defender.damage_reduction_pct)
        if defender.seal > 0.0:
            dmg *= 1.0 - min(MAX_SEAL_DMG_SUPPRESSION, defender.seal * SEAL_DMG_SUPPRESSION_PER_STACK)
        attacker.damage_dealt += dmg
    if not bypass_armor and defender.armor > 0.0:
        absorbed = min(defender.armor, dmg)
        defender.armor -= absorbed
        dmg -= absorbed
    if dmg > 0.0:
        defender.hp = max(0.0, defender.hp - dmg)
    return dmg


def _apply_heal(target: _CombatantState, amount: float) -> float:
    """Heal `target` up to max_hp, reduced by Curse stacks."""
    if amount <= 0.0 or target.hp <= 0.0:
        return 0.0
    curse_reduction = min(0.60, target.curse * 0.03)
    effective = amount * (1.0 - curse_reduction)
    before = target.hp
    target.hp = min(target.max_hp, target.hp + effective)
    return target.hp - before


def _apply_max_hp_gain(target: _CombatantState, amount: float) -> None:
    """Increase max_hp and current hp, reduced by Curse stacks."""
    if amount <= 0.0 or target.hp <= 0.0:
        return
    curse_reduction = min(0.60, target.curse * 0.01)
    effective = amount * (1.0 - curse_reduction)
    target.max_hp += effective
    target.hp += effective


def _apply_effect_bundle(
    actor: _CombatantState,
    target: _CombatantState,
    item: _ActiveItem,
    bundle: _EffectBundle,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
    *,
    extra_mult: float = 1.0,
) -> float:
    """Apply one `_EffectBundle` for `item`, returning Burn stacks inflicted (for aura tracking)."""
    if bundle.probability < 1.0 and rng.random() >= bundle.probability:
        return 0.0

    mult = extra_mult
    if bundle.per_empty_star:
        if item.empty_star_count <= 0:
            return 0.0
        mult *= float(item.empty_star_count)
    elif bundle.per_star_light:
        if item.star_light_count <= 0:
            return 0.0
        mult *= float(item.star_light_count)
    elif bundle.per_distinct_star_food:
        if item.distinct_star_food_count <= 0:
            return 0.0
        mult *= float(item.distinct_star_food_count)
    elif bundle.per_star:
        if item.star_target_count <= 0:
            return 0.0
        mult *= float(item.star_target_count)

    if mult <= 0.0:
        return 0.0

    burn_added = 0.0
    if bundle.damage > 0.0:
        _apply_damage(actor, target, bundle.damage * mult, bypass_armor=False)
    if bundle.armor > 0.0:
        actor.armor += bundle.armor * mult
    if bundle.heal > 0.0:
        healed = _apply_heal(actor, bundle.heal * mult)
        if record_events and healed > 0.0:
            events.append(
                CombatEvent(
                    time_s=round(t, 2),
                    actor=actor.name,
                    item_id=item.item_id,
                    kind="heal",
                    value=round(healed, 2),
                )
            )
    if bundle.max_hp > 0.0:
        _apply_max_hp_gain(actor, bundle.max_hp * mult)
    if bundle.stamina > 0.0:
        actor.stamina = min(actor.max_stamina, actor.stamina + bundle.stamina * mult)
    if bundle.mana > 0.0:
        _gain_mana(actor, bundle.mana * mult)
    if bundle.mana_steal > 0.0 and target.mana > 0.0:
        stolen = min(target.mana, bundle.mana_steal * mult)
        target.mana -= stolen
        _gain_mana(actor, stolen)
    if bundle.haste > 0.0:
        _gain_haste(actor, bundle.haste * mult)
    if bundle.chill > 0.0:
        _apply_debuff(actor, target, "chill", bundle.chill * mult, rng, t, record_events, events)
    if bundle.slow > 0.0:
        _apply_debuff(actor, target, "slow", bundle.slow * mult, rng, t, record_events, events)
    if bundle.luck > 0.0:
        actor.luck += bundle.luck * mult
    if bundle.blind > 0.0:
        _apply_debuff(actor, target, "blind", bundle.blind * mult, rng, t, record_events, events)
    if bundle.empower > 0.0:
        actor.empower += bundle.empower * mult
    if bundle.regen > 0.0:
        actor.regen += bundle.regen * mult
    if bundle.thorns > 0.0:
        actor.thorns += bundle.thorns * mult
        if item.bloom_remaining_s > 0.0 and item.bloom_active_on_thorns_effects:
            for b_th in item.bloom_active_on_thorns_effects:
                _apply_effect_bundle(actor, target, item, b_th, rng, t, record_events, events)
    if bundle.lifesteal > 0.0:
        actor.lifesteal += bundle.lifesteal * mult
    if bundle.poison > 0.0:
        _apply_debuff(actor, target, "poison", bundle.poison * mult, rng, t, record_events, events)
    if bundle.burn > 0.0:
        burn_added = _apply_debuff(actor, target, "burn", bundle.burn * mult, rng, t, record_events, events)
    if bundle.bleed > 0.0:
        _apply_debuff(actor, target, "bleed", bundle.bleed * mult, rng, t, record_events, events)
    if bundle.both_bleed > 0.0:
        _apply_debuff(actor, target, "bleed", bundle.both_bleed * mult, rng, t, record_events, events)
        actor.bleed += bundle.both_bleed * mult
    if bundle.curse > 0.0:
        _apply_debuff(actor, target, "curse", bundle.curse * mult, rng, t, record_events, events)
    if bundle.cleanse > 0.0:
        _cleanse_debuffs(actor, bundle.cleanse * mult)
    if bundle.random_buff > 0.0:
        _grant_random_buffs(actor, bundle.random_buff * mult, rng)
    if bundle.random_debuff > 0.0:
        _inflict_random_debuffs(actor, target, bundle.random_debuff * mult, rng, t, record_events, events)
    if bundle.steal_health > 0.0:
        stolen_hp = _apply_damage(actor, target, bundle.steal_health * mult, bypass_armor=True)
        if stolen_hp > 0.0:
            _apply_heal(actor, stolen_hp)
    if bundle.steal_stamina > 0.0 and target.stamina > 0.0:
        stolen_s = min(target.stamina, bundle.steal_stamina * mult)
        target.stamina -= stolen_s
        actor.stamina = min(actor.max_stamina, actor.stamina + stolen_s)
    if bundle.steal_empower > 0.0 and target.empower > 0.0:
        stolen_e = min(target.empower, bundle.steal_empower * mult)
        target.empower -= stolen_e
        actor.empower += stolen_e
    if bundle.remove_buff > 0.0:
        _remove_buffs(target, bundle.remove_buff * mult)
    if bundle.remove_max_hp > 0.0:
        removed_hp = bundle.remove_max_hp * mult
        target.max_hp = max(1.0, target.max_hp - removed_hp)
        target.hp = min(target.hp, target.max_hp)

    # Season 8 mechanics
    if bundle.resist > 0.0:
        actor.resist += bundle.resist * mult
    if bundle.seal > 0.0:
        _gain_seal(actor, item, bundle.seal * mult)
    if bundle.star_seal_buff > 0.0:
        for tgt_idx in item.star_target_indices:
            _gain_seal(actor, actor.items[tgt_idx], bundle.star_seal_buff)
    if bundle.stun_s > 0.0:
        _apply_stun(actor, target, bundle.stun_s * mult, rng, t, record_events, events)
    if bundle.disable_s > 0.0 and bundle.disable_count > 0:
        _apply_disable(actor, target, bundle.disable_count, bundle.disable_s * mult, rng, t, record_events, events)
    if bundle.static > 0.0:
        _gain_static(actor, target, item, bundle.static * mult, rng, t, record_events, events)
    if bundle.star_static_buff > 0.0:
        for tgt_idx in item.star_target_indices:
            _gain_static(actor, target, actor.items[tgt_idx], bundle.star_static_buff, rng, t, record_events, events)
    if bundle.insanity > 0.0:
        _apply_debuff(actor, target, "insanity", bundle.insanity * mult, rng, t, record_events, events)
    if bundle.self_insanity > 0.0:
        actor.insanity += bundle.self_insanity * mult
    if bundle.dodge > 0.0:
        actor.dodge += bundle.dodge * mult
    if bundle.invulnerable_s > 0.0:
        actor.invulnerable_remaining_s = max(actor.invulnerable_remaining_s, bundle.invulnerable_s * mult)
        if record_events:
            events.append(
                CombatEvent(
                    time_s=round(t, 2),
                    actor=actor.name,
                    item_id=item.item_id,
                    kind="invulnerable",
                    value=round(bundle.invulnerable_s * mult, 2),
                )
            )
    if bundle.soul > 0:
        _trap_soul(actor, target, item, round(bundle.soul * mult), rng, t, record_events, events)
    if bundle.bloom_s > 0.0:
        _trigger_bloom(actor, item, bundle.bloom_s, t, record_events, events)
    if bundle.activate_bleed and target.bleed > 0.0:
        _apply_damage(actor, target, target.bleed, bypass_armor=True)
    if bundle.activate_burn and target.burn > 0.0:
        _apply_damage(actor, target, target.burn, bypass_armor=False)
    if bundle.activate_regen and actor.regen > 0.0:
        _apply_heal(actor, actor.regen)
    if bundle.double_bleed and target.bleed > 0.0:
        target.bleed *= 2.0
    if bundle.bleed_interval_s > 0.0:
        actor.opponent_bleed_interval_s = min(actor.opponent_bleed_interval_s, bundle.bleed_interval_s)

    # Self scaling growth (capped gently to avoid runaway numbers over 60s).
    if bundle.self_damage_growth > 0.0:
        item.bonus_damage = min(60.0, item.bonus_damage + bundle.self_damage_growth * mult)
    if bundle.self_crit_chance_growth > 0.0:
        item.bonus_crit_chance = min(0.80, item.bonus_crit_chance + bundle.self_crit_chance_growth * mult)
    if bundle.self_crit_damage_growth > 0.0:
        item.bonus_crit_damage = min(3.0, item.bonus_crit_damage + bundle.self_crit_damage_growth * mult)
    if bundle.self_speed_growth > 0.0:
        item.bonus_speed_mult = min(1.0, item.bonus_speed_mult + bundle.self_speed_growth * mult)

    # Buffs directed at adjacent Star targets.
    if (
        bundle.star_damage_buff > 0.0
        or bundle.star_speed_buff > 0.0
        or bundle.star_crit_chance_buff > 0.0
        or bundle.star_crit_damage_buff > 0.0
        or bundle.star_accuracy_buff > 0.0
    ):
        for tgt_idx in item.star_target_indices:
            tgt_item = actor.items[tgt_idx]
            if bundle.star_damage_buff > 0.0:
                tgt_item.bonus_damage = min(60.0, tgt_item.bonus_damage + bundle.star_damage_buff)
            if bundle.star_speed_buff > 0.0:
                tgt_item.bonus_speed_mult = min(1.0, tgt_item.bonus_speed_mult + bundle.star_speed_buff)
            if bundle.star_crit_chance_buff > 0.0:
                tgt_item.bonus_crit_chance = min(0.80, tgt_item.bonus_crit_chance + bundle.star_crit_chance_buff)
            if bundle.star_crit_damage_buff > 0.0:
                tgt_item.bonus_crit_damage = min(3.0, tgt_item.bonus_crit_damage + bundle.star_crit_damage_buff)
            if bundle.star_accuracy_buff > 0.0:
                tgt_item.bonus_accuracy = min(0.60, tgt_item.bonus_accuracy + bundle.star_accuracy_buff)

    return burn_added


def _make_bag_proxy_item(bag: _ActiveBag) -> _ActiveItem:
    """Create a lightweight proxy `_ActiveItem` for firing Bag start/phase triggers."""
    return _ActiveItem(
        item_id=bag.item_id,
        cooldown=1.0,
        cd_progress=0.0,
        stamina_cost=0.0,
        damage_min=0.0,
        damage_max=0.0,
        accuracy=1.0,
        crit_chance=0.0,
        crit_damage=0.5,
        armor_gain=0.0,
        thorns_gain=0.0,
        heal_amount=0.0,
        poison_apply=0.0,
        burn_apply=0.0,
        curse_apply=0.0,
        bleed_apply=0.0,
        lifesteal_gain=0.0,
        is_weapon=False,
        star_target_indices=bag.inside_item_indices,
        star_target_count=len(bag.inside_item_indices),
    )


def _apply_time_phase(
    actor: _CombatantState,
    target: _CombatantState,
    phase: str,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
) -> None:
    """Apply all item and placed-Bag triggers bound to time-of-day `phase`."""
    for item in actor.items:
        for phases, bundle in item.phase_effects:
            if phase in phases:
                _apply_effect_bundle(actor, target, item, bundle, rng, t, record_events, events)
    for bag in actor.bags:
        if not bag.spec.phase_effects:
            continue
        proxy = _make_bag_proxy_item(bag)
        for phases, bundle in bag.spec.phase_effects:
            if phase in phases:
                _apply_effect_bundle(actor, target, proxy, bundle, rng, t, record_events, events)


def _apply_start_of_combat(
    actor: _CombatantState,
    target: _CombatantState,
    rng: random.Random,
    record_events: bool,
    events: list[CombatEvent],
) -> None:
    """Apply Start-of-Dawn / Start-of-Combat passive item and Bag abilities at t = 0."""
    # Aggregate passive hero-level properties (Light count, Damage/Stun reduction, Stamina Sack).
    for bag in actor.bags:
        if bag.spec.max_stamina_bonus > 0.0:
            actor.max_stamina += bag.spec.max_stamina_bonus
            actor.stamina += bag.spec.max_stamina_bonus
        if bag.spec.start_effects:
            proxy = _make_bag_proxy_item(bag)
            for bundle in bag.spec.start_effects:
                _apply_effect_bundle(actor, target, proxy, bundle, rng, 0.0, record_events, events)

    for item in actor.items:
        if item.light_value > 0:
            actor.light_count += item.light_value
        if item.damage_reduction_pct > 0.0:
            actor.damage_reduction_pct = min(0.50, actor.damage_reduction_pct + item.damage_reduction_pct)
        if item.stun_reduction_pct > 0.0:
            actor.stun_reduction_pct = min(0.80, actor.stun_reduction_pct + item.stun_reduction_pct)
        for bundle in item.start_effects:
            _apply_effect_bundle(actor, target, item, bundle, rng, 0.0, record_events, events)

    _apply_time_phase(actor, target, "dawn", rng, 0.0, record_events, events)


def _check_hp_thresholds(
    actor: _CombatantState,
    target: _CombatantState,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
) -> None:
    """Trigger one-shot HP-threshold abilities (Maximus Seal bursts, Berserker Sack, etc.)."""
    if actor.hp <= 0.0 or target.hp <= 0.0:
        return
    hp_ratio = actor.hp / max(1.0, actor.max_hp)
    for item in actor.items:
        if item.hp_threshold_fired or not item.hp_threshold_effects:
            continue
        if item.trigger_hp_below > 0.0 and hp_ratio <= item.trigger_hp_below:
            item.hp_threshold_fired = True
            seals_consumed = 0.0
            if item.hp_threshold_consumes_seal:
                seals_consumed = item.seal_stacks if item.seal_stacks > 0.0 else actor.seal
                if item.seal_stacks > 0.0:
                    actor.seal = max(0.0, actor.seal - item.seal_stacks)
                    item.seal_stacks = 0.0
                else:
                    actor.seal = 0.0
                if record_events and seals_consumed > 0.0:
                    events.append(
                        CombatEvent(
                            time_s=round(t, 2),
                            actor=actor.name,
                            item_id=item.item_id,
                            kind="seal_burst",
                            value=round(seals_consumed, 2),
                        )
                    )
            for bundle in item.hp_threshold_effects:
                if bundle.per_seal:
                    if seals_consumed <= 0.0:
                        continue
                    _apply_effect_bundle(
                        actor, target, item, bundle, rng, t, record_events, events, extra_mult=seals_consumed
                    )
                else:
                    _apply_effect_bundle(actor, target, item, bundle, rng, t, record_events, events)

    for bag in actor.bags:
        if bag.hp_threshold_triggered or bag.spec.hp_threshold_pct <= 0.0:
            continue
        if hp_ratio <= bag.spec.hp_threshold_pct:
            bag.hp_threshold_triggered = True
            if bag.spec.invuln_s_per_item_inside > 0.0 and bag.inside_item_indices:
                dur = bag.spec.invuln_s_per_item_inside * float(len(bag.inside_item_indices))
                actor.invulnerable_remaining_s = max(actor.invulnerable_remaining_s, dur)
                if record_events:
                    events.append(
                        CombatEvent(
                            time_s=round(t, 2),
                            actor=actor.name,
                            item_id=bag.item_id,
                            kind="invulnerable",
                            value=round(dur, 2),
                        )
                    )


def _item_speed_factor(actor: _CombatantState, target: _CombatantState, item: _ActiveItem) -> float:
    """Compute effective per-tick cooldown speed multiplier for `item`."""
    # Haste speeds up (+1%/stack), Chill/Slow slows down (1/(1+0.01*chill)) unless immune.
    if actor.haste > 0.0:
        base_speed = min(MAX_HASTE_SPEED_MULT, 1.0 + 0.01 * actor.haste)
    elif actor.chill > 0.0 and not item.immune_to_chill:
        base_speed = max(MIN_CHILL_SPEED_MULT, 1.0 / (1.0 + 0.01 * actor.chill))
    else:
        base_speed = 1.0

    extra = item.bonus_speed_mult
    if item.burn_aura_rate > 0.0 and target.burn > 0.0:
        extra += min(1.0, item.burn_aura_rate * target.burn)
    if item.speed_per_insanity > 0.0:
        total_ins = actor.insanity + target.insanity
        if total_ins > 0.0:
            extra += min(1.0, item.speed_per_insanity * total_ins)
    if item.bloom_remaining_s > 0.0:
        extra += item.bloom_active_speed_bonus if item.bloom_active_speed_bonus > 0.0 else BLOOM_DEFAULT_SPEED_BONUS
    return min(MAX_HASTE_SPEED_MULT, base_speed * (1.0 + extra))


def _can_trigger_gated_item(actor: _CombatantState, item: _ActiveItem) -> bool:
    """Check single-use potion conditions (HP below threshold, out of stamina, low mana)."""
    if item.max_triggers > 0 and item.triggers_used >= item.max_triggers:
        return False
    if item.trigger_hp_below > 0.0 or item.trigger_out_of_stamina or item.trigger_low_mana:
        hp_ok = item.trigger_hp_below > 0.0 and (actor.hp / max(1.0, actor.max_hp)) <= item.trigger_hp_below
        stam_ok = item.trigger_out_of_stamina and actor.stamina < 0.8
        mana_ok = item.trigger_low_mana and actor.mana < 2.0
        return hp_ok or stam_ok or mana_ok
    return True


def _trigger_item(
    actor: _CombatantState,
    target: _CombatantState,
    item: _ActiveItem,
    rng: random.Random,
    t: float,
    record_events: bool,
    events: list[CombatEvent],
    current_phase: str = "dawn",
) -> None:
    """Execute one item activation, including Dodge, Luck/Crit, Mana spend, Season 8 hooks, and Star listeners."""
    hit_landed = True
    is_crit = False
    burn_inflicted_here = 0.0

    # Offensive hit
    if item.damage_max > 0.0:
        insanity_acc_pen = min(
            MAX_INSANITY_ACCURACY_PENALTY,
            INSANITY_ACCURACY_PENALTY_PER_STACK * actor.insanity,
        )
        eff_accuracy = max(
            0.05,
            min(
                1.0,
                item.accuracy
                + item.bonus_accuracy
                + LUCK_ACCURACY_PER_STACK * actor.luck
                + item.accuracy_per_target_bleed * target.bleed
                - BLIND_ACCURACY_PER_STACK * actor.blind
                - insanity_acc_pen,
            ),
        )
        if rng.random() <= eff_accuracy:
            # Season 8 Dodge check: consumes 1 Dodge stack on target to evade hit completely.
            if target.dodge >= 1.0:
                target.dodge -= 1.0
                target.dodges_triggered += 1
                hit_landed = False
                if record_events:
                    events.append(
                        CombatEvent(
                            time_s=round(t, 2),
                            actor=target.name,
                            item_id=item.item_id,
                            kind="dodge",
                            value=1.0,
                        )
                    )
            else:
                low = min(item.damage_min, item.damage_max)
                high = max(item.damage_min, item.damage_max)
                raw = rng.uniform(low, high)
                # Empower (+1 dmg per stack) + per-Burn + per-Soul + accumulated growth.
                raw += actor.empower + item.bonus_damage
                if item.damage_per_target_burn > 0.0 and target.burn > 0.0:
                    raw += item.damage_per_target_burn * target.burn
                if item.damage_per_soul > 0.0 and item.souls_trapped > 0:
                    raw += item.damage_per_soul * float(item.souls_trapped)

                bloom_cc = item.bloom_active_crit_chance if item.bloom_remaining_s > 0.0 else 0.0
                ins_cc = item.crit_chance_per_insanity * (actor.insanity + target.insanity)
                eff_crit_chance = max(
                    0.0,
                    min(
                        1.0,
                        item.crit_chance
                        + item.bonus_crit_chance
                        + bloom_cc
                        + ins_cc
                        + LUCK_CRIT_CHANCE_PER_STACK * actor.luck
                        - CURSE_CRIT_REDUCTION_PER_STACK * actor.curse
                        + item.crit_chance_per_target_chill * target.chill
                        + item.crit_chance_per_target_bleed * target.bleed
                        + item.crit_chance_per_actor_luck * actor.luck,
                    ),
                )
                is_crit = rng.random() < eff_crit_chance
                if is_crit:
                    crit_mult = (
                        1.0
                        + max(item.crit_damage, actor.crit_damage_bonus)
                        + item.bonus_crit_damage
                        + BLEED_CRIT_DAMAGE_PER_STACK * target.bleed
                        + item.crit_damage_per_target_chill * target.chill
                    )
                    raw *= crit_mult

                # Defensive "When hit" block / reactive procs on target (e.g. Wooden Buckler, Electric Crown, Bramblethorn).
                blocked_amt = 0.0
                for def_item in target.items:
                    for def_b in def_item.on_hit_taken_effects:
                        if def_b.block_damage > 0.0:
                            if def_b.probability >= 1.0 or rng.random() < def_b.probability:
                                blocked_amt += def_b.block_damage
                        else:
                            _apply_effect_bundle(target, actor, def_item, def_b, rng, t, record_events, events)
                    if is_crit and def_item.on_crit_taken_effects:
                        for def_cb in def_item.on_crit_taken_effects:
                            _apply_effect_bundle(target, actor, def_item, def_cb, rng, t, record_events, events)
                if blocked_amt > 0.0:
                    raw = max(0.0, raw - blocked_amt)

                hp_dmg = _apply_damage(actor, target, raw, bypass_armor=False)
                if record_events:
                    events.append(
                        CombatEvent(
                            time_s=round(t, 2),
                            actor=actor.name,
                            item_id=item.item_id,
                            kind="crit" if is_crit else "hit",
                            value=round(raw, 2),
                            detail=f"hp_dmg={hp_dmg:.1f}",
                        )
                    )
                if actor.lifesteal > 0.0 and raw > 0.0 and target.invulnerable_remaining_s <= 0.0:
                    _apply_heal(actor, min(raw, actor.lifesteal))
                if item.is_weapon and target.thorns > 0.0:
                    thorns_dmg = target.thorns + (1.0 if is_crit else 0.0)
                    _apply_damage(target, actor, thorns_dmg, bypass_armor=False)
        else:
            hit_landed = False
            if record_events:
                events.append(
                    CombatEvent(
                        time_s=round(t, 2),
                        actor=actor.name,
                        item_id=item.item_id,
                        kind="miss",
                        value=0.0,
                    )
                )

    # Direct item stats (synthetic items or non-wiki fallback)
    if item.armor_gain > 0.0:
        actor.armor += item.armor_gain
    if item.thorns_gain > 0.0:
        actor.thorns += item.thorns_gain
    if item.heal_amount > 0.0:
        healed = _apply_heal(actor, item.heal_amount)
        if record_events and healed > 0.0:
            events.append(
                CombatEvent(
                    time_s=round(t, 2),
                    actor=actor.name,
                    item_id=item.item_id,
                    kind="heal",
                    value=round(healed, 2),
                )
            )
    if item.lifesteal_gain > 0.0:
        actor.lifesteal += item.lifesteal_gain
    if item.mana_gain > 0.0:
        _gain_mana(actor, item.mana_gain)
    if item.mana_steal > 0.0 and target.mana > 0.0:
        stolen = min(target.mana, item.mana_steal)
        target.mana -= stolen
        _gain_mana(actor, stolen)
    if item.haste_gain > 0.0:
        _gain_haste(actor, item.haste_gain)
    if item.luck_gain > 0.0:
        actor.luck += item.luck_gain
    if item.empower_gain > 0.0:
        actor.empower += item.empower_gain
    if item.regen_gain > 0.0:
        actor.regen += item.regen_gain
    if item.stamina_gain > 0.0:
        actor.stamina = min(actor.max_stamina, actor.stamina + item.stamina_gain)
    if item.max_hp_gain > 0.0:
        _apply_max_hp_gain(actor, item.max_hp_gain)
    if item.cleanse_amount > 0.0:
        _cleanse_debuffs(actor, item.cleanse_amount)

    # Bag inside-activation hooks (e.g. Warrior Backpack, Wizard's Pouch, Recharge Rucksack, Bag of Lost Souls).
    for bag_b in item.bag_on_activate_effects:
        burn_inflicted_here += _apply_effect_bundle(actor, target, item, bag_b, rng, t, record_events, events)

    # On-attack Mana-powered bonus effect (fires even if weapon attack misses/is dodged).
    if (
        item.mana_spend_on_attack
        and item.mana_cost > 0.0
        and item.mana_spend_effect is not None
        and actor.mana + 1e-9 >= item.mana_cost
    ):
        actor.mana = max(0.0, actor.mana - item.mana_cost)
        actor.mana_spent += item.mana_cost
        burn_inflicted_here += _apply_effect_bundle(
            actor, target, item, item.mana_spend_effect, rng, t, record_events, events
        )
        if record_events:
            events.append(
                CombatEvent(
                    time_s=round(t, 2),
                    actor=actor.name,
                    item_id=item.item_id,
                    kind="mana_spend",
                    value=round(item.mana_cost, 2),
                )
            )

    # Debuffs applied on trigger (for weapons, require hit_landed)
    if hit_landed:
        if item.poison_apply > 0.0:
            _apply_debuff(actor, target, "poison", item.poison_apply, rng, t, record_events, events)
        if item.burn_apply > 0.0:
            burn_inflicted_here += _apply_debuff(actor, target, "burn", item.burn_apply, rng, t, record_events, events)
        if item.bleed_apply > 0.0:
            _apply_debuff(actor, target, "bleed", item.bleed_apply, rng, t, record_events, events)
        if item.curse_apply > 0.0:
            _apply_debuff(actor, target, "curse", item.curse_apply, rng, t, record_events, events)
        if item.chill_apply > 0.0:
            _apply_debuff(actor, target, "chill", item.chill_apply, rng, t, record_events, events)
        if item.blind_apply > 0.0:
            _apply_debuff(actor, target, "blind", item.blind_apply, rng, t, record_events, events)

        # Structured active effects
        for bundle in item.active_effects:
            burn_inflicted_here += _apply_effect_bundle(
                actor, target, item, bundle, rng, t, record_events, events
            )

        # During-phase on-hit bonus effects (e.g. Apophian Saif inflicts 3 Slow on hit during Dusk/Night)
        if item.during_phase_effects:
            for phases, dp_bundle in item.during_phase_effects:
                if current_phase in phases and dp_bundle.self_speed_growth <= 0.0:
                    burn_inflicted_here += _apply_effect_bundle(
                        actor, target, item, dp_bundle, rng, t, record_events, events
                    )

        # Bag inside-hit hooks (e.g. Pumpkin Patch, Bloody Backpack, Ranger's Satchel, Bag of Bargains)
        for bag_hb in item.bag_on_hit_effects:
            burn_inflicted_here += _apply_effect_bundle(actor, target, item, bag_hb, rng, t, record_events, events)

        # On-hit Mana-powered bonus effect
        if (
            not item.mana_spend_on_attack
            and item.mana_cost > 0.0
            and item.mana_spend_effect is not None
            and actor.mana + 1e-9 >= item.mana_cost
        ):
            actor.mana = max(0.0, actor.mana - item.mana_cost)
            actor.mana_spent += item.mana_cost
            burn_inflicted_here += _apply_effect_bundle(
                actor, target, item, item.mana_spend_effect, rng, t, record_events, events
            )
            if record_events:
                events.append(
                    CombatEvent(
                        time_s=round(t, 2),
                        actor=actor.name,
                        item_id=item.item_id,
                        kind="mana_spend",
                        value=round(item.mana_cost, 2),
                    )
                )

        # Luck-powered bonus effect (e.g. Karmic Essence)
        if item.luck_cost > 0.0 and item.luck_spend_effect is not None and actor.luck + 1e-9 >= item.luck_cost:
            actor.luck = max(0.0, actor.luck - item.luck_cost)
            burn_inflicted_here += _apply_effect_bundle(
                actor, target, item, item.luck_spend_effect, rng, t, record_events, events
            )

        # On-critical-hit effects (item + Bloom-active crit + Bag inside-crit hooks like Retiarius Net)
        if is_crit:
            for bundle in item.crit_effects:
                burn_inflicted_here += _apply_effect_bundle(
                    actor, target, item, bundle, rng, t, record_events, events
                )
            if item.bloom_remaining_s > 0.0 and item.bloom_active_crit_effects:
                for b_cr in item.bloom_active_crit_effects:
                    burn_inflicted_here += _apply_effect_bundle(
                        actor, target, item, b_cr, rng, t, record_events, events
                    )
            for bag_cb in item.bag_on_crit_effects:
                burn_inflicted_here += _apply_effect_bundle(
                    actor, target, item, bag_cb, rng, t, record_events, events
                )

    # Notify adjacent Star listeners (Essences, Conflagration Staff, Cyclone Gem, Wildfire Essence).
    if item.star_listeners and target.hp > 0.0 and actor.hp > 0.0:
        for watcher_idx in item.star_listeners:
            watcher = actor.items[watcher_idx]
            for bundle in watcher.star_trigger_effects:
                _apply_effect_bundle(actor, target, watcher, bundle, rng, t, record_events, events)
            if watcher.haste_per_star_burn_10 > 0.0 and burn_inflicted_here > 0.0:
                watcher.star_burn_accum += burn_inflicted_here
                while watcher.star_burn_accum >= 10.0:
                    watcher.star_burn_accum -= 10.0
                    _gain_haste(actor, watcher.haste_per_star_burn_10)


def _process_status_tick(
    actor: _CombatantState,
    opponent: _CombatantState,
    rng: random.Random | None = None,
    t: float = 0.0,
    record_events: bool = False,
    events: list[CombatEvent] | None = None,
) -> None:
    """Process 2.0s Regen, Poison, and Season 8 Insanity madness ticks on `actor`."""
    if actor.regen > 0.0:
        _apply_heal(actor, actor.regen)
    if actor.poison > 0.0:
        _apply_damage(opponent, actor, actor.poison, bypass_armor=True)
    if actor.insanity > 0.0:
        _apply_damage(opponent, actor, actor.insanity * INSANITY_TICK_DMG_PER_STACK, bypass_armor=True)
        if actor.insanity >= INSANITY_DEBUFF_PROC_THRESHOLD and rng is not None:
            _inflict_random_debuffs(opponent, actor, 1.0, rng, t, record_events, events)
        actor.insanity = max(0.0, actor.insanity - 1.0)


def _process_burn_tick(
    actor: _CombatantState,
    opponent: _CombatantState,
) -> None:
    """Process 1.0s Burn tick (wiki: deals 1 dmg per stack, decays by 1 every 1s)."""
    if actor.burn > 0.0:
        _apply_damage(opponent, actor, actor.burn, bypass_armor=False)
        actor.burn = max(0.0, actor.burn - 1.0)


def _process_bleed_tick(
    actor: _CombatantState,
    opponent: _CombatantState,
) -> None:
    """Process Bleed tick (wiki: deals 1 dmg per stack ignoring armor every 3s, or faster with Blood Moon Berry)."""
    if actor.bleed > 0.0:
        _apply_damage(opponent, actor, actor.bleed, bypass_armor=True)


def simulate_combat(
    player_grid: GridState,
    opponent_grid: GridState,
    catalog: Catalog,
    *,
    player_hero: Any | None = None,
    opponent_hero: Any | None = None,
    round_num: int = 1,
    seed: int = 0,
    dt: float = DEFAULT_DT,
    max_seconds: float = MAX_COMBAT_SECONDS,
    fatigue_start_s: float = FATIGUE_START_SECONDS,
    record_events: bool = False,
    player_hp_override: float | None = None,
    opponent_hp_override: float | None = None,
    player_armor_override: float | None = None,
    opponent_armor_override: float | None = None,
) -> CombatResult:
    """Run a deterministic tick-based combat simulation between two boards."""
    p_rng = random.Random(seed)
    o_rng = random.Random((seed * 2654435761 + 1) & 0xFFFFFFFF)

    p_hp, p_armor, p_stam, p_regen, p_crit = _extract_hero_stats(player_hero, round_num)
    o_hp, o_armor, o_stam, o_regen, o_crit = _extract_hero_stats(opponent_hero, round_num)

    if player_hp_override is not None:
        p_hp = player_hp_override
    if opponent_hp_override is not None:
        o_hp = opponent_hp_override
    if player_armor_override is not None:
        p_armor = player_armor_override
    if opponent_armor_override is not None:
        o_armor = opponent_armor_override

    p_items, p_bags, p_stars = _compile_board_full(player_grid, catalog)
    o_items, o_bags, o_stars = _compile_board_full(opponent_grid, catalog)

    player = _CombatantState(
        name="player",
        max_hp=p_hp,
        hp=p_hp,
        armor=p_armor,
        max_stamina=p_stam,
        stamina=p_stam,
        stamina_regen=p_regen,
        crit_damage_bonus=p_crit,
        items=p_items,
        bags=p_bags,
        star_hits=p_stars,
    )
    opponent = _CombatantState(
        name="opponent",
        max_hp=o_hp,
        hp=o_hp,
        armor=o_armor,
        max_stamina=o_stam,
        stamina=o_stam,
        stamina_regen=o_regen,
        crit_damage_bonus=o_crit,
        items=o_items,
        bags=o_bags,
        star_hits=o_stars,
    )

    events: list[CombatEvent] = []
    phases_reached: list[str] = ["dawn"]
    current_phase = "dawn"
    # Apply Start-of-Dawn / Start-of-Combat passive triggers at t = 0.
    _apply_start_of_combat(player, opponent, p_rng, record_events, events)
    _apply_start_of_combat(opponent, player, o_rng, record_events, events)

    p_active = [it for it in p_items if not it.is_passive_only]
    o_active = [it for it in o_items if not it.is_passive_only]
    combatants = ((player, opponent, p_active, p_rng), (opponent, player, o_active, o_rng))

    has_delay_items = any(it.after_delay_effects for it in p_items) or any(it.after_delay_effects for it in o_items)
    has_hp_thresh = (
        any(it.hp_threshold_effects for it in p_items)
        or any(it.hp_threshold_effects for it in o_items)
        or any(b.spec.hp_threshold_pct > 0.0 for b in p_bags)
        or any(b.spec.hp_threshold_pct > 0.0 for b in o_bags)
    )

    # Upcoming time-of-day transitions (Day, Dusk, Night).
    phase_schedule: tuple[tuple[float, str], ...] = (
        (TIME_PHASE_DAY_S, "day"),
        (TIME_PHASE_DUSK_S, "dusk"),
        (TIME_PHASE_NIGHT_S, "night"),
    )
    next_phase_idx = 0

    t = 0.0
    next_status_s = STATUS_TICK_INTERVAL
    next_burn_s = BURN_TICK_INTERVAL
    next_p_bleed_s = BLEED_TICK_INTERVAL
    next_o_bleed_s = BLEED_TICK_INTERVAL
    next_fatigue_s = fatigue_start_s + 1.0
    fatigue_tick = 0
    fatigue_total = 0.0
    eps = 1e-9

    while t < max_seconds - eps and player.hp > 0.0 and opponent.hp > 0.0:
        t += dt

        # Advance Season 8 time-of-day phases (Day, Dusk, Night).
        while next_phase_idx < len(phase_schedule) and t + eps >= phase_schedule[next_phase_idx][0]:
            current_phase = phase_schedule[next_phase_idx][1]
            phases_reached.append(current_phase)
            if record_events:
                events.append(
                    CombatEvent(
                        time_s=round(t, 2),
                        actor="world",
                        item_id=current_phase,
                        kind="time_phase",
                        value=0.0,
                        detail=current_phase,
                    )
                )
            _apply_time_phase(player, opponent, current_phase, p_rng, t, record_events, events)
            _apply_time_phase(opponent, player, current_phase, o_rng, t, record_events, events)
            next_phase_idx += 1

        if player.hp <= 0.0 or opponent.hp <= 0.0:
            break

        # Fire one-shot "After Xs" delayed triggers (e.g. Cyclone Gem, Scroll of Air, Shinobi Nutmeg).
        if has_delay_items:
            for actor, target, _, actor_rng in combatants:
                for item in actor.items:
                    if not item.after_delay_effects:
                        continue
                    for bit_idx, (delay_s, bundle) in enumerate(item.after_delay_effects):
                        bit = 1 << bit_idx
                        if not (item.after_delay_fired & bit) and t + eps >= delay_s:
                            item.after_delay_fired |= bit
                            _apply_effect_bundle(actor, target, item, bundle, actor_rng, t, record_events, events)

        # Decrement Invulnerability and Stun timers.
        if player.invulnerable_remaining_s > 0.0:
            player.invulnerable_remaining_s = max(0.0, player.invulnerable_remaining_s - dt)
        if opponent.invulnerable_remaining_s > 0.0:
            opponent.invulnerable_remaining_s = max(0.0, opponent.invulnerable_remaining_s - dt)

        # Continuous stamina regeneration
        player.stamina = min(player.max_stamina, player.stamina + player.stamina_regen * dt)
        opponent.stamina = min(opponent.max_stamina, opponent.stamina + opponent.stamina_regen * dt)

        # Advance cooldowns (modulated by Haste/Chill/Stun/Disable/Bloom/Insanity/Phase auras) and trigger ready items
        for actor, target, active_items, actor_rng in combatants:
            if actor.hp <= 0.0 or target.hp <= 0.0:
                break

            # Decrement per-item Bloom & Disable timers.
            for item in actor.items:
                if item.bloom_remaining_s > 0.0:
                    item.bloom_remaining_s = max(0.0, item.bloom_remaining_s - dt)
                if item.disabled_remaining_s > 0.0:
                    item.disabled_remaining_s = max(0.0, item.disabled_remaining_s - dt)

            # Stun freezes all item cooldowns on `actor`.
            if actor.stun_remaining_s > 0.0:
                actor.stun_remaining_s = max(0.0, actor.stun_remaining_s - dt)
                continue

            a_haste = actor.haste
            a_chill = actor.chill
            if a_haste > 0.0:
                actor_speed = min(MAX_HASTE_SPEED_MULT, 1.0 + 0.01 * a_haste)
            elif a_chill > 0.0:
                actor_speed = max(MIN_CHILL_SPEED_MULT, 1.0 / (1.0 + 0.01 * a_chill))
            else:
                actor_speed = 1.0
            t_burn = target.burn
            total_ins = actor.insanity + target.insanity

            for item in active_items:
                if item.max_triggers > 0 and item.triggers_used >= item.max_triggers:
                    continue
                if item.disabled_remaining_s > 0.0:
                    continue
                base_spd = 1.0 if (a_chill > 0.0 and item.immune_to_chill and a_haste <= 0.0) else actor_speed
                extra_spd = item.bonus_speed_mult
                if item.burn_aura_rate > 0.0 and t_burn > 0.0:
                    extra_spd += min(1.0, item.burn_aura_rate * t_burn)
                if item.speed_per_insanity > 0.0 and total_ins > 0.0:
                    extra_spd += min(1.0, item.speed_per_insanity * total_ins)
                if item.bloom_remaining_s > 0.0:
                    extra_spd += (
                        item.bloom_active_speed_bonus
                        if item.bloom_active_speed_bonus > 0.0
                        else BLOOM_DEFAULT_SPEED_BONUS
                    )
                if item.during_phase_effects:
                    for phases, dp_bundle in item.during_phase_effects:
                        if current_phase in phases and dp_bundle.self_speed_growth > 0.0:
                            extra_spd += dp_bundle.self_speed_growth
                spd = base_spd if extra_spd == 0.0 else min(MAX_HASTE_SPEED_MULT, base_spd * (1.0 + extra_spd))

                item.cd_progress += dt * spd
                if item.cd_progress + eps < item.cooldown:
                    continue
                if item.max_triggers > 0 and not _can_trigger_gated_item(actor, item):
                    # Hold ready until potion condition is met.
                    item.cd_progress = item.cooldown
                    continue
                if item.stamina_cost > 0.0 and actor.stamina + eps < item.stamina_cost:
                    actor.stamina_starved_ticks += 1
                    # Keep item primed to re-check on next tick.
                    item.cd_progress = item.cooldown
                    continue
                if item.stamina_cost > 0.0:
                    actor.stamina = max(0.0, actor.stamina - item.stamina_cost)
                _trigger_item(actor, target, item, actor_rng, t, record_events, events, current_phase=current_phase)
                item.triggers_used += 1
                item.cd_progress = max(0.0, item.cd_progress - item.cooldown)
                if target.hp <= 0.0 or actor.hp <= 0.0:
                    break

        if player.hp <= 0.0 or opponent.hp <= 0.0:
            break

        # Check HP-threshold triggers (Maximus Seal bursts, Berserker Sack invulnerability, etc.)
        if has_hp_thresh:
            _check_hp_thresholds(player, opponent, p_rng, t, record_events, events)
            _check_hp_thresholds(opponent, player, o_rng, t, record_events, events)
            if player.hp <= 0.0 or opponent.hp <= 0.0:
                break

        # Burn ticks every 1.0s (wiki-accurate)
        if t + eps >= next_burn_s:
            _process_burn_tick(player, opponent)
            _process_burn_tick(opponent, player)
            next_burn_s += BURN_TICK_INTERVAL

        if player.hp <= 0.0 or opponent.hp <= 0.0:
            break

        # Regen, Poison, and Insanity tick every 2.0s
        if t + eps >= next_status_s:
            _process_status_tick(player, opponent, o_rng, t, record_events, events)
            _process_status_tick(opponent, player, p_rng, t, record_events, events)
            next_status_s += STATUS_TICK_INTERVAL

        if player.hp <= 0.0 or opponent.hp <= 0.0:
            break

        # Bleed ticks (default every 3.0s, or faster via Dusk/Night Blood Moon Berry)
        if t + eps >= next_p_bleed_s:
            _process_bleed_tick(player, opponent)
            next_p_bleed_s += opponent.opponent_bleed_interval_s
        if t + eps >= next_o_bleed_s:
            _process_bleed_tick(opponent, player)
            next_o_bleed_s += player.opponent_bleed_interval_s

        if player.hp <= 0.0 or opponent.hp <= 0.0:
            break

        # Fatigue ramp after 30s
        if t + eps >= next_fatigue_s:
            fatigue_tick += 1
            fatigue_dmg = float(fatigue_tick) * 1.5
            _apply_damage(None, player, fatigue_dmg, bypass_armor=True)
            _apply_damage(None, opponent, fatigue_dmg, bypass_armor=True)
            fatigue_total += fatigue_dmg
            if record_events:
                events.append(
                    CombatEvent(
                        time_s=round(t, 2),
                        actor="fatigue",
                        item_id="fatigue",
                        kind="fatigue",
                        value=round(fatigue_dmg, 2),
                    )
                )
            next_fatigue_s += 1.0

    # Determine winner
    if player.hp > 0.0 and opponent.hp <= 0.0:
        won = True
    elif opponent.hp > 0.0 and player.hp <= 0.0:
        won = False
    else:
        p_ratio = player.hp / max(1.0, player.max_hp)
        o_ratio = opponent.hp / max(1.0, opponent.max_hp)
        if abs(p_ratio - o_ratio) > 1e-6:
            won = p_ratio > o_ratio
        else:
            won = player.damage_dealt >= opponent.damage_dealt

    return CombatResult(
        won=won,
        duration_s=round(t, 2),
        player_hp_remaining=round(player.hp, 2),
        opponent_hp_remaining=round(opponent.hp, 2),
        player_armor_remaining=round(player.armor, 2),
        opponent_armor_remaining=round(opponent.armor, 2),
        player_damage_dealt=round(player.damage_dealt, 2),
        opponent_damage_dealt=round(opponent.damage_dealt, 2),
        player_stamina_starved_ticks=player.stamina_starved_ticks,
        opponent_stamina_starved_ticks=opponent.stamina_starved_ticks,
        player_star_hits=player.star_hits,
        opponent_star_hits=opponent.star_hits,
        fatigue_damage_total=round(fatigue_total, 2),
        player_mana_generated=round(player.mana_generated, 2),
        player_mana_spent=round(player.mana_spent, 2),
        player_haste_end=round(player.haste, 2),
        player_chill_applied=round(player.chill_applied, 2),
        player_luck_end=round(player.luck, 2),
        opponent_chill_end=round(opponent.chill, 2),
        player_light_count=player.light_count,
        player_seal_end=round(player.seal, 2),
        player_resist_end=round(player.resist, 2),
        player_debuffs_resisted=round(player.debuffs_resisted, 2),
        player_slow_applied=round(player.slow_applied, 2),
        opponent_slow_end=round(opponent.chill, 2),
        player_stun_applied_s=round(player.stun_applied_s, 2),
        player_disable_applied_s=round(player.disable_applied_s, 2),
        player_static_gained=round(player.static_gained, 2),
        player_discharges=player.discharges,
        player_insanity_applied=round(player.insanity_applied, 2),
        opponent_insanity_end=round(opponent.insanity, 2),
        player_dodges_triggered=player.dodges_triggered,
        player_invulnerable_blocked_dmg=round(player.invulnerable_blocked_dmg, 2),
        player_souls_trapped=player.souls,
        player_bloom_activations=player.bloom_activations,
        phases_reached=phases_reached,
        events=events,
    )
