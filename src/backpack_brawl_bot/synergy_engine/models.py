"""Typed domain models for the Season 8 Backpack Brawl synergy engine."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

EdgeType = Literal[
    "STAR_BUFFS",
    "MECH_FEEDS",
    "MECH_STACKS",
    "CRAFTS_INTO",
    "ABSORBS",
    "BAG_SYNERGY",
    "ANTI_SYNERGY",
]

ItemCategory = Literal[
    "hero_shop",
    "shared_shop",
    "relic",
    "starting_hero_bag",
    "round8_unique",
    "shop_bag",
    "hero_special",
    "holiday_special",
]

CounterType = Literal[
    "cleanse",
    "resist",
    "blind",
    "control",
    "buff_steal",
    "armor_bypass",
]

PowerWindow = Literal["early", "mid", "late", "all"]


class SynergyEdge(BaseModel):
    """Directed multi-relational synergy or anti-synergy edge between two items."""

    model_config = ConfigDict(frozen=True)

    edge_type: EdgeType
    source_id: str
    target_id: str
    weight: float
    hero_scope: str = "shared"
    explanation: str = ""
    conditions: tuple[str, ...] = ()


class HeroArchetype(BaseModel):
    """Catalog-derived build archetype for one of the 19 Backpack Brawl heroes."""

    model_config = ConfigDict(frozen=True)

    hero: str
    archetype_id: str
    name: str
    core_mechanics: dict[str, float] = Field(default_factory=dict)
    signature_tags: tuple[str, ...] = ()
    anchor_uniques: tuple[str, ...] = ()
    starting_bags: tuple[str, ...] = ()
    key_items: tuple[str, ...] = ()
    description: str = ""


class CraftLineage(BaseModel):
    """Multi-hop crafting and absorb lineage summary for an item."""

    model_config = ConfigDict(frozen=True)

    direct_recipes_from: tuple[tuple[tuple[str, ...], str], ...] = ()
    direct_recipes_to: tuple[tuple[str, ...], ...] = ()
    final_targets: tuple[str, ...] = ()
    total_gold_cost_min: int = 0
    cell_compression_delta: int = 0
    dead_turn_risk: float = 0.0
    contention_partners: tuple[str, ...] = ()
    absorbs_tags: tuple[str, ...] = ()
    absorbed_by: tuple[str, ...] = ()


class CounterExposure(BaseModel):
    """Explicit counter-matchup exposure profile for an item or board."""

    model_config = ConfigDict(frozen=True)

    counter_type: CounterType
    severity: float
    level: Literal["low", "moderate", "high"]
    reason: str
    mitigations: tuple[str, ...] = ()


class RelicUniquePairAssessment(BaseModel):
    """Evaluated legal (Relic, Round-8 Unique) pair conditioned on Starting Hero Bag(s)."""

    model_config = ConfigDict(frozen=True)

    hero: str
    relic_id: str
    relic_name: str
    unique_id: str
    unique_name: str
    starting_bags: tuple[str, ...] = ()
    total_score: float
    direct_synergy: float
    pool_support_depth: float
    weakness_coverage: float
    geometric_fit: float
    conflict_penalties: float
    top_enablers: tuple[str, ...] = ()
    key_weaknesses: tuple[str, ...] = ()
    explanation: str = ""


class RadarScores(BaseModel):
    """Ten-axis Strengths & Weaknesses radar for a board (0.0 to 10.0 per axis)."""

    model_config = ConfigDict(frozen=True)

    dps: float
    ehp_defense: float
    stamina_economy: float
    mana_economy: float
    star_utilization: float
    bag_utilization: float
    craft_upside: float
    debuff_pressure: float
    cleanse_resist: float
    counter_resilience: float


class UpgradeCandidate(BaseModel):
    """Ranked marginal board upgrade candidate (buy, craft, Relic, or Unique)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["shop_buy", "craft_completion", "relic_pick", "unique_pick"]
    item_id: str
    name: str
    score_gain: float
    gold_cost: int = 0
    reason: str = ""


class ItemAssessment(BaseModel):
    """Full Season 8 Strengths, Synergies, and Weaknesses report for one item."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    name: str
    hero: str
    item_hero: str
    rarity: str
    category: ItemCategory
    role_tags: tuple[str, ...] = ()
    power_window: PowerWindow = "mid"
    overall_score: float
    strengths: tuple[str, ...] = ()
    synergies_by_category: dict[str, tuple[SynergyEdge, ...]] = Field(default_factory=dict)
    weaknesses: tuple[str, ...] = ()
    craft_lineage: CraftLineage
    best_relic_pairings: tuple[tuple[str, float, str], ...] = ()
    best_unique_pairings: tuple[tuple[str, float, str], ...] = ()
    best_bags: tuple[tuple[str, float, str], ...] = ()
    counter_vulnerabilities: tuple[CounterExposure, ...] = ()
    unused_benefit_penalty: float = 0.0
    unused_benefit_reasons: tuple[str, ...] = ()
    clip_risk: float = 0.0


class BoardAssessment(BaseModel):
    """Full Season 8 legality, 10-axis radar, synergy, and upgrade report for a board."""

    model_config = ConfigDict(frozen=True)

    hero: str
    round_num: int | None = None
    item_ids: tuple[str, ...] = ()
    is_legal: bool
    legality_errors: tuple[str, ...] = ()
    relic_id: str | None = None
    unique_id: str | None = None
    starting_bags: tuple[str, ...] = ()
    detected_archetypes: tuple[tuple[str, float], ...] = ()
    overall_score: float
    radar_axes: RadarScores
    active_synergies: tuple[SynergyEdge, ...] = ()
    missed_synergies: tuple[str, ...] = ()
    weaknesses: tuple[str, ...] = ()
    counter_exposure: tuple[CounterExposure, ...] = ()
    placement_feasibility: dict[str, Any] = Field(default_factory=dict)
    top_upgrades: tuple[UpgradeCandidate, ...] = ()
