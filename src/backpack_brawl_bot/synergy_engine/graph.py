"""Multi-relational Season 8 synergy graph, craft DAG, and 19-hero archetype engine."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import networkx as nx

from backpack_brawl_bot.models.ability_parser import (
    BagSpec,
    ParsedItemAbilities,
    expand_item_types,
    load_official_bag_specs,
    load_official_parsed_abilities,
    normalize_item_type,
)
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog
from backpack_brawl_bot.models.schemas import ItemDef, rotate_cells, rotate_stars, unique_rotations
from backpack_brawl_bot.synergy_engine.models import (
    CraftLineage,
    HeroArchetype,
    ItemCategory,
    SynergyEdge,
)

# Real Backpack Brawl board dimensions (6 rows x 9 cols).
BOARD_ROWS: int = 6
BOARD_COLS: int = 9

# Canonical 19 playable heroes in Season 8 (v8.1.2).
ALL_HEROES: tuple[str, ...] = (
    "buzz",
    "celeste",
    "chana",
    "dorf",
    "enoch",
    "fern",
    "harkon",
    "hob_gang",
    "kragg",
    "maximus",
    "morrow",
    "mycella",
    "nymphedora",
    "pepper",
    "ronan",
    "sage",
    "skara",
    "tink",
    "zahir",
)

# Nick's 10 owned heroes from AGENTS.md (Rule 9).
OWNED_HEROES: tuple[str, ...] = (
    "zahir",
    "pepper",
    "nymphedora",
    "buzz",
    "ronan",
    "mycella",
    "dorf",
    "skara",
    "enoch",
    "chana",
)

# Sage's Round-8 Unique `nutmeg` evolves into two Special-rarity items that share its Unique slot.
SAGE_NUTMEG_LINEAGE: frozenset[str] = frozenset({"nutmeg", "genin_nutmeg", "shinobi_nutmeg"})

# Mechanics that form core win-condition stacking axes in Season 8.
STACKING_MECHANICS: frozenset[str] = frozenset(
    {
        "bleed",
        "blind",
        "bloom",
        "burn",
        "chill",
        "curse",
        "dawn",
        "day",
        "dusk",
        "empower",
        "haste",
        "insanity",
        "light",
        "lifesteal",
        "luck",
        "mana",
        "night",
        "poison",
        "regeneration",
        "seal",
        "soul",
        "static",
        "thorns",
    }
)

# Mechanics treated as specialized high-signal stacking win conditions (always paired cleanly).
SPECIALIZED_STACK_MECHANICS: frozenset[str] = frozenset(
    {
        "bleed",
        "bloom",
        "burn",
        "chill",
        "curse",
        "dawn",
        "dusk",
        "insanity",
        "light",
        "night",
        "poison",
        "seal",
        "soul",
        "static",
        "thorns",
    }
)

# Relative importance multiplier for mechanic feeding/stacking weights.
MECHANIC_WEIGHTS: dict[str, float] = {
    "mana": 1.35,
    "soul": 1.45,
    "light": 1.40,
    "seal": 1.40,
    "static": 1.45,
    "insanity": 1.40,
    "bloom": 1.35,
    "poison": 1.30,
    "burn": 1.30,
    "bleed": 1.30,
    "chill": 1.25,
    "curse": 1.30,
    "thorns": 1.25,
    "blind": 1.20,
    "slow": 1.15,
    "stun": 1.30,
    "disable": 1.30,
    "haste": 1.10,
    "luck": 1.05,
    "empower": 1.15,
    "regeneration": 1.10,
    "lifesteal": 1.15,
    "armor": 1.00,
    "resist": 1.20,
    "cleanse": 1.20,
    "dodge": 1.15,
    "steal": 1.20,
    "dawn": 1.15,
    "day": 1.05,
    "dusk": 1.15,
    "night": 1.20,
}

# 19-hero core mechanic profiles (extends solver/synergy._HERO_CORE_MECHANICS with Season 8 tokens).
HERO_CORE_MECHANICS: dict[str, dict[str, float]] = {
    "buzz": {
        "poison": 4.8,
        "thorns": 4.0,
        "haste": 4.0,
        "regeneration": 3.5,
        "bloom": 3.5,
        "mana": 3.0,
        "empower": 3.0,
        "luck": 2.5,
    },
    "celeste": {
        "static": 5.5,
        "mana": 4.8,
        "empower": 4.2,
        "armor": 3.8,
        "haste": 3.5,
        "luck": 3.2,
        "chill": 3.0,
    },
    "chana": {
        "burn": 5.2,
        "chill": 4.8,
        "mana": 4.8,
        "haste": 3.5,
        "armor": 3.0,
        "blind": 2.5,
        "luck": 2.5,
    },
    "dorf": {
        "armor": 4.8,
        "burn": 4.2,
        "empower": 4.0,
        "thorns": 3.5,
        "haste": 3.0,
        "stun": 3.0,
        "luck": 2.5,
    },
    "enoch": {
        "soul": 5.5,
        "curse": 4.8,
        "lifesteal": 4.0,
        "max_health": 3.8,
        "regeneration": 3.5,
        "blind": 3.5,
        "steal": 3.2,
        "poison": 2.5,
        "haste": 2.5,
    },
    "fern": {
        "regeneration": 5.0,
        "bloom": 4.8,
        "max_health": 4.5,
        "thorns": 4.0,
        "haste": 3.5,
        "empower": 3.0,
        "bleed": 2.5,
    },
    "harkon": {
        "empower": 5.2,
        "max_health": 4.2,
        "regeneration": 4.0,
        "lifesteal": 3.8,
        "armor": 3.0,
        "haste": 3.0,
        "bleed": 2.8,
    },
    "hob_gang": {
        "poison": 4.5,
        "blind": 4.0,
        "steal": 4.2,
        "haste": 3.8,
        "luck": 3.5,
        "bleed": 3.0,
        "armor": 2.5,
    },
    "kragg": {
        "armor": 5.0,
        "empower": 4.2,
        "haste": 4.0,
        "regeneration": 3.5,
        "burn": 3.2,
        "thorns": 3.0,
        "luck": 2.5,
    },
    "maximus": {
        "light": 5.5,
        "seal": 5.5,
        "armor": 5.0,
        "blind": 4.5,
        "burn": 4.2,
        "dawn": 3.8,
        "resist": 3.5,
        "haste": 3.0,
    },
    "morrow": {
        "insanity": 5.2,
        "chill": 4.8,
        "max_health": 4.2,
        "slow": 3.8,
        "curse": 3.5,
        "luck": 3.2,
        "haste": 3.2,
        "bleed": 2.5,
    },
    "mycella": {
        "poison": 5.2,
        "bloom": 4.5,
        "regeneration": 4.2,
        "steal": 3.8,
        "max_health": 3.5,
        "lifesteal": 3.0,
        "thorns": 2.5,
    },
    "nymphedora": {
        "haste": 5.5,
        "luck": 4.5,
        "bleed": 4.2,
        "blind": 3.5,
        "empower": 3.5,
        "chill": 2.5,
        "regeneration": 2.5,
    },
    "pepper": {
        "regeneration": 5.0,
        "haste": 4.8,
        "max_health": 4.2,
        "lifesteal": 3.5,
        "burn": 3.2,
        "bleed": 3.0,
        "luck": 3.0,
        "armor": 2.5,
    },
    "ronan": {
        "thorns": 4.8,
        "armor": 4.5,
        "bleed": 4.2,
        "empower": 3.8,
        "haste": 3.5,
        "regeneration": 3.0,
        "luck": 3.0,
        "lifesteal": 2.5,
    },
    "sage": {
        "poison": 5.2,
        "bleed": 4.8,
        "burn": 3.8,
        "haste": 3.8,
        "luck": 3.2,
        "mana": 2.8,
        "night": 2.5,
    },
    "skara": {
        "bleed": 5.2,
        "haste": 4.2,
        "empower": 4.2,
        "burn": 3.8,
        "lifesteal": 3.5,
        "armor": 3.5,
        "thorns": 3.0,
        "luck": 2.5,
    },
    "tink": {
        "armor": 4.5,
        "burn": 4.2,
        "mana": 4.0,
        "regeneration": 3.5,
        "steal": 3.5,
        "haste": 3.2,
        "bleed": 2.8,
    },
    "zahir": {
        "poison": 4.5,
        "burn": 4.5,
        "haste": 4.2,
        "luck": 3.8,
        "regeneration": 3.5,
        "chill": 3.0,
        "curse": 2.8,
        "steal": 2.8,
    },
}

_HERO_NORM_RE = re.compile(r"[^a-z0-9]+")


def normalize_hero_key(hero: str | None) -> str:
    """Normalize a hero display name or slug to canonical snake_case."""
    if not hero:
        return "shared"
    key = _HERO_NORM_RE.sub("_", str(hero).strip().lower()).strip("_")
    if not key or key in ("shared", "shared_pool", "default", "all", "none"):
        return "shared"
    if key == "hobgang":
        return "hob_gang"
    return key


def normalize_mech(mech: str) -> str:
    """Normalize legacy mechanic aliases (`soul_trapper` -> `soul`, `steal_buff` -> `steal`)."""
    m = mech.strip().lower()
    if m == "soul_trapper":
        return "soul"
    if m == "steal_buff":
        return "steal"
    if m == "frost":
        return "chill"
    if m == "regen":
        return "regeneration"
    return m


def is_holiday_special(item: ItemDef) -> bool:
    """Return True iff `item` is a Shared seasonal/holiday Special item."""
    return item.rarity.strip().lower() == "special" and normalize_hero_key(item.hero) == "shared"


def classify_item_category(item: ItemDef) -> ItemCategory:
    """Partition an ItemDef into its exact Season 8 category."""
    rar = item.rarity.strip().lower()
    hero_key = normalize_hero_key(item.hero)
    if rar == "relic":
        return "relic"
    if item.is_starting_hero_bag:
        return "starting_hero_bag"
    if item.is_round8_unique:
        return "round8_unique"
    if item.is_bag:
        return "shop_bag"
    if rar == "special":
        return "holiday_special" if hero_key == "shared" else "hero_special"
    return "shared_shop" if hero_key == "shared" else "hero_shop"


def items_hero_compatible(hero_a: str, hero_b: str) -> bool:
    """Return True iff two items with normalized heroes can coexist in the same legal run."""
    return hero_a == "shared" or hero_b == "shared" or hero_a == hero_b


def compute_star_clip_risk(item: ItemDef) -> float:
    """Estimate `6x9` board boundary clip risk (0.0 to 1.0) across valid placements."""
    if not item.stars or not item.cells:
        return 0.0
    best_retention = 0.0
    total_stars = len(item.stars)
    for rot in unique_rotations(item.cells, item.stars):
        rcells = rotate_cells(item.cells, rot)
        rstars = rotate_stars(item.cells, item.stars, rot)
        max_r = max(c.row for c in rcells)
        max_c = max(c.col for c in rcells)
        max_origins_r = BOARD_ROWS - max_r
        max_origins_c = BOARD_COLS - max_c
        if max_origins_r <= 0 or max_origins_c <= 0:
            continue
        # Evaluate average in-bounds star fraction across all legal origins on 6x9.
        in_bounds_sum = 0.0
        origin_count = max_origins_r * max_origins_c
        for r in range(max_origins_r):
            for c in range(max_origins_c):
                hits = sum(
                    1
                    for s in rstars
                    if 0 <= r + s.row < BOARD_ROWS and 0 <= c + s.col < BOARD_COLS
                )
                in_bounds_sum += hits / total_stars
        avg_ret = in_bounds_sum / origin_count
        best_retention = max(best_retention, avg_ret)
    return round(max(0.0, min(1.0, 1.0 - best_retention)), 4)


def _item_match_tokens(item: ItemDef, parsed: ParsedItemAbilities | None) -> frozenset[str]:
    """Return all canonical type, subtype, counts-as, item-id, and special star-match tokens."""
    tokens: set[str] = set()
    raw_types = list(item.tags) + list(item.subtypes)
    if parsed is not None:
        raw_types.extend(parsed.raw_types)
        tokens.update(parsed.expanded_types)
        tokens.update(parsed.counts_as.keys())
        for m in parsed.mechanics_produced:
            tokens.add(normalize_mech(m))
    tokens.update(expand_item_types(raw_types))
    tokens.add(item.id.strip().lower())
    # Named-item aliases referenced by stars (e.g. "dragonleaf", "light", "heist", "ore", "rock").
    iid_low = item.id.strip().lower()
    if "dragonleaf" in iid_low:
        tokens.add("dragonleaf")
    if "ore" in iid_low:
        tokens.add("ore")
    if "heist" in iid_low:
        tokens.add("heist")
    if "essence" in iid_low:
        tokens.add("essence")
    if any(m == "light" for m in item.mechanics_produced) or (
        parsed is not None and "light" in parsed.bracket_tokens
    ):
        tokens.add("light")
    return frozenset(tokens)


def _star_targets_match(
    star_tags: tuple[str, ...],
    target_tokens: frozenset[str],
    target_item: ItemDef,
) -> tuple[bool, tuple[str, ...]]:
    """Return `(matched, matched_tags)` checking whether `target_item` matches a star filter."""
    if not star_tags:
        return (not target_item.is_bag), ("wildcard",)
    low_targets = {normalize_item_type(t) for t in star_tags if t}
    if "bag" not in low_targets and target_item.is_bag:
        return False, ()
    overlap = sorted(low_targets & target_tokens)
    if overlap:
        return True, tuple(overlap)
    return False, ()


class SynergyGraph:
    """Multi-relational Season 8 synergy graph backed by `networkx.MultiDiGraph`."""

    def __init__(
        self,
        *,
        catalog: Catalog | None = None,
        abilities: dict[str, ParsedItemAbilities] | None = None,
        bag_specs: dict[str, BagSpec] | None = None,
        include_holiday: bool = False,
    ) -> None:
        self.catalog: Catalog = catalog or load_compiled_catalog()
        self.abilities: dict[str, ParsedItemAbilities] = (
            abilities if abilities is not None else load_official_parsed_abilities()
        )
        self.bag_specs: dict[str, BagSpec] = (
            bag_specs if bag_specs is not None else load_official_bag_specs()
        )
        self.include_holiday: bool = include_holiday
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.craft_dag: nx.DiGraph = nx.DiGraph()

        # Partition indices for O(1) lookups.
        self.relic_ids: tuple[str, ...] = ()
        self.starting_bags_by_hero: dict[str, tuple[str, ...]] = {}
        self.round8_uniques_by_hero: dict[str, tuple[str, ...]] = {}
        self.shop_bag_ids: tuple[str, ...] = ()
        self.hero_shop_pool: dict[str, tuple[str, ...]] = {}
        self.shared_shop_ids: tuple[str, ...] = ()

        # Precomputed per-item metadata maps.
        self.item_tokens: dict[str, frozenset[str]] = {}
        self.item_clip_risk: dict[str, float] = {}
        self.produced_rates: dict[str, dict[str, float]] = {}
        self.consumed_rates: dict[str, dict[str, float]] = {}
        self.stamina_per_sec: dict[str, float] = {}
        self.mana_net_per_sec: dict[str, float] = {}
        self.time_phases: dict[str, frozenset[str]] = {}

        # Recipe & absorb indices.
        self.recipes_by_result: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        self.recipes_by_ingredient: dict[str, list[tuple[tuple[str, ...], str]]] = defaultdict(list)
        self.absorbed_by: dict[str, list[str]] = defaultdict(list)
        self._archetypes_cache: dict[str, tuple[HeroArchetype, ...]] = {}

        self._build()

    def _build(self) -> None:
        """Populate nodes, partitions, craft DAG, and all 6 directed edge layers."""
        active_items: dict[str, ItemDef] = {}
        relics: list[str] = []
        sb_map: dict[str, list[str]] = defaultdict(list)
        r8_map: dict[str, list[str]] = defaultdict(list)
        shop_bags: list[str] = []
        shared_shop: list[str] = []
        hero_shop: dict[str, list[str]] = defaultdict(list)

        # 1. Nodes & partitions
        for item_id, item in sorted(self.catalog.items.items()):
            if not self.include_holiday and is_holiday_special(item):
                continue
            active_items[item_id] = item
            parsed = self.abilities.get(item_id)
            cat = classify_item_category(item)
            hero_key = normalize_hero_key(item.hero)
            tokens = _item_match_tokens(item, parsed)
            clip_risk = compute_star_clip_risk(item)

            prod_rates: dict[str, float] = {}
            cons_rates: dict[str, float] = {}
            if parsed is not None:
                for m, rate in parsed.mechanics_produced_rate.items():
                    nm = normalize_mech(m)
                    prod_rates[nm] = prod_rates.get(nm, 0.0) + float(rate)
                for m, rate in parsed.mechanics_consumed_rate.items():
                    nm = normalize_mech(m)
                    cons_rates[nm] = cons_rates.get(nm, 0.0) + float(rate)
                for m in parsed.mechanics_produced:
                    nm = normalize_mech(m)
                    prod_rates.setdefault(nm, 0.4)
                for m in parsed.mechanics_consumed:
                    nm = normalize_mech(m)
                    cons_rates.setdefault(nm, 0.4)
                stam_ps = float(parsed.stamina_per_sec)
                mana_net = float(parsed.mana_net_per_sec)
                phases = frozenset(
                    ph for cl in parsed.clauses for ph in cl.time_phases if ph
                )
            else:
                for m in item.mechanics_produced:
                    prod_rates[normalize_mech(m)] = 0.4
                for m in item.mechanics_consumed:
                    cons_rates[normalize_mech(m)] = 0.4
                cd = item.cooldown if item.cooldown > 0 else 2.5
                stam_ps = (item.stamina_cost / cd) if item.stamina_cost > 0 else 0.0
                mana_net = 0.0
                phases = frozenset()

            # Incorporate direct ItemDef stat producers so fallback items also have rates.
            cd_eff = item.cooldown if item.cooldown > 0 else 3.0
            if item.armor_gain > 0:
                prod_rates["armor"] = max(prod_rates.get("armor", 0.0), item.armor_gain / cd_eff)
            if item.thorns_gain > 0:
                prod_rates["thorns"] = max(prod_rates.get("thorns", 0.0), item.thorns_gain / cd_eff)
            if item.poison_apply > 0:
                prod_rates["poison"] = max(prod_rates.get("poison", 0.0), item.poison_apply / cd_eff)
            if item.burn_apply > 0:
                prod_rates["burn"] = max(prod_rates.get("burn", 0.0), item.burn_apply / cd_eff)
            if item.curse_apply > 0:
                prod_rates["curse"] = max(prod_rates.get("curse", 0.0), item.curse_apply / cd_eff)
            if item.bleed_apply > 0:
                prod_rates["bleed"] = max(prod_rates.get("bleed", 0.0), item.bleed_apply / cd_eff)
            if item.lifesteal_gain > 0:
                prod_rates["lifesteal"] = max(
                    prod_rates.get("lifesteal", 0.0), item.lifesteal_gain / cd_eff
                )

            self.item_tokens[item_id] = tokens
            self.item_clip_risk[item_id] = clip_risk
            self.produced_rates[item_id] = prod_rates
            self.consumed_rates[item_id] = cons_rates
            self.stamina_per_sec[item_id] = stam_ps
            self.mana_net_per_sec[item_id] = mana_net
            self.time_phases[item_id] = phases

            self.graph.add_node(
                item_id,
                item=item,
                abilities=parsed,
                category=cat,
                hero=hero_key,
                rarity=item.rarity.strip().lower(),
                is_bag=item.is_bag,
                is_starting_hero_bag=item.is_starting_hero_bag,
                is_round8_unique=item.is_round8_unique,
                is_relic=(cat == "relic"),
                is_holiday_special=(cat == "holiday_special"),
                expanded_types=tokens,
                mechanics_produced=frozenset(prod_rates.keys()),
                mechanics_consumed=frozenset(cons_rates.keys()),
                clip_risk=clip_risk,
            )

            if cat == "relic":
                relics.append(item_id)
            elif cat == "starting_hero_bag":
                sb_map[hero_key].append(item_id)
            elif cat == "round8_unique":
                r8_map[hero_key].append(item_id)
            elif cat == "shop_bag":
                shop_bags.append(item_id)
            elif cat == "shared_shop":
                shared_shop.append(item_id)
            elif cat in ("hero_shop", "hero_special"):
                hero_shop[hero_key].append(item_id)

        self.relic_ids = tuple(sorted(relics))
        self.starting_bags_by_hero = {h: tuple(sorted(sb_map.get(h, ()))) for h in ALL_HEROES}
        self.round8_uniques_by_hero = {h: tuple(sorted(r8_map.get(h, ()))) for h in ALL_HEROES}
        self.shop_bag_ids = tuple(sorted(shop_bags))
        self.shared_shop_ids = tuple(sorted(shared_shop))
        self.hero_shop_pool = {h: tuple(sorted(hero_shop.get(h, ()))) for h in ALL_HEROES}

        # 2. CRAFTS_INTO & ABSORBS (full cycle-free DAG)
        self._build_craft_and_absorb_edges(active_items)

        # 3. BAG_SYNERGY (all 34 Bags)
        self._build_bag_edges(active_items)

        # 4. STAR_BUFFS (geometry/subtype-aware)
        self._build_star_edges(active_items)

        # 5. MECH_FEEDS & MECH_STACKS
        self._build_mechanic_edges(active_items)

        # 6. ANTI_SYNERGY
        self._build_anti_synergy_edges(active_items)

    def _add_edge(self, edge: SynergyEdge, *, detail: str = "") -> None:
        key = f"{edge.edge_type}:{detail}" if detail else edge.edge_type
        self.graph.add_edge(
            edge.source_id,
            edge.target_id,
            key=key,
            edge_type=edge.edge_type,
            weight=round(float(edge.weight), 4),
            hero_scope=edge.hero_scope,
            explanation=edge.explanation,
            conditions=edge.conditions,
        )

    def _build_craft_and_absorb_edges(self, active_items: dict[str, ItemDef]) -> None:
        all_recipes: list[tuple[tuple[str, ...], str, float]] = []
        for rec in self.catalog.recipes.values():
            if rec.result_id not in active_items or any(i not in active_items for i in rec.ingredients):
                continue
            all_recipes.append((tuple(rec.ingredients), rec.result_id, float(rec.craft_bonus)))
        for ings, res_id in self.catalog.multi_recipes:
            if res_id not in active_items or any(i not in active_items for i in ings):
                continue
            all_recipes.append((tuple(ings), res_id, 14.0))

        for ings, res_id, bonus in all_recipes:
            self.recipes_by_result[res_id].append(ings)
            res_item = active_items[res_id]
            res_hero = normalize_hero_key(res_item.hero)
            ing_cells = sum(len(active_items[i].cells) for i in ings)
            compression = ing_cells - len(res_item.cells)
            conds: tuple[str, ...] = (
                (f"craft_{len(ings)}_ing",)
                + (("space_compressing",) if compression > 0 else ())
            )
            for ing in dict.fromkeys(ings):
                self.recipes_by_ingredient[ing].append((ings, res_id))
                self.craft_dag.add_edge(ing, res_id, ingredients=ings)
                weight = max(2.0, bonus * 0.5 + max(0, compression) * 1.2 + res_item.base_power * 0.1)
                self._add_edge(
                    SynergyEdge(
                        edge_type="CRAFTS_INTO",
                        source_id=ing,
                        target_id=res_id,
                        weight=round(weight, 3),
                        hero_scope=res_hero,
                        explanation=f"Crafts into {res_item.name} ({' + '.join(ings)})",
                        conditions=conds,
                    ),
                    detail=f"{res_id}:{len(ings)}",
                )

        # ABSORBS layer
        for absorber_id, item in active_items.items():
            parsed = self.abilities.get(absorber_id)
            if parsed is None or not parsed.absorbs_tags:
                continue
            abs_hero = normalize_hero_key(item.hero)
            want_tags = {normalize_item_type(t) for t in parsed.absorbs_tags if t}
            for cand_id, cand in active_items.items():
                if cand_id == absorber_id or cand.is_bag:
                    continue
                cand_hero = normalize_hero_key(cand.hero)
                if not items_hero_compatible(abs_hero, cand_hero):
                    continue
                if want_tags & self.item_tokens[cand_id]:
                    self.absorbed_by[cand_id].append(absorber_id)
                    scope = abs_hero if abs_hero != "shared" else cand_hero
                    self._add_edge(
                        SynergyEdge(
                            edge_type="ABSORBS",
                            source_id=cand_id,
                            target_id=absorber_id,
                            weight=5.0,
                            hero_scope=scope,
                            explanation=f"{item.name} absorbs {cand.name} ({', '.join(sorted(want_tags))})",
                            conditions=("absorb",),
                        ),
                        detail=absorber_id,
                    )

    def _build_bag_edges(self, active_items: dict[str, ItemDef]) -> None:
        for bag_id, spec in sorted(self.bag_specs.items()):
            if bag_id not in active_items:
                continue
            bag_item = active_items[bag_id]
            bag_hero = normalize_hero_key(bag_item.hero)
            eff_tags = tuple(spec.combat_tags or spec.eligible_tags)
            has_shop_only = bool(spec.shop_condition_tags and not eff_tags and spec.bonus_value <= 0.0)
            if spec.bonus_value <= 0.0 and not eff_tags and not has_shop_only:
                continue
            tag_set = {normalize_item_type(t) for t in (eff_tags or spec.shop_condition_tags)}
            for cand_id, cand in active_items.items():
                if cand_id == bag_id or cand.is_bag:
                    continue
                cand_hero = normalize_hero_key(cand.hero)
                if not items_hero_compatible(bag_hero, cand_hero):
                    continue
                if spec.requires_cooldown and cand.cooldown <= 0.0:
                    continue
                if spec.applies_to_all_items:
                    matched = True
                    match_label = "any_item"
                else:
                    overlap = sorted(tag_set & self.item_tokens[cand_id])
                    matched = bool(overlap)
                    match_label = ",".join(overlap)
                if not matched:
                    continue
                weight = max(1.5, float(spec.bonus_value)) * (1.2 if spec.is_starting_hero_bag else 1.0)
                if spec.applies_to_all_items:
                    # Keep universal bags prioritized for strong/matching combat items without flooding noise.
                    weight *= 0.65
                scope = bag_hero if bag_hero != "shared" else cand_hero
                conds: list[str] = [f"bonus:{spec.bonus_kind}"]
                if spec.is_starting_hero_bag:
                    conds.append("starting_hero_bag")
                if spec.is_round8_unique_bag:
                    conds.append("round8_unique_bag")
                if spec.requires_cooldown:
                    conds.append("requires_cooldown")
                self._add_edge(
                    SynergyEdge(
                        edge_type="BAG_SYNERGY",
                        source_id=bag_id,
                        target_id=cand_id,
                        weight=round(weight, 3),
                        hero_scope=scope,
                        explanation=f"{bag_item.name} buffs {cand.name} ({spec.bonus_kind}, {match_label})",
                        conditions=tuple(conds),
                    ),
                    detail=spec.bonus_kind,
                )

    def _build_star_edges(self, active_items: dict[str, ItemDef]) -> None:
        # Inverted index: token -> list of active item IDs for fast star matching.
        token_to_items: dict[str, list[str]] = defaultdict(list)
        non_bag_ids: list[str] = []
        for iid, item in active_items.items():
            if not item.is_bag:
                non_bag_ids.append(iid)
            for tok in self.item_tokens[iid]:
                token_to_items[tok].append(iid)

        for src_id, src_item in active_items.items():
            if not src_item.stars:
                continue
            parsed = self.abilities.get(src_id)
            src_hero = normalize_hero_key(src_item.hero)
            star_tags = tuple(
                normalize_item_type(t)
                for t in (
                    src_item.star_target_tags
                    or (parsed.star_target_tags if parsed is not None else ())
                )
                if t
            )
            star_bonus = max((s.bonus for s in src_item.stars), default=2.0)
            star_count = len(src_item.stars)
            reach_factor = 1.0 - 0.35 * self.item_clip_risk[src_id]
            is_wildcard = (not star_tags) and not src_item.requires_empty_star

            conds: list[str] = []
            if src_item.requires_distinct_star_types or (
                parsed is not None and parsed.requires_distinct_star_types
            ):
                conds.append("requires_distinct_type")
            if src_item.requires_empty_star or (
                parsed is not None and parsed.requires_empty_star
            ):
                conds.append("requires_empty_star")
            if is_wildcard:
                conds.append("wildcard")
            conds_t = tuple(conds)

            if src_item.requires_empty_star and not star_tags:
                # Empty-star items do not buff other items directly; their star rule is empty space.
                continue

            if is_wildcard:
                # For wildcard star items, connect to hero-compatible non-bag items with moderate weight,
                # prioritizing same-hero, relics, uniques, and high base-power items to keep graph crisp.
                candidates = non_bag_ids
            else:
                cand_set: set[str] = set()
                for tok in star_tags:
                    cand_set.update(token_to_items.get(tok, ()))
                candidates = sorted(cand_set)

            base_weight = (
                (1.5 + 0.45 * min(star_count, 8) + 0.35 * min(star_bonus, 8.0)) * reach_factor
            )
            if is_wildcard:
                base_weight *= 0.65

            for dst_id in candidates:
                if dst_id == src_id:
                    continue
                dst_item = active_items[dst_id]
                dst_hero = normalize_hero_key(dst_item.hero)
                if not items_hero_compatible(src_hero, dst_hero):
                    continue
                matched, match_tags = _star_targets_match(
                    star_tags, self.item_tokens[dst_id], dst_item
                )
                if not matched:
                    continue
                if is_wildcard and dst_item.base_power < 6.0 and dst_item.rarity.lower() not in (
                    "relic",
                    "unique",
                    "mythic",
                    "legendary",
                ):
                    # Wildcard star edges to low-impact filler items add noise without strategic signal.
                    continue
                scope = src_hero if src_hero != "shared" else dst_hero
                self._add_edge(
                    SynergyEdge(
                        edge_type="STAR_BUFFS",
                        source_id=src_id,
                        target_id=dst_id,
                        weight=round(base_weight, 3),
                        hero_scope=scope,
                        explanation=(
                            f"{src_item.name} ({star_count}★) buffs {dst_item.name} "
                            f"via {', '.join(match_tags)}"
                        ),
                        conditions=conds_t,
                    ),
                    detail="star",
                )

    def _build_mechanic_edges(self, active_items: dict[str, ItemDef]) -> None:
        producers_by_mech: dict[str, list[tuple[str, float]]] = defaultdict(list)
        consumers_by_mech: dict[str, list[tuple[str, float]]] = defaultdict(list)

        for iid in active_items:
            for m, r in self.produced_rates[iid].items():
                if r > 0:
                    producers_by_mech[m].append((iid, r))
            for m, r in self.consumed_rates[iid].items():
                if r > 0:
                    consumers_by_mech[m].append((iid, r))

        # 1. MECH_FEEDS: producer -> consumer quantitative alignment
        for mech, consumers in consumers_by_mech.items():
            producers = producers_by_mech.get(mech)
            if not producers:
                continue
            m_imp = MECHANIC_WEIGHTS.get(mech, 1.0)
            # Sort producers by rate descending and cap ultra-broad generic buffs for graph compactness.
            prods_sorted = sorted(producers, key=lambda x: (-x[1], x[0]))
            if mech in ("armor", "haste", "health", "buff", "debuff") and len(prods_sorted) > 60:
                prods_sorted = prods_sorted[:60]
            for src_id, r_p in prods_sorted:
                src_hero = normalize_hero_key(active_items[src_id].hero)
                for dst_id, r_c in consumers:
                    if src_id == dst_id:
                        continue
                    dst_hero = normalize_hero_key(active_items[dst_id].hero)
                    if not items_hero_compatible(src_hero, dst_hero):
                        continue
                    rate_align = min(r_p, r_c) * 1.6 + 0.45 * math.sqrt(r_p * r_c)
                    weight = min(14.0, (1.2 + rate_align) * m_imp)
                    scope = src_hero if src_hero != "shared" else dst_hero
                    self._add_edge(
                        SynergyEdge(
                            edge_type="MECH_FEEDS",
                            source_id=src_id,
                            target_id=dst_id,
                            weight=round(weight, 3),
                            hero_scope=scope,
                            explanation=(
                                f"{active_items[src_id].name} feeds {mech} "
                                f"({r_p:.2f}/s -> {r_c:.2f}/s) into {active_items[dst_id].name}"
                            ),
                            conditions=(f"mech:{mech}",),
                        ),
                        detail=mech,
                    )

        # 2. MECH_STACKS: shared win-condition amplification
        for mech in sorted(STACKING_MECHANICS):
            prods = producers_by_mech.get(mech, [])
            if len(prods) < 2:
                continue
            m_imp = MECHANIC_WEIGHTS.get(mech, 1.0)
            # Keep specialized Season 8 axes full; cap ultra-common axes to top producers per hero.
            is_spec = mech in SPECIALIZED_STACK_MECHANICS
            ranked = sorted(prods, key=lambda x: (-x[1], x[0]))
            if not is_spec and len(ranked) > 36:
                ranked = ranked[:36]
            elif len(ranked) > 64:
                ranked = ranked[:64]

            for idx, (u_id, r_u) in enumerate(ranked):
                u_hero = normalize_hero_key(active_items[u_id].hero)
                for v_id, r_v in ranked[idx + 1 :]:
                    v_hero = normalize_hero_key(active_items[v_id].hero)
                    if not items_hero_compatible(u_hero, v_hero):
                        continue
                    weight = min(10.0, (1.0 + 0.65 * math.sqrt(r_u * r_v)) * m_imp)
                    scope = u_hero if u_hero != "shared" else v_hero
                    expl = f"Stacks {mech} win-condition ({r_u:.2f}/s + {r_v:.2f}/s)"
                    self._add_edge(
                        SynergyEdge(
                            edge_type="MECH_STACKS",
                            source_id=u_id,
                            target_id=v_id,
                            weight=round(weight, 3),
                            hero_scope=scope,
                            explanation=expl,
                            conditions=(f"stack:{mech}",),
                        ),
                        detail=mech,
                    )
                    self._add_edge(
                        SynergyEdge(
                            edge_type="MECH_STACKS",
                            source_id=v_id,
                            target_id=u_id,
                            weight=round(weight, 3),
                            hero_scope=scope,
                            explanation=expl,
                            conditions=(f"stack:{mech}",),
                        ),
                        detail=mech,
                    )

    def _build_anti_synergy_edges(self, active_items: dict[str, ItemDef]) -> None:
        # 1. Stamina overdraft between heavy stamina weapons (>0.55/s each, >1.15/s combined).
        heavy_stam = [
            (iid, rate)
            for iid, rate in self.stamina_per_sec.items()
            if rate >= 0.55 and iid in active_items
        ]
        for idx, (u_id, r_u) in enumerate(heavy_stam):
            u_hero = normalize_hero_key(active_items[u_id].hero)
            for v_id, r_v in heavy_stam[idx + 1 :]:
                if r_u + r_v <= 1.15:
                    continue
                v_hero = normalize_hero_key(active_items[v_id].hero)
                if not items_hero_compatible(u_hero, v_hero):
                    continue
                scope = u_hero if u_hero != "shared" else v_hero
                pen = -min(8.0, (r_u + r_v - 1.0) * 4.5)
                expl = f"Stamina overdraft: {r_u:.2f}/s + {r_v:.2f}/s > 1.0/s base regen"
                for a, b in ((u_id, v_id), (v_id, u_id)):
                    self._add_edge(
                        SynergyEdge(
                            edge_type="ANTI_SYNERGY",
                            source_id=a,
                            target_id=b,
                            weight=round(pen, 3),
                            hero_scope=scope,
                            explanation=expl,
                            conditions=("stamina_overdraft",),
                        ),
                        detail="stamina_overdraft",
                    )

        # 2. Duplicate-Food / distinct-type haste loss self-edges for distinct-type star items.
        for iid, item in active_items.items():
            if item.requires_distinct_star_types:
                self._add_edge(
                    SynergyEdge(
                        edge_type="ANTI_SYNERGY",
                        source_id=iid,
                        target_id=iid,
                        weight=-3.5,
                        hero_scope=normalize_hero_key(item.hero),
                        explanation=(
                            f"{item.name} requires distinct star targets; duplicate copies lose haste/star procs"
                        ),
                        conditions=("duplicate_distinct_loss",),
                    ),
                    detail="duplicate_distinct",
                )

        # 3. Dawn rush vs Night late-ramp phase clash.
        dawn_only = [
            iid
            for iid, ph in self.time_phases.items()
            if "dawn" in ph and "night" not in ph and "dusk" not in ph
        ]
        night_only = [
            iid
            for iid, ph in self.time_phases.items()
            if "night" in ph and "dawn" not in ph and "day" not in ph
        ]
        for u_id in dawn_only:
            u_hero = normalize_hero_key(active_items[u_id].hero)
            for v_id in night_only:
                v_hero = normalize_hero_key(active_items[v_id].hero)
                if not items_hero_compatible(u_hero, v_hero):
                    continue
                scope = u_hero if u_hero != "shared" else v_hero
                for a, b in ((u_id, v_id), (v_id, u_id)):
                    self._add_edge(
                        SynergyEdge(
                            edge_type="ANTI_SYNERGY",
                            source_id=a,
                            target_id=b,
                            weight=-2.5,
                            hero_scope=scope,
                            explanation="Phase clash: Dawn burst tempo vs Night late-combat ramp",
                            conditions=("phase_clash",),
                        ),
                        detail="phase_clash",
                    )

        # 4. Ingredient contention between distinct craft recipes sharing a scarce ingredient.
        for ing, uses in self.recipes_by_ingredient.items():
            targets = sorted({res for _, res in uses})
            if len(targets) < 2 or len(targets) > 8:
                continue
            for idx, u_id in enumerate(targets):
                u_hero = normalize_hero_key(active_items[u_id].hero)
                for v_id in targets[idx + 1 :]:
                    v_hero = normalize_hero_key(active_items[v_id].hero)
                    if not items_hero_compatible(u_hero, v_hero):
                        continue
                    scope = u_hero if u_hero != "shared" else v_hero
                    for a, b in ((u_id, v_id), (v_id, u_id)):
                        self._add_edge(
                            SynergyEdge(
                                edge_type="ANTI_SYNERGY",
                                source_id=a,
                                target_id=b,
                                weight=-1.5,
                                hero_scope=scope,
                                explanation=f"Recipe contention over shared ingredient '{ing}'",
                                conditions=("recipe_contention", f"ingredient:{ing}"),
                            ),
                            detail=f"contention:{ing}",
                        )

        # 5. Hard mutual-exclusion constraints: Relic-Relic and same-hero Round-8 Unique-Unique.
        for idx, r_u in enumerate(self.relic_ids):
            for r_v in self.relic_ids[idx + 1 :]:
                for a, b in ((r_u, r_v), (r_v, r_u)):
                    self._add_edge(
                        SynergyEdge(
                            edge_type="ANTI_SYNERGY",
                            source_id=a,
                            target_id=b,
                            weight=-100.0,
                            hero_scope="shared",
                            explanation="Illegal: at most 1 Relic allowed per run",
                            conditions=("mutual_exclusion", "max_1_relic"),
                        ),
                        detail="max_1_relic",
                    )

        for hero, u_list in self.round8_uniques_by_hero.items():
            for idx, u_a in enumerate(u_list):
                for u_b in u_list[idx + 1 :]:
                    for a, b in ((u_a, u_b), (u_b, u_a)):
                        self._add_edge(
                            SynergyEdge(
                                edge_type="ANTI_SYNERGY",
                                source_id=a,
                                target_id=b,
                                weight=-100.0,
                                hero_scope=hero,
                                explanation=f"Illegal: at most 1 Round-8 Unique allowed per {hero} run",
                                conditions=("mutual_exclusion", "max_1_unique"),
                            ),
                            detail="max_1_unique",
                        )

    # ------------------------------------------------------------------
    # Craft DAG & Lineage Queries
    # ------------------------------------------------------------------

    def compute_min_craft_gold(self, item_id: str, _seen: frozenset[str] = frozenset()) -> int:
        """Compute minimum cumulative base-ingredient gold cost to craft `item_id`."""
        item = self.catalog.items.get(item_id)
        if item is None:
            return 0
        recipes = self.recipes_by_result.get(item_id)
        if not recipes or item_id in _seen:
            return max(0, int(item.cost))
        next_seen = _seen | {item_id}
        best = min(
            sum(self.compute_min_craft_gold(ing, next_seen) for ing in ings)
            for ings in recipes
        )
        return best if best > 0 else max(0, int(item.cost))

    def get_craft_lineage(self, item_id: str) -> CraftLineage:
        """Return multi-hop crafting cost, cell compression, dead-turn risk, and absorb lineage."""
        item = self.catalog.items.get(item_id)
        parsed = self.abilities.get(item_id)
        if item is None:
            return CraftLineage()

        direct_from = tuple(
            sorted(
                ((tuple(ings), res) for ings, res in self.recipes_by_ingredient.get(item_id, ())),
                key=lambda x: (x[1], x[0]),
            )
        )
        direct_to = tuple(sorted(self.recipes_by_result.get(item_id, ())))

        # Final craft targets (sinks reachable in the acyclic craft DAG).
        final_targets: list[str] = []
        if item_id in self.craft_dag:
            for desc in sorted(nx.descendants(self.craft_dag, item_id)):
                if self.craft_dag.out_degree(desc) == 0:
                    final_targets.append(desc)

        # Gold cost and cell compression
        total_gold = self.compute_min_craft_gold(item_id)
        compression = 0
        if direct_to:
            best_comp = max(
                sum(len(self.catalog.items[i].cells) for i in ings if i in self.catalog.items)
                - len(item.cells)
                for ings in direct_to
            )
            compression = best_comp
        elif direct_from:
            best_comp = max(
                sum(len(self.catalog.items[i].cells) for i in ings if i in self.catalog.items)
                - len(self.catalog.items[res].cells)
                for ings, res in direct_from
                if res in self.catalog.items
            )
            compression = best_comp

        # Dead-turn risk (0..1): higher when multi-ingredient or when ingredients have low base_power.
        dead_turn_risk = 0.0
        if direct_to:
            min_ings = min(direct_to, key=len)
            weak_ings = sum(
                1
                for ing in min_ings
                if ing in self.catalog.items and self.catalog.items[ing].base_power < 4.5
            )
            hop_count = len(nx.ancestors(self.craft_dag, item_id)) if item_id in self.craft_dag else 0
            dead_turn_risk = min(
                1.0,
                0.15 * max(0, len(min_ings) - 1)
                + 0.22 * weak_ings
                + 0.08 * min(hop_count, 5),
            )
        elif direct_from and item.base_power < 4.5:
            dead_turn_risk = 0.35

        # Ingredient contention partners
        contention: set[str] = set()
        for ings in direct_to:
            for ing in ings:
                for _, other_res in self.recipes_by_ingredient.get(ing, ()):
                    if other_res != item_id:
                        contention.add(other_res)

        absorbs = parsed.absorbs_tags if parsed is not None else ()
        absorbed = tuple(sorted(set(self.absorbed_by.get(item_id, ()))))

        return CraftLineage(
            direct_recipes_from=direct_from,
            direct_recipes_to=direct_to,
            final_targets=tuple(final_targets),
            total_gold_cost_min=total_gold,
            cell_compression_delta=compression,
            dead_turn_risk=round(dead_turn_risk, 3),
            contention_partners=tuple(sorted(contention)),
            absorbs_tags=absorbs,
            absorbed_by=absorbed,
        )

    # ------------------------------------------------------------------
    # Query Helpers
    # ------------------------------------------------------------------

    def get_edges_for_item(
        self,
        item_id: str,
        *,
        edge_type: str | None = None,
        hero: str | None = None,
        direction: str = "both",
    ) -> list[SynergyEdge]:
        """Return typed SynergyEdge objects incident to `item_id`, optionally filtered."""
        if item_id not in self.graph:
            return []
        hero_key = normalize_hero_key(hero) if hero else "shared"
        out: list[SynergyEdge] = []
        edge_iters: list[Any] = []
        if direction in ("out", "both"):
            edge_iters.append(self.graph.out_edges(item_id, data=True))
        if direction in ("in", "both"):
            edge_iters.append(self.graph.in_edges(item_id, data=True))

        seen: set[tuple[str, str, str, str]] = set()
        for edges in edge_iters:
            for u, v, data in edges:
                et = data.get("edge_type")
                if edge_type is not None and et != edge_type:
                    continue
                scope = str(data.get("hero_scope", "shared"))
                if hero_key != "shared" and scope not in ("shared", hero_key):
                    continue
                other = v if u == item_id else u
                other_hero = str(self.graph.nodes[other].get("hero", "shared"))
                if hero_key != "shared" and other_hero not in ("shared", hero_key):
                    continue
                dedup_key = (et, u, v, str(data.get("explanation", "")))
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                out.append(
                    SynergyEdge(
                        edge_type=et,
                        source_id=u,
                        target_id=v,
                        weight=float(data.get("weight", 0.0)),
                        hero_scope=scope,
                        explanation=str(data.get("explanation", "")),
                        conditions=tuple(data.get("conditions", ())),
                    )
                )
        out.sort(key=lambda e: (-abs(e.weight), e.edge_type, e.source_id, e.target_id))
        return out

    def get_hero_archetypes(self, hero: str) -> tuple[HeroArchetype, ...]:
        """Derive 3–4 catalog-backed HeroArchetypes from Starting Bags, Round-8 Uniques, and core mechanics."""
        hk = normalize_hero_key(hero)
        if hk not in HERO_CORE_MECHANICS:
            return ()
        cached = self._archetypes_cache.get(hk)
        if cached is not None:
            return cached

        starting_bags = self.starting_bags_by_hero.get(hk, ())
        uniques = self.round8_uniques_by_hero.get(hk, ())
        core_mechs = HERO_CORE_MECHANICS.get(hk, {})
        hero_items = self.hero_shop_pool.get(hk, ())

        # Collect Starting Hero Bag signature tags.
        bag_tags: list[str] = []
        for sb in starting_bags:
            spec = self.bag_specs.get(sb)
            if spec is not None:
                bag_tags.extend(spec.combat_tags or spec.eligible_tags)

        # Group the hero's 8-9 Round-8 Uniques by their dominant mechanic or type axis.
        axis_uniques: dict[str, list[str]] = defaultdict(list)
        axis_tags: dict[str, Counter[str]] = defaultdict(Counter)
        axis_mechs: dict[str, Counter[str]] = defaultdict(Counter)

        for uid in uniques:
            mechs = set(self.produced_rates.get(uid, ())) | set(self.consumed_rates.get(uid, ()))
            # Prefer a core mechanic of this hero; else pick strongest specialized mechanic or primary tag.
            ranked_m = sorted(
                (m for m in mechs if m in core_mechs),
                key=lambda m: (-core_mechs[m], m),
            )
            if ranked_m:
                primary = ranked_m[0]
            else:
                spec_m = sorted(
                    (m for m in mechs if m in SPECIALIZED_STACK_MECHANICS),
                    key=lambda m: (-MECHANIC_WEIGHTS.get(m, 1.0), m),
                )
                if spec_m:
                    primary = spec_m[0]
                else:
                    u_item = self.catalog.items[uid]
                    primary = (
                        u_item.subtypes[0]
                        if u_item.subtypes
                        else (u_item.tags[0] if u_item.tags else "tempo")
                    )
            axis_uniques[primary].append(uid)
            for m in mechs:
                if m in MECHANIC_WEIGHTS:
                    axis_mechs[primary][m] += 1
            for tok in self.catalog.items[uid].tags:
                if tok != hk and tok not in ("unique", "bag"):
                    axis_tags[primary][tok] += 1

        # Build up to 4 distinct archetypes per hero: top unique-backed axes + core-mechanic fallback.
        sorted_axes = sorted(
            axis_uniques.keys(),
            key=lambda ax: (
                -len(axis_uniques[ax]),
                -core_mechs.get(ax, 0.0),
                ax,
            ),
        )
        # Ensure at least 3 archetypes by seeding from top core mechanics not yet represented.
        for cm in sorted(core_mechs, key=lambda m: (-core_mechs[m], m)):
            if len(sorted_axes) >= 3:
                break
            if cm not in sorted_axes:
                sorted_axes.append(cm)

        archetypes: list[HeroArchetype] = []
        for axis in sorted_axes[:4]:
            # Construct mechanic affinity weights for this archetype.
            aff: dict[str, float] = {}
            if axis in MECHANIC_WEIGHTS or axis in core_mechs:
                aff[axis] = round(max(5.0, core_mechs.get(axis, 4.5)), 2)
            for m, cnt in axis_mechs[axis].most_common(4):
                aff.setdefault(m, round(max(3.2, core_mechs.get(m, 3.0) + 0.3 * cnt), 2))
            for m, w in sorted(core_mechs.items(), key=lambda kv: (-kv[1], kv[0]))[:4]:
                aff.setdefault(m, round(w * 0.75, 2))

            sig_tags = tuple(
                dict.fromkeys(
                    [t for t, _ in axis_tags[axis].most_common(3)]
                    + [t for t in bag_tags[:2] if t not in ("weapon",)]
                )
            )[:4]

            # Key hero items aligned with this axis.
            key_items: list[tuple[float, str]] = []
            for iid in hero_items:
                item = self.catalog.items[iid]
                if item.is_bag:
                    continue
                score = 0.0
                for m, w in aff.items():
                    if m in self.produced_rates.get(iid, ()) or m in self.consumed_rates.get(iid, ()):
                        score += w
                if axis in self.item_tokens.get(iid, ()):
                    score += 4.5
                for st in sig_tags:
                    if st in self.item_tokens.get(iid, ()):
                        score += 1.5
                if score > 0:
                    key_items.append((score + item.base_power * 0.1, iid))
            key_items.sort(key=lambda x: (-x[0], x[1]))

            arc_id = f"{hk}_{axis}"
            arc_name = f"{hk.replace('_', ' ').title()} {axis.replace('_', ' ').title()}"
            anchors = tuple(sorted(axis_uniques.get(axis, ())))
            archetypes.append(
                HeroArchetype(
                    hero=hk,
                    archetype_id=arc_id,
                    name=arc_name,
                    core_mechanics=aff,
                    signature_tags=sig_tags,
                    anchor_uniques=anchors,
                    starting_bags=starting_bags,
                    key_items=tuple(iid for _, iid in key_items[:6]),
                    description=(
                        f"{arc_name} core anchored by "
                        f"{', '.join(anchors[:3]) if anchors else ', '.join(starting_bags)}."
                    ),
                )
            )

        res = tuple(archetypes)
        self._archetypes_cache[hk] = res
        return res

    def detect_hero_archetypes(
        self,
        hero: str,
        item_ids: Iterable[str],
    ) -> list[tuple[HeroArchetype, float]]:
        """Score and rank a hero's catalog-derived archetypes against a live board's items."""
        archetypes = self.get_hero_archetypes(hero)
        if not archetypes:
            return []
        clean_ids = [str(iid).strip().lower() for iid in item_ids if str(iid).strip()]
        scored: list[tuple[HeroArchetype, float]] = []
        for arc in archetypes:
            score = 0.0
            for iid in clean_ids:
                if iid in arc.anchor_uniques:
                    score += 10.0
                if iid in ("genin_nutmeg", "shinobi_nutmeg") and "nutmeg" in arc.anchor_uniques:
                    score += 10.0
                if iid in arc.key_items:
                    score += 3.5
                mechs = set(self.produced_rates.get(iid, ())) | set(self.consumed_rates.get(iid, ()))
                for m, w in arc.core_mechanics.items():
                    if m in mechs:
                        score += w * 0.65
                toks = self.item_tokens.get(iid, frozenset())
                for tag in arc.signature_tags:
                    if tag in toks:
                        score += 1.2
            scored.append((arc, round(score, 2)))
        scored.sort(key=lambda x: (-x[1], x[0].archetype_id))
        return scored


# ---------------------------------------------------------------------------
# Cached Singleton & Public Convenience Functions
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2)
def get_synergy_graph(*, include_holiday: bool = False) -> SynergyGraph:
    """Return a cached Season 8 `SynergyGraph` built from the compiled catalog."""
    return SynergyGraph(include_holiday=include_holiday)


def clear_synergy_graph_cache() -> None:
    """Clear the cached `SynergyGraph` (primarily for tests)."""
    get_synergy_graph.cache_clear()


def get_hero_archetypes(hero: str) -> tuple[HeroArchetype, ...]:
    """Return catalog-derived `HeroArchetype`s for any of the 19 Season 8 heroes."""
    return get_synergy_graph().get_hero_archetypes(hero)


def detect_hero_archetypes(hero: str, item_ids: Iterable[str]) -> list[tuple[HeroArchetype, float]]:
    """Detect and rank the active Season 8 archetype(s) for `hero` given `item_ids`."""
    return get_synergy_graph().detect_hero_archetypes(hero, item_ids)
