"""Marginal Board-EV evaluator unifying shop buy/sell decisions with CP-SAT objectives.

Scores an entire board (or a marginal buy/sell/swap move) across the five signals that
drive CP-SAT placement and combat win-rate:
  1. Effective base power (matching ``placement._effective_base_power``)
  2. Bidirectional star potential (unifying catalog ``ItemDef.stars`` & wiki star tags)
  3. Hero Bag distinct-item capacity & hero-specific perks (unified across all 19 heroes
     via `load_official_bag_specs()`, including Enoch's `pumpkin_patch`, Ronan Cactus/Shield
     perimeter rules, and all 34 shop/unique bags)
  4. Mechanic & archetype synergy (producer/consumer links, hero core mechanics,
     active build-arc amplification, and on-board craft-pair value)
  5. Dynamic stamina-curve overdraft penalty (matching ``evaluate_stamina_curve``)

All functions are pure and side-effect free.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backpack_brawl_bot.models.ability_parser import BagSpec, load_official_bag_specs
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.guide_rules import is_season_2_present
from backpack_brawl_bot.models.schemas import ItemDef
from backpack_brawl_bot.solver.synergy import (
    _ARC_AFFINITIES,
    _hero_mechanic_weights,
    detect_build_arc,
    load_wiki_synergy_index,
)

# 2x3 Hero Bag (rows 2..3, cols 4..6) has 6 cells -> at most 6 non-overlapping items can touch it.
_HERO_BAG_MAX_DISTINCT_ITEMS: int = 6

_SHIELD_KEYWORDS: tuple[str, ...] = (
    "shield",
    "buckler",
    "aegis",
    "unbreakable_wall",
    "thornwall",
)


@dataclass(frozen=True)
class EvWeights:
    """Tunable weight vector for ``evaluate_board`` and ``delta_ev``."""

    base_power_weight: float = 1.0
    star_weight: float = 1.0
    hero_bag_weight: float = 1.0
    mechanic_weight: float = 1.0
    stamina_penalty_weight: float = 1.0
    star_realization_factor: float = 0.65
    max_stamina_ratio: float | None = None
    stamina_overdraft_unit: float = 8.0
    craft_pair_bonus: float = 3.5


_DEFAULT_EV_WEIGHTS_PATH = Path(__file__).resolve().parents[3] / "data" / "ev_weights_calibrated.json"
_EV_WEIGHTS_CACHE: tuple[Path, float, dict[str, EvWeights]] | None = None


def load_calibrated_ev_weights(hero: str, path: Path | None = None) -> EvWeights:
    """Load empirically calibrated ``EvWeights`` for ``hero`` if present, else defaults."""
    global _EV_WEIGHTS_CACHE
    resolved = path or _DEFAULT_EV_WEIGHTS_PATH
    if not resolved.is_file():
        return EvWeights()
    try:
        mtime = resolved.stat().st_mtime
    except OSError:
        return EvWeights()
    if _EV_WEIGHTS_CACHE is None or _EV_WEIGHTS_CACHE[0] != resolved or _EV_WEIGHTS_CACHE[1] != mtime:
        parsed: dict[str, EvWeights] = {}
        try:
            raw: Any = json.loads(resolved.read_text(encoding="utf-8"))
            by_hero = raw.get("by_hero") if isinstance(raw, dict) else None
            if isinstance(by_hero, dict):
                for h_key, entry in by_hero.items():
                    w_dict = entry.get("weights") if isinstance(entry, dict) else None
                    if not isinstance(w_dict, dict):
                        continue
                    parsed[str(h_key).strip().lower()] = EvWeights(
                        base_power_weight=max(0.5, min(2.0, float(w_dict.get("base_power_weight", 1.0)))),
                        star_weight=max(0.5, min(2.5, float(w_dict.get("star_weight", 1.0)))),
                        hero_bag_weight=max(0.5, min(2.0, float(w_dict.get("hero_bag_weight", 1.0)))),
                        mechanic_weight=max(0.5, min(2.5, float(w_dict.get("mechanic_weight", 1.0)))),
                        stamina_penalty_weight=max(0.5, min(2.0, float(w_dict.get("stamina_penalty_weight", 1.0)))),
                        star_realization_factor=max(0.4, min(0.9, float(w_dict.get("star_realization_factor", 0.65)))),
                        max_stamina_ratio=(
                            float(w_dict["max_stamina_ratio"])
                            if w_dict.get("max_stamina_ratio") is not None
                            else None
                        ),
                        stamina_overdraft_unit=max(4.0, min(16.0, float(w_dict.get("stamina_overdraft_unit", 8.0)))),
                        craft_pair_bonus=max(1.0, min(8.0, float(w_dict.get("craft_pair_bonus", 3.5)))),
                    )
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            parsed = {}
        _EV_WEIGHTS_CACHE = (resolved, mtime, parsed)
    hero_lower = hero.strip().lower()
    return _EV_WEIGHTS_CACHE[2].get(hero_lower, EvWeights())


@dataclass(frozen=True)
class BoardEval:
    """Exact additive decomposition of expected combat value for a board."""

    total_ev: float
    base_power_ev: float
    star_potential_ev: float
    hero_bag_ev: float
    mechanic_synergy_ev: float
    stamina_penalty: float
    per_item_ev: dict[str, float]


@dataclass(frozen=True)
class MarginalMoveEval:
    """Marginal EV impact of adding an offer (optionally dropping one board item)."""

    add_item_id: str
    drop_item_id: str | None
    delta_ev: float
    ev_per_gold: float
    ev_per_cell: float
    reasons: tuple[str, ...]


def _effective_base_power(item_def: ItemDef | None, hero_lower: str) -> float:
    """Mirror ``placement._effective_base_power`` with a gentle off-hero discount (never on Relics)."""
    if item_def is None:
        return 1.0
    bp = max(item_def.base_power, 0.5) if item_def.stamina_cost <= 0.0 else item_def.base_power
    item_rarity = (item_def.rarity or "").strip().lower()
    item_hero = (item_def.hero or "shared").strip().lower()
    if item_rarity != "relic" and item_hero not in ("", "shared", "neutral", hero_lower):
        bp *= 0.65
    return bp


_HERO_STARTING_BAGS_BY_HERO: dict[str, tuple[BagSpec, ...]] | None = None


def _get_hero_starting_bags(hero_lower: str) -> tuple[BagSpec, ...]:
    """Return all official Starting Hero Bags for `hero_lower` across all 19 heroes."""
    global _HERO_STARTING_BAGS_BY_HERO
    if _HERO_STARTING_BAGS_BY_HERO is None:
        by_hero: dict[str, list[BagSpec]] = defaultdict(list)
        for spec in load_official_bag_specs().values():
            if spec.is_starting_hero_bag and spec.hero and spec.hero != "shared":
                by_hero[spec.hero.strip().lower().replace("_", " ")].append(spec)
                by_hero[spec.hero.strip().lower()].append(spec)
        _HERO_STARTING_BAGS_BY_HERO = {
            k: tuple(dict.fromkeys(v)) for k, v in by_hero.items()
        }
    key = hero_lower.strip().lower()
    return _HERO_STARTING_BAGS_BY_HERO.get(key) or _HERO_STARTING_BAGS_BY_HERO.get(
        key.replace("_", " "), ()
    )


def _item_cell_count(item_def: ItemDef | None) -> int:
    if item_def is None or not item_def.cells:
        return 1
    return max(1, len(item_def.cells))


def _default_max_stamina_ratio(hero_lower: str, weights: EvWeights) -> float:
    if weights.max_stamina_ratio is not None:
        return weights.max_stamina_ratio
    if hero_lower == "enoch":
        return 1.35
    return 1.25


def _hero_bag_slot_value(
    item_id: str,
    item_def: ItemDef | None,
    hero_lower: str,
    cells_count: int,
    effective_unlocked: int,
    mech_fit_score: float,
    types_lower: frozenset[str],
    cooldown: float,
) -> float:
    """Compute one item's Starting Hero Bag value if positioned to touch the Hero Bag(s).

    Unifies all 19 heroes' Starting Hero Bags from ``load_official_bag_specs()`` alongside
    calibrated hero-specific perimeter priorities:
      - Base Hero Bag touch incentive: +1.5 per distinct touching item.
      - Multi-cell perimeter straddle bonus: +1.5 when room exists around the 2x3 bag.
      - Ronan (`warrior_backpack`): Cactus/Cactrio (+6.0), Shields (+3.0).
      - Enoch (`pumpkin_patch`): Pumpkins (+3.5) and Melee/Ranged/Pet activations inside.
      - All 19 heroes (including Sage's 2 satchels & Hob Gang's 3 packs): data-driven
        ``BagSpec`` tag & cooldown matching from ``official_encyclopedia.json``.
    """
    if item_def is not None and item_def.is_bag:
        return 0.0

    id_low = item_id.lower()
    tags_low = {t.lower() for t in item_def.tags} if item_def is not None else set()
    if item_def is not None and item_def.subtypes:
        tags_low.update(t.lower() for t in item_def.subtypes)
    tags_low |= set(types_lower)
    match_tokens = tags_low | {id_low}
    item_hero = (item_def.hero or "shared").strip().lower() if item_def is not None else "shared"

    # Gate base Hero Bag touch/straddle bonus on eligibility for targeted Hero Bags
    # (e.g., Enoch's `pumpkin_patch` only buffs melee/ranged/pet/pumpkin, not `rock`).
    hero_bags = _get_hero_starting_bags(hero_lower)
    eligible_for_starting_bag = True
    if hero_bags and not any(b.applies_to_all_items for b in hero_bags):
        all_elig = {t for b in hero_bags for t in (*b.eligible_tags, *b.shop_condition_tags)}
        eligible_for_starting_bag = (
            item_hero == hero_lower
            or bool(all_elig & match_tokens)
            or (hero_lower == "dorf" and bool(tags_low & {"gem", "mineral", "ore", "rock", "tool"}))
        )

    if not eligible_for_starting_bag:
        return 0.0

    val = 1.5
    if cells_count >= 2 and effective_unlocked >= 12:
        val += 1.5

    if hero_lower == "ronan":
        if id_low in ("cactus", "cactrio"):
            val += 6.0
        elif "shield" in tags_low or any(k in id_low for k in _SHIELD_KEYWORDS):
            val += 3.0
        elif item_hero == "ronan":
            val += 1.0
    elif hero_lower == "enoch":
        # Enoch's Starting Hero Bag is `pumpkin_patch` (eligible: melee, ranged, pet, pumpkin).
        if "pumpkin" in tags_low or "pumpkin" in id_low:
            val += 3.5
        elif item_hero == "enoch":
            val += 1.5
        if 0.0 < cooldown <= 3.5 and (
            item_hero == "enoch"
            or mech_fit_score > 0.0
            or bool(tags_low & {"weapon", "melee", "ranged", "pet", "pumpkin"})
        ):
            val += round(2.0 * (3.5 / max(1.6, cooldown)), 3)
        elif cooldown > 3.5 and item_hero == "enoch":
            val += 0.75
    elif hero_lower == "dorf":
        is_mineral_gem = any(
            k in id_low
            for k in (
                "ore",
                "coal",
                "ruby",
                "emerald",
                "sapphire",
                "amethyst",
                "diamond",
                "crystal",
                "lava_rock",
                "quartz_sprite",
                "pickaxe",
                "mining_pick",
                "warpick",
                "forge_hammer",
            )
        ) or bool(tags_low & {"gem", "mineral", "ore", "rock", "tool"})
        is_raw_common_mat = id_low in ("rock", "lumps_of_coal", "iron_ore")
        if is_mineral_gem:
            # Mining Chest econ peaks early/mid; decay raw mats late so combat gems/weapons win.
            if is_raw_common_mat and effective_unlocked >= 36:
                val += 1.0
            else:
                val += 3.5
        elif item_hero == "dorf":
            val += 2.0
    elif hero_lower == "mycella":
        # RareCroqs Mycella VODs: Sporeweaver's Sac only procs on Mushroom/Fungus activations
        # (never Axolotl Familiar or Spore Print Scroll).
        if id_low in ("axolotl_familiar", "spore_print_scroll"):
            val += 0.0
        elif bool(tags_low & {"fungus", "mushroom"}) or (
            id_low != "spore_print_scroll"
            and any(k in id_low for k in ("spore", "cap", "agaric", "mushroom", "walkermelon"))
        ):
            val += 4.5
    elif hero_lower == "buzz":
        if id_low == "sunflower":
            val += 4.5
        elif item_hero == "buzz" or bool(tags_low & {"plant", "pet"}):
            val += 2.0
    elif hero_lower == "zahir":
        # Bag of Bargains procs Burn (Day) / Poison (Night) on Weapon or Pet hits inside.
        if bool(tags_low & {"weapon", "melee", "ranged", "pet"}):
            val += 3.5
        elif item_hero == "zahir":
            val += 1.5
    elif hero_lower == "nymphedora":
        # Ranger's Satchel grants Blind at Dawn per Dragonleaf inside + proc on hits.
        if "dragonleaf" in id_low:
            val += 5.0
        elif bool(tags_low & {"weapon", "ranged", "melee", "pet", "plant"}):
            val += 2.5
        elif item_hero == "nymphedora":
            val += 1.5
    elif hero_lower == "pepper":
        # Cutting Board Bag procs Max HP on Melee/Ranged/Rat hit per Food inside; Potato spawns free food.
        if id_low == "potato":
            val += 4.5
        elif bool(tags_low & {"food", "weapon", "melee", "ranged", "rat", "tool"}):
            val += 3.0
        elif item_hero == "pepper":
            val += 1.5
    elif hero_lower == "chana":
        # Wizard's Pouch grants Mana on fast inside activations; Starbloom is the 6-star mana anchor.
        if id_low == "starbloom":
            val += 4.5
        elif 0.0 < cooldown <= 3.5 and (item_hero == "chana" or bool(tags_low & {"weapon", "magic", "wand", "staff"})):
            val += 3.0
        elif item_hero == "chana":
            val += 1.5
    elif hero_lower == "skara":
        # Bloody Backpack procs dual Bleed on weapon/pet hits inside & boosts Bandage/Potion.
        if id_low == "bandage" or bool(tags_low & {"weapon", "melee", "ranged", "pet", "potion"}):
            val += 3.5
        elif item_hero == "skara":
            val += 1.5
    elif hero_lower == "maximus":
        # Templar's Backpack procs Armor on inside activations and triggers Light shop bonus.
        if "light" in tags_low or id_low == "lumen":
            val += 4.0
        elif item_hero == "maximus":
            val += 2.0
    else:
        # Unified data-driven Starting Hero Bag scoring for remaining heroes (Fern, Sage, Tink,
        # Kragg, Harkon, Morrow, Celeste, Hob Gang) from `load_official_bag_specs()`.
        best_spec_bonus = 0.0
        for bspec in _get_hero_starting_bags(hero_lower):
            if bspec.bonus_value <= 0.0 or not bspec.eligible_tags:
                continue
            elig = set(bspec.eligible_tags)
            shop_tags = set(bspec.shop_condition_tags)
            if shop_tags & match_tokens:
                best_spec_bonus = max(best_spec_bonus, min(4.5, bspec.bonus_value + 1.0))
            elif elig & match_tokens:
                if bspec.requires_cooldown and cooldown <= 0.0:
                    continue
                if not bspec.applies_to_all_items:
                    best_spec_bonus = max(best_spec_bonus, min(4.0, bspec.bonus_value))
                elif item_hero == hero_lower or (0.0 < cooldown <= 3.5):
                    best_spec_bonus = max(best_spec_bonus, min(3.0, bspec.bonus_value * 0.65))
        if best_spec_bonus > 0.0:
            val += round(best_spec_bonus, 3)
        elif item_hero == hero_lower:
            val += 1.5

    return val


def _collect_star_specs(
    item_def: ItemDef | None,
    wiki_star_tags: frozenset[str],
    wiki_star_count: int,
) -> list[tuple[frozenset[str], float]]:
    """Return `(required_tags_lower, bonus)` slots from catalog stars + wiki star tags."""
    specs: list[tuple[frozenset[str], float]] = []
    if item_def is not None and item_def.stars:
        for star in item_def.stars:
            if star.bonus > 0.0:
                specs.append((frozenset(t.lower() for t in star.tag_filter), float(star.bonus)))

    if wiki_star_tags:
        covered_tags: set[str] = set()
        for req, _ in specs:
            covered_tags.update(req)
        missing = wiki_star_tags - covered_tags
        if missing:
            extra_slots = max(1, min(3, wiki_star_count or 1)) if not specs else 1
            for _ in range(extra_slots):
                specs.append((frozenset(missing), 2.0))

    specs.sort(key=lambda s: s[1], reverse=True)
    return specs


def evaluate_board(
    board_item_ids: Sequence[str],
    catalog: Catalog,
    *,
    hero: str = "enoch",
    round_num: int = 1,
    unlocked_cells: int = 20,
    hero_stamina_regen: float = 1.15,
    weights: EvWeights | None = None,
) -> BoardEval:
    """Score a board using CP-SAT's star, Hero Bag, mechanic, and stamina objectives.

    Returns a ``BoardEval`` whose ``total_ev`` equals
    ``base_power_ev + star_potential_ev + hero_bag_ev + mechanic_synergy_ev - stamina_penalty``.
    For boards with duplicate item IDs, ``per_item_ev[item_id]`` reports the mean EV per copy.
    """
    hero_lower = hero.strip().lower() or "enoch"
    w = weights if weights is not None else load_calibrated_ev_weights(hero_lower)
    items_list = [str(iid) for iid in board_item_ids if str(iid).strip()]
    if not items_list:
        return BoardEval(
            total_ev=0.0,
            base_power_ev=0.0,
            star_potential_ev=0.0,
            hero_bag_ev=0.0,
            mechanic_synergy_ev=0.0,
            stamina_penalty=0.0,
            per_item_ev={},
        )

    synergy_index = load_wiki_synergy_index()
    n = len(items_list)
    item_defs: list[ItemDef | None] = [catalog.items.get(iid) for iid in items_list]
    profiles = [synergy_index.get(iid.lower()) for iid in items_list]
    is_bag_flags = [bool(idef is not None and idef.is_bag) for idef in item_defs]
    cells_counts = [_item_cell_count(idef) for idef in item_defs]

    # `unlocked_cells` already reflects all placed bags on the physical 6x9 (54-cell) board.
    occupied_cells = sum(cells_counts[i] for i in range(n) if not is_bag_flags[i])
    effective_unlocked = max(1, min(54, int(unlocked_cells)))
    fit_scale = (
        1.0
        if occupied_cells <= effective_unlocked
        else effective_unlocked / float(occupied_cells)
    )

    # Precompute tags, mechanics, and cooldown per instance.
    item_tags: list[frozenset[str]] = []
    prod_mechs: list[frozenset[str]] = []
    cons_mechs: list[frozenset[str]] = []
    cooldowns: list[float] = []
    for i in range(n):
        idef = item_defs[i]
        prof = profiles[i]
        tags_set: set[str] = set()
        if idef is not None:
            tags_set.update(t.lower() for t in idef.tags)
        if prof is not None:
            tags_set.update(prof.types)
            prod = set(prof.mechanics_produced)
            cons = set(prof.mechanics_consumed)
            cd = prof.cooldown if prof.cooldown > 0.0 else (idef.cooldown if idef else 0.0)
        else:
            prod = set()
            cons = set()
            cd = idef.cooldown if idef is not None else 0.0
        if idef is not None:
            if idef.thorns_gain > 0:
                prod.add("thorns")
            if idef.bleed_apply > 0:
                prod.add("bleed")
            if idef.curse_apply > 0:
                prod.add("curse")
            if idef.poison_apply > 0:
                prod.add("poison")
            if idef.burn_apply > 0:
                prod.add("burn")
            if idef.lifesteal_gain > 0:
                prod.add("lifesteal")
            if idef.armor_gain > 0:
                prod.add("armor")
        item_tags.append(frozenset(tags_set))
        prod_mechs.append(frozenset(prod))
        cons_mechs.append(frozenset(cons))
        cooldowns.append(float(cd))

    # 1. Base power EV
    inst_base = [0.0] * n
    for i in range(n):
        if is_bag_flags[i]:
            # Bags unlock cells rather than dealing direct combat damage.
            inst_base[i] = 0.5 * cells_counts[i] * w.base_power_weight
        else:
            inst_base[i] = (
                _effective_base_power(item_defs[i], hero_lower)
                * fit_scale
                * w.base_power_weight
            )

    # 2. Bidirectional star potential EV (CP-SAT ItemDef.stars + wiki star_target_tags)
    inst_star = [0.0] * n
    density_boost = 1.0 if effective_unlocked >= 24 else 0.90
    realization = w.star_realization_factor * density_boost

    for i in range(n):
        if is_bag_flags[i]:
            continue
        prof_i = profiles[i]
        specs = _collect_star_specs(
            item_defs[i],
            prof_i.star_target_tags if prof_i is not None else frozenset(),
            prof_i.star_count if prof_i is not None else 0,
        )
        if not specs:
            continue
        # Track how many of i's stars each neighbor j has already activated (preferring
        # distinct neighbors first, and capping any single neighbor by min(2, cells_j)).
        idef_i = item_defs[i]
        rar_i = (idef_i.rarity or "").strip().lower() if idef_i is not None else ""
        hub_mult = 1.8 if rar_i in ("relic", "unique") else 1.0
        neighbor_uses: dict[int, int] = defaultdict(int)
        for req_tags, bonus in specs:
            best_j: int | None = None
            best_key: tuple[int, float, int] | None = None
            for j in range(n):
                if j == i or is_bag_flags[j]:
                    continue
                max_touches = min(2, cells_counts[j])
                if neighbor_uses[j] >= max_touches:
                    continue
                if req_tags and not (req_tags & item_tags[j]):
                    continue
                # Prefer unused distinct neighbors, then higher-power targets.
                key = (neighbor_uses[j], -inst_base[j], j)
                if best_key is None or key < best_key:
                    best_key = key
                    best_j = j
            if best_j is not None:
                neighbor_uses[best_j] += 1
                val = bonus * hub_mult * realization * fit_scale * w.star_weight
                inst_star[i] += 0.6 * val
                inst_star[best_j] += 0.4 * val

    # 3. Hero Bag distinct-item capacity bonus
    hero_mechs = _hero_mechanic_weights(hero_lower)
    hero_mech_keys = frozenset(hero_mechs.keys())
    raw_hero_mech_fit = [0.0] * n
    for i in range(n):
        if is_bag_flags[i]:
            continue
        all_m = prod_mechs[i] | cons_mechs[i]
        fit = sum(hero_mechs.get(m, 0.0) * 0.55 for m in all_m)
        idef = item_defs[i]
        item_hero = (idef.hero or "shared").strip().lower() if idef is not None else "shared"
        rarity = (idef.rarity or "common").strip().lower() if idef is not None else "common"
        if item_hero not in (hero_lower,) and rarity in ("common", "uncommon") and fit > 0.0:
            fit *= 0.45
        raw_hero_mech_fit[i] = min(5.0, fit)

    hb_candidates: list[tuple[float, int]] = []
    for i in range(n):
        if is_bag_flags[i]:
            continue
        prof_i = profiles[i]
        hb_val = _hero_bag_slot_value(
            items_list[i],
            item_defs[i],
            hero_lower,
            cells_counts[i],
            effective_unlocked,
            raw_hero_mech_fit[i],
            prof_i.types if prof_i is not None else frozenset(),
            cooldowns[i],
        )
        if hb_val > 0.0:
            hb_candidates.append((hb_val, i))

    hb_candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    hero_bags = _get_hero_starting_bags(hero_lower)
    hb_cells_total = sum(b.cell_count for b in hero_bags) if hero_bags else _HERO_BAG_MAX_DISTINCT_ITEMS
    hb_capacity = min(max(_HERO_BAG_MAX_DISTINCT_ITEMS, hb_cells_total), max(1, effective_unlocked // 3))
    inst_hb = [0.0] * n
    for hb_val, i in hb_candidates[:hb_capacity]:
        inst_hb[i] = hb_val * fit_scale * w.hero_bag_weight

    # Placed non-starting shop/unique bags (e.g. `bag_of_lost_souls`, `fanny_pack`, `bottom_trawl`,
    # `toolbox`, `retiarius_net`) earn bag-synergy EV attributed to the bag itself so non-bag
    # `per_item_ev` stays invariant while `delta_ev` accurately values shop bags (`medium_bag` -> 0.0).
    all_bag_specs = load_official_bag_specs()
    for i in range(n):
        if not is_bag_flags[i]:
            continue
        bid_low = items_list[i].lower()
        bspec = all_bag_specs.get(bid_low)
        idef_bag = item_defs[i]
        if bspec is not None:
            if bspec.is_starting_hero_bag or bspec.bonus_value <= 0.0 or not bspec.eligible_tags:
                continue
            elig_tags = frozenset(bspec.eligible_tags)
            bag_val = bspec.bonus_value
            req_cd = bspec.requires_cooldown
            bag_cap = max(1, bspec.cell_count or cells_counts[i])
        elif idef_bag is not None and idef_bag.bag_bonus_value > 0.0 and idef_bag.bag_bonus_tags:
            if idef_bag.is_starting_hero_bag:
                continue
            elig_tags = frozenset(t.lower() for t in idef_bag.bag_bonus_tags)
            bag_val = idef_bag.bag_bonus_value
            req_cd = "speed" in elig_tags
            bag_cap = max(1, cells_counts[i])
        else:
            continue
        matched_count = 0
        for j in range(n):
            if is_bag_flags[j]:
                continue
            if req_cd and cooldowns[j] <= 0.0:
                continue
            j_tokens = item_tags[j] | {items_list[j].lower()}
            if elig_tags & j_tokens:
                matched_count += 1
        if matched_count > 0:
            slots_used = min(bag_cap, matched_count)
            inst_hb[i] += round(bag_val * 0.5 * slots_used * w.hero_bag_weight, 4)

    # 4. Mechanic synergy, build-arc alignment, and on-board craft pairs
    arc_summary = detect_build_arc(
        items_list,
        catalog=catalog,
        hero=hero_lower,
        hero_stamina_regen=hero_stamina_regen,
        round_num=round_num,
    )
    inst_mech = [0.0] * n
    pairwise_mech = [0.0] * n

    for i in range(n):
        if is_bag_flags[i]:
            continue
        if is_season_2_present(items_list[i]):
            inst_mech[i] -= 6.0
            continue
        inst_mech[i] += raw_hero_mech_fit[i]
        if arc_summary.arc in _ARC_AFFINITIES:
            aff = _ARC_AFFINITIES[arc_summary.arc]
            arc_pts = sum(aff[m] * 0.35 for m in (prod_mechs[i] | cons_mechs[i]) if m in aff)
            inst_mech[i] += min(3.5, arc_pts)

    for i in range(n):
        if is_bag_flags[i]:
            continue
        for j in range(i + 1, n):
            if is_bag_flags[j]:
                continue
            # Identical duplicate Foods do not trigger Backpack Brawl's distinct-Food adjacency haste.
            if items_list[i].lower() == items_list[j].lower() and "food" in item_tags[i]:
                continue
            direct = (prod_mechs[i] & cons_mechs[j]) | (cons_mechs[i] & prod_mechs[j])
            stacked = ((prod_mechs[i] & prod_mechs[j]) & hero_mech_keys) - direct
            pair_pts = min(5.0, 2.5 * len(direct)) + min(2.5, 1.0 * len(stacked))
            if pair_pts > 0.0:
                pairwise_mech[i] += 0.5 * pair_pts
                pairwise_mech[j] += 0.5 * pair_pts

    for i in range(n):
        inst_mech[i] += min(8.0, pairwise_mech[i])

    # Distinct-type Food Adjacency Haste (+10% faster per distinct adjacent Food type)
    # and On-Shop-Entered economy generators (Cauldron, Rat King's Crown, Mystery Stew, etc.).
    food_indices = [i for i in range(n) if not is_bag_flags[i] and "food" in item_tags[i]]
    if len(food_indices) >= 2:
        distinct_food_ids = {items_list[i].lower() for i in food_indices}
        if len(distinct_food_ids) >= 2:
            for fi in food_indices:
                other_types = len(distinct_food_ids - {items_list[fi].lower()})
                inst_mech[fi] += min(4.8, 1.25 * other_types)

    _on_shop_econ_per_round: dict[str, float] = {
        "cauldron": 0.95,
        "shovel": 0.85,
        "gold_attuned_shovel": 0.95,
        "fishing_rod": 0.70,
        "rickety_mining_cart": 0.90,
        "rat_king_s_crown": 1.0,
        "mystery_stew": 0.90,
        "trick_or_treat_bucket": 0.85,
        "golden_egg": 0.70,
        "treasure_chest": 0.75,
    }
    rem_rounds = max(0, 13 - int(round_num))
    if rem_rounds > 0:
        for i in range(n):
            if is_bag_flags[i]:
                continue
            rate = _on_shop_econ_per_round.get(items_list[i].lower(), 0.0)
            if rate > 0.0:
                inst_mech[i] += min(8.0, rate * rem_rounds)

    # Ronan first-shield coverage bonus: going 0 -> 1 shield is mission-critical for Block &
    # Warrior Backpack triggers, ensuring UpgradeSwap willingly replaces weak clutter for a shield.
    if hero_lower == "ronan":
        first_shield_idx = next(
            (
                i
                for i in range(n)
                if not is_bag_flags[i]
                and "shield_spikes" not in items_list[i].lower()
                and (
                    "shield" in item_tags[i]
                    or any(k in items_list[i].lower() for k in _SHIELD_KEYWORDS)
                )
            ),
            None,
        )
        if first_shield_idx is not None:
            inst_mech[first_shield_idx] += 12.0

    # On-board 2-ingredient craft pairs (each instance can participate in at most one pair).
    used_for_craft: set[int] = set()
    indices_by_id: dict[str, list[int]] = defaultdict(list)
    for i, iid in enumerate(items_list):
        if not is_bag_flags[i]:
            indices_by_id[iid].append(i)

    for rec in catalog.recipes.values():
        a_id, b_id = rec.ingredients
        res_def = catalog.items.get(rec.result_id)
        if res_def is not None:
            res_hero = (res_def.hero or "shared").strip().lower()
            if res_hero not in ("", "shared", "neutral", hero_lower):
                continue
        if a_id == b_id:
            avail = [idx for idx in indices_by_id.get(a_id, ()) if idx not in used_for_craft]
            if len(avail) >= 2:
                i1, i2 = avail[0], avail[1]
                used_for_craft.add(i1)
                used_for_craft.add(i2)
                inst_mech[i1] += 0.5 * w.craft_pair_bonus
                inst_mech[i2] += 0.5 * w.craft_pair_bonus
        else:
            avail_a = [idx for idx in indices_by_id.get(a_id, ()) if idx not in used_for_craft]
            avail_b = [idx for idx in indices_by_id.get(b_id, ()) if idx not in used_for_craft]
            if avail_a and avail_b:
                i1, i2 = avail_a[0], avail_b[0]
                used_for_craft.add(i1)
                used_for_craft.add(i2)
                inst_mech[i1] += 0.5 * w.craft_pair_bonus
                inst_mech[i2] += 0.5 * w.craft_pair_bonus

    for i in range(n):
        inst_mech[i] = inst_mech[i] * fit_scale * w.mechanic_weight

    # 5. Dynamic stamina-curve overdraft penalty
    regen = max(0.4, arc_summary.effective_stamina_regen)
    demand = arc_summary.stamina_demand_per_sec
    max_ratio = _default_max_stamina_ratio(hero_lower, w)
    budget = regen * max_ratio

    stam_rates = [0.0] * n
    weapons_count = 0
    for i in range(n):
        idef = item_defs[i]
        if idef is None or is_bag_flags[i]:
            continue
        if "weapon" in item_tags[i] or idef.stamina_cost > 0.0:
            weapons_count += 1
        if idef.stamina_cost > 0.0:
            cd = idef.cooldown if idef.cooldown > 0.0 else 2.2
            stam_rates[i] = idef.stamina_cost / cd

    inst_stam_pen = [0.0] * n
    if demand > budget and sum(stam_rates) > 0.0:
        excess_ratio = (demand / regen) - max_ratio
        excess_rate = demand - budget
        raw_pen = (
            w.stamina_overdraft_unit * (0.65 * excess_ratio + 0.70 * (excess_ratio**1.35))
            + 3.0 * excess_rate
        )
        if weapons_count <= 1 and excess_ratio < 0.2:
            raw_pen *= 0.5
        total_pen = raw_pen * w.stamina_penalty_weight
        rate_sum = sum(stam_rates)
        for i in range(n):
            if stam_rates[i] > 0.0:
                inst_stam_pen[i] = total_pen * (stam_rates[i] / rate_sum)

    # Exact additive aggregation
    base_power_ev = round(sum(inst_base), 4)
    star_potential_ev = round(sum(inst_star), 4)
    hero_bag_ev = round(sum(inst_hb), 4)
    mechanic_synergy_ev = round(sum(inst_mech), 4)
    stamina_penalty = round(sum(inst_stam_pen), 4)
    total_ev = round(
        base_power_ev + star_potential_ev + hero_bag_ev + mechanic_synergy_ev - stamina_penalty,
        4,
    )

    per_id_totals: dict[str, list[float]] = defaultdict(list)
    for i, iid in enumerate(items_list):
        ev_i = inst_base[i] + inst_star[i] + inst_hb[i] + inst_mech[i] - inst_stam_pen[i]
        per_id_totals[iid].append(ev_i)

    per_item_ev = {
        iid: round(sum(vals), 4) for iid, vals in per_id_totals.items()
    }

    return BoardEval(
        total_ev=total_ev,
        base_power_ev=base_power_ev,
        star_potential_ev=star_potential_ev,
        hero_bag_ev=hero_bag_ev,
        mechanic_synergy_ev=mechanic_synergy_ev,
        stamina_penalty=stamina_penalty,
        per_item_ev=per_item_ev,
    )


def delta_ev(
    board_item_ids: Sequence[str],
    add_item_id: str,
    catalog: Catalog,
    *,
    drop_item_id: str | None = None,
    hero: str = "enoch",
    gold_cost: int = 1,
    round_num: int = 1,
    unlocked_cells: int = 20,
    hero_stamina_regen: float = 1.15,
    weights: EvWeights | None = None,
) -> MarginalMoveEval:
    """Compute exact ``EV(board - drop + add) - EV(board)`` normalized by gold and cell footprint."""
    before = evaluate_board(
        board_item_ids,
        catalog,
        hero=hero,
        round_num=round_num,
        unlocked_cells=unlocked_cells,
        hero_stamina_regen=hero_stamina_regen,
        weights=weights,
    )

    after_ids = [str(iid) for iid in board_item_ids]
    if drop_item_id is not None:
        try:
            idx = after_ids.index(drop_item_id)
        except ValueError as exc:
            raise ValueError(f"drop_item_id {drop_item_id!r} not present on board") from exc
        after_ids.pop(idx)
    after_ids.append(add_item_id)

    add_def = catalog.items.get(add_item_id)
    add_cells = _item_cell_count(add_def)
    after_unlocked = (
        min(54, int(unlocked_cells) + add_cells)
        if (add_def is not None and add_def.is_bag)
        else int(unlocked_cells)
    )
    after = evaluate_board(
        after_ids,
        catalog,
        hero=hero,
        round_num=round_num,
        unlocked_cells=after_unlocked,
        hero_stamina_regen=hero_stamina_regen,
        weights=weights,
    )

    d_total = round(after.total_ev - before.total_ev, 4)
    d_base = round(after.base_power_ev - before.base_power_ev, 4)
    d_star = round(after.star_potential_ev - before.star_potential_ev, 4)
    d_hb = round(after.hero_bag_ev - before.hero_bag_ev, 4)
    d_mech = round(after.mechanic_synergy_ev - before.mechanic_synergy_ev, 4)
    d_stam = round(after.stamina_penalty - before.stamina_penalty, 4)

    eff_gold = max(1, int(gold_cost))

    reasons: list[str] = []
    if drop_item_id is not None:
        reasons.append(f"swap({drop_item_id}->{add_item_id})")
    if abs(d_base) >= 0.05:
        reasons.append(f"base({d_base:+.2f})")
    if abs(d_star) >= 0.05:
        reasons.append(f"star({d_star:+.2f})")
    if abs(d_hb) >= 0.05:
        reasons.append(f"hero_bag({d_hb:+.2f})")
    if abs(d_mech) >= 0.05:
        reasons.append(f"mech({d_mech:+.2f})")
    if d_stam >= 0.05:
        reasons.append(f"stamina_pen({-d_stam:+.2f})")
    elif d_stam <= -0.05:
        reasons.append(f"stamina_relief({-d_stam:+.2f})")

    return MarginalMoveEval(
        add_item_id=add_item_id,
        drop_item_id=drop_item_id,
        delta_ev=d_total,
        ev_per_gold=round(d_total / eff_gold, 4),
        ev_per_cell=round(d_total / add_cells, 4),
        reasons=tuple(reasons),
    )


def best_swap_for_offer(
    board_item_ids: Sequence[str],
    add_item_id: str,
    catalog: Catalog,
    *,
    hero: str = "enoch",
    gold_cost: int = 1,
    round_num: int = 1,
    unlocked_cells: int = 20,
    hero_stamina_regen: float = 1.15,
    protected_ids: frozenset[str] | set[str] = frozenset(),
    weights: EvWeights | None = None,
    min_delta_ev: float = 0.0,
) -> MarginalMoveEval | None:
    """Return the highest-EV unprotected board item to evict for ``add_item_id``, or ``None``.

    Evaluates exact marginal swaps ``EV(board - drop + add) - EV(board)`` across every distinct
    unprotected non-bag item on ``board_item_ids`` and returns the best strictly improving move.
    """
    if not board_item_ids:
        return None

    protected = frozenset(protected_ids)
    candidates: list[str] = []
    seen: set[str] = set()
    for raw_id in board_item_ids:
        iid = str(raw_id)
        if iid in seen or iid in protected:
            continue
        seen.add(iid)
        idef = catalog.items.get(iid)
        if idef is not None and idef.is_bag:
            continue
        candidates.append(iid)

    best_move: MarginalMoveEval | None = None
    best_key: tuple[float, float, float, str] | None = None
    for drop_id in candidates:
        move = delta_ev(
            board_item_ids,
            add_item_id,
            catalog,
            drop_item_id=drop_id,
            hero=hero,
            gold_cost=gold_cost,
            round_num=round_num,
            unlocked_cells=unlocked_cells,
            hero_stamina_regen=hero_stamina_regen,
            weights=weights,
        )
        if move.delta_ev <= min_delta_ev:
            continue
        # Maximize delta_ev, then ev_per_cell, then ev_per_gold; tie-break deterministically.
        key = (move.delta_ev, move.ev_per_cell, move.ev_per_gold, "")
        if best_key is None or key[:3] > best_key[:3] or (
            key[:3] == best_key[:3] and drop_id < (best_move.drop_item_id or "")
        ):
            best_key = (move.delta_ev, move.ev_per_cell, move.ev_per_gold, drop_id)
            best_move = move

    return best_move


class BoardEvaluator:
    """Stateful convenience wrapper binding catalog, hero, regen, and EV weights."""

    def __init__(
        self,
        catalog: Catalog,
        *,
        hero: str = "enoch",
        hero_stamina_regen: float = 1.15,
        weights: EvWeights | None = None,
    ) -> None:
        self.catalog = catalog
        self.hero = hero
        self.hero_stamina_regen = hero_stamina_regen
        self.weights = weights

    def evaluate(
        self,
        board_item_ids: Sequence[str],
        *,
        round_num: int = 1,
        unlocked_cells: int = 20,
    ) -> BoardEval:
        """Evaluate ``board_item_ids`` with this evaluator's bound settings."""
        return evaluate_board(
            board_item_ids,
            self.catalog,
            hero=self.hero,
            round_num=round_num,
            unlocked_cells=unlocked_cells,
            hero_stamina_regen=self.hero_stamina_regen,
            weights=self.weights,
        )

    def delta_ev(
        self,
        board_item_ids: Sequence[str],
        add_item_id: str,
        *,
        drop_item_id: str | None = None,
        gold_cost: int = 1,
        round_num: int = 1,
        unlocked_cells: int = 20,
    ) -> MarginalMoveEval:
        """Compute exact marginal move EV for adding ``add_item_id``."""
        return delta_ev(
            board_item_ids,
            add_item_id,
            self.catalog,
            drop_item_id=drop_item_id,
            hero=self.hero,
            gold_cost=gold_cost,
            round_num=round_num,
            unlocked_cells=unlocked_cells,
            hero_stamina_regen=self.hero_stamina_regen,
            weights=self.weights,
        )

    def best_swap_for_offer(
        self,
        board_item_ids: Sequence[str],
        add_item_id: str,
        *,
        gold_cost: int = 1,
        round_num: int = 1,
        unlocked_cells: int = 20,
        protected_ids: frozenset[str] | set[str] = frozenset(),
        min_delta_ev: float = 0.0,
    ) -> MarginalMoveEval | None:
        """Return best net-positive eviction swap for ``add_item_id``, if any."""
        return best_swap_for_offer(
            board_item_ids,
            add_item_id,
            self.catalog,
            hero=self.hero,
            gold_cost=gold_cost,
            round_num=round_num,
            unlocked_cells=unlocked_cells,
            hero_stamina_regen=self.hero_stamina_regen,
            protected_ids=protected_ids,
            weights=self.weights,
            min_delta_ev=min_delta_ev,
        )

    def rank_offers(
        self,
        board_item_ids: Sequence[str],
        offers: Iterable[tuple[str, int]],
        *,
        round_num: int = 1,
        unlocked_cells: int = 20,
    ) -> list[MarginalMoveEval]:
        """Rank `(item_id, gold_cost)` offers by `ev_per_gold`, `ev_per_cell`, and `delta_ev`."""
        scored = [
            self.delta_ev(
                board_item_ids,
                item_id,
                gold_cost=cost,
                round_num=round_num,
                unlocked_cells=unlocked_cells,
            )
            for item_id, cost in offers
        ]
        scored.sort(key=lambda m: (m.ev_per_gold, m.ev_per_cell, m.delta_ev), reverse=True)
        return scored
