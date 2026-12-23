"""Hard-constrained Relic (<=1) & Round-8 Unique (<=1) synergy matrix and live scorers."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    ItemDef,
    rotate_cells,
    rotate_stars,
    unique_rotations,
)
from backpack_brawl_bot.synergy_engine.graph import (
    ALL_HEROES,
    BOARD_COLS,
    BOARD_ROWS,
    HERO_CORE_MECHANICS,
    MECHANIC_WEIGHTS,
    OWNED_HEROES,
    SAGE_NUTMEG_LINEAGE,
    SynergyGraph,
    get_synergy_graph,
    normalize_hero_key,
)
from backpack_brawl_bot.synergy_engine.models import RelicUniquePairAssessment

# Number of Unique choices offered at Round 8 in Backpack Brawl.
ROUND8_UNIQUE_OFFER_COUNT: int = 3

# Default path for the live audited account Relic collection snapshot (Tab S8+).
DEFAULT_UNLOCKED_RELICS_PATH: Path = (
    Path(__file__).resolve().parents[3] / "data" / "unlocked_relics.json"
)


def load_account_unlocked_relics(path: Path | None = None) -> frozenset[str] | None:
    """Load audited unlocked Relic IDs from `data/unlocked_relics.json`, or None if absent."""
    target = path or DEFAULT_UNLOCKED_RELICS_PATH
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_ids = payload.get("unlocked_ids")
    if isinstance(raw_ids, list):
        ids = frozenset(str(r).strip().lower() for r in raw_ids if str(r).strip())
        return ids or None
    entries = payload.get("unlocked")
    if isinstance(entries, list):
        ids = frozenset(
            str(e.get("id", "")).strip().lower()
            for e in entries
            if isinstance(e, dict) and str(e.get("id", "")).strip()
        )
        return ids or None
    return None


def get_unlocked_relics_for_heroes(
    owned_heroes: Iterable[str] | None = None,
    *,
    catalog: Catalog | None = None,
) -> frozenset[str]:
    """Return Relic IDs unlocked given `owned_heroes` (baseline Relics + owned-hero Emerald unlocks)."""
    cat = catalog or get_synergy_graph().catalog
    owned = {normalize_hero_key(h) for h in (owned_heroes or OWNED_HEROES)}
    unlocked: set[str] = set()
    for iid, item in cat.items.items():
        if item.rarity.strip().lower() != "relic":
            continue
        uh = normalize_hero_key(item.unlock_hero) if item.unlock_hero else "shared"
        if uh == "shared" or uh in owned:
            unlocked.add(iid)
    return frozenset(unlocked)


def resolve_unique_lineage(item_id: str, item: ItemDef | None) -> str | None:
    """Return canonical Round-8 Unique lineage ID if `item_id` consumes the 1-Unique slot, else None."""
    iid = item_id.strip().lower()
    if iid in SAGE_NUTMEG_LINEAGE:
        return "nutmeg"
    if item is None:
        return None
    # Starting Hero Bags NEVER consume the Round-8 Unique slot.
    if item.is_starting_hero_bag:
        return None
    if item.is_round8_unique:
        return iid
    return None


def validate_run_constraints(
    hero: str,
    item_ids: Iterable[str],
    *,
    unlocked_relics: Iterable[str] | None = None,
    catalog: Catalog | None = None,
) -> list[str]:
    """Validate Season 8 hard run constraints (<=1 Relic, <=1 hero Round-8 Unique, Starting Bags exempt)."""
    hk = normalize_hero_key(hero)
    cat = catalog or get_synergy_graph().catalog
    errors: list[str] = []

    if hk not in ALL_HEROES:
        errors.append(f"Unknown hero '{hero}' (expected one of 19 Season 8 heroes).")

    allowed_relics: frozenset[str] | None = (
        frozenset(str(r).strip().lower() for r in unlocked_relics if str(r).strip())
        if unlocked_relics is not None
        else None
    )

    relic_hits: list[str] = []
    unique_instances: list[tuple[str, str]] = []  # (raw_item_id, lineage_id)
    unique_lineages: dict[str, list[str]] = {}
    starting_bag_hits: list[str] = []

    for raw_id in item_ids:
        iid = str(raw_id).strip().lower()
        if not iid:
            continue
        item = cat.items.get(iid)
        if item is None:
            errors.append(f"Unknown item_id '{iid}' not found in compiled catalog.")
            continue

        item_hero = normalize_hero_key(item.hero)
        rarity = item.rarity.strip().lower()

        # 1. Shared Relics (zero off-hero restriction, <= 1 per run)
        if rarity == "relic":
            relic_hits.append(iid)
            if allowed_relics is not None and iid not in allowed_relics:
                errors.append(
                    f"Relic '{iid}' is locked (not in allowed unlocked_relics set)."
                )
            continue

        # 2. Starting Hero Bags (NEVER count against Round-8 Unique cap, must match hero)
        if item.is_starting_hero_bag:
            starting_bag_hits.append(iid)
            if hk in ALL_HEROES and item_hero != hk:
                errors.append(
                    f"Cross-hero Starting Hero Bag '{iid}' belongs to '{item_hero}', not '{hk}'."
                )
            continue

        # 3. Round-8 Uniques + Sage's Nutmeg evolution lineage (<= 1 per run, must match hero)
        lineage = resolve_unique_lineage(iid, item)
        if lineage is not None:
            unique_instances.append((iid, lineage))
            unique_lineages.setdefault(lineage, []).append(iid)
            if hk in ALL_HEROES and item_hero != hk:
                errors.append(
                    f"Cross-hero Round-8 Unique '{iid}' belongs to '{item_hero}', not '{hk}'."
                )
            continue

        # 4. Regular hero-exclusive items must match `hero`
        if hk in ALL_HEROES and item_hero not in ("shared", hk):
            errors.append(
                f"Cross-hero item '{iid}' belongs to '{item_hero}', not '{hk}'."
            )

    # Hard Relic cap: <= 1 Relic total per run.
    if len(relic_hits) > 1:
        errors.append(
            f"Relic cap violated: found {len(relic_hits)} Relics ({', '.join(relic_hits)}); "
            "at most 1 Relic is allowed per run."
        )

    # Hard Round-8 Unique cap: <= 1 Round-8 Unique lineage per run (and no duplicate non-lineage Uniques).
    if len(unique_lineages) > 1:
        found = ", ".join(
            f"{lin}({','.join(ids)})" if len(ids) > 1 or ids[0] != lin else lin
            for lin, ids in sorted(unique_lineages.items())
        )
        errors.append(
            f"Round-8 Unique cap violated: found {len(unique_lineages)} Unique lineages ({found}); "
            "at most 1 Round-8 Unique is allowed per run."
        )
    else:
        for lin, ids in unique_lineages.items():
            # Reject duplicate copies of the exact same Unique (e.g. 2x `thornwall`),
            # while allowing distinct stages of Sage's Nutmeg lineage (`nutmeg` -> `genin_nutmeg`/`shinobi_nutmeg`).
            if len(ids) > len(set(ids)):
                errors.append(
                    f"Duplicate Round-8 Unique '{lin}' appeared {len(ids)} times; "
                    "at most 1 Round-8 Unique is allowed per run."
                )

    return errors


def _compute_pair_geometric_fit(
    relic: ItemDef,
    unique_item: ItemDef,
    starting_bags: tuple[ItemDef, ...],
    graph: SynergyGraph,
) -> float:
    """Estimate `6x9` geometric fit & star-alignment feasibility (0.0 to 10.0)."""
    # 1. Base cell budget check (total footprint of Relic + Unique + Starting Bags vs 6x9=54 cells)
    bag_cells = sum(len(b.cells) for b in starting_bags)
    relic_cells = len(relic.cells)
    unique_cells = len(unique_item.cells)
    total_cells = max(bag_cells, relic_cells + unique_cells)
    if total_cells > BOARD_ROWS * BOARD_COLS:
        return 0.0

    # 2. Boundary clip resilience for both Relic and Unique on 6x9
    relic_ret = 1.0 - graph.item_clip_risk.get(relic.id, 0.0)
    unique_ret = 1.0 - graph.item_clip_risk.get(unique_item.id, 0.0)
    fit_score = 4.5 * relic_ret + 3.5 * unique_ret

    # 3. Direct mutual star-alignment feasibility test on 6x9 when stars can target each other
    relic_hits_unique = graph.graph.has_edge(relic.id, unique_item.id, key="STAR_BUFFS:star")
    unique_hits_relic = graph.graph.has_edge(unique_item.id, relic.id, key="STAR_BUFFS:star")

    if relic_hits_unique or unique_hits_relic:
        # Check if there exists a non-overlapping placement near center of 6x9 where stars touch.
        center_r, center_c = 2, 4
        aligned = False
        u_rots = unique_rotations(unique_item.cells, unique_item.stars)
        r_rots = unique_rotations(relic.cells, relic.stars)
        for u_rot in u_rots:
            u_cells = {
                (center_r + c.row, center_c + c.col)
                for c in rotate_cells(unique_item.cells, u_rot)
            }
            if any(not (0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS) for r, c in u_cells):
                continue
            u_stars = {
                (center_r + s.row, center_c + s.col)
                for s in rotate_stars(unique_item.cells, unique_item.stars, u_rot)
            }
            for r_rot in r_rots:
                r_rel_cells = rotate_cells(relic.cells, r_rot)
                r_rel_stars = rotate_stars(relic.cells, relic.stars, r_rot)
                for rr in range(BOARD_ROWS):
                    for rc in range(BOARD_COLS):
                        r_cells = {(rr + c.row, rc + c.col) for c in r_rel_cells}
                        if (r_cells & u_cells) or any(
                            not (0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS) for r, c in r_cells
                        ):
                            continue
                        r_stars = {(rr + s.row, rc + s.col) for s in r_rel_stars}
                        if (relic_hits_unique and (r_stars & u_cells)) or (
                            unique_hits_relic and (u_stars & r_cells)
                        ):
                            aligned = True
                            break
                    if aligned:
                        break
                if aligned:
                    break
            if aligned:
                break
        fit_score += 2.0 if aligned else -0.5
    else:
        # Neutral bonus when both pieces are compact and easy to pack into starting bags.
        fit_score += 1.2 if (relic_cells + unique_cells <= 6) else 0.5

    return round(max(0.0, min(10.0, fit_score)), 2)


def _pair_edge_weight(graph: SynergyGraph, src: str, dst: str, edge_types: tuple[str, ...]) -> float:
    """Sum positive edge weights across `edge_types` between `src` and `dst`."""
    data = graph.graph.get_edge_data(src, dst)
    if not data:
        return 0.0
    total = 0.0
    for attrs in data.values():
        if attrs.get("edge_type") in edge_types:
            total += float(attrs.get("weight", 0.0))
    return total


def _precompute_hero_pool_links(
    relic_ids: tuple[str, ...],
    unique_ids: tuple[str, ...],
    hero_pool: tuple[str, ...],
    starting_bags: tuple[str, ...],
    graph: SynergyGraph,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], set[str]]:
    """Precompute positive edge weights between each Relic/Unique and `hero_pool` items."""
    pos_types = ("STAR_BUFFS", "MECH_FEEDS", "MECH_STACKS", "BAG_SYNERGY", "ABSORBS")
    sb_set = set(starting_bags)
    pool_items = [cid for cid in hero_pool if cid not in sb_set]
    pool_produced_mechs: set[str] = set()
    for cid in pool_items:
        pool_produced_mechs.update(graph.produced_rates.get(cid, ()))

    def _links_for(anchor_ids: tuple[str, ...]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for aid in anchor_ids:
            links: dict[str, float] = {}
            for cid in pool_items:
                if cid == aid:
                    continue
                w = _pair_edge_weight(graph, aid, cid, pos_types) + _pair_edge_weight(
                    graph, cid, aid, pos_types
                )
                if w > 0.0:
                    links[cid] = w
            out[aid] = links
        return out

    return _links_for(relic_ids), _links_for(unique_ids), pool_produced_mechs


def _score_single_pair(
    hero_key: str,
    relic_id: str,
    unique_id: str,
    starting_bags: tuple[str, ...],
    hero_pool: tuple[str, ...],
    graph: SynergyGraph,
    *,
    relic_links: dict[str, float] | None = None,
    unique_links: dict[str, float] | None = None,
    pool_produced_mechs: set[str] | None = None,
) -> RelicUniquePairAssessment:
    """Compute full 5-component score for one legal `(Relic, Round-8 Unique)` pair."""
    relic = graph.catalog.items[relic_id]
    unique_item = graph.catalog.items[unique_id]
    sb_defs = tuple(graph.catalog.items[b] for b in starting_bags if b in graph.catalog.items)
    core_mechs = HERO_CORE_MECHANICS.get(hero_key, {})

    # Include Sage's nutmeg evolutions when scoring `nutmeg` as the Round-8 Unique.
    unique_family = (
        ("nutmeg", "genin_nutmeg", "shinobi_nutmeg")
        if unique_id == "nutmeg"
        else (unique_id,)
    )
    unique_family = tuple(uid for uid in unique_family if uid in graph.graph)

    # 1. Direct synergy: Relic <-> Unique family <-> Starting Hero Bag(s)
    direct = 0.0
    pos_types = ("STAR_BUFFS", "MECH_FEEDS", "MECH_STACKS", "BAG_SYNERGY", "ABSORBS")
    for uid in unique_family:
        scale = 1.0 if uid == unique_id else 0.45
        direct += scale * (
            _pair_edge_weight(graph, relic_id, uid, pos_types)
            + _pair_edge_weight(graph, uid, relic_id, pos_types)
        )
    for sb in starting_bags:
        direct += 0.65 * _pair_edge_weight(graph, sb, relic_id, ("BAG_SYNERGY",))
        for uid in unique_family:
            scale = 0.75 if uid == unique_id else 0.30
            direct += scale * _pair_edge_weight(graph, sb, uid, ("BAG_SYNERGY",))

    # Hero core-mechanic alignment of Relic + Unique combined.
    r_mechs = set(graph.produced_rates.get(relic_id, ())) | set(
        graph.consumed_rates.get(relic_id, ())
    )
    u_mechs: set[str] = set()
    for uid in unique_family:
        u_mechs.update(graph.produced_rates.get(uid, ()))
        u_mechs.update(graph.consumed_rates.get(uid, ()))

    shared_mechs = r_mechs & u_mechs
    for m in shared_mechs:
        direct += 1.4 * MECHANIC_WEIGHTS.get(m, 1.0)
    for m in r_mechs:
        if m in core_mechs:
            direct += 0.55 * core_mechs[m]
    for m in u_mechs:
        if m in core_mechs:
            direct += 0.45 * core_mechs[m]

    # Cap direct synergy smoothly to keep scales balanced.
    direct = round(min(30.0, direct), 2)

    # 2. Support-pool depth across hero + Shared shop items
    if relic_links is None or unique_links is None:
        r_map, u_map, pool_mechs = _precompute_hero_pool_links(
            (relic_id,), (unique_id,), hero_pool, starting_bags, graph
        )
        r_links = r_map[relic_id]
        u_links = u_map[unique_id]
        avail_mechs = pool_mechs
    else:
        r_links = relic_links
        u_links = unique_links
        avail_mechs = pool_produced_mechs or set()

    relic_partners = len(r_links)
    unique_partners = len(u_links)
    joint_keys = set(r_links) & set(u_links)
    joint_partners = len(joint_keys)

    enabler_scores: list[tuple[float, str]] = [
        (r_links[cid] + u_links[cid] + 3.0, cid) for cid in joint_keys
    ]
    for cid, w in r_links.items():
        if cid not in joint_keys and w >= 3.0:
            enabler_scores.append((w, cid))
    for cid, w in u_links.items():
        if cid not in joint_keys and w >= 3.0:
            enabler_scores.append((w, cid))

    enabler_scores.sort(key=lambda x: (-x[0], x[1]))
    pool_depth = round(
        min(
            20.0,
            2.2 * math.log1p(relic_partners)
            + 2.2 * math.log1p(unique_partners)
            + 2.8 * math.log1p(joint_partners),
        ),
        2,
    )

    # 3. Weakness coverage (complementarity between Relic and Unique)
    coverage = 0.0
    weaknesses: list[str] = []
    u_prod = graph.produced_rates.get(unique_id, {})
    u_cons = graph.consumed_rates.get(unique_id, {})
    r_prod = graph.produced_rates.get(relic_id, {})
    r_cons = graph.consumed_rates.get(relic_id, {})

    u_stam = graph.stamina_per_sec.get(unique_id, 0.0)
    r_stam = graph.stamina_per_sec.get(relic_id, 0.0)
    # Relic supplies stamina recovery / haste / mana / defense that Unique needs
    if u_stam >= 0.45 and (
        "stamina" in r_prod or "stamina_recovery" in r_prod or "haste" in r_prod
    ):
        coverage += 3.0
    elif u_stam >= 0.60:
        weaknesses.append(f"high_stamina_demand({u_stam:.2f}/s)")

    if ("mana" in u_cons and "mana" in r_prod) or ("mana" in r_cons and "mana" in u_prod):
        coverage += 4.0
    elif "mana" in u_cons and "mana" not in u_prod and "mana" not in core_mechs:
        weaknesses.append("unfed_unique_mana")

    # Defensive / mitigation coverage (Armor, Health, Cleanse, Resist, Invulnerable)
    def_mechs = {"armor", "health", "max_health", "regeneration", "cleanse", "resist", "invulnerable", "dodge"}
    off_mechs = {"bleed", "burn", "poison", "curse", "empower", "luck", "static", "seal", "soul"}
    u_is_off = bool(set(u_prod) & off_mechs) or unique_item.damage_max > 0
    u_has_def = bool(set(u_prod) & def_mechs) or unique_item.armor_gain > 0
    r_has_def = bool(set(r_prod) & def_mechs)
    r_is_off = bool(set(r_prod) & off_mechs)
    if u_is_off and not u_has_def and r_has_def:
        coverage += 3.2
    elif u_has_def and not u_is_off and r_is_off:
        coverage += 3.0
    if "cleanse" in r_prod or "resist" in r_prod:
        coverage += 1.5
    if not u_has_def and not r_has_def:
        weaknesses.append("low_defensive_mitigation")

    coverage = round(min(12.0, coverage), 2)

    # 4. 6x9 Geometric fit
    geo_fit = _compute_pair_geometric_fit(relic, unique_item, sb_defs, graph)
    if geo_fit < 5.0:
        weaknesses.append(f"tight_6x9_star_geometry({geo_fit:.1f}/10)")

    # 5. Conflict & dead-benefit penalties
    penalties = 0.0
    if relic_partners == 0 and relic.star_target_tags:
        penalties -= 9.0
        weaknesses.append(f"dead_relic_star_tags({','.join(relic.star_target_tags[:3])})")
    if r_cons and not (set(r_cons) & (set(u_prod) | set(core_mechs))):
        # Check if hero pool actually produces what the Relic consumes
        unmet = [
            m
            for m in r_cons
            if m not in ("dawn", "day", "dusk", "night", "buff", "debuff", "health", "max_health")
            and m not in avail_mechs
        ]
        if unmet:
            penalties -= 7.0
            weaknesses.append(f"unmet_relic_mechanic({unmet[0]})")
    if r_stam + u_stam > 1.15:
        penalties -= 4.0
        weaknesses.append("combined_stamina_overdraft")

    r_phases = graph.time_phases.get(relic_id, frozenset())
    u_phases = graph.time_phases.get(unique_id, frozenset())
    if ("dawn" in r_phases and "night" in u_phases and "night" not in r_phases) or (
        "night" in r_phases and "dawn" in u_phases and "dawn" not in r_phases
    ):
        penalties -= 2.5
        weaknesses.append("dawn_vs_night_phase_clash")

    penalties = round(penalties, 2)
    total = round(direct + pool_depth + weakness_coverage_val(coverage) + geo_fit + penalties, 2)

    top_enablers = tuple(cid for _, cid in enabler_scores[:6])
    expl_bits: list[str] = []
    if shared_mechs:
        expl_bits.append(f"shared mechanics: {', '.join(sorted(shared_mechs)[:3])}")
    if joint_partners > 0:
        expl_bits.append(f"{joint_partners} joint shop enablers")
    if coverage >= 3.0:
        expl_bits.append("strong weakness coverage")
    if weaknesses:
        expl_bits.append(f"watch: {weaknesses[0]}")

    return RelicUniquePairAssessment(
        hero=hero_key,
        relic_id=relic_id,
        relic_name=relic.name,
        unique_id=unique_id,
        unique_name=unique_item.name,
        starting_bags=starting_bags,
        total_score=total,
        direct_synergy=direct,
        pool_support_depth=pool_depth,
        weakness_coverage=coverage,
        geometric_fit=geo_fit,
        conflict_penalties=penalties,
        top_enablers=top_enablers,
        key_weaknesses=tuple(weaknesses),
        explanation="; ".join(expl_bits) or "Baseline legal pairing",
    )


def weakness_coverage_val(coverage: float) -> float:
    """Identity helper keeping score breakdown explicit and NaN-free."""
    return 0.0 if math.isnan(coverage) else float(coverage)


@lru_cache(maxsize=64)
def _cached_hero_matrix(
    hero_key: str,
    unlocked_key: tuple[str, ...] | None,
) -> tuple[RelicUniquePairAssessment, ...]:
    graph = get_synergy_graph()
    if hero_key not in ALL_HEROES:
        return ()
    if unlocked_key is None:
        relic_ids = graph.relic_ids
    else:
        allowed = set(unlocked_key)
        relic_ids = tuple(r for r in graph.relic_ids if r in allowed)
    unique_ids = graph.round8_uniques_by_hero.get(hero_key, ())
    starting_bags = graph.starting_bags_by_hero.get(hero_key, ())
    hero_pool = tuple(
        sorted(
            set(graph.hero_shop_pool.get(hero_key, ()))
            | set(graph.shared_shop_ids)
            | set(graph.shop_bag_ids)
        )
    )
    r_link_map, u_link_map, pool_mechs = _precompute_hero_pool_links(
        relic_ids, unique_ids, hero_pool, starting_bags, graph
    )

    pairs = [
        _score_single_pair(
            hero_key,
            r_id,
            u_id,
            starting_bags,
            hero_pool,
            graph,
            relic_links=r_link_map[r_id],
            unique_links=u_link_map[u_id],
            pool_produced_mechs=pool_mechs,
        )
        for r_id in relic_ids
        for u_id in unique_ids
    ]
    pairs.sort(key=lambda p: (-p.total_score, p.relic_id, p.unique_id))
    return tuple(pairs)


def clear_relic_unique_cache() -> None:
    """Clear the cached hero Relic x Round-8 Unique matrices."""
    _cached_hero_matrix.cache_clear()


def build_hero_relic_unique_matrix(
    hero: str,
    *,
    unlocked_relics: Iterable[str] | None = None,
    owned_heroes: Iterable[str] | None = None,
    graph: SynergyGraph | None = None,
) -> list[RelicUniquePairAssessment]:
    """Build all legal `(Relic, Round-8 Unique)` pair scores for `hero` (296 pairs; 333 for Sage)."""
    hk = normalize_hero_key(hero)
    if hk not in ALL_HEROES:
        raise ValueError(f"Unknown hero '{hero}' (expected one of 19 Season 8 heroes).")

    effective_unlocked: frozenset[str] | None = None
    if unlocked_relics is not None:
        effective_unlocked = frozenset(
            str(r).strip().lower() for r in unlocked_relics if str(r).strip()
        )
    if owned_heroes is not None:
        by_owned = get_unlocked_relics_for_heroes(
            owned_heroes, catalog=graph.catalog if graph is not None else None
        )
        effective_unlocked = (
            by_owned if effective_unlocked is None else (effective_unlocked & by_owned)
        )

    if graph is None:
        key = tuple(sorted(effective_unlocked)) if effective_unlocked is not None else None
        return list(_cached_hero_matrix(hk, key))

    # Custom graph path (uncached).
    relic_ids = (
        tuple(r for r in graph.relic_ids if r in effective_unlocked)
        if effective_unlocked is not None
        else graph.relic_ids
    )
    unique_ids = graph.round8_uniques_by_hero.get(hk, ())
    starting_bags = graph.starting_bags_by_hero.get(hk, ())
    hero_pool = tuple(
        sorted(
            set(graph.hero_shop_pool.get(hk, ()))
            | set(graph.shared_shop_ids)
            | set(graph.shop_bag_ids)
        )
    )
    r_link_map, u_link_map, pool_mechs = _precompute_hero_pool_links(
        relic_ids, unique_ids, hero_pool, starting_bags, graph
    )
    pairs = [
        _score_single_pair(
            hk,
            r_id,
            u_id,
            starting_bags,
            hero_pool,
            graph,
            relic_links=r_link_map[r_id],
            unique_links=u_link_map[u_id],
            pool_produced_mechs=pool_mechs,
        )
        for r_id in relic_ids
        for u_id in unique_ids
    ]
    pairs.sort(key=lambda p: (-p.total_score, p.relic_id, p.unique_id))
    return pairs


def _expected_max_without_replacement(scores: list[float], draw_size: int) -> float:
    """Exact order-statistic E[max] drawing `draw_size` items without replacement from `scores`."""
    n = len(scores)
    if n == 0:
        return 0.0
    k = max(1, min(draw_size, n))
    asc = sorted(scores)
    denom = math.comb(n, k)
    if denom <= 0:
        return asc[-1]
    return sum(math.comb(j, k - 1) * asc[j] for j in range(k - 1, n)) / denom


def _board_synergy_score(
    hero_key: str,
    candidate_id: str,
    board_items: Iterable[str],
    graph: SynergyGraph,
) -> float:
    """Score how strongly `candidate_id` synergizes with the current live `board_items`."""
    if candidate_id not in graph.graph:
        return 0.0
    clean_board = [str(b).strip().lower() for b in board_items if str(b).strip()]
    if not clean_board:
        return 0.0

    pos_types = ("STAR_BUFFS", "MECH_FEEDS", "MECH_STACKS", "BAG_SYNERGY", "ABSORBS")
    counts = Counter(clean_board)
    score = 0.0
    cand_item = graph.catalog.items[candidate_id]
    cand_prod = graph.produced_rates.get(candidate_id, {})
    cand_cons = graph.consumed_rates.get(candidate_id, {})

    board_stam = sum(graph.stamina_per_sec.get(b, 0.0) for b in clean_board)
    board_mana_cons = sum(graph.consumed_rates.get(b, {}).get("mana", 0.0) for b in clean_board)
    board_mana_prod = sum(graph.produced_rates.get(b, {}).get("mana", 0.0) for b in clean_board)

    for bid, qty in counts.items():
        if bid == candidate_id or bid not in graph.graph:
            continue
        link = _pair_edge_weight(graph, candidate_id, bid, pos_types) + _pair_edge_weight(
            graph, bid, candidate_id, pos_types
        )
        # Distinct-star items get diminishing value from duplicate copies of the same item.
        eff_qty = 1.0 if cand_item.requires_distinct_star_types else min(float(qty), 2.5)
        score += min(10.0, link) * (0.45 * eff_qty)

        # Anti-synergy penalty (excluding mutual-exclusion which is validated separately)
        edge_data = graph.graph.get_edge_data(candidate_id, bid) or {}
        for attrs in edge_data.values():
            if attrs.get("edge_type") == "ANTI_SYNERGY":
                conds = attrs.get("conditions", ())
                if "mutual_exclusion" not in conds:
                    score += float(attrs.get("weight", 0.0)) * 0.5

    # Board-level resource gap complementarity
    if board_mana_cons > board_mana_prod + 0.2 and "mana" in cand_prod:
        score += 3.5
    if "mana" in cand_cons and board_mana_prod <= 0.0 and "mana" not in cand_prod:
        score -= 4.0
    if board_stam > 0.95 and ("stamina" in cand_prod or "stamina_recovery" in cand_prod):
        score += 3.0
    if board_stam + graph.stamina_per_sec.get(candidate_id, 0.0) > 1.35 and (
        graph.stamina_per_sec.get(candidate_id, 0.0) > 0.35
    ):
        score -= 3.5

    return round(score, 2)


def score_relic_given_board(
    hero: str,
    relic_id: str,
    board_items: Iterable[str] = (),
    *,
    unlocked_relics: Iterable[str] | None = None,
    graph: SynergyGraph | None = None,
) -> float:
    """Score a Round-5 Relic offer using live board synergy + E[max] Round-8 Unique compatibility."""
    g = graph or get_synergy_graph()
    hk = normalize_hero_key(hero)
    rid = relic_id.strip().lower()
    item = g.catalog.items.get(rid)
    if item is None or item.rarity.strip().lower() != "relic":
        return -25.0
    if unlocked_relics is not None:
        allowed = {str(r).strip().lower() for r in unlocked_relics if str(r).strip()}
        if rid not in allowed:
            return -25.0
    if hk not in ALL_HEROES:
        return round(_board_synergy_score(hk, rid, board_items, g), 2)

    matrix = build_hero_relic_unique_matrix(hk, unlocked_relics=unlocked_relics, graph=graph)
    relic_rows = [p for p in matrix if p.relic_id == rid]
    if not relic_rows:
        return -25.0

    # Expected Round-8 Unique compatibility (drawing 3 of 8-9 Uniques at Round 8).
    pair_scores = [p.total_score for p in relic_rows]
    expected_r8 = _expected_max_without_replacement(pair_scores, ROUND8_UNIQUE_OFFER_COUNT)

    # Live board synergy + starting bag synergy
    starting_bags = g.starting_bags_by_hero.get(hk, ())
    board_list = list(board_items)
    live_board = _board_synergy_score(hk, rid, board_list, g)
    if not board_list and starting_bags:
        live_board = _board_synergy_score(hk, rid, starting_bags, g)

    # Blend: expected Round-8 pairing value (scaled to solver-friendly ~0..25 range) + live board fit
    return round(0.55 * expected_r8 + 0.65 * live_board, 2)


def score_unique_given_board_and_relic(
    hero: str,
    unique_id: str,
    board_items: Iterable[str] = (),
    locked_relic_id: str | None = None,
    *,
    graph: SynergyGraph | None = None,
) -> float:
    """Score a Round-8 Unique offer conditioned on live board items and any locked Round-5 Relic."""
    g = graph or get_synergy_graph()
    hk = normalize_hero_key(hero)
    uid = unique_id.strip().lower()
    item = g.catalog.items.get(uid)
    if item is None:
        return -25.0

    lineage = resolve_unique_lineage(uid, item)
    if lineage is None:
        return -25.0
    if hk in ALL_HEROES and normalize_hero_key(item.hero) != hk:
        return -25.0

    canonical_uid = lineage  # maps genin_nutmeg/shinobi_nutmeg -> nutmeg for matrix lookup
    matrix = build_hero_relic_unique_matrix(hk, graph=graph)
    u_rows = [p for p in matrix if p.unique_id == canonical_uid]

    if locked_relic_id:
        lrid = locked_relic_id.strip().lower()
        match = next((p for p in u_rows if p.relic_id == lrid), None)
        relic_pair_score = match.total_score if match is not None else (
            sum(p.total_score for p in u_rows) / len(u_rows) if u_rows else 0.0
        )
    else:
        # No locked Relic yet: use average top-quartile compatibility across the 37 Relics.
        if u_rows:
            top_q = sorted((p.total_score for p in u_rows), reverse=True)[:10]
            relic_pair_score = sum(top_q) / len(top_q)
        else:
            relic_pair_score = 0.0

    live_board = _board_synergy_score(hk, uid, board_items, g)
    return round(0.60 * relic_pair_score + 0.65 * live_board, 2)
