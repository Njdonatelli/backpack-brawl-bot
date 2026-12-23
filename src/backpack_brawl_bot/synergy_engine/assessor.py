"""Unified Season 8 item & board Strengths / Synergies / Weaknesses assessor and formatters."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from backpack_brawl_bot.models.schemas import GridState, ItemDef, PlacedItem
from backpack_brawl_bot.synergy_engine.graph import (
    ALL_HEROES,
    BOARD_COLS,
    BOARD_ROWS,
    HERO_CORE_MECHANICS,
    SynergyGraph,
    classify_item_category,
    get_synergy_graph,
    items_hero_compatible,
    normalize_hero_key,
)
from backpack_brawl_bot.synergy_engine.models import (
    BoardAssessment,
    CounterExposure,
    HeroArchetype,
    ItemAssessment,
    PowerWindow,
    RadarScores,
    RelicUniquePairAssessment,
    SynergyEdge,
    UpgradeCandidate,
)
from backpack_brawl_bot.synergy_engine.relic_unique import (
    build_hero_relic_unique_matrix,
    get_unlocked_relics_for_heroes,
    resolve_unique_lineage,
    score_relic_given_board,
    score_unique_given_board_and_relic,
    validate_run_constraints,
)

_DOT_MECHS: frozenset[str] = frozenset({"poison", "burn", "bleed", "curse", "insanity"})
_DEBUFF_MECHS: frozenset[str] = frozenset(
    {"poison", "burn", "bleed", "curse", "insanity", "blind", "chill", "slow", "seal", "stun", "disable"}
)
_BUFF_STACK_MECHS: frozenset[str] = frozenset(
    {"haste", "luck", "empower", "regeneration", "thorns", "lifesteal", "dodge", "armor", "resist"}
)
_DEFENSIVE_MECHS: frozenset[str] = frozenset(
    {"armor", "health", "max_health", "regeneration", "lifesteal", "dodge", "invulnerable", "resist", "cleanse"}
)


def _severity_level(sev: float) -> str:
    if sev >= 6.5:
        return "high"
    if sev >= 3.5:
        return "moderate"
    return "low"


def _compute_counter_exposures(
    item_ids: Sequence[str],
    graph: SynergyGraph,
) -> tuple[CounterExposure, ...]:
    """Evaluate explicit counter-matchup exposures across one or more items."""
    dot_rate = 0.0
    debuff_rate = 0.0
    weapon_dps = 0.0
    cooldown_items = 0
    total_active = 0
    buff_rate = 0.0
    armor_rate = 0.0
    non_armor_ehp = 0.0
    cleanse_rate = 0.0
    resist_rate = 0.0
    accuracy_support = 0.0

    for iid in item_ids:
        item = graph.catalog.items.get(iid)
        if item is None or item.is_bag:
            continue
        total_active += 1
        prod = graph.produced_rates.get(iid, {})
        toks = graph.item_tokens.get(iid, frozenset())

        for m in _DOT_MECHS:
            dot_rate += prod.get(m, 0.0)
        for m in _DEBUFF_MECHS:
            debuff_rate += prod.get(m, 0.0)
        for m in _BUFF_STACK_MECHS:
            buff_rate += prod.get(m, 0.0)

        armor_rate += prod.get("armor", 0.0)
        non_armor_ehp += (
            prod.get("regeneration", 0.0)
            + prod.get("lifesteal", 0.0)
            + prod.get("health", 0.0)
            + prod.get("max_health", 0.0)
            + prod.get("dodge", 0.0)
        )
        cleanse_rate += prod.get("cleanse", 0.0)
        resist_rate += prod.get("resist", 0.0) + prod.get("invulnerable", 0.0)
        accuracy_support += prod.get("luck", 0.0)

        cd = item.cooldown if item.cooldown > 0 else 0.0
        if cd > 0.0:
            cooldown_items += 1
            if item.damage_max > 0 and ("melee" in toks or "ranged" in toks or "weapon" in toks):
                avg_dmg = 0.5 * (item.damage_min + item.damage_max)
                weapon_dps += avg_dmg / cd
                if item.accuracy >= 1.1:
                    accuracy_support += 1.0

    exposures: list[CounterExposure] = []

    # 1. Cleanse vs DoT
    if dot_rate > 0.15:
        sev = min(10.0, 2.5 + 3.0 * math.log1p(dot_rate * 2.5))
        exposures.append(
            CounterExposure(
                counter_type="cleanse",
                severity=round(sev, 2),
                level=_severity_level(sev),  # type: ignore[arg-type]
                reason=f"DoT output ({dot_rate:.2f} stacks/s) is stripped by heavy Cleanse boards.",
                mitigations=("Layer Seal/Curse or fast re-application to outpace Cleanse.",),
            )
        )

    # 2. Resist vs Debuff
    if debuff_rate > 0.25:
        sev = min(10.0, 2.0 + 2.8 * math.log1p(debuff_rate * 2.0))
        exposures.append(
            CounterExposure(
                counter_type="resist",
                severity=round(sev, 2),
                level=_severity_level(sev),  # type: ignore[arg-type]
                reason=f"Debuff-reliant pressure ({debuff_rate:.2f} stacks/s) loses value into Resist stacks.",
                mitigations=("Mix direct weapon/crit damage or buff-strip to break Resist.",),
            )
        )

    # 3. Blind vs Melee/Ranged weapons
    if weapon_dps > 1.0:
        blind_mit = min(3.5, accuracy_support * 0.9 + cleanse_rate * 1.2)
        sev = max(1.0, min(10.0, 2.5 + 2.2 * math.log1p(weapon_dps * 0.4) - blind_mit))
        exposures.append(
            CounterExposure(
                counter_type="blind",
                severity=round(sev, 2),
                level=_severity_level(sev),  # type: ignore[arg-type]
                reason=f"Attack-based DPS ({weapon_dps:.1f}/s) misses under Blind stacks.",
                mitigations=("Add Luck, Accuracy buffs, or Cleanse to keep hit rate high.",),
            )
        )

    # 4. Slow / Stun / Disable vs Cooldown engines
    if cooldown_items > 0 and total_active > 0:
        cd_ratio = cooldown_items / total_active
        ctrl_mit = min(3.5, resist_rate * 1.5 + cleanse_rate * 1.0)
        sev = max(1.0, min(9.5, 2.0 + 5.0 * cd_ratio - ctrl_mit))
        exposures.append(
            CounterExposure(
                counter_type="control",
                severity=round(sev, 2),
                level=_severity_level(sev),  # type: ignore[arg-type]
                reason=(
                    f"{cooldown_items}/{total_active} active items rely on cooldown cycles "
                    "vulnerable to Slow/Stun/Disable."
                ),
                mitigations=("Add Haste, Resist, or passive on-hit/on-battle-start triggers.",),
            )
        )

    # 5. Buff-Steal vs Buff stackers
    if buff_rate > 0.45:
        sev = min(10.0, 2.0 + 2.7 * math.log1p(buff_rate * 1.8))
        exposures.append(
            CounterExposure(
                counter_type="buff_steal",
                severity=round(sev, 2),
                level=_severity_level(sev),  # type: ignore[arg-type]
                reason=f"Heavy buff generation ({buff_rate:.2f}/s) feeds opponent Buff-Steal/Purge.",
                mitigations=("Diversify into debuffs, direct damage, or Max Health.",),
            )
        )

    # 6. Armor-Bypass vs Armor walls
    if armor_rate > 0.5 and armor_rate > non_armor_ehp * 1.2:
        sev = min(9.5, 2.5 + 2.6 * math.log1p(armor_rate * 1.5))
        exposures.append(
            CounterExposure(
                counter_type="armor_bypass",
                severity=round(sev, 2),
                level=_severity_level(sev),  # type: ignore[arg-type]
                reason=(
                    f"Defense leans heavily on Armor ({armor_rate:.2f}/s vs {non_armor_ehp:.2f}/s sustain), "
                    "exposed to Poison/Burn/Armor-shred."
                ),
                mitigations=("Pair Armor with Cleanse, Regeneration, or Max Health.",),
            )
        )

    exposures.sort(key=lambda c: (-c.severity, c.counter_type))
    return tuple(exposures)


def _classify_power_window(item: ItemDef, graph: SynergyGraph) -> PowerWindow:
    parsed = graph.abilities.get(item.id)
    phases = graph.time_phases.get(item.id, frozenset())
    rar = item.rarity.strip().lower()
    ramp = parsed.ramp_seconds if parsed is not None else 0.0

    if item.is_starting_hero_bag or item.is_bag:
        return "all"
    if "dawn" in phases and "night" not in phases and "dusk" not in phases:
        return "early"
    if "night" in phases or "dusk" in phases or ramp >= 12.0:
        return "late"
    if rar in ("mythic", "unique") or item.cost >= 12:
        return "late"
    if rar in ("common", "uncommon") and item.cost <= 5:
        return "early"
    if rar in ("relic",):
        return "all"
    return "mid"


def _compute_item_role_tags(item: ItemDef, graph: SynergyGraph) -> tuple[str, ...]:
    roles: list[str] = []
    toks = graph.item_tokens.get(item.id, frozenset())
    prod = graph.produced_rates.get(item.id, {})
    cons = graph.consumed_rates.get(item.id, {})
    cat = classify_item_category(item)

    if cat == "relic":
        roles.append("relic")
    elif cat == "starting_hero_bag":
        roles.append("starting_hero_bag")
    elif cat == "round8_unique":
        roles.append("round8_unique")
    elif item.is_bag:
        roles.append("shop_bag")

    if item.damage_max > 0 or "weapon" in toks:
        roles.append("damage_dealer")
    if item.armor_gain > 0 or set(prod) & _DEFENSIVE_MECHS:
        roles.append("defense_sustain")
    if set(prod) & _DOT_MECHS:
        roles.append("dot_engine")
    if set(prod) & {"stun", "disable", "slow", "blind", "seal"}:
        roles.append("disruption")
    if len(item.stars) >= 4:
        roles.append("star_hub")
    if "mana" in prod:
        roles.append("mana_producer")
    if "mana" in cons:
        roles.append("mana_consumer")
    if "cleanse" in prod or "resist" in prod:
        roles.append("anti_debuff")
    if graph.recipes_by_ingredient.get(item.id):
        roles.append("craft_material")
    if graph.recipes_by_result.get(item.id):
        roles.append("craft_payoff")
    if graph.abilities.get(item.id) and graph.abilities[item.id].absorbs_tags:
        roles.append("absorber")
    if not roles:
        roles.append("utility")
    return tuple(dict.fromkeys(roles))


def _evaluate_unused_penalty_safe(
    item_id: str,
    item_name: str,
    board_items: Iterable[str],
    hero: str,
) -> tuple[float, tuple[str, ...]]:
    """Lazy-import and reuse `solver.synergy.evaluate_unused_benefit_penalty` without circular imports."""
    if hero == "shared":
        return 0.0, ()
    try:
        from backpack_brawl_bot.solver.synergy import evaluate_unused_benefit_penalty

        return evaluate_unused_benefit_penalty(item_id, item_name, list(board_items), hero=hero)
    except Exception:  # noqa: BLE001
        return 0.0, ()


def assess_item(
    item_id: str,
    hero: str | None = None,
    *,
    board_items: Iterable[str] = (),
    locked_relic: str | None = None,
    locked_unique: str | None = None,
    unlocked_relics: Iterable[str] | None = None,
    owned_heroes: Iterable[str] | None = None,
    graph: SynergyGraph | None = None,
) -> ItemAssessment:
    """Assess an item's full Season 8 Strengths, Synergies (7 groups), Weaknesses, and Counter Exposure."""
    iid = item_id.strip().lower()
    g = graph or get_synergy_graph()
    if iid not in g.graph:
        # Check if it's a holiday-only Special item and rebuild with include_holiday=True if needed.
        if iid in g.catalog.items:
            g = get_synergy_graph(include_holiday=True)
        else:
            raise KeyError(f"Unknown item_id '{item_id}' not found in Season 8 catalog.")

    item = g.catalog.items[iid]
    parsed = g.abilities.get(iid)
    item_hero = normalize_hero_key(item.hero)
    eval_hero = normalize_hero_key(hero) if hero else item_hero
    if eval_hero not in ALL_HEROES and eval_hero != "shared":
        raise ValueError(f"Unknown hero '{hero}' (expected one of 19 Season 8 heroes or 'shared').")

    category = classify_item_category(item)
    role_tags = _compute_item_role_tags(item, g)
    power_window = _classify_power_window(item, g)
    lineage = g.get_craft_lineage(iid)
    clip_risk = g.item_clip_risk.get(iid, 0.0)
    board_list = [str(b).strip().lower() for b in board_items if str(b).strip()]

    # Effective unlocked Relic set
    eff_unlocked: frozenset[str] | None = None
    if unlocked_relics is not None:
        eff_unlocked = frozenset(str(r).strip().lower() for r in unlocked_relics if str(r).strip())
    if owned_heroes is not None:
        by_owned = get_unlocked_relics_for_heroes(owned_heroes, catalog=g.catalog)
        eff_unlocked = by_owned if eff_unlocked is None else (eff_unlocked & by_owned)

    # ------------------------------------------------------------------
    # 1. Synergies grouped across all 7 categories
    # ------------------------------------------------------------------
    all_edges = g.get_edges_for_item(iid, hero=eval_hero if eval_hero != "shared" else None)

    star_edges = tuple(e for e in all_edges if e.edge_type == "STAR_BUFFS")[:12]
    craft_edges = tuple(e for e in all_edges if e.edge_type in ("CRAFTS_INTO", "ABSORBS"))[:12]
    mech_edges = tuple(e for e in all_edges if e.edge_type in ("MECH_FEEDS", "MECH_STACKS"))[:12]
    bag_edges = tuple(e for e in all_edges if e.edge_type == "BAG_SYNERGY")[:10]

    # Types/subtypes enablers: items matching this item's specific subtypes/tags via stars or bags
    subtype_set = set(item.subtypes) | (
        set(item.tags) - {"weapon", "accessory", "armor", "shared", item_hero}
    )
    type_edges: list[SynergyEdge] = []
    for e in all_edges:
        if e.edge_type in ("STAR_BUFFS", "BAG_SYNERGY", "ABSORBS"):
            other = e.target_id if e.source_id == iid else e.source_id
            if (subtype_set and (subtype_set & g.item_tokens.get(other, frozenset()))) or any(
                st in e.explanation.lower() for st in subtype_set
            ):
                type_edges.append(e)
    if not type_edges and subtype_set:
        # Synthesize subtype-peer links for items whose subtypes are their primary synergy anchor.
        for cand_id, cand in g.catalog.items.items():
            if cand_id == iid or cand_id not in g.graph or cand.is_bag:
                continue
            cand_hero = normalize_hero_key(cand.hero)
            if eval_hero != "shared" and cand_hero not in ("shared", eval_hero):
                continue
            if not items_hero_compatible(item_hero, cand_hero):
                continue
            overlap = sorted(subtype_set & set(cand.star_target_tags))
            if overlap:
                type_edges.append(
                    SynergyEdge(
                        edge_type="STAR_BUFFS",
                        source_id=cand_id,
                        target_id=iid,
                        weight=3.0,
                        hero_scope=eval_hero,
                        explanation=f"{cand.name} stars specifically target {', '.join(overlap)}",
                        conditions=tuple(f"subtype:{t}" for t in overlap),
                    )
                )
        type_edges.sort(key=lambda e: (-e.weight, e.source_id))
    type_edges_t = tuple(type_edges[:10])

    # Best Bags
    best_bags_list: list[tuple[str, float, str]] = []
    for e in bag_edges:
        bid = e.source_id if e.target_id == iid else e.target_id
        if bid in g.catalog.items and g.catalog.items[bid].is_bag:
            best_bags_list.append((bid, round(e.weight, 2), e.explanation))
    best_bags = tuple(best_bags_list[:6])

    # Best Legal Relics (respecting locked_relic & unlocked_relics; never pair a Relic with another Relic)
    best_relics_list: list[tuple[str, float, str]] = []
    relic_edges_list: list[SynergyEdge] = []
    if category != "relic":
        candidate_relics: Sequence[str]
        if locked_relic:
            lrid = locked_relic.strip().lower()
            candidate_relics = (lrid,) if lrid in g.relic_ids else ()
        elif eff_unlocked is not None:
            candidate_relics = tuple(r for r in g.relic_ids if r in eff_unlocked)
        else:
            candidate_relics = g.relic_ids

        # If this item is a Round-8 Unique on a known hero, read directly from the exact matrix!
        lineage_uid = resolve_unique_lineage(iid, item)
        if lineage_uid is not None and eval_hero in ALL_HEROES:
            matrix = build_hero_relic_unique_matrix(
                eval_hero, unlocked_relics=eff_unlocked, graph=graph
            )
            u_rows = [
                p
                for p in matrix
                if p.unique_id == lineage_uid and p.relic_id in candidate_relics
            ]
            for p in u_rows[:5]:
                best_relics_list.append((p.relic_id, p.total_score, p.explanation))
                relic_edges_list.append(
                    SynergyEdge(
                        edge_type="MECH_STACKS",
                        source_id=p.relic_id,
                        target_id=iid,
                        weight=p.total_score,
                        hero_scope=eval_hero,
                        explanation=f"Legal Relic+Unique pair ({p.total_score:.1f}): {p.explanation}",
                        conditions=("legal_relic_unique_pair",),
                    )
                )
        else:
            scored_r: list[tuple[float, str, str]] = []
            for rid in candidate_relics:
                link_e = [
                    e
                    for e in all_edges
                    if (e.source_id == rid or e.target_id == rid) and e.edge_type != "ANTI_SYNERGY"
                ]
                w = sum(e.weight for e in link_e)
                if w <= 0.0:
                    continue
                reason = link_e[0].explanation if link_e else f"Synergizes with {rid}"
                scored_r.append((round(w, 2), rid, reason))
            scored_r.sort(key=lambda x: (-x[0], x[1]))
            for w, rid, reason in scored_r[:5]:
                best_relics_list.append((rid, w, reason))
                relic_edges_list.append(
                    SynergyEdge(
                        edge_type="MECH_STACKS",
                        source_id=rid,
                        target_id=iid,
                        weight=w,
                        hero_scope=eval_hero,
                        explanation=reason,
                        conditions=("best_relic",),
                    )
                )

    # Best Legal Hero Round-8 Uniques
    best_uniques_list: list[tuple[str, float, str]] = []
    unique_edges_list: list[SynergyEdge] = []
    if resolve_unique_lineage(iid, item) is None:
        heroes_to_check = (eval_hero,) if eval_hero in ALL_HEROES else ALL_HEROES
        if category == "relic" and eval_hero in ALL_HEROES:
            matrix = build_hero_relic_unique_matrix(
                eval_hero, unlocked_relics=(iid,), graph=graph
            )
            r_rows = [
                p
                for p in matrix
                if p.relic_id == iid
                and (not locked_unique or p.unique_id == locked_unique.strip().lower())
            ]
            for p in r_rows[:5]:
                best_uniques_list.append((p.unique_id, p.total_score, p.explanation))
                unique_edges_list.append(
                    SynergyEdge(
                        edge_type="MECH_STACKS",
                        source_id=iid,
                        target_id=p.unique_id,
                        weight=p.total_score,
                        hero_scope=eval_hero,
                        explanation=f"Legal Relic+Unique pair ({p.total_score:.1f}): {p.explanation}",
                        conditions=("legal_relic_unique_pair",),
                    )
                )
        else:
            cand_uniques: list[str] = []
            for hk in heroes_to_check:
                cand_uniques.extend(g.round8_uniques_by_hero.get(hk, ()))
            if locked_unique:
                luid = locked_unique.strip().lower()
                cand_uniques = [u for u in cand_uniques if u == luid]
            scored_u: list[tuple[float, str, str]] = []
            for uid in cand_uniques:
                link_e = [
                    e
                    for e in all_edges
                    if (e.source_id == uid or e.target_id == uid) and e.edge_type != "ANTI_SYNERGY"
                ]
                w = sum(e.weight for e in link_e)
                if w <= 0.0:
                    continue
                reason = link_e[0].explanation if link_e else f"Synergizes with {uid}"
                scored_u.append((round(w, 2), uid, reason))
            scored_u.sort(key=lambda x: (-x[0], x[1]))
            for w, uid, reason in scored_u[:5]:
                best_uniques_list.append((uid, w, reason))
                unique_edges_list.append(
                    SynergyEdge(
                        edge_type="MECH_STACKS",
                        source_id=iid,
                        target_id=uid,
                        weight=w,
                        hero_scope=eval_hero,
                        explanation=reason,
                        conditions=("best_unique",),
                    )
                )

    synergies_by_category: dict[str, tuple[SynergyEdge, ...]] = {
        "star_positioning": star_edges,
        "crafting_absorb": craft_edges,
        "types_subtypes": type_edges_t,
        "buffs_debuffs": mech_edges,
        "best_relics": tuple(relic_edges_list),
        "best_uniques": tuple(unique_edges_list),
        "best_bags": bag_edges,
    }

    # ------------------------------------------------------------------
    # 2. Strengths
    # ------------------------------------------------------------------
    strengths: list[str] = []
    cells = max(1, len(item.cells))
    cost = max(1, int(item.cost))
    cd = item.cooldown if item.cooldown > 0 else 0.0

    if item.damage_max > 0 and cd > 0:
        avg_dmg = 0.5 * (item.damage_min + item.damage_max)
        dps = avg_dmg / cd
        strengths.append(
            f"Base weapon DPS: {dps:.2f}/s ({dps / cells:.2f}/cell, {dps / cost:.2f}/gold; cd={cd:.1f}s)."
        )
    if item.armor_gain > 0 and cd > 0:
        aps = item.armor_gain / cd
        strengths.append(f"Armor generation: {aps:.2f}/s ({aps / cells:.2f}/cell).")
    if item.base_power > 0:
        strengths.append(
            f"Efficiency: base_power={item.base_power:.1f} ({item.base_power / cells:.2f}/cell across {cells} cells, window={power_window})."
        )
    if item.stars:
        star_partner_count = sum(
            1 for e in all_edges if e.edge_type == "STAR_BUFFS" and e.source_id == iid
        )
        distinct_note = " (distinct targets required)" if item.requires_distinct_star_types else ""
        empty_note = " (rewards empty star slots)" if item.requires_empty_star else ""
        strengths.append(
            f"Star hub: {len(item.stars)}★ targeting "
            f"{', '.join(item.star_target_tags) or 'any item'} "
            f"({star_partner_count} legal partners{distinct_note}{empty_note})."
        )
    prod = g.produced_rates.get(iid, {})
    if prod:
        top_prod = sorted(prod.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        strengths.append(
            "Mechanic outputs: " + ", ".join(f"{m} ({r:.2f}/s)" for m, r in top_prod) + "."
        )
    if best_bags:
        sb_matches = [
            b
            for b, _, _ in best_bags
            if b in g.catalog.items and g.catalog.items[b].is_starting_hero_bag
        ]
        if sb_matches:
            strengths.append(f"Fits mandatory Starting Hero Bag(s): {', '.join(sb_matches)}.")
        else:
            strengths.append(f"Supported by {len(best_bags)} bonus bag(s) (top: {best_bags[0][0]}).")
    if lineage.final_targets:
        comp_txt = (
            f", compresses +{lineage.cell_compression_delta} cells"
            if lineage.cell_compression_delta > 0
            else ""
        )
        strengths.append(
            f"Craft ceiling: upgrades toward {', '.join(lineage.final_targets[:4])}{comp_txt}."
        )
    elif lineage.direct_recipes_to and lineage.cell_compression_delta > 0:
        strengths.append(
            f"Space-compressing craft payoff (+{lineage.cell_compression_delta} cells saved vs ingredients)."
        )
    if lineage.absorbs_tags:
        strengths.append(f"Absorbs {', '.join(lineage.absorbs_tags)} items for scaling.")

    # ------------------------------------------------------------------
    # 3. Weaknesses & Counter Exposure
    # ------------------------------------------------------------------
    weaknesses: list[str] = []
    stam_ps = g.stamina_per_sec.get(iid, 0.0)
    mana_net = g.mana_net_per_sec.get(iid, 0.0)
    cons = g.consumed_rates.get(iid, {})

    if stam_ps >= 0.45:
        weaknesses.append(
            f"High stamina drain ({stam_ps:.2f}/s vs 1.0/s base hero regen); limits multi-weapon builds."
        )
    if mana_net < -0.15 or ("mana" in cons and "mana" not in prod):
        weaknesses.append(
            f"Mana dependent (net {mana_net:.2f}/s); stalls without dedicated Mana generators."
        )

    unused_pen, unused_reasons = _evaluate_unused_penalty_safe(
        iid, item.name, board_list, eval_hero
    )
    if unused_pen < 0.0:
        weaknesses.append(
            f"Unused-benefit risk on {eval_hero}: {unused_pen:.1f} ({', '.join(unused_reasons)})."
        )

    if item.stars and item.star_target_tags and not any(
        e.edge_type == "STAR_BUFFS" and e.source_id == iid for e in all_edges
    ):
        weaknesses.append(
            f"Narrow/dead star tags ({', '.join(item.star_target_tags)}) have 0 legal targets for {eval_hero}."
        )
    if item.requires_distinct_star_types:
        weaknesses.append(
            "Distinct-target star restriction: duplicate copies of the same target lose star/haste procs."
        )
    if clip_risk >= 0.25:
        max_dist = max((abs(s.row) + abs(s.col) for s in item.stars), default=0)
        weaknesses.append(
            f"6x9 geometric clip risk ({clip_risk * 100:.0f}% avg star clipping; max offset dist={max_dist})."
        )
    if parsed is not None and parsed.ramp_seconds >= 10.0:
        weaknesses.append(
            f"Slow ramp latency ({parsed.ramp_seconds:.0f}s delay); vulnerable to fast Dawn burst."
        )
    elif g.time_phases.get(iid) and (
        g.time_phases[iid] <= {"dusk", "night"}
    ):
        weaknesses.append(
            f"Late-phase trigger ({'/'.join(sorted(g.time_phases[iid]))}); inactive in early combat."
        )
    if parsed is not None and parsed.self_downsides:
        weaknesses.append(f"Self-downsides: {', '.join(parsed.self_downsides[:3])}.")
    if lineage.dead_turn_risk >= 0.35:
        weaknesses.append(
            f"Craft bottleneck / dead-turn risk ({lineage.dead_turn_risk:.2f}, min craft cost={lineage.total_gold_cost_min}g)."
        )
    if len(lineage.contention_partners) >= 3:
        weaknesses.append(
            f"Ingredient contention with {len(lineage.contention_partners)} competing recipes "
            f"(e.g. {', '.join(lineage.contention_partners[:3])})."
        )

    # Hard Relic/Unique slot opportunity cost
    if category == "relic" and eval_hero in ALL_HEROES:
        matrix = build_hero_relic_unique_matrix(eval_hero, unlocked_relics=eff_unlocked, graph=graph)
        top_other = []
        seen_r: set[str] = {iid}
        for p in matrix:
            if p.relic_id not in seen_r:
                seen_r.add(p.relic_id)
                top_other.append(f"{p.relic_id} ({p.total_score:.1f})")
            if len(top_other) >= 3:
                break
        if top_other:
            weaknesses.append(
                f"1-Relic slot opportunity cost on {eval_hero}: locks out {', '.join(top_other)}."
            )
    elif resolve_unique_lineage(iid, item) is not None and eval_hero in ALL_HEROES:
        lin = resolve_unique_lineage(iid, item)
        matrix = build_hero_relic_unique_matrix(eval_hero, unlocked_relics=eff_unlocked, graph=graph)
        top_other_u = []
        seen_u: set[str] = {lin or iid}
        for p in matrix:
            if p.unique_id not in seen_u:
                seen_u.add(p.unique_id)
                top_other_u.append(f"{p.unique_id} ({p.total_score:.1f})")
            if len(top_other_u) >= 3:
                break
        if top_other_u:
            weaknesses.append(
                f"1-Unique slot opportunity cost on {eval_hero}: locks out {', '.join(top_other_u)}."
            )

    counter_exposures = _compute_counter_exposures((iid,), g)

    # ------------------------------------------------------------------
    # 4. Overall Item Score (0..100 scale, deterministic & NaN-free)
    # ------------------------------------------------------------------
    core_mechs = HERO_CORE_MECHANICS.get(eval_hero, {})
    mech_align = sum(
        core_mechs.get(m, 0.0) * 0.8
        for m in (set(prod) | set(cons))
        if m in core_mechs
    )
    synergy_depth = (
        min(15.0, sum(e.weight for e in star_edges[:5]) * 0.45)
        + min(15.0, sum(e.weight for e in mech_edges[:5]) * 0.35)
        + min(10.0, len(craft_edges) * 2.2)
        + min(8.0, len(best_bags) * 2.0)
    )
    base_eff = min(28.0, (item.base_power / max(1.0, math.sqrt(cells))) * 2.1)
    penalty_drag = (
        abs(min(0.0, unused_pen)) * 1.1
        + clip_risk * 8.0
        + (4.5 if stam_ps >= 0.55 else 0.0)
        + lineage.dead_turn_risk * 6.0
    )
    overall = max(
        0.0,
        min(100.0, 22.0 + base_eff + synergy_depth + min(18.0, mech_align) - penalty_drag),
    )

    return ItemAssessment(
        item_id=iid,
        name=item.name,
        hero=eval_hero,
        item_hero=item_hero,
        rarity=item.rarity,
        category=category,
        role_tags=role_tags,
        power_window=power_window,
        overall_score=round(overall, 2),
        strengths=tuple(strengths),
        synergies_by_category=synergies_by_category,
        weaknesses=tuple(weaknesses),
        craft_lineage=lineage,
        best_relic_pairings=tuple(best_relics_list),
        best_unique_pairings=tuple(best_uniques_list),
        best_bags=best_bags,
        counter_vulnerabilities=counter_exposures,
        unused_benefit_penalty=round(float(unused_pen), 2),
        unused_benefit_reasons=tuple(unused_reasons),
        clip_risk=clip_risk,
    )


def _check_placement_feasibility(
    item_ids: Sequence[str],
    hero_key: str,
    placements: Sequence[PlacedItem] | None,
    grid_state: GridState | None,
    graph: SynergyGraph,
) -> tuple[dict[str, Any], list[str], float | None]:
    """Check `6x9` geometry and optionally delegate to `board_optimizer.assess_board_configuration`."""
    geo_errors: list[str] = []
    star_eff_override: float | None = None

    if grid_state is not None:
        if grid_state.rows > BOARD_ROWS or grid_state.cols > BOARD_COLS:
            geo_errors.append(
                f"GridState dimensions {grid_state.rows}x{grid_state.cols} exceed real {BOARD_ROWS}x{BOARD_COLS} board."
            )
        from backpack_brawl_bot.solver.board_optimizer import assess_board_configuration

        cfg = assess_board_configuration(grid_state, graph.catalog)
        star_eff_override = float(cfg.star_efficiency)
        return (
            {
                "mode": "grid_state",
                "board_dims": f"{grid_state.rows}x{grid_state.cols}",
                "feasible": len(geo_errors) == 0,
                **cfg.to_dict(),
            },
            geo_errors,
            star_eff_override,
        )

    if placements:
        occupied: set[tuple[int, int]] = set()
        overlaps = 0
        oob = 0
        for pi in placements:
            idef = graph.catalog.items.get(pi.item_id)
            if idef is None:
                continue
            for cell in pi.occupied_cells(idef):
                if not (0 <= cell.row < BOARD_ROWS and 0 <= cell.col < BOARD_COLS):
                    oob += 1
                key = (cell.row, cell.col)
                if key in occupied:
                    overlaps += 1
                occupied.add(key)
        if oob > 0:
            geo_errors.append(f"{oob} placed cell(s) fall outside the {BOARD_ROWS}x{BOARD_COLS} board.")
        if overlaps > 0:
            geo_errors.append(f"{overlaps} overlapping cell(s) detected across placements.")
        return (
            {
                "mode": "placements",
                "board_dims": f"{BOARD_ROWS}x{BOARD_COLS}",
                "feasible": len(geo_errors) == 0,
                "occupied_cells": len(occupied),
                "max_board_cells": BOARD_ROWS * BOARD_COLS,
                "out_of_bounds_cells": oob,
                "overlapping_cells": overlaps,
            },
            geo_errors,
            None,
        )

    # Abstract item-list 6x9 capacity & bag-cell check.
    non_bag_cells = 0
    bag_cells = 0
    clip_vals: list[float] = []
    for iid in item_ids:
        item = graph.catalog.items.get(iid)
        if item is None:
            continue
        if item.is_bag:
            bag_cells += len(item.cells)
        else:
            non_bag_cells += len(item.cells)
            if item.stars:
                clip_vals.append(graph.item_clip_risk.get(iid, 0.0))

    # If user didn't explicitly include Starting Bags in item_ids, assume at least Starting Bag capacity.
    if bag_cells == 0 and hero_key in ALL_HEROES:
        bag_cells = sum(
            len(graph.catalog.items[sb].cells)
            for sb in graph.starting_bags_by_hero.get(hero_key, ())
            if sb in graph.catalog.items
        )

    max_cells = BOARD_ROWS * BOARD_COLS
    if non_bag_cells > max_cells:
        geo_errors.append(
            f"Total non-bag item footprint ({non_bag_cells} cells) exceeds {BOARD_ROWS}x{BOARD_COLS} ({max_cells} cells)."
        )
    avg_clip = round(sum(clip_vals) / len(clip_vals), 3) if clip_vals else 0.0
    return (
        {
            "mode": "footprint_budget",
            "board_dims": f"{BOARD_ROWS}x{BOARD_COLS}",
            "feasible": non_bag_cells <= max_cells,
            "non_bag_cells": non_bag_cells,
            "bag_cells_present": bag_cells,
            "max_board_cells": max_cells,
            "needs_more_bags": non_bag_cells > bag_cells,
            "avg_star_clip_risk": avg_clip,
        },
        geo_errors,
        None,
    )


def assess_board(
    hero: str,
    item_ids: Iterable[str],
    *,
    placements: Sequence[PlacedItem] | None = None,
    grid_state: GridState | None = None,
    round_num: int | None = None,
    unlocked_relics: Iterable[str] | None = None,
    owned_heroes: Iterable[str] | None = None,
    graph: SynergyGraph | None = None,
) -> BoardAssessment:
    """Assess a Season 8 board's legality, 10-axis radar, active/missed synergies, and Top-5 upgrades."""
    g = graph or get_synergy_graph()
    hk = normalize_hero_key(hero)
    clean_ids = tuple(str(iid).strip().lower() for iid in item_ids if str(iid).strip())

    # Effective unlocked Relics
    eff_unlocked: frozenset[str] | None = None
    if unlocked_relics is not None:
        eff_unlocked = frozenset(str(r).strip().lower() for r in unlocked_relics if str(r).strip())
    if owned_heroes is not None:
        by_owned = get_unlocked_relics_for_heroes(owned_heroes, catalog=g.catalog)
        eff_unlocked = by_owned if eff_unlocked is None else (eff_unlocked & by_owned)

    # 1. Hard run constraints + 6x9 geometry
    legality_errors = validate_run_constraints(
        hk, clean_ids, unlocked_relics=eff_unlocked, catalog=g.catalog
    )
    placement_info, geo_errors, star_eff_override = _check_placement_feasibility(
        clean_ids, hk, placements, grid_state, g
    )
    legality_errors.extend(geo_errors)
    is_legal = len(legality_errors) == 0

    # Identify equipped Relic, Round-8 Unique lineage, and Starting Hero Bag(s)
    relic_id: str | None = None
    unique_id: str | None = None
    starting_bags_present: list[str] = []
    bags_on_board: list[str] = []
    non_bag_ids: list[str] = []

    for iid in clean_ids:
        item = g.catalog.items.get(iid)
        if item is None:
            continue
        if item.rarity.strip().lower() == "relic" and relic_id is None:
            relic_id = iid
        if item.is_starting_hero_bag:
            starting_bags_present.append(iid)
            bags_on_board.append(iid)
        else:
            lin = resolve_unique_lineage(iid, item)
            if lin is not None and unique_id is None:
                unique_id = lin
            if item.is_bag:
                bags_on_board.append(iid)
            else:
                non_bag_ids.append(iid)

    # Include mandatory hero starting bags for bag-fit analysis if omitted by caller
    effective_bags = tuple(
        dict.fromkeys(
            bags_on_board + list(g.starting_bags_by_hero.get(hk, ()))
        )
    )

    # 2. Archetype detection
    detected = g.detect_hero_archetypes(hk, clean_ids)
    detected_summary = tuple((arc.archetype_id, score) for arc, score in detected[:3] if score > 0)

    # 3. Active & Missed Synergies across board items
    active_edges: list[SynergyEdge] = []
    anti_edges: list[SynergyEdge] = []
    unique_present = list(dict.fromkeys(clean_ids))
    pos_types = ("STAR_BUFFS", "MECH_FEEDS", "MECH_STACKS", "BAG_SYNERGY", "ABSORBS")
    for u in unique_present:
        if u not in g.graph:
            continue
        for v in unique_present:
            if u == v or v not in g.graph:
                continue
            edata = g.graph.get_edge_data(u, v) or {}
            for attrs in edata.values():
                et = attrs.get("edge_type")
                edge = SynergyEdge(
                    edge_type=et,
                    source_id=u,
                    target_id=v,
                    weight=float(attrs.get("weight", 0.0)),
                    hero_scope=str(attrs.get("hero_scope", hk)),
                    explanation=str(attrs.get("explanation", "")),
                    conditions=tuple(attrs.get("conditions", ())),
                )
                if et in pos_types:
                    active_edges.append(edge)
                elif et == "ANTI_SYNERGY":
                    anti_edges.append(edge)

    active_edges.sort(key=lambda e: (-e.weight, e.edge_type, e.source_id, e.target_id))

    # Board aggregate combat & economy stats
    total_dps = 0.0
    total_ehp = 0.0
    total_stam_demand = 0.0
    total_stam_supply = 1.0  # Base hero stamina regen
    total_mana_prod = 0.0
    total_mana_cons = 0.0
    total_debuff = 0.0
    total_cleanse_resist = 0.0

    counts = Counter(clean_ids)
    for iid in clean_ids:
        item = g.catalog.items.get(iid)
        if item is None:
            continue
        prod = g.produced_rates.get(iid, {})
        cons = g.consumed_rates.get(iid, {})
        cd = item.cooldown if item.cooldown > 0 else 3.0
        if item.damage_max > 0:
            total_dps += (0.5 * (item.damage_min + item.damage_max)) / cd
        total_dps += (
            prod.get("poison", 0.0) * 1.4
            + prod.get("burn", 0.0) * 1.3
            + prod.get("bleed", 0.0) * 1.5
            + prod.get("static", 0.0) * 1.6
            + prod.get("empower", 0.0) * 1.1
        )
        total_ehp += (
            prod.get("armor", 0.0) * 1.2
            + prod.get("regeneration", 0.0) * 1.5
            + prod.get("lifesteal", 0.0) * 1.4
            + prod.get("health", 0.0) * 0.5
            + prod.get("max_health", 0.0) * 0.6
            + prod.get("dodge", 0.0) * 1.5
            + prod.get("invulnerable", 0.0) * 3.0
        )
        total_stam_demand += g.stamina_per_sec.get(iid, 0.0)
        total_stam_supply += (
            prod.get("stamina", 0.0) * 0.8 + prod.get("stamina_recovery", 0.0) * 0.6
        )
        total_mana_prod += prod.get("mana", 0.0)
        total_mana_cons += cons.get("mana", 0.0)
        total_debuff += sum(prod.get(m, 0.0) for m in _DEBUFF_MECHS)
        total_cleanse_resist += (
            prod.get("cleanse", 0.0) * 2.2
            + prod.get("resist", 0.0) * 2.2
            + prod.get("invulnerable", 0.0) * 2.5
            + prod.get("luck", 0.0) * 0.4
        )

    # Missed synergies & weaknesses
    missed: list[str] = []
    weaknesses: list[str] = []

    if total_mana_cons > 0.1 and total_mana_prod < total_mana_cons * 0.6:
        msg = (
            f"Mana deficit: consuming {total_mana_cons:.2f}/s vs producing {total_mana_prod:.2f}/s."
        )
        missed.append(msg)
        weaknesses.append(msg)
    elif total_mana_prod > 0.3 and total_mana_cons <= 0.0:
        missed.append(
            f"Orphan Mana production ({total_mana_prod:.2f}/s) with 0 Mana consumers on board."
        )

    if total_stam_demand > total_stam_supply * 1.15:
        weaknesses.append(
            f"Stamina overdraft: demand {total_stam_demand:.2f}/s > supply {total_stam_supply:.2f}/s."
        )

    # Unfilled star tags & duplicate distinct-star items
    star_items = [iid for iid in unique_present if iid in g.catalog.items and g.catalog.items[iid].stars]
    star_matched_items = 0
    for sid in star_items:
        item = g.catalog.items[sid]
        has_partner = any(
            e.edge_type == "STAR_BUFFS" and e.source_id == sid for e in active_edges
        )
        if has_partner:
            star_matched_items += 1
        elif item.star_target_tags:
            missed.append(
                f"Unfilled stars on {item.name}: wants {', '.join(item.star_target_tags[:3])}."
            )
        if item.requires_distinct_star_types:
            # Check if any matching star target is duplicated on board
            dup_targets = [
                bid
                for bid, qty in counts.items()
                if qty > 1
                and bid != sid
                and any(
                    e.edge_type == "STAR_BUFFS" and e.source_id == sid and e.target_id == bid
                    for e in active_edges
                )
            ]
            if dup_targets:
                missed.append(
                    f"Duplicate target(s) {', '.join(dup_targets)} lose distinct-star procs on {item.name}."
                )

    # Bag utilization
    bag_hits = 0
    for iid in non_bag_ids:
        if any(
            g.graph.has_edge(b, iid)
            and any(d.get("edge_type") == "BAG_SYNERGY" for d in (g.graph.get_edge_data(b, iid) or {}).values())
            for b in effective_bags
            if b in g.graph
        ):
            bag_hits += 1
    bag_util_ratio = (bag_hits / len(non_bag_ids)) if non_bag_ids else 1.0
    if non_bag_ids and bag_util_ratio < 0.4:
        missed.append(
            f"Low bag utilization ({bag_hits}/{len(non_bag_ids)} items match equipped/starting bags)."
        )

    # Pending craft completions (exact craft ready or 1 ingredient away!)
    ready_crafts: list[tuple[str, tuple[str, ...]]] = []
    one_away_crafts: list[tuple[str, str, tuple[str, ...]]] = []  # (missing_ing, result_id, all_ings)
    checked_recipes: set[tuple[tuple[str, ...], str]] = set()
    for iid in unique_present:
        for ings, res_id in g.recipes_by_ingredient.get(iid, ()):
            key = (ings, res_id)
            if key in checked_recipes:
                continue
            checked_recipes.add(key)
            req = Counter(ings)
            missing = []
            for ing, need in req.items():
                short = need - counts.get(ing, 0)
                if short > 0:
                    missing.extend([ing] * short)
            if not missing:
                ready_crafts.append((res_id, ings))
            elif len(missing) == 1:
                one_away_crafts.append((missing[0], res_id, ings))

    if ready_crafts:
        missed.append(
            f"Ready craft(s) on board: {', '.join(res for res, _ in ready_crafts[:3])}."
        )
    if placement_info.get("needs_more_bags"):
        weaknesses.append(
            f"Board needs more bag cells ({placement_info['non_bag_cells']} item cells vs "
            f"{placement_info['bag_cells_present']} bag cells)."
        )
    if total_cleanse_resist < 0.3:
        weaknesses.append("Low Cleanse/Resist mitigation against DoT and debuff matchups.")
    if anti_edges:
        for ae in anti_edges[:3]:
            if "mutual_exclusion" not in ae.conditions:
                weaknesses.append(f"Anti-synergy ({ae.source_id} <-> {ae.target_id}): {ae.explanation}")

    # 4. Counter exposure & 10-axis Radar
    counter_exposure = _compute_counter_exposures(clean_ids, g)
    max_exp = max((c.severity for c in counter_exposure), default=0.0)
    avg_exp = (
        sum(c.severity for c in counter_exposure) / len(counter_exposure)
        if counter_exposure
        else 0.0
    )

    if total_stam_demand <= 0.0:
        stam_axis = 10.0
    else:
        ratio = total_stam_supply / max(0.1, total_stam_demand)
        stam_axis = min(10.0, max(0.0, ratio * 7.5))

    if total_mana_cons <= 0.0:
        mana_axis = 8.5 if total_mana_prod <= 0.2 else 6.0
    else:
        mana_axis = min(10.0, max(0.0, (total_mana_prod / total_mana_cons) * 7.5))

    star_util_ratio = (
        star_eff_override
        if star_eff_override is not None
        else ((star_matched_items / len(star_items)) if star_items else 0.7)
    )
    craft_axis = min(
        10.0,
        2.5 * len(ready_crafts) + 1.4 * len(one_away_crafts),
    )

    radar = RadarScores(
        dps=round(min(10.0, 2.8 * math.log1p(total_dps * 0.45)), 2),
        ehp_defense=round(min(10.0, 2.9 * math.log1p(total_ehp * 0.85)), 2),
        stamina_economy=round(stam_axis, 2),
        mana_economy=round(mana_axis, 2),
        star_utilization=round(min(10.0, star_util_ratio * 10.0), 2),
        bag_utilization=round(min(10.0, bag_util_ratio * 10.0), 2),
        craft_upside=round(craft_axis, 2),
        debuff_pressure=round(min(10.0, 2.8 * math.log1p(total_debuff * 1.5)), 2),
        cleanse_resist=round(min(10.0, 3.2 * math.log1p(total_cleanse_resist * 1.8)), 2),
        counter_resilience=round(max(0.0, 10.0 - (0.65 * max_exp + 0.35 * avg_exp)), 2),
    )

    # 5. Top-5 Marginal Upgrades (craft completions, open Relic, open Round-8 Unique, shop buys)
    upgrades: list[UpgradeCandidate] = []
    seen_upg: set[tuple[str, str]] = set()

    # 5a. Ready & 1-away crafts
    for res_id, ings in ready_crafts:
        res_item = g.catalog.items.get(res_id)
        if res_item is None:
            continue
        gain = round(max(4.0, res_item.base_power * 0.45 + 5.0), 2)
        key = ("craft_completion", res_id)
        if key not in seen_upg:
            seen_upg.add(key)
            upgrades.append(
                UpgradeCandidate(
                    kind="craft_completion",
                    item_id=res_id,
                    name=res_item.name,
                    score_gain=gain,
                    gold_cost=0,
                    reason=f"Ready to craft now from {' + '.join(ings)}.",
                )
            )

    for miss_ing, res_id, ings in one_away_crafts:
        miss_item = g.catalog.items.get(miss_ing)
        res_item = g.catalog.items.get(res_id)
        if miss_item is None or res_item is None:
            continue
        if hk in ALL_HEROES and normalize_hero_key(miss_item.hero) not in ("shared", hk):
            continue
        gain = round(max(3.0, res_item.base_power * 0.35 + 3.0), 2)
        key = ("shop_buy", miss_ing)
        if key not in seen_upg:
            seen_upg.add(key)
            upgrades.append(
                UpgradeCandidate(
                    kind="shop_buy",
                    item_id=miss_ing,
                    name=miss_item.name,
                    score_gain=gain,
                    gold_cost=max(0, int(miss_item.cost)),
                    reason=f"1 ingredient away from crafting {res_item.name} ({' + '.join(ings)}).",
                )
            )

    # 5b. Open Relic pick (only if board currently has 0 Relics and hero is valid)
    if relic_id is None and hk in ALL_HEROES:
        cand_relics = (
            tuple(r for r in g.relic_ids if r in eff_unlocked)
            if eff_unlocked is not None
            else g.relic_ids
        )
        scored_relics = sorted(
            (
                (score_relic_given_board(hk, r, clean_ids, unlocked_relics=eff_unlocked, graph=graph), r)
                for r in cand_relics
            ),
            key=lambda x: (-x[0], x[1]),
        )
        for r_score, rid in scored_relics[:2]:
            ritem = g.catalog.items[rid]
            upgrades.append(
                UpgradeCandidate(
                    kind="relic_pick",
                    item_id=rid,
                    name=ritem.name,
                    score_gain=round(max(1.0, r_score * 0.5), 2),
                    gold_cost=0,
                    reason=f"Top open Relic slot pick for {hk} (board+R8 EV={r_score:.1f}).",
                )
            )

    # 5c. Open Round-8 Unique pick (only if board currently has 0 Round-8 Uniques)
    if unique_id is None and hk in ALL_HEROES:
        cand_uniques = g.round8_uniques_by_hero.get(hk, ())
        scored_uniques = sorted(
            (
                (
                    score_unique_given_board_and_relic(
                        hk, u, clean_ids, locked_relic_id=relic_id, graph=graph
                    ),
                    u,
                )
                for u in cand_uniques
            ),
            key=lambda x: (-x[0], x[1]),
        )
        for u_score, uid in scored_uniques[:2]:
            uitem = g.catalog.items[uid]
            lock_note = f" paired with {relic_id}" if relic_id else ""
            upgrades.append(
                UpgradeCandidate(
                    kind="unique_pick",
                    item_id=uid,
                    name=uitem.name,
                    score_gain=round(max(1.0, u_score * 0.5), 2),
                    gold_cost=0,
                    reason=f"Top open Round-8 Unique for {hk}{lock_note} (score={u_score:.1f}).",
                )
            )

    # 5d. High-synergy shop buys filling board gaps (mana, stamina, cleanse, star/mech partners)
    if hk in ALL_HEROES:
        shop_pool = set(g.hero_shop_pool.get(hk, ())) | set(g.shared_shop_ids)
        need_mana = total_mana_cons > total_mana_prod + 0.1
        need_stam = total_stam_demand > total_stam_supply
        need_cleanse = total_cleanse_resist < 0.3
        shop_scored: list[tuple[float, str, str]] = []
        for cid in shop_pool:
            if cid in counts or cid not in g.graph:
                continue
            citem = g.catalog.items[cid]
            if citem.is_bag or citem.rarity.strip().lower() in ("special", "relic", "unique"):
                continue
            link = 0.0
            for bid in unique_present:
                edata = g.graph.get_edge_data(cid, bid) or {}
                for attrs in edata.values():
                    if attrs.get("edge_type") in pos_types:
                        link += float(attrs.get("weight", 0.0))
                edata_in = g.graph.get_edge_data(bid, cid) or {}
                for attrs in edata_in.values():
                    if attrs.get("edge_type") in pos_types:
                        link += float(attrs.get("weight", 0.0))
            cprod = g.produced_rates.get(cid, {})
            reasons: list[str] = []
            gap_bonus = 0.0
            if need_mana and "mana" in cprod:
                gap_bonus += 5.0
                reasons.append("fixes Mana deficit")
            if need_stam and ("stamina" in cprod or "stamina_recovery" in cprod):
                gap_bonus += 4.5
                reasons.append("fixes Stamina overdraft")
            if need_cleanse and ("cleanse" in cprod or "resist" in cprod):
                gap_bonus += 3.5
                reasons.append("adds Cleanse/Resist")
            total_gain = link * 0.32 + gap_bonus + citem.base_power * 0.12
            if total_gain >= 4.0:
                reason_txt = (
                    "; ".join(reasons) if reasons else f"High board synergy ({link:.1f} edge weight)"
                )
                shop_scored.append((round(total_gain, 2), cid, reason_txt))
        shop_scored.sort(key=lambda x: (-x[0], x[1]))
        for gain, cid, reason_txt in shop_scored[:4]:
            key = ("shop_buy", cid)
            if key not in seen_upg:
                seen_upg.add(key)
                citem = g.catalog.items[cid]
                upgrades.append(
                    UpgradeCandidate(
                        kind="shop_buy",
                        item_id=cid,
                        name=citem.name,
                        score_gain=gain,
                        gold_cost=max(0, int(citem.cost)),
                        reason=reason_txt,
                    )
                )

    upgrades.sort(key=lambda u: (-u.score_gain, u.kind, u.item_id))

    # 6. Overall board score (0..100)
    radar_avg = (
        radar.dps * 1.4
        + radar.ehp_defense * 1.3
        + radar.stamina_economy * 1.1
        + radar.mana_economy * 0.9
        + radar.star_utilization * 1.1
        + radar.bag_utilization * 0.8
        + radar.craft_upside * 0.6
        + radar.debuff_pressure * 1.0
        + radar.cleanse_resist * 0.9
        + radar.counter_resilience * 0.9
    )
    synergy_bonus = min(12.0, sum(e.weight for e in active_edges[:10]) * 0.22)
    legality_pen = 0.0 if is_legal else 25.0
    overall_board = max(0.0, min(100.0, radar_avg + synergy_bonus - legality_pen))

    return BoardAssessment(
        hero=hk,
        round_num=round_num,
        item_ids=clean_ids,
        is_legal=is_legal,
        legality_errors=tuple(legality_errors),
        relic_id=relic_id,
        unique_id=unique_id,
        starting_bags=tuple(dict.fromkeys(starting_bags_present)),
        detected_archetypes=detected_summary,
        overall_score=round(overall_board, 2),
        radar_axes=radar,
        active_synergies=tuple(active_edges[:20]),
        missed_synergies=tuple(missed),
        weaknesses=tuple(weaknesses),
        counter_exposure=counter_exposure,
        placement_feasibility=placement_info,
        top_upgrades=tuple(upgrades[:5]),
    )


# ---------------------------------------------------------------------------
# Markdown & JSON Formatters
# ---------------------------------------------------------------------------


def to_json_str(payload: Any) -> str:
    """Serialize any Pydantic model, list of models, or dict to deterministic pretty JSON."""
    if hasattr(payload, "model_dump"):
        data = payload.model_dump()
    elif isinstance(payload, (list, tuple)):
        data = [x.model_dump() if hasattr(x, "model_dump") else x for x in payload]
    else:
        data = payload
    return json.dumps(data, indent=2, sort_keys=False)


def format_item_assessment_md(assessment: ItemAssessment) -> str:
    """Render an `ItemAssessment` as clean, scannable Markdown."""
    lines: list[str] = [
        f"# {assessment.name} (`{assessment.item_id}`)",
        "",
        (
            f"- **Hero Scope:** `{assessment.hero}` (item hero: `{assessment.item_hero}`) | "
            f"**Rarity:** `{assessment.rarity}` | **Category:** `{assessment.category}` | "
            f"**Window:** `{assessment.power_window}` | **Overall Score:** **{assessment.overall_score:.1f}/100**"
        ),
        f"- **Roles:** {', '.join(assessment.role_tags) or 'none'} | **6x9 Clip Risk:** {assessment.clip_risk * 100:.0f}%",
        "",
        "## Strengths",
    ]
    if assessment.strengths:
        lines.extend(f"- {s}" for s in assessment.strengths)
    else:
        lines.append("- None identified.")

    lines.extend(["", "## Synergies"])
    cat_labels = (
        ("star_positioning", "Star Positioning"),
        ("crafting_absorb", "Crafting & Absorb"),
        ("types_subtypes", "Types & Subtypes"),
        ("buffs_debuffs", "Buffs & Debuffs"),
    )
    for key, label in cat_labels:
        edges = assessment.synergies_by_category.get(key, ())
        lines.append(f"### {label}")
        if edges:
            for e in edges[:6]:
                cond = f" [{', '.join(e.conditions)}]" if e.conditions else ""
                lines.append(f"- `{e.source_id}` -> `{e.target_id}` (**{e.weight:.1f}**): {e.explanation}{cond}")
        else:
            lines.append("- None.")

    if assessment.best_relic_pairings:
        lines.extend(["", "### Best Legal Relics"])
        for rid, sc, reason in assessment.best_relic_pairings:
            lines.append(f"- `{rid}` (**{sc:.1f}**): {reason}")

    if assessment.best_unique_pairings:
        lines.extend(["", "### Best Legal Hero Round-8 Uniques"])
        for uid, sc, reason in assessment.best_unique_pairings:
            lines.append(f"- `{uid}` (**{sc:.1f}**): {reason}")

    if assessment.best_bags:
        lines.extend(["", "### Best Bags"])
        for bid, sc, reason in assessment.best_bags:
            lines.append(f"- `{bid}` (**{sc:.1f}**): {reason}")

    lines.extend(["", "## Weaknesses"])
    if assessment.weaknesses:
        lines.extend(f"- {w}" for w in assessment.weaknesses)
    else:
        lines.append("- No major structural weaknesses flagged.")

    lines.extend(["", "## Counter-Matchup Exposure"])
    if assessment.counter_vulnerabilities:
        for c in assessment.counter_vulnerabilities:
            mit = f" Mitigation: {c.mitigations[0]}" if c.mitigations else ""
            lines.append(f"- **{c.counter_type}** ({c.level}, {c.severity:.1f}/10): {c.reason}{mit}")
    else:
        lines.append("- Low exposure across all 6 counter classes.")

    return "\n".join(lines)


def format_board_assessment_md(assessment: BoardAssessment) -> str:
    """Render a `BoardAssessment` as clean, scannable Markdown."""
    r = assessment.radar_axes
    legality = "LEGAL" if assessment.is_legal else f"ILLEGAL ({len(assessment.legality_errors)} violation(s))"
    round_txt = f"Round {assessment.round_num}" if assessment.round_num is not None else "Unspecified round"
    lines: list[str] = [
        f"# Board Assessment: `{assessment.hero}` ({round_txt})",
        "",
        f"- **Status:** **{legality}** | **Overall Score:** **{assessment.overall_score:.1f}/100**",
        (
            f"- **Relic:** `{assessment.relic_id or 'none'}` | **Round-8 Unique:** `{assessment.unique_id or 'none'}` | "
            f"**Starting Bags:** `{', '.join(assessment.starting_bags) or 'none'}`"
        ),
        "- **Detected Archetypes:** "
        + (
            ", ".join(f"`{a}` ({s:.1f})" for a, s in assessment.detected_archetypes)
            if assessment.detected_archetypes
            else "none"
        ),
    ]
    if assessment.legality_errors:
        lines.extend(["", "## Legality Violations"])
        lines.extend(f"- {err}" for err in assessment.legality_errors)

    lines.extend(
        [
            "",
            "## 10-Axis Radar (0–10)",
            f"- **DPS:** {r.dps:.1f} | **EHP/Defense:** {r.ehp_defense:.1f} | **Debuff Pressure:** {r.debuff_pressure:.1f}",
            f"- **Stamina Economy:** {r.stamina_economy:.1f} | **Mana Economy:** {r.mana_economy:.1f} | **Cleanse/Resist:** {r.cleanse_resist:.1f}",
            f"- **Star Utilization:** {r.star_utilization:.1f} | **Bag Utilization:** {r.bag_utilization:.1f} | **Craft Upside:** {r.craft_upside:.1f} | **Counter Resilience:** {r.counter_resilience:.1f}",
        ]
    )

    lines.extend(["", "## Active Synergies"])
    if assessment.active_synergies:
        for e in assessment.active_synergies[:10]:
            lines.append(f"- `{e.source_id}` -> `{e.target_id}` (`{e.edge_type}`, **{e.weight:.1f}**): {e.explanation}")
    else:
        lines.append("- No active inter-item synergies detected.")

    lines.extend(["", "## Missed Synergies & Weaknesses"])
    if assessment.missed_synergies or assessment.weaknesses:
        for m in assessment.missed_synergies:
            lines.append(f"- [Missed] {m}")
        for w in assessment.weaknesses:
            lines.append(f"- [Weakness] {w}")
    else:
        lines.append("- None flagged.")

    lines.extend(["", "## Counter Exposure"])
    if assessment.counter_exposure:
        for c in assessment.counter_exposure:
            lines.append(f"- **{c.counter_type}** ({c.level}, {c.severity:.1f}/10): {c.reason}")
    else:
        lines.append("- Low counter exposure.")

    lines.extend(["", "## Top-5 Marginal Upgrades"])
    if assessment.top_upgrades:
        for idx, u in enumerate(assessment.top_upgrades, 1):
            cost_s = f" ({u.gold_cost}g)" if u.gold_cost > 0 else ""
            lines.append(
                f"{idx}. **{u.name}** (`{u.item_id}`, `{u.kind}`{cost_s}, **+{u.score_gain:.1f}**): {u.reason}"
            )
    else:
        lines.append("- No marginal upgrades suggested.")

    return "\n".join(lines)


def format_synergy_matrix_md(
    hero: str,
    pairs: Sequence[RelicUniquePairAssessment],
    *,
    top: int = 20,
    archetypes: Sequence[HeroArchetype] = (),
) -> str:
    """Render a hero's ranked legal `(Relic, Round-8 Unique)` matrix as Markdown."""
    hk = normalize_hero_key(hero)
    sb = pairs[0].starting_bags if pairs else ()
    lines: list[str] = [
        f"# Season 8 Synergy Matrix: `{hk}`",
        "",
        (
            f"- **Legal (Relic, Round-8 Unique) Pairs Evaluated:** {len(pairs)} "
            f"| **Mandatory Starting Bag(s):** `{', '.join(sb) or 'none'}`"
        ),
    ]
    if archetypes:
        lines.extend(["", "## Catalog-Derived Archetypes"])
        for arc in archetypes:
            lines.append(
                f"- **{arc.name}** (`{arc.archetype_id}`): anchors `{', '.join(arc.anchor_uniques) or 'none'}` "
                f"| core: {', '.join(list(arc.core_mechanics)[:4])}"
            )

    shown = list(pairs[: max(1, top)])
    lines.extend(
        [
            "",
            f"## Top {len(shown)} Legal (Relic, Round-8 Unique) Pairings",
            "",
            "| Rank | Relic | Round-8 Unique | Total | Direct | Pool | Cover | 6x9 Fit | Pen | Top Enablers |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for idx, p in enumerate(shown, 1):
        enablers = ", ".join(p.top_enablers[:3]) or "-"
        lines.append(
            f"| {idx} | `{p.relic_id}` | `{p.unique_id}` | **{p.total_score:.1f}** | "
            f"{p.direct_synergy:.1f} | {p.pool_support_depth:.1f} | {p.weakness_coverage:.1f} | "
            f"{p.geometric_fit:.1f} | {p.conflict_penalties:.1f} | {enablers} |"
        )
    return "\n".join(lines)
