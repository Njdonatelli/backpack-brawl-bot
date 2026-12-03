"""Build-arc detection, dynamic stamina-curve fitting, and multi-step craft-path valuation.

Uses the full 1,030-item / 391-recipe catalog alongside ingested wiki.gg
Buffs/Debuffs, Absorb Effects, Season 2 metadata, and live telemetry feedback.
"""

from __future__ import annotations

from dataclasses import dataclass

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.guide_rules import (
    is_season_2_present,
    load_live_calibration_feedback,
    lookup_absorb_effect,
    lookup_item_buffs_debuffs,
)
from backpack_brawl_bot.models.schemas import ItemDef

_RARITY_TIER: dict[str, int] = {
    "common": 1,
    "uncommon": 2,
    "rare": 3,
    "epic": 4,
    "legendary": 5,
    "mythic": 6,
}

# Buff/debuff affinities for Ronan archetypes (from wiki_buffs_debuffs.json).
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
}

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

    # Empirical live-telemetry calibration delta (only when round-normalized to prevent Simpson's paradox)
    feedback = load_live_calibration_feedback()
    if feedback.get("round_normalized") is True:
        item_deltas = feedback.get("item_score_deltas", {})
        if isinstance(item_deltas, dict):
            emp = item_deltas.get(item_id)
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


def score_craft_path(
    item_id: str,
    board_item_ids: set[str],
    catalog: Catalog,
    *,
    hero: str = "ronan",
) -> CraftPathEval:
    """Value 1-step completions and 2-step endgame craft chains across all 391 catalog recipes."""
    if not item_id or not board_item_ids:
        return CraftPathEval(0.0, (), (), (), "")

    direct_results: list[str] = []
    two_step_targets: list[str] = []
    partner_ids: set[str] = set()

    # Build lightweight reverse index of recipes using a given ingredient (2-ing + 3+-ing).
    by_ing: dict[str, list[str]] = {}
    for rec in catalog.recipes.values():
        for ing in rec.ingredients:
            by_ing.setdefault(ing, []).append(rec.result_id)
    for m_ings, m_res in getattr(catalog, "multi_recipes", ()):
        for ing in m_ings:
            by_ing.setdefault(ing, []).append(m_res)

    best_direct_val = 0.0
    best_two_step_val = 0.0

    def _hero_ok(item_def: ItemDef | None) -> bool:
        if item_def is None:
            return True
        return item_def.hero.strip().lower() in ("shared", hero.lower(), "")

    def _register_direct(res_id: str, partners: tuple[str, ...]) -> None:
        nonlocal best_direct_val, best_two_step_val
        res_def = catalog.items.get(res_id)
        if not _hero_ok(res_def):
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
            next_tier = _RARITY_TIER.get(next_def.rarity.lower(), 2)
            if next_tier >= 4:
                two_step_targets.append(next_res_id)
                best_two_step_val = max(best_two_step_val, 4.0 + 1.5 * (next_tier - 3))

    for rec in catalog.recipes.values():
        ings = rec.ingredients
        if item_id not in ings:
            continue
        other = ings[1] if ings[0] == item_id else ings[0]
        if other not in board_item_ids:
            continue
        _register_direct(rec.result_id, (other,))

    # Support 3+-ingredient Mythic recipes (e.g., Flaming Sword = Fine Sword + Speed Essence + Whetstone).
    for m_ings, m_res in getattr(catalog, "multi_recipes", ()):
        if item_id not in m_ings:
            continue
        remaining = list(m_ings)
        remaining.remove(item_id)
        if all(r_ing in board_item_ids for r_ing in remaining):
            _register_direct(m_res, tuple(remaining))

    if not direct_results:
        return CraftPathEval(0.0, (), (), (), "")

    total = round(min(26.0, best_direct_val + best_two_step_val), 1)
    parts = [f"craft_1step({direct_results[0]},+{best_direct_val:.1f})"]
    if two_step_targets:
        parts.append(f"craft_2step({two_step_targets[0]},+{best_two_step_val:.1f})")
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
