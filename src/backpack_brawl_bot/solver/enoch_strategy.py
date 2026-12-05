"""Enoch-specific shop, stamina, bag, and Boon scoring strategy.

Thin backward-compatible facade delegating to the unified `hero_strategy` seam.
"""

from __future__ import annotations

from backpack_brawl_bot.solver.hero_strategy import (
    _ENOCH_SCYTHE_LINE,
    ENOCH_BAG_PRIORITY_UNTIL_ROUND,
    ENOCH_CPSAT_EVERY_N_ROUNDS,
    ENOCH_CPSAT_MAX_ITEMS,
    ENOCH_CPSAT_MAX_SOLVES_PER_MATCH,
    ENOCH_ENABLE_SELL_WEAK,
    ENOCH_MAX_REROLLS_PER_ROUND,
    ENOCH_MAX_STAMINA_RATIO,
    ENOCH_PROFILE,
    ENOCH_STAMINA_OVERDRAFT_PENALTY,
    ENOCH_TARGET_BAG_CELLS,
    score_hero_boon,
    score_hero_offer,
)
from backpack_brawl_bot.vision.tooltip import ItemTooltip

# Re-exported constants for callers & tests (single source of truth in `hero_strategy.ENOCH_PROFILE`).
_ENOCH_TIER_S = ENOCH_PROFILE.tier_s
_ENOCH_TIER_A = ENOCH_PROFILE.tier_a
_ENOCH_JUNK = ENOCH_PROFILE.junk_words
_RARITY_BONUS = ENOCH_PROFILE.rarity_bonus
_ENOCH_BOON_KEYWORDS = ENOCH_PROFILE.boon_keywords


def score_enoch_offer(
    tooltip: ItemTooltip | None,
    item_id: str | None,
    cost: int,
    on_sale: bool,
    round_num: int,
    unlocked_cells: int,
    weapons_count: int,
    empty_cells: int,
    stamina_demand_per_sec: float = 0.0,
    stamina_regen: float = 1.15,
    board_item_ids: list[str] | None = None,
    catalog: object | None = None,
) -> tuple[float, str]:
    """Score a shop offer for Enoch (bags, Scythe upgrade line, class crafts, zero Bananas)."""
    return score_hero_offer(
        "enoch",
        tooltip,
        item_id,
        cost,
        on_sale,
        round_num,
        unlocked_cells,
        weapons_count,
        empty_cells,
        stamina_demand_per_sec=stamina_demand_per_sec,
        stamina_regen=stamina_regen,
        board_item_ids=board_item_ids,
        catalog=catalog,  # type: ignore[arg-type]
    )


def score_enoch_boon(card_text: str) -> float:
    """Score a Boon card's OCR text for Enoch synergy."""
    return score_hero_boon("enoch", card_text)


__all__ = [
    "ENOCH_BAG_PRIORITY_UNTIL_ROUND",
    "ENOCH_CPSAT_EVERY_N_ROUNDS",
    "ENOCH_CPSAT_MAX_ITEMS",
    "ENOCH_CPSAT_MAX_SOLVES_PER_MATCH",
    "ENOCH_ENABLE_SELL_WEAK",
    "ENOCH_MAX_REROLLS_PER_ROUND",
    "ENOCH_MAX_STAMINA_RATIO",
    "ENOCH_STAMINA_OVERDRAFT_PENALTY",
    "ENOCH_TARGET_BAG_CELLS",
    "_ENOCH_BOON_KEYWORDS",
    "_ENOCH_JUNK",
    "_ENOCH_SCYTHE_LINE",
    "_ENOCH_TIER_A",
    "_ENOCH_TIER_S",
    "_RARITY_BONUS",
    "score_enoch_boon",
    "score_enoch_offer",
]
