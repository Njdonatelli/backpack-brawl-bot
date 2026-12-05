"""Ronan-specific shop, stamina, bag, and Boon scoring strategy.

Thin backward-compatible facade delegating to the unified `hero_strategy` seam
(upgraded with Milestone 1 `score_item_synergy(..., hero="ronan")`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from backpack_brawl_bot.solver.hero_policy import RONAN_POLICY
from backpack_brawl_bot.solver.hero_strategy import (
    RONAN_PROFILE,
    score_hero_boon,
    score_hero_offer,
)
from backpack_brawl_bot.vision.tooltip import ItemTooltip

if TYPE_CHECKING:
    from backpack_brawl_bot.models.catalog import Catalog

# Single source of truth in `hero_policy.RONAN_POLICY` & `hero_strategy.RONAN_PROFILE`.
_TIER_S = RONAN_POLICY.tier_s
_TIER_A = RONAN_POLICY.tier_a
_AVOID_ALWAYS = RONAN_POLICY.avoid_always
_AVOID_LATE = RONAN_POLICY.avoid_late
_JUNK_ITEMS = RONAN_POLICY.junk_shop_words
_RARITY_BONUS = RONAN_PROFILE.rarity_bonus
_BOON_KEYWORDS = RONAN_PROFILE.boon_keywords


def score_ronan_offer(
    tooltip: ItemTooltip | None,
    item_id: str | None,
    cost: int,
    on_sale: bool,
    round_num: int,
    unlocked_cells: int,
    weapons_count: int,
    empty_cells: int,
    *,
    board_item_ids: list[str] | set[str] | None = None,
    catalog: Catalog | None = None,
    hero_stamina_regen: float = 1.05,
    target_bag_cells: int = 38,
    bag_priority_until_round: int = 8,
    max_stamina_ratio: float = 1.25,
    stamina_overdraft_penalty: float = 8.0,
    gold: int = 12,
) -> tuple[float, str]:
    """Score a shop offer for Ronan using bag/stamina guards, wiki synergy, and craft paths."""
    return score_hero_offer(
        "ronan",
        tooltip,
        item_id,
        cost,
        on_sale,
        round_num,
        unlocked_cells,
        weapons_count,
        empty_cells,
        board_item_ids=board_item_ids,
        catalog=catalog,
        hero_stamina_regen=hero_stamina_regen,
        target_bag_cells=target_bag_cells,
        bag_priority_until_round=bag_priority_until_round,
        max_stamina_ratio=max_stamina_ratio,
        stamina_overdraft_penalty=stamina_overdraft_penalty,
        gold=gold,
    )


def score_ronan_boon(card_text: str) -> float:
    """Score a Boon card's OCR text for Ronan synergy."""
    return score_hero_boon("ronan", card_text)


__all__ = [
    "_AVOID_ALWAYS",
    "_AVOID_LATE",
    "_BOON_KEYWORDS",
    "_JUNK_ITEMS",
    "_RARITY_BONUS",
    "_TIER_A",
    "_TIER_S",
    "score_ronan_boon",
    "score_ronan_offer",
]
