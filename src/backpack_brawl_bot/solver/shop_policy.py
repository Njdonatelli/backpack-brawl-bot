"""Shop evaluation policy for buy, sell, reroll, lock, and fight decisions."""

from __future__ import annotations

from dataclasses import dataclass

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import GameState, HeroDef, MoveOp
from backpack_brawl_bot.solver.placement import PlacementSolver
from backpack_brawl_bot.solver.stats import compute_board_stats


@dataclass(frozen=True)
class ShopAction:
    """A ranked shop action with its MoveOp and human-readable reasoning."""

    op: MoveOp
    score: float
    reason: str


class ShopPolicy:
    """Evaluates shop offers against gold, recipes, bags, stamina, and placement synergy."""

    def __init__(
        self,
        solver: PlacementSolver | None = None,
        reroll_cost: int = 2,
    ) -> None:
        self.solver = solver or PlacementSolver(time_limit_s=0.5, num_search_workers=2)
        self.reroll_cost = reroll_cost

    def choose_actions(
        self,
        state: GameState,
        catalog: Catalog,
        hero: HeroDef | None = None,
        stamina_overdraft_penalty: float = 18.0,
    ) -> list[ShopAction]:
        """Return ranked MoveOps with reasoning strings for the current shop."""
        gold = state.gold if state.gold is not None else 0
        round_num = state.round_num if state.round_num is not None else 1
        stamina_regen = hero.stamina_regen if hero is not None else None

        owned_ids: set[str] = {p.item_id for p in state.grid.placed_items}
        owned_ids.update(state.grid.storage_items)

        baseline = self.solver.solve(
            state.grid,
            catalog,
            stamina_regen=stamina_regen,
            stamina_overdraft_penalty=stamina_overdraft_penalty,
        )
        board_stats = compute_board_stats(state.grid, catalog, hero=hero, solution=baseline)

        buy_candidates: list[ShopAction] = []
        lock_candidates: list[ShopAction] = []
        sell_candidates: list[ShopAction] = []

        best_offer_density = 0.0
        best_offer_id: str | None = None

        for offer in state.shop_offers:
            if offer.item_id is None or offer.item_id not in catalog.items:
                continue
            item_def = catalog.get_item(offer.item_id)
            cost = offer.cost if offer.cost is not None else item_def.cost

            if not item_def.is_bag:
                offer_density = item_def.base_power / max(1, len(item_def.cells))
                if offer_density > best_offer_density:
                    best_offer_density = offer_density
                    best_offer_id = offer.item_id

            reasons: list[str] = []
            score = item_def.base_power

            # Check recipe completion with already-owned items.
            completes_recipe = False
            for recipe in catalog.recipes.values():
                ing_a, ing_b = recipe.ingredients
                if (offer.item_id == ing_a and ing_b in owned_ids) or (
                    offer.item_id == ing_b and ing_a in owned_ids
                ):
                    score += recipe.craft_bonus
                    completes_recipe = True
                    reasons.append(f"completes recipe {recipe.id} (+{recipe.craft_bonus:.1f})")

            # Bag expansion priority in early rounds.
            if item_def.is_bag and round_num <= 5:
                bag_prio = 10.0
                score += bag_prio
                reasons.append(f"early bag expansion r{round_num} (+{bag_prio:.1f})")

            # Solver synergy delta (for non-bag items).
            if not item_def.is_bag:
                candidate_sol = self.solver.solve(
                    state.grid,
                    catalog,
                    extra_items=[(f"shop_{offer.slot_index}_{offer.item_id}", offer.item_id)],
                    stamina_regen=stamina_regen,
                    stamina_overdraft_penalty=stamina_overdraft_penalty,
                )
                delta = candidate_sol.objective_value - baseline.objective_value
                if delta > 0:
                    score += delta
                    reasons.append(f"synergy delta +{delta:.1f}")
                elif not completes_recipe:
                    reasons.append("no board fit/synergy")

            if offer.on_sale:
                score += 1.5
                reasons.append("on sale (+1.5)")

            net_score = score - float(cost)
            reason_str = ", ".join(reasons) if reasons else f"base power {item_def.base_power:.1f}"

            if cost <= gold:
                if net_score > 0 or completes_recipe or (item_def.is_bag and round_num <= 5):
                    buy_candidates.append(
                        ShopAction(
                            op=MoveOp(
                                kind="buy",
                                item_id=offer.item_id,
                                slot_index=offer.slot_index,
                            ),
                            score=net_score,
                            reason=f"buy {offer.item_id} ({cost}g): {reason_str}",
                        )
                    )
            elif not offer.locked and (completes_recipe or net_score >= 5.0):
                lock_candidates.append(
                    ShopAction(
                        op=MoveOp(
                            kind="lock",
                            item_id=offer.item_id,
                            slot_index=offer.slot_index,
                        ),
                        score=net_score,
                        reason=f"lock {offer.item_id} ({cost}g > {gold}g): {reason_str}",
                    )
                )

        # Recommend selling the weakest non-recipe item when board is full/near-full.
        if state.grid.placed_items and board_stats.cell_utilization >= 0.8:
            protected_ids: set[str] = set()
            for recipe in catalog.recipes.values():
                ing_a, ing_b = recipe.ingredients
                if ing_a in owned_ids and ing_b in owned_ids:
                    protected_ids.add(ing_a)
                    protected_ids.add(ing_b)

            weakest_item = None
            weakest_density = float("inf")
            for placed in state.grid.placed_items:
                if placed.item_id not in catalog.items or placed.item_id in protected_ids:
                    continue
                p_def = catalog.get_item(placed.item_id)
                if p_def.is_bag:
                    continue
                density = p_def.base_power / max(1, len(p_def.cells))
                if board_stats.stamina_starved and p_def.stamina_cost > 0.0:
                    density -= 1.5
                if density < weakest_density:
                    weakest_density = density
                    weakest_item = (placed, p_def)

            if weakest_item is not None and (
                best_offer_density >= weakest_density + 1.0
                or board_stats.cell_utilization >= 0.9
                or board_stats.stamina_starved
            ):
                placed, p_def = weakest_item
                sell_score = max(1.0, float(p_def.sell_value) + (best_offer_density - weakest_density))
                upgrade_note = (
                    f"to make room for {best_offer_id}"
                    if best_offer_id is not None and best_offer_density > weakest_density
                    else "board full/near-full"
                )
                sell_candidates.append(
                    ShopAction(
                        op=MoveOp(
                            kind="sell",
                            item_id=placed.item_id,
                            src_cell=placed.origin,
                        ),
                        score=round(sell_score, 2),
                        reason=(
                            f"sell weak {placed.item_id} (+{p_def.sell_value}g, "
                            f"density {weakest_density:.1f}): {upgrade_note}"
                        ),
                    )
                )

        buy_candidates.sort(key=lambda a: a.score, reverse=True)
        lock_candidates.sort(key=lambda a: a.score, reverse=True)
        sell_candidates.sort(key=lambda a: a.score, reverse=True)

        actions: list[ShopAction] = []
        actions.extend(buy_candidates)
        actions.extend(sell_candidates)
        actions.extend(lock_candidates)

        if not buy_candidates and gold >= self.reroll_cost:
            actions.append(
                ShopAction(
                    op=MoveOp(kind="reroll"),
                    score=0.5,
                    reason=f"reroll shop ({self.reroll_cost}g): no positive-value buys",
                )
            )

        actions.append(
            ShopAction(
                op=MoveOp(kind="fight"),
                score=0.0,
                reason="proceed to battle",
            )
        )
        return actions


def choose_shop_actions(
    state: GameState,
    catalog: Catalog,
    solver: PlacementSolver | None = None,
    hero: HeroDef | None = None,
    stamina_overdraft_penalty: float = 18.0,
) -> list[ShopAction]:
    """Convenience wrapper for `ShopPolicy.choose_actions`."""
    return ShopPolicy(solver=solver).choose_actions(
        state,
        catalog,
        hero=hero,
        stamina_overdraft_penalty=stamina_overdraft_penalty,
    )
