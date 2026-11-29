"""OR-Tools CP-SAT placement solver, shop policy, stats, and move planner."""

from backpack_brawl_bot.solver.placement import PlacementSolver
from backpack_brawl_bot.solver.plan_diff import build_move_plan
from backpack_brawl_bot.solver.shop_policy import ShopAction, ShopPolicy, choose_shop_actions
from backpack_brawl_bot.solver.stats import compute_board_stats

__all__ = [
    "PlacementSolver",
    "ShopAction",
    "ShopPolicy",
    "build_move_plan",
    "choose_shop_actions",
    "compute_board_stats",
]
