"""OR-Tools CP-SAT placement solver, shop policy, stats, and move planner."""

from backpack_brawl_bot.solver.board_optimizer import (
    BagReconfigMove,
    BoardConfigAssessment,
    StarOptimizationMove,
    StarPlacementCandidate,
    assess_board_configuration,
    plan_bag_reconfiguration,
    rank_star_optimal_targets,
)
from backpack_brawl_bot.solver.placement import PlacementSolver
from backpack_brawl_bot.solver.plan_diff import build_move_plan
from backpack_brawl_bot.solver.shop_policy import ShopAction, ShopPolicy, choose_shop_actions
from backpack_brawl_bot.solver.stats import compute_board_stats

__all__ = [
    "BagReconfigMove",
    "BoardConfigAssessment",
    "PlacementSolver",
    "ShopAction",
    "ShopPolicy",
    "StarOptimizationMove",
    "StarPlacementCandidate",
    "assess_board_configuration",
    "build_move_plan",
    "choose_shop_actions",
    "compute_board_stats",
    "plan_bag_reconfiguration",
    "rank_star_optimal_targets",
]
