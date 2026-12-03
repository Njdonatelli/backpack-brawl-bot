"""MaaFramework automation layer for Backpack Brawl Bot."""

from backpack_brawl_bot.automation.controller import (
    DeviceController,
    DryRunController,
    MaaAdbController,
)
from backpack_brawl_bot.automation.daily_revenue import (
    DailyRevenueConfig,
    DailyRevenueReport,
    collect_daily_revenue,
)
from backpack_brawl_bot.automation.revenue_ledger import DailyRevenueState
from backpack_brawl_bot.automation.rewards import (
    RewardSweepResult,
    collect_home_rewards,
    detect_home_reward_badges,
)

__all__ = [
    "DailyRevenueConfig",
    "DailyRevenueReport",
    "DailyRevenueState",
    "DeviceController",
    "DryRunController",
    "MaaAdbController",
    "RewardSweepResult",
    "collect_daily_revenue",
    "collect_home_rewards",
    "detect_home_reward_badges",
]
