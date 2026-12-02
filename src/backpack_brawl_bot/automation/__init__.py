"""MaaFramework automation layer for Backpack Brawl Bot."""

from backpack_brawl_bot.automation.controller import (
    DeviceController,
    DryRunController,
    MaaAdbController,
)
from backpack_brawl_bot.automation.rewards import (
    RewardSweepResult,
    collect_home_rewards,
    detect_home_reward_badges,
)

__all__ = [
    "DeviceController",
    "DryRunController",
    "MaaAdbController",
    "RewardSweepResult",
    "collect_home_rewards",
    "detect_home_reward_badges",
]
