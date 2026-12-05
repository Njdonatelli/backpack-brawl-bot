"""MaaFramework automation layer for Backpack Brawl Bot."""

import importlib

_LAZY_EXPORTS: dict[str, str] = {
    "DailyRevenueConfig": "backpack_brawl_bot.automation.daily_revenue",
    "DailyRevenueReport": "backpack_brawl_bot.automation.daily_revenue",
    "DailyRevenueState": "backpack_brawl_bot.automation.revenue_ledger",
    "DeviceController": "backpack_brawl_bot.automation.controller",
    "DryRunController": "backpack_brawl_bot.automation.controller",
    "MaaAdbController": "backpack_brawl_bot.automation.controller",
    "RewardSweepResult": "backpack_brawl_bot.automation.rewards",
    "collect_daily_revenue": "backpack_brawl_bot.automation.daily_revenue",
    "collect_home_rewards": "backpack_brawl_bot.automation.rewards",
    "detect_home_reward_badges": "backpack_brawl_bot.automation.rewards",
}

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


def __getattr__(name: str) -> object:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
