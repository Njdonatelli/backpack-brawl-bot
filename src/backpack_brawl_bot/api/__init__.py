"""Stdlib HTTP REST API package for Backpack Brawl Bot."""

import importlib

_LAZY_EXPORTS: dict[str, str] = {
    "BackpackAPIHandler": "backpack_brawl_bot.api.server",
    "BackpackHTTPServer": "backpack_brawl_bot.api.server",
    "CompareRequest": "backpack_brawl_bot.api.server",
    "SimulateRequest": "backpack_brawl_bot.api.server",
    "SolveRequest": "backpack_brawl_bot.api.server",
    "create_live_feed_server": "backpack_brawl_bot.api.live_feed",
    "create_server": "backpack_brawl_bot.api.server",
    "get_lan_ip": "backpack_brawl_bot.api.live_feed",
}

__all__ = [
    "BackpackAPIHandler",
    "BackpackHTTPServer",
    "CompareRequest",
    "SimulateRequest",
    "SolveRequest",
    "create_live_feed_server",
    "create_server",
    "get_lan_ip",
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
