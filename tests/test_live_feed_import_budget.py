"""Tests for lazy barrel imports and live_feed import budget."""

from __future__ import annotations

import subprocess
import sys

FORBIDDEN_HEAVY_MODULES = ("cv2", "numpy", "ortools", "torch", "scipy", "PIL")


def test_live_feed_import_budget_excludes_heavy_ml_and_cv_packages() -> None:
    code = (
        "import json, sys; "
        "import backpack_brawl_bot.api.live_feed; "
        f"forbidden = {FORBIDDEN_HEAVY_MODULES!r}; "
        "loaded = [m for m in forbidden if any(k == m or k.startswith(m + '.') for k in sys.modules)]; "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "[]", f"Unexpected heavy modules loaded: {proc.stdout}"


def test_lazy_barrel_exports_resolve_identically() -> None:
    from backpack_brawl_bot.api import create_live_feed_server, create_server
    from backpack_brawl_bot.api.live_feed import (
        create_live_feed_server as direct_create_live_feed_server,
    )
    from backpack_brawl_bot.api.server import create_server as direct_create_server
    from backpack_brawl_bot.automation import DailyRevenueState, DeviceController
    from backpack_brawl_bot.automation.controller import (
        DeviceController as direct_DeviceController,
    )
    from backpack_brawl_bot.automation.revenue_ledger import (
        DailyRevenueState as direct_DailyRevenueState,
    )

    assert create_server is direct_create_server
    assert create_live_feed_server is direct_create_live_feed_server
    assert DeviceController is direct_DeviceController
    assert DailyRevenueState is direct_DailyRevenueState
