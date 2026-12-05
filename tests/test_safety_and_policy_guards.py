"""Regression tests for C2 spend-safety, C3 live storage_items crash, and C5 hero policy guards."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from backpack_brawl_bot.automation.daily_revenue import (
    _is_unexpected_paid_offer_screen,
    find_safe_daily_deal_coin_buttons,
)
from backpack_brawl_bot.automation.merge_madness_runner import _dismiss_end_overlays
from backpack_brawl_bot.automation.runner import _handle_unknown_screen
from backpack_brawl_bot.models.catalog_builder import load_full_catalog
from backpack_brawl_bot.solver.hero_policy import RONAN_POLICY, validate_hero_policy
from backpack_brawl_bot.vision.ocr import OcrBox


def test_daily_deal_rejects_gem_icon_and_promo_ad_free_and_caps_scroll() -> None:
    fh, fw = 2400, 1080
    frame = np.zeros((fh, fw, 3), dtype=np.uint8)
    # Bright green button background around both price boxes
    frame[1080:1180, 180:400] = (40, 210, 40)
    frame[1580:1680, 180:400] = (40, 210, 40)
    # Put a blue/cyan Gem icon immediately left of the first price box (x=220..265)
    frame[1095:1165, 200:255] = (230, 180, 20)

    boxes = [
        OcrBox(text="Daily Deals", score=0.99, x=100, y=800, w=300, h=50),
        OcrBox(text="Get Ad-Free Pack $9.99", score=0.99, x=100, y=400, w=400, h=50),
        OcrBox(text="250", score=0.99, x=260, y=1100, w=90, h=50),
        # Beyond daily_y + 0.34 when no Free Gift banner is present -> should be excluded
        OcrBox(text="500", score=0.99, x=260, y=1800, w=90, h=50),
    ]
    deals, refresh_box, is_ad_free = find_safe_daily_deal_coin_buttons(boxes, fh, fw, frame=frame)
    assert deals == []
    assert refresh_box is None
    assert is_ad_free is False


def test_unexpected_paid_offer_screen_aborts_home_surface() -> None:
    boxes = [
        OcrBox(text="Limited Offer", score=0.99, x=300, y=400, w=400, h=60),
        OcrBox(text="$4.99", score=0.99, x=450, y=1400, w=180, h=60),
    ]
    assert _is_unexpected_paid_offer_screen(boxes, "wild_garden") is True
    assert _is_unexpected_paid_offer_screen(boxes, "endless_riches") is True

    garden_boxes = [OcrBox(text="Wild Garden", score=0.99, x=300, y=200, w=400, h=60)]
    assert _is_unexpected_paid_offer_screen(garden_boxes, "wild_garden") is False


def test_merge_madness_dismiss_never_taps_continue_40_zone() -> None:
    ctrl = MagicMock()
    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)
    # Unrecognized overlay -> must NOT tap (0.50, 0.84) where Continue 40 Gems sits
    detect_boxes = MagicMock(side_effect=[
        [OcrBox(text="Continue 40", score=0.99, x=420, y=1980, w=240, h=60)],
        [OcrBox(text="Moves: 5", score=0.99, x=400, y=400, w=200, h=50)],
    ])
    ctrl.screencap.return_value = frame
    _dismiss_end_overlays(ctrl, detect_boxes, frame, max_taps=2, delay_s=0.0)
    assert ctrl.click.called
    x, y = ctrl.click.call_args_list[0][0]
    assert (x, y) != (540, 2016)
    assert (x, y) == (int(1080 * 0.082), int(2400 * 0.935))


def test_handle_unknown_screen_blocks_destructive_and_iap_taps() -> None:
    ctrl = MagicMock()
    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)
    # Must not tap "End Run" or "Leave", and must not tap "Confirm" when "$" is on screen
    boxes = [
        OcrBox(text="End Run", score=0.99, x=200, y=1200, w=200, h=60),
        OcrBox(text="Leave", score=0.99, x=500, y=1200, w=200, h=60),
        OcrBox(text="Confirm", score=0.99, x=500, y=1500, w=200, h=60),
        OcrBox(text="$4.99", score=0.99, x=500, y=1600, w=150, h=50),
    ]
    rec = SimpleNamespace(ocr_fn=SimpleNamespace(detect_boxes=lambda _f: boxes))
    action, _, _ = _handle_unknown_screen(ctrl, rec, frame, idle_polls=0)
    assert action == "unmatched_ocr"
    ctrl.click.assert_not_called()


def test_hero_policy_word_boundaries_protect_tier_s_items() -> None:
    for item_name in (
        "Wrath Potion",
        "Regenerating Shield",
        "Golden Eggnog",
        "Wing Clipper",
        "Winged Thorns",
        "Leafblade Skean",
        "Soul Cleaver",
    ):
        assert not RONAN_POLICY.is_avoid_always(item_name), f"avoid_always hit {item_name}"
        assert not RONAN_POLICY.is_junk_shop(item_name), f"junk_shop hit {item_name}"
        assert not RONAN_POLICY.is_junk_board(item_name), f"junk_board hit {item_name}"
        assert not RONAN_POLICY.is_junk_storage(item_name), f"junk_storage hit {item_name}"

    cat = load_full_catalog()
    assert validate_hero_policy(RONAN_POLICY, catalog=cat) == []
