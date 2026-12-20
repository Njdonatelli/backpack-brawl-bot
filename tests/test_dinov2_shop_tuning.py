"""Unit tests for the tuned wood-shelf DINOv2 shop-offer matcher."""

from __future__ import annotations

import numpy as np

from backpack_brawl_bot.models import ShopOffer, load_full_catalog
from backpack_brawl_bot.vision.dinov2_item_matcher import (
    _SHOP_WOOD_BGR,
    Dinov2ItemMatcher,
    _segment_shop_offer_crop,
    _shop_cost_plausible_and_bonus,
)


def test_shop_cost_plausible_and_bonus_handles_patch_drift_and_sales() -> None:
    """Soft cost prior tolerates +/-3g patch drift (e.g. wooden_sword 1->3) while rejecting impossible prices."""
    ok_exact, b_exact = _shop_cost_plausible_and_bonus(3, 3, False)
    assert ok_exact is True and b_exact == 0.04

    ok_drift2, b_drift2 = _shop_cost_plausible_and_bonus(1, 3, False)
    assert ok_drift2 is True and b_drift2 < 0.0

    ok_impossible, _ = _shop_cost_plausible_and_bonus(20, 2, False)
    assert ok_impossible is False

    ok_sale, b_sale = _shop_cost_plausible_and_bonus(8, 4, True)
    assert ok_sale is True and b_sale == 0.03

    ok_bad_sale, _ = _shop_cost_plausible_and_bonus(24, 3, True)
    assert ok_bad_sale is False


def test_segment_shop_offer_crop_removes_wood_and_coin_badge_and_preserves_aspect() -> None:
    """Coin-anchored wood segmentation must extract horizontal vs vertical item aspect ratios cleanly."""
    h, w = 1151, 720
    frame = np.full((h, w, 3), _SHOP_WOOD_BGR, dtype=np.uint8)
    u = h / 2400.0
    # Draw a bright blue 1x3 horizontal bar anchored right of coin (cb_x=200, cb_y=360)
    cb_x, cb_y = 200, 360
    frame[cb_y + 4 : cb_y + 34, cb_x + 12 : cb_x + 150] = (210, 120, 30)
    drag_xy = (round(cb_x + 45 * u), round(cb_y + 65 * u))

    crop, mask, ar, used_fb = _segment_shop_offer_crop(frame, drag_xy, on_sale=False)
    assert used_fb is False
    assert crop.ndim == 3 and mask.shape[:2] == crop.shape[:2]
    assert ar < 0.45  # Clearly horizontal!


def test_identify_shop_offers_filters_by_cost_hero_and_aspect_before_margin() -> None:
    """identify_shop_offers must accept clear matches and reject low-margin/impossible candidates."""
    catalog = load_full_catalog()
    matcher = Dinov2ItemMatcher.__new__(Dinov2ItemMatcher)
    matcher._catalog = catalog
    matcher._shop_loaded = True
    matcher._shop_entries = [
        {"item_id": "golden_egg", "hero": "shared", "ar": 1.35},
        {"item_id": "book_of_everlasting_flame", "hero": "chana", "ar": 1.35},
        {"item_id": "iron_ore", "hero": "dorf", "ar": 1.0},
    ]
    # Exact unit vectors so golden_egg matches at cosine 1.0 and chana-expensive book is filtered out by cost!
    matcher._shop_emb_matrix = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.14, 0.0],  # Would destroy margin if not filtered out by cost=20 vs 3g SALE!
            [0.98, 0.0, 0.19],  # Hero=dorf -> filtered out for hero='chana'!
        ],
        dtype=np.float32,
    )
    hsv_u = np.zeros(144, dtype=np.float32)
    hsv_u[0] = 1.0
    matcher._shop_hsv_matrix = np.stack([hsv_u, hsv_u, hsv_u], axis=0)
    thumb = np.full((48, 48, 3), (60, 180, 220), dtype=np.uint8)
    mask = np.full((48, 48), 255, dtype=np.uint8)
    matcher._shop_thumb_bgr = np.stack([thumb, thumb, thumb], axis=0)
    matcher._shop_thumb_mask = np.stack([mask, mask, mask], axis=0)
    matcher._embed_batch = lambda crops, **kw: np.array([[1.0, 0.0, 0.0]] * len(crops), dtype=np.float32)  # type: ignore[method-assign]

    h, w = 1151, 720
    frame = np.full((h, w, 3), _SHOP_WOOD_BGR, dtype=np.uint8)
    u = h / 2400.0
    cb_x, cb_y = 220, 260
    frame[cb_y + 6 : cb_y + 72, cb_x + 12 : cb_x + 62] = (60, 180, 220)
    offer = ShopOffer(
        slot_index=0,
        item_id=None,
        cost=3,
        on_sale=True,
        drag_xy=(round(cb_x + 45 * u), round(cb_y + 65 * u)),
    )
    hits = matcher.identify_shop_offers(frame, [offer], hero="chana")
    assert 0 in hits
    assert hits[0][0] == "golden_egg"
    assert hits[0][1] >= 0.66
