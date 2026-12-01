"""Unit tests for multi-scale OpenCV shop-slot sprite matcher."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from backpack_brawl_bot.vision.calibration import (
    BoardGridConfig,
    CalibrationConfig,
    RectROI,
    ResolutionConfig,
)
from backpack_brawl_bot.vision.shop_matcher import ShopMatcher


def _make_synthetic_sprite(seed: int, size: int = 96) -> np.ndarray:
    """Create a deterministic BGRA sprite with a distinct geometric pattern."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 4), dtype=np.uint8)
    # Draw an opaque inner icon with distinct shapes
    cv2.rectangle(img, (12, 12), (size - 12, size - 12), (40, 120, 220, 255), -1)
    for _ in range(5):
        p1 = tuple(int(v) for v in rng.integers(16, size - 16, size=2))
        p2 = tuple(int(v) for v in rng.integers(16, size - 16, size=2))
        color = tuple(int(v) for v in rng.integers(30, 255, size=3)) + (255,)
        cv2.line(img, p1, p2, color, 3)
    return img


def _make_calibration(width: int = 400, height: int = 300) -> CalibrationConfig:
    return CalibrationConfig(
        resolution=ResolutionConfig(width=width, height=height),
        board_grid=BoardGridConfig(rows=3, cols=3, x=10, y=10, width=150, height=150),
        shop_slots={
            0: RectROI(x=20, y=180, width=120, height=100),
            1: RectROI(x=160, y=180, width=120, height=100),
        },
    )


def test_match_slot_synthetic_scaled_hit(tmp_path: Path) -> None:
    sprite_a = _make_synthetic_sprite(101)
    sprite_b = _make_synthetic_sprite(202)
    cv2.imwrite(str(tmp_path / "wooden_sword.png"), sprite_a)
    cv2.imwrite(str(tmp_path / "leather_armor.png"), sprite_b)

    matcher = ShopMatcher(template_dir=tmp_path, confidence_threshold=0.55)
    assert matcher.template_count == 2

    # Place sprite_a at 0.65x scale onto a dark shop slot background
    slot = np.full((120, 120, 3), 25, dtype=np.uint8)
    scaled = cv2.resize(sprite_a[:, :, :3], (0, 0), fx=0.65, fy=0.65, interpolation=cv2.INTER_AREA)
    sh, sw = scaled.shape[:2]
    slot[20 : 20 + sh, 20 : 20 + sw] = scaled

    res = matcher.match_slot(slot)
    assert res.is_confident is True
    assert res.item_id == "wooden_sword"
    assert res.confidence >= 0.55


def test_match_slot_unknown_returns_fallback_none(tmp_path: Path) -> None:
    sprite_a = _make_synthetic_sprite(101)
    cv2.imwrite(str(tmp_path / "wooden_sword.png"), sprite_a)

    matcher = ShopMatcher(template_dir=tmp_path, confidence_threshold=0.60)
    blank_slot = np.full((120, 120, 3), 30, dtype=np.uint8)

    res = matcher.match_slot(blank_slot)
    assert res.is_confident is False
    assert res.item_id is None


def test_match_slot_empty_template_dir(tmp_path: Path) -> None:
    matcher = ShopMatcher(template_dir=tmp_path)
    assert matcher.template_count == 0
    slot = np.full((100, 100, 3), 50, dtype=np.uint8)
    res = matcher.match_slot(slot)
    assert res.is_confident is False
    assert res.item_id is None
    assert res.confidence == 0.0


def test_match_shop_slots_integration(tmp_path: Path) -> None:
    sprite = _make_synthetic_sprite(303)
    cv2.imwrite(str(tmp_path / "healing_potion.png"), sprite)

    matcher = ShopMatcher(template_dir=tmp_path, confidence_threshold=0.55)
    cal = _make_calibration()
    screen = np.full((300, 400, 3), 20, dtype=np.uint8)

    # Place sprite in slot 0
    scaled = cv2.resize(sprite[:, :, :3], (0, 0), fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    sh, sw = scaled.shape[:2]
    screen[190 : 190 + sh, 30 : 30 + sw] = scaled

    results = matcher.match_shop_slots(screen, cal)
    assert set(results.keys()) == {0, 1}
    assert results[0].is_confident is True
    assert results[0].item_id == "healing_potion"
    assert results[1].is_confident is False
    assert results[1].item_id is None


def test_match_slot_latency_under_budget(tmp_path: Path) -> None:
    for i in range(40):
        cv2.imwrite(str(tmp_path / f"item_{i}.png"), _make_synthetic_sprite(i + 1))

    matcher = ShopMatcher(template_dir=tmp_path, confidence_threshold=0.55)
    slot = np.full((120, 120, 3), 25, dtype=np.uint8)

    t0 = time.perf_counter()
    for _ in range(10):
        matcher.match_slot(slot)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert elapsed_ms < 25.0
