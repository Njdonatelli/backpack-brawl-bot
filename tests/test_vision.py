"""Unit tests for the OpenCV vision, calibration, and template pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backpack_brawl_bot.models.schemas import Coord, ScreenState
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    TemplateLibrary,
    load_calibration,
    load_templates,
    render_debug_overlay,
    slice_board_and_shop,
)


def _draw_sword_icon(canvas: np.ndarray, rect: tuple[int, int, int, int]) -> None:
    """Draw a distinct high-contrast geometric sword icon inside `rect`."""
    x, y, w, h = rect
    cx, cy = x + w // 2, y + h // 2
    cv2.rectangle(canvas, (x + 8, y + 8), (x + w - 8, y + h - 8), (40, 40, 60), -1)
    cv2.line(canvas, (cx - w // 4, cy + h // 4), (cx + w // 4, cy - h // 4), (0, 220, 255), 5)
    cv2.circle(canvas, (cx - w // 6, cy + h // 6), max(4, min(w, h) // 10), (0, 120, 255), -1)


def _draw_shield_icon(canvas: np.ndarray, rect: tuple[int, int, int, int]) -> None:
    """Draw a distinct high-contrast geometric shield icon inside `rect`."""
    x, y, w, h = rect
    cx, cy = x + w // 2, y + h // 2
    cv2.rectangle(canvas, (x + 8, y + 8), (x + w - 8, y + h - 8), (50, 30, 30), -1)
    cv2.circle(canvas, (cx, cy), max(8, min(w, h) // 3), (255, 180, 0), 4)
    cv2.rectangle(canvas, (cx - 8, cy - 8), (cx + 8, cy + 8), (255, 255, 255), -1)


def test_calibration_load_and_scaling() -> None:
    cal = load_calibration()
    assert cal.resolution.width == 1080
    assert cal.resolution.height == 2400
    assert cal.board_grid.rows == 6
    assert cal.board_grid.cols == 9

    x, y, w, h = cal.cell_rect(0, 0)
    assert (x, y, w, h) == (0, 1260, 120, 120)
    assert cal.cell_center(0, 0) == (60, 1320)
    assert cal.shop_slot_rect(0) == (185, 380, 170, 270)
    assert cal.button_center("fight") == (872, 112)

    scaled = cal.scale_to(1600, 720)
    assert scaled.resolution.width == 720
    assert scaled.resolution.height == 1600
    sx, sy, sw, sh = scaled.cell_rect(0, 0)
    assert (sx, sy) == (0, 840)
    assert sw > 0 and sh > 0


def test_render_debug_overlay_shape_and_immutability() -> None:
    cal = load_calibration()
    img = np.zeros((1600, 720, 3), dtype=np.uint8)
    overlay = render_debug_overlay(img, cal)
    assert overlay.shape == img.shape
    assert overlay is not img
    assert int(overlay.sum()) > 0
    assert int(img.sum()) == 0


def test_slice_board_and_shop(tmp_path: Path) -> None:
    cal = load_calibration()
    img = np.full((2400, 1080, 3), 25, dtype=np.uint8)
    paths = slice_board_and_shop(img, cal, tmp_path / "slices")
    assert len(paths) == 6 * 9 + 5
    cell_00 = cv2.imread(str(tmp_path / "slices" / "cell_r0_c0.png"))
    shop_0 = cv2.imread(str(tmp_path / "slices" / "shop_0.png"))
    assert cell_00 is not None and cell_00.shape[:2] == (120, 120)
    assert shop_0 is not None and shop_0.shape[:2] == (270, 170)


def test_recognizer_screen_items_and_ocr(tmp_path: Path) -> None:
    cal = load_calibration()
    img = np.full((2400, 1080, 3), 15, dtype=np.uint8)

    # Draw a unique banner for SHOP screen matching
    cv2.rectangle(img, (340, 200), (740, 320), (20, 180, 240), -1)
    cv2.circle(img, (540, 260), 40, (255, 255, 255), 4)
    screen_tmpl = img[200:320, 340:740].copy()

    # Draw sword in grid (1, 2) and shield in shop slot 1
    sword_rect = cal.cell_rect(1, 2)
    _draw_sword_icon(img, sword_rect)
    sx, sy, sw, sh = sword_rect
    sword_tmpl = img[sy + 6 : sy + sh - 6, sx + 6 : sx + sw - 6].copy()

    shop_rect = cal.shop_slot_rect(1)
    _draw_shield_icon(img, shop_rect)
    shx, shy, shw, shh = shop_rect
    shield_tmpl = img[shy + 6 : shy + shh - 6, shx + 6 : shx + shw - 6].copy()

    # Save templates to tmp_path and load via load_templates
    (tmp_path / "screens").mkdir()
    (tmp_path / "items").mkdir()
    cv2.imwrite(str(tmp_path / "screens" / "shop.png"), screen_tmpl)
    cv2.imwrite(str(tmp_path / "items" / "wooden_sword.png"), sword_tmpl)
    cv2.imwrite(str(tmp_path / "items" / "buckler.png"), shield_tmpl)

    lib = load_templates(tmp_path)
    ocr_values = iter(["5", "Gold: 14", "R3", "5 lives", "2"])
    recognizer = BoardRecognizer(
        cal=cal,
        templates=lib,
        screen_threshold=0.8,
        item_threshold=0.8,
        ocr_fn=lambda _crop: next(ocr_values),
    )

    screen, conf = recognizer.classify_screen(img)
    assert screen == ScreenState.SHOP
    assert conf >= 0.8

    grid = recognizer.parse_grid(img)
    assert len(grid.placed_items) == 1
    assert grid.placed_items[0].item_id == "wooden_sword"
    assert (grid.placed_items[0].origin.row, grid.placed_items[0].origin.col) == (1, 2)

    offers = recognizer.parse_shop(img)
    assert len(offers) == 5
    assert offers[1].item_id == "buckler"
    assert offers[1].confidence >= 0.8
    assert offers[0].item_id is None

    hud = recognizer.parse_hud(img)
    assert hud == {"gold": 14, "round": 3, "lives": 5, "trophies": 2}

    # Verify scaled 720x1600 screenshot still classifies screen cleanly
    scaled_img = cv2.resize(img, (720, 1600), interpolation=cv2.INTER_AREA)
    scaled_screen, _ = recognizer.classify_screen(scaled_img)
    assert scaled_screen == ScreenState.SHOP


def test_empty_templates_graceful_unknown(tmp_path: Path) -> None:
    cal = load_calibration()
    empty_lib = load_templates(tmp_path / "missing_dir")
    assert empty_lib == TemplateLibrary()

    recognizer = BoardRecognizer(cal=cal, templates=empty_lib)
    img = np.zeros((2400, 1080, 3), dtype=np.uint8)

    screen, conf = recognizer.classify_screen(img)
    assert screen == ScreenState.UNKNOWN
    assert conf == 0.0

    grid = recognizer.parse_grid(img)
    assert grid.placed_items == []

    offers = recognizer.parse_shop(img)
    assert all(o.item_id is None for o in offers)
    assert recognizer.parse_hud_int(img, "gold") is None


def test_unlocked_mask_and_rotated_multicell_nms(tmp_path: Path) -> None:
    from backpack_brawl_bot.models import load_catalog
    from backpack_brawl_bot.vision import DigitTemplateOcr, preprocess_hud_crop

    cal = load_calibration()
    catalog = load_catalog()
    img = np.full((2400, 1080, 3), 20, dtype=np.uint8)

    (tmp_path / "ui").mkdir()
    (tmp_path / "items").mkdir()
    lx, ly, lw, lh = cal.cell_rect(0, 0)
    cv2.rectangle(img, (lx + 4, ly + 4), (lx + lw - 4, ly + lh - 4), (40, 40, 90), -1)
    cv2.line(img, (lx + 8, ly + 8), (lx + lw - 8, ly + lh - 8), (0, 0, 200), 3)
    cv2.imwrite(str(tmp_path / "ui" / "cell_locked.png"), img[ly : ly + lh, lx : lx + lw].copy())

    c1 = cal.cell_rect(0, 1)
    c2 = cal.cell_rect(0, 2)
    x1, y1, w1, h1 = c1[0] + 6, c1[1] + 6, (c2[0] + c2[2] - 6) - (c1[0] + 6), c1[3] - 12
    cv2.rectangle(img, (x1, y1), (x1 + w1, y1 + h1), (40, 40, 60), -1)
    cv2.line(img, (x1 + 12, y1 + h1 // 2), (x1 + w1 - 12, y1 + h1 // 2), (0, 220, 255), 6)
    cv2.circle(img, (x1 + 24, y1 + h1 // 2), 10, (0, 120, 255), -1)
    horiz_crop = img[y1 : y1 + h1, x1 : x1 + w1].copy()
    vert_tmpl = cv2.rotate(horiz_crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(str(tmp_path / "items" / "wooden_sword.png"), vert_tmpl)

    lib = load_templates(tmp_path)
    recognizer = BoardRecognizer(cal=cal, templates=lib, catalog=catalog, item_threshold=0.8)
    grid = recognizer.parse_grid(img)
    assert grid.unlocked_mask[0][0] is False
    assert grid.unlocked_mask[0][1] is True
    assert len(grid.placed_items) == 1
    assert grid.placed_items[0].item_id == "wooden_sword"
    assert grid.placed_items[0].rotation == 90

    canvas = np.zeros((40, 80, 3), dtype=np.uint8)
    cv2.putText(canvas, "42", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    bin_crop = preprocess_hud_crop(canvas, scale=2)
    assert bin_crop.shape == (80, 160)
    assert DigitTemplateOcr({})(canvas) == ""


def test_detect_occupied_cells_and_dynamic_shop_coins() -> None:
    from backpack_brawl_bot.vision.ocr import OcrBox

    cal = load_calibration()
    img = np.full((2400, 1080, 3), 25, dtype=np.uint8)
    unlocked = [[False] * 9 for _ in range(6)]
    unlocked[2][2] = True
    unlocked[2][3] = True
    # Draw high-contrast item in (2, 3), leave (2, 2) uniform empty
    _draw_sword_icon(img, cal.cell_rect(2, 3))

    class _MockOcr:
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [
                OcrBox(text="4", score=0.99, x=220, y=400, w=40, h=40),
                OcrBox(text="2", score=0.98, x=830, y=780, w=40, h=40),
                OcrBox(text="SALE", score=0.97, x=832, y=820, w=50, h=20),
            ]

        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_MockOcr())
    occ = rec.detect_occupied_cells(img, unlocked)
    assert Coord(row=2, col=3) in occ
    assert Coord(row=2, col=2) not in occ

    offers = rec.parse_shop(img)
    assert len(offers) == 2
    assert offers[0].cost == 4 and offers[0].on_sale is False and offers[0].drag_xy is not None
    assert offers[1].cost == 2 and offers[1].on_sale is True and offers[1].drag_xy is not None


def test_rapid_ocr_silences_empty_crop_warning(capsys: pytest.CaptureFixture[str]) -> None:
    import logging

    from backpack_brawl_bot.vision.ocr import RapidOcrEngine

    eng = RapidOcrEngine()
    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    assert eng.detect_boxes(blank) == []
    captured = capsys.readouterr()
    assert "text detection result is empty" not in captured.err
    assert "text detection result is empty" not in captured.out
    assert logging.getLogger("RapidOCR").level >= logging.ERROR
