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


def test_detect_unlocked_mask_recognizes_purple_bag_and_rejects_warm_center_stone() -> None:
    """Chana's purple Witch's Satchel (B>R, G<R) must unlock while warm center stone (G>R) stays locked."""
    cal = load_calibration()
    templates = load_templates(Path("assets/templates"))
    rec = BoardRecognizer(cal=cal, templates=templates)
    # Build synthetic 2400x1080 board: default teal-slate stone everywhere.
    img = np.full((2400, 1080, 3), (59, 55, 45), dtype=np.uint8)
    # Center spotlight warm stone at (1,4) and (4,3) (B-R=-3..+4, but G-R=+6..+8) -> MUST stay locked!
    for r, c, bgr in ((1, 4, (74, 83, 77)), (4, 3, (66, 70, 62))):
        x, y, w, h = cal.cell_rect(r, c)
        img[y : y + h, x : x + w] = bgr
    # Chana purple 3x2 Witch's Satchel at r2..3, c2..4 (B=50, G=25, R=38) -> MUST unlock!
    for r in (2, 3):
        for c in (2, 3, 4):
            x, y, w, h = cal.cell_rect(r, c)
            img[y : y + h, x : x + w] = (50, 25, 38)
    # Standard brown 2x2 bag at r2..3, c5..6 (B=23, G=24, R=52) -> MUST unlock!
    for r in (2, 3):
        for c in (5, 6):
            x, y, w, h = cal.cell_rect(r, c)
            img[y : y + h, x : x + w] = (23, 24, 52)

    mask = rec.detect_unlocked_mask(img)
    unlocked_coords = {(r, c) for r in range(6) for c in range(9) if mask[r][c]}
    expected = {(r, c) for r in (2, 3) for c in (2, 3, 4, 5, 6)}
    assert unlocked_coords == expected


def test_detect_unlocked_mask_green_bag_unlocked_and_dimmed_stone_locked() -> None:
    """Opus Round 4 C2 regression: saturated teal-green bags unlock while dimmed stone stays locked."""
    cal = load_calibration()
    templates = load_templates(Path("assets/templates"))
    rec = BoardRecognizer(cal=cal, templates=templates)
    # Dimmed dungeon stone (B=35, G=33, R=27) everywhere -> MUST stay locked!
    img = np.full((2400, 1080, 3), (35, 33, 27), dtype=np.uint8)
    # Saturated green/teal bag (B=70, G=110, R=50) at r2..3, c3..4 -> MUST unlock!
    for r in (2, 3):
        for c in (3, 4):
            x, y, w, h = cal.cell_rect(r, c)
            img[y : y + h, x : x + w] = (70, 110, 50)
    mask = rec.detect_unlocked_mask(img)
    unlocked_coords = {(r, c) for r in range(6) for c in range(9) if mask[r][c]}
    assert unlocked_coords == {(2, 3), (2, 4), (3, 3), (3, 4)}


def test_capture_tooltip_frame_polls_late_modal_and_detects_missing_modal() -> None:
    """Opus Round 4 C1/W8 regression: polls until modal diff appears; returns False when no modal renders."""
    from backpack_brawl_bot.vision.tooltip import capture_tooltip_frame

    base = np.full((200, 100, 3), 40, dtype=np.uint8)
    modal = base.copy()
    modal[40:150, 10:90] = 180

    class _FakeCtrl:
        def __init__(self, seq: list[np.ndarray]) -> None:
            self._seq = seq
            self.calls = 0

        def screencap(self) -> np.ndarray:
            out = self._seq[min(self.calls, len(self._seq) - 1)]
            self.calls += 1
            return out

    # Late modal appears on poll #2 (after 1st screencap matches baseline)
    ctrl_late = _FakeCtrl([base.copy(), modal])
    frame_ok, vis_ok = capture_tooltip_frame(
        ctrl_late, base, initial_wait=0.0, poll_wait=0.0, max_polls=2, sleep_fn=lambda _s: None, poll_enabled=True
    )
    assert vis_ok is True
    assert ctrl_late.calls == 2
    assert int(frame_ok[60, 50, 0]) == 180

    # No modal ever renders -> returns False after initial + 2 polls
    ctrl_none = _FakeCtrl([base.copy(), base.copy(), base.copy()])
    _frame_no, vis_no = capture_tooltip_frame(
        ctrl_none, base, initial_wait=0.0, poll_wait=0.0, max_polls=2, sleep_fn=lambda _s: None, poll_enabled=True
    )
    assert vis_no is False
    assert ctrl_none.calls == 3


def test_pm039_ronan_knights_pack_dark_olive_unlocks_while_stone_stays_locked() -> None:
    """PM-039: Ronan's dark-olive Knight's Pack corners unlock while dungeon stone stays locked."""
    for bgr in ((29.0, 41.0, 33.0), (25.0, 33.0, 28.0), (27.0, 38.0, 31.0)):
        assert BoardRecognizer._is_locked_stone_bgr(*bgr) is False
    for stone in ((58.0, 50.0, 31.0), (66.0, 64.0, 53.0), (55.0, 51.0, 38.0), (35.0, 33.0, 27.0)):
        assert BoardRecognizer._is_locked_stone_bgr(*stone) is True


def test_pm056_dinov2_board_sync_excludes_bags_while_keeping_storage_bags() -> None:
    """PM-056: DINOv2 board sync must skip is_bag items (e.g. Sporeweaver's Sac) on board while keeping them in Storage."""
    from types import SimpleNamespace

    from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog
    from backpack_brawl_bot.vision import load_calibration
    from backpack_brawl_bot.vision.dinov2_item_matcher import Dinov2ItemMatcher, MatchCandidate

    cat = load_compiled_catalog()
    assert cat is not None
    cal = load_calibration()
    fh, fw = cal.resolution.height, cal.resolution.width
    frame = np.zeros((fh, fw, 3), dtype=np.uint8)
    mask = [[True] * 9 for _ in range(6)]

    board_bag_det = SimpleNamespace(
        region="board",
        is_bag=False,
        cx=float(cal.board_grid.x + cal.board_grid.width * 0.5),
        cy=float(cal.board_grid.y + cal.board_grid.height * 0.5),
        w_px=120.0,
        h_px=180.0,
        angle_deg=0.0,
        w_cells=2,
        h_cells=3,
    )
    board_item_det = SimpleNamespace(
        region="board",
        is_bag=False,
        cx=float(cal.board_grid.x + cal.board_grid.width * 0.2),
        cy=float(cal.board_grid.y + cal.board_grid.height * 0.2),
        w_px=60.0,
        h_px=60.0,
        angle_deg=0.0,
        w_cells=1,
        h_cells=1,
    )
    storage_bag_det = SimpleNamespace(
        region="storage",
        is_bag=False,
        cx=float(fw * 0.4),
        cy=float(fh * 0.88),
        w_px=100.0,
        h_px=100.0,
        angle_deg=0.0,
        w_cells=2,
        h_cells=2,
    )
    obb_stub = SimpleNamespace(
        is_available=True,
        detect=lambda _f, _c, conf_threshold=0.35: [board_bag_det, board_item_det, storage_bag_det],
    )

    matcher = object.__new__(Dinov2ItemMatcher)
    matcher._catalog = cat
    matcher.active_provider = "CPUExecutionProvider"
    matcher.identify_crops = lambda crops, **_kw: [  # type: ignore[method-assign]
        [MatchCandidate(item_id="sporeweaver_s_sac", score=0.91, rotation=0, dino_cos=0.9, hsv_cos=0.9, ncc_score=0.9, source="test")],
        [MatchCandidate(item_id="spore", score=0.88, rotation=0, dino_cos=0.9, hsv_cos=0.9, ncc_score=0.9, source="test")],
        [MatchCandidate(item_id="armor_pack", score=0.87, rotation=0, dino_cos=0.9, hsv_cos=0.9, ncc_score=0.9, source="test")],
    ][: len(crops)]

    placed, storage, _meta = matcher.recognize_board_and_storage(
        frame, cal, mask, obb_stub, hero="mycella"  # type: ignore[arg-type]
    )
    assert [p.item_id for p in placed] == ["spore"]
    assert storage == ["armor_pack"]


def test_pm066_left_edge_3x1_bag_coin_badge_detected_and_drag_x_clamped() -> None:
    """PM-066 + Opus R10 C1/C2: left-edge gold coin detected with symmetric drag clamp; stray non-coin digits rejected; black crops fail closed."""
    from backpack_brawl_bot.vision import BoardRecognizer, OcrBox, TemplateLibrary, load_calibration

    cal = load_calibration()
    fh, fw = cal.resolution.height, cal.resolution.width
    frame = np.full((fh, fw, 3), (60, 80, 110), dtype=np.uint8)
    # Paint real gold coin badges (BGR ~30, 175, 225) at (cx=17, cy=848) and (cx=255, cy=515);
    # leave stray digits at (cx=5, cy=400) and (cx=1060, cy=500) with NO coin badge!
    frame[825:872, 0:42] = (30, 175, 225)
    frame[492:538, 232:278] = (30, 175, 225)

    class _EdgeCoinOcr:
        def detect_boxes(
            self, img: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            ox, _oy = offset_xy
            out: list[OcrBox] = [
                OcrBox(text="4", score=0.99, x=240, y=500, w=30, h=30),
                OcrBox(text="9", score=0.99, x=0, y=385, w=12, h=30),       # stray UI digit (no coin)
                OcrBox(text="7", score=0.99, x=1048, y=485, w=24, h=30),    # right-bezel digit (no coin)
            ]
            if ox == 0:
                out.append(OcrBox(text="3", score=0.99, x=2, y=833, w=30, h=30))
            return out

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_EdgeCoinOcr())  # type: ignore[arg-type]
    offers = rec.detect_live_shop_offers(frame)
    # Only the 2 real gold-coin offers pass; both stray non-coin digits are rejected.
    assert sorted(o.cost for o in offers if o.cost is not None) == [3, 4]
    bag_offer = next(o for o in offers if o.cost == 3)
    assert bag_offer.drag_xy is not None
    assert 80 <= bag_offer.drag_xy[0] <= fw - 80

    # Opus R10 C2: Degenerate/pitch-black crops must fail closed as locked stone.
    assert BoardRecognizer._is_locked_stone_bgr(0.0, 0.0, 0.0) is True
    assert BoardRecognizer._is_locked_stone_bgr(5.0, 5.0, 5.0) is True


def test_opus_r9c_tooltip_directional_close_and_safe_dismiss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opus R9c C1/C2: brightening scrim (modal closing) returns False; modal_visible=False dismisses at blank top bar (0.50w, 0.04h)."""
    from unittest.mock import MagicMock

    from backpack_brawl_bot.vision.tooltip import (
        capture_tooltip_frame,
        inspect_shop_offer_tooltip,
    )

    monkeypatch.setattr("backpack_brawl_bot.vision.tooltip.time.sleep", lambda _s: None)
    fh, fw = 2400, 1080
    # Dimmed baseline (tooltip already open, luminance ~50) vs brightened shop frame (tooltip closed, luminance ~145),
    # with realistic live-frame pixel variance (std > 8.0).
    rng = np.random.default_rng(42)
    dimmed = np.clip(50 + rng.integers(-25, 26, size=(fh, fw, 3)), 0, 255).astype(np.uint8)
    bright = np.clip(145 + rng.integers(-25, 26, size=(fh, fw, 3)), 0, 255).astype(np.uint8)

    ctrl = MagicMock()
    ctrl.screencap.return_value = bright
    _frame, modal_visible = capture_tooltip_frame(
        ctrl, dimmed, initial_wait=0.0, poll_wait=0.0, max_polls=1, sleep_fn=lambda _s: None, poll_enabled=True
    )
    assert modal_visible is False

    # When tap produces identical frame (no modal opened), dismiss must tap blank top bar (0.50w, 0.04h), not (0.05w, 0.22h).
    ctrl2 = MagicMock()
    ctrl2.screencap.return_value = bright
    rec = MagicMock()
    rec.ocr_fn.detect_boxes.return_value = []
    cache: dict = {}
    inspect_shop_offer_tooltip(
        ctrl2, rec, bright, (540, 600), cache, slot_index=0, cost=3
    )
    click_coords = [(c.args[0], c.args[1]) for c in ctrl2.click.call_args_list]
    assert (int(fw * 0.50), int(fh * 0.04)) in click_coords
    assert (int(fw * 0.05), int(fh * 0.22)) not in click_coords
    assert cache == {}


def test_detect_open_floor_cells_flags_empty_stone_not_items_bags_or_black() -> None:
    """Open floor = empty teal stone. Items on stone, bags, and pitch-black crops are not floor."""
    cal = load_calibration()
    templates = load_templates(Path("assets/templates"))
    rec = BoardRecognizer(cal=cal, templates=templates)
    img = np.full((2400, 1080, 3), (59, 55, 45), dtype=np.uint8)
    # Brown bag at r2..3, c2..5 with a hole at (2, 4) and (3, 4) left as stone.
    for r in (2, 3):
        for c in (2, 3, 5):
            x, y, w, h = cal.cell_rect(r, c)
            img[y : y + h, x : x + w] = (23, 24, 52)
    # Item drawn over stone at (4, 4): busy centre, so not open floor.
    x, y, w, h = cal.cell_rect(4, 4)
    img[y + h // 4 : y + 3 * h // 4, x + w // 4 : x + 3 * w // 4] = 0
    img[y + h // 3 : y + 2 * h // 3, x + w // 3 : x + 2 * w // 3] = 220
    # Faded (pitch-black) cell at (0, 0) must not count as floor.
    x, y, w, h = cal.cell_rect(0, 0)
    img[y : y + h, x : x + w] = 0

    floor = {(c.row, c.col) for c in rec.detect_open_floor_cells(img)}
    assert (2, 4) in floor and (3, 4) in floor
    assert not floor & {(2, 2), (2, 3), (2, 5), (3, 2), (3, 3), (3, 5)}
    assert (4, 4) not in floor
    assert (0, 0) not in floor


def test_battle_template_restricted_to_top_hud_band() -> None:
    """Pause-icon battle template must only match in the top HUD bar, not mid-screen Victory art."""
    cal = load_calibration()
    # Synthetic pause icon (two bright vertical bars on dark background) at 1080x2400 scale.
    tmpl = np.full((90, 100, 3), 25, dtype=np.uint8)
    tmpl[15:75, 20:40] = 235
    tmpl[15:75, 60:80] = 235
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(screens={"battle": tmpl}))

    # False match placed at y ~ 29% (Victory banner zone) on a 1080x2400 frame -> UNKNOWN.
    mid_img = np.full((2400, 1080, 3), 25, dtype=np.uint8)
    mid_img[700:790, 300:400] = tmpl
    state_mid, _ = rec.classify_screen(mid_img)
    assert state_mid == ScreenState.UNKNOWN

    # Real pause icon placed at y ~ 3% (top battle bar) -> BATTLE.
    top_img = np.full((2400, 1080, 3), 25, dtype=np.uint8)
    top_img[65:155, 260:360] = tmpl
    state_top, score_top = rec.classify_screen(top_img)
    assert state_top == ScreenState.BATTLE
    assert score_top >= 0.90
