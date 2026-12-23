"""Unit tests for purging shared seasonal `special` Storage clutter while protecting carry `special` items."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.storage_ops import (
    _is_seasonal_storage_clutter,
    evaluate_storage_item_for_hero,
)
from backpack_brawl_bot.models import (
    Catalog,
    Coord,
    GameState,
    GridState,
    PlacedItem,
    ScreenState,
)
from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog
from backpack_brawl_bot.solver.hero_policy import get_hero_policy, validate_hero_policy
from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker, TrackedItem
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    CalibrationConfig,
    TemplateLibrary,
    load_calibration,
)


def _make_cal() -> CalibrationConfig:
    return load_calibration().scale_to(1600, 720)


@lru_cache(maxsize=1)
def _compiled_catalog() -> Catalog:
    cat = load_compiled_catalog()
    assert cat is not None
    return cat


def _full_unlocked_mask() -> list[list[bool]]:
    return [[True] * 9 for _ in range(6)]


def _make_storage_frame(blobs: list[tuple[int, int, int, int, tuple[int, int, int]]]) -> np.ndarray:
    """Create a 1600x720 frame with dark Storage backdrop and bright rectangular item blobs."""
    frame = np.full((1600, 720, 3), (24, 22, 20), dtype=np.uint8)
    for x1, y1, x2, y2, bgr in blobs:
        frame[y1:y2, x1:x2] = bgr
    return frame


def _run_sell_sweep(
    *,
    catalog: Catalog,
    hero: str,
    blobs: list[tuple[int, int, int, int, tuple[int, int, int]]],
    ocr_by_point: dict[tuple[int, int], list[str]] | None = None,
    default_ocr: list[str] | None = None,
    board_ids: list[str],
    storage_ids: list[str],
    round_num: int = 14,
    dinov2_dets: list[dict[str, Any]] | None = None,
    no_ocr: bool = False,
    max_sells: int = 2,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[int, list[dict[str, Any]], list[tuple[str, str]], list[tuple[int, int, int, int]], list[tuple[int, int]]]:
    """Run `_sell_storage_sweep` on custom Storage blobs and capture sells, thoughts, drags, and clicks."""
    monkeypatch.setattr("backpack_brawl_bot.automation.storage_ops.time.sleep", lambda _s: None)
    monkeypatch.setattr("backpack_brawl_bot.vision.tooltip.time.sleep", lambda _s: None)

    cal = _make_cal()
    mask = _full_unlocked_mask()
    active_blobs = list(blobs)

    def _render_active() -> np.ndarray:
        return _make_storage_frame(active_blobs)

    last_clicked: list[tuple[int, int]] = []

    class _FakeOCR:
        def detect_boxes(self, _img: np.ndarray) -> list[SimpleNamespace]:
            texts = default_ocr or []
            if ocr_by_point and last_clicked:
                cx, cy = last_clicked[-1]
                best_pt = min(
                    ocr_by_point.keys(),
                    key=lambda pt: max(abs(pt[0] - cx), abs(pt[1] - cy)),
                )
                if max(abs(best_pt[0] - cx), abs(best_pt[1] - cy)) <= 80:
                    texts = ocr_by_point[best_pt]
            return [SimpleNamespace(text=t) for t in texts]

    class _FakeRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(
                cal=cal,
                templates=TemplateLibrary(),
                catalog=catalog,
                ocr_fn=None if no_ocr else _FakeOCR(),
            )

        def parse_hud_int(self, _img: np.ndarray, _field: str) -> int | None:
            return 14

    class _FakeCtrl:
        def __init__(self) -> None:
            self.modal_open = False
            self.drags: list[tuple[int, int, int, int]] = []
            self.clicks: list[tuple[int, int]] = []

        def click(self, x: int, y: int) -> None:
            self.clicks.append((x, y))
            if x > 100:
                last_clicked.append((x, y))
                self.modal_open = True
            else:
                self.modal_open = False

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 260) -> None:
            del duration_ms
            self.drags.append((x1, y1, x2, y2))
            # Remove the dragged Storage blob so `blob_gone` confirms the sell.
            for idx, (bx1, by1, bx2, by2, _bgr) in enumerate(active_blobs):
                bcx = (bx1 + bx2) // 2
                bcy = (by1 + by2) // 2
                if max(abs(bcx - x1), abs(bcy - y1)) <= 80:
                    del active_blobs[idx]
                    break
            self.modal_open = False

        def screencap(self) -> np.ndarray:
            frame = _render_active()
            if self.modal_open:
                frame[250:750, 100:620] = (180, 180, 180)
            return frame

    tracker = PersistentBoardTracker(unlocked_mask=mask, gold=14, round_num=round_num)
    tracker.placed_items = [
        TrackedItem(instance_id=f"b{idx}", item_id=iid, origin=Coord(row=0, col=idx % 9))
        for idx, iid in enumerate(board_ids)
    ]
    tracker.storage_items = list(storage_ids)

    ctrl = _FakeCtrl()
    action = BackpackShopTurnAction(
        recognizer=_FakeRec(),
        catalog=catalog,
        calibration=cal,
        controller=ctrl,  # type: ignore[arg-type]
        tracker=tracker,
        settle_delay_s=0.01,
        hero=hero,
    )
    thoughts: list[tuple[str, str]] = []
    action._think = lambda tag, msg, **_kw: thoughts.append((tag, msg))  # type: ignore[method-assign]
    if dinov2_dets is not None:
        action._last_visual_sync = {
            "storage_detections": [dict(d) for d in dinov2_dets],
            "board_ids": list(board_ids),
            "storage_ids": list(storage_ids),
        }

    state = GameState(
        screen=ScreenState.SHOP,
        hero=hero,
        round_num=round_num,
        gold=14,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=mask,
            placed_items=[
                PlacedItem(instance_id=f"p{idx}", item_id=iid, origin=Coord(row=0, col=idx % 9))
                for idx, iid in enumerate(board_ids)
            ],
            storage_items=list(storage_ids),
        ),
    )
    ops: list[dict[str, Any]] = []
    _, _, sold = action._sell_storage_sweep(_render_active(), state, cal, ops, max_sells=max_sells)
    return sold, ops, thoughts, ctrl.drags, ctrl.clicks


def test_catalog_special_item_classification_has_zero_false_positives_or_missed_carries() -> None:
    """Every `special` catalog item is cleanly partitioned into seasonal clutter vs protected carry."""
    cat = _compiled_catalog()
    protected_shared = {"indomitable_snowman", "golden_eggnog", "egg_bunny"}

    for idef in cat.items.values():
        rarity = str(idef.rarity or "").strip().lower()
        hero_val = str(idef.hero or "").strip().lower()
        is_clutter = _is_seasonal_storage_clutter(idef.id, idef.name, idef)
        if rarity != "special":
            assert is_clutter is False, f"Non-special catalog item falsely flagged as seasonal clutter: {idef.id}"
        elif hero_val not in ("", "shared", "neutral"):
            assert is_clutter is False, f"Hero-specific special carry falsely flagged as clutter: {idef.id} ({idef.hero})"
        elif idef.id in protected_shared:
            assert is_clutter is False, f"Protected shared special carry falsely flagged as clutter: {idef.id}"
        else:
            assert is_clutter is True, f"Shared seasonal special clutter missed: {idef.id} ({idef.name})"


@pytest.mark.parametrize(
    ("item_id", "title", "subtitle"),
    [
        ("long_present", "Long Present", "Special Accessory"),
        ("tiny_present", "Tiny Present", "Special Accessory"),
        ("small_present", "Small Present", "Special Accessory"),
        ("fancy_big_present", "Fancy Big Present", "Special Accessory"),
        ("magic_wrapping_paper", "Magic Wrapping Paper", "Special Accessory"),
        ("snowball", "Snowball", "Special Ranged Weapon"),
        ("snow_boulder", "Snow Boulder", "Special Ranged Weapon"),
        ("love_letter", "Love Letter", "Special Accessory"),
        ("odd_mystery_egg", "Odd Mystery Egg", "Special Accessory"),
        ("filled_chocolate_heart", "Filled Chocolate Heart", "Special Food"),
        ("filled_chocolate_clover", "Filled Chocolate Clover", "Special Food"),
        ("filled_chocolate_shield", "Filled Chocolate Shield", "Special Food"),
        ("box_of_chocolates", "Box of Chocolates", "Special Accessory"),
        ("big_chocolate_gift_box", "Big Chocolate Gift Box", "Special Accessory"),
        ("experimental_ice_cream", "Experimental Ice Cream", "Special Food"),
        ("hot_choconut", "Hot Choconut", "Special Potion"),
        ("bouquet_of_roses", "Bouquet of Roses", "Special Plant"),
    ],
)
def test_buzz_r14_seasonal_clutter_evaluates_sell_and_drains_via_dinov2_and_ocr(
    monkeypatch: pytest.MonkeyPatch,
    item_id: str,
    title: str,
    subtitle: str,
) -> None:
    """Buzz R14: seasonal `special` clutter evaluates `should_sell=True` and sells via both DINOv2 & OCR."""
    cat = _compiled_catalog()
    idef = cat.items[item_id]
    mask = _full_unlocked_mask()
    state = GameState(
        screen=ScreenState.SHOP,
        hero="buzz",
        round_num=14,
        gold=14,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask, storage_items=[item_id]),
    )
    tracker = PersistentBoardTracker(unlocked_mask=mask, gold=14, round_num=14)
    tracker.placed_items = [
        TrackedItem(instance_id="b1", item_id="brambleheart", origin=Coord(row=0, col=0)),
        TrackedItem(instance_id="b2", item_id="honey_bee", origin=Coord(row=0, col=2)),
        TrackedItem(instance_id="b3", item_id="coconut", origin=Coord(row=0, col=4)),
    ]
    tracker.storage_items = [item_id]

    ev = evaluate_storage_item_for_hero(
        idef,
        hero="buzz",
        policy=get_hero_policy("buzz"),
        current_state=state,
        tracker=tracker,
        catalog=cat,
        storage_item_count=7,
    )
    assert ev.should_sell is True
    assert ev.is_protected is False
    assert ev.sell_reason == "seasonal_storage_clutter"
    assert ev.reason == "seasonal_storage_clutter"

    # 1. High-confidence DINOv2 path (Buzz R14 replay: 0.85) sells immediately without visual fast-skip!
    blob = [(90, 1430, 170, 1510, (70, 180, 220))]
    sold_vis, ops_vis, thoughts_vis, _drags_vis, clicks_vis = _run_sell_sweep(
        catalog=cat,
        hero="buzz",
        blobs=blob,
        default_ocr=[title, subtitle],
        board_ids=["brambleheart", "honey_bee", "coconut"],
        storage_ids=[item_id],
        dinov2_dets=[{"x": 130, "y": 1470, "item_id": item_id, "score": 0.85}],
        monkeypatch=monkeypatch,
    )
    assert sold_vis == 1, f"Expected DINOv2 seasonal sell for {title}, thoughts={thoughts_vis}"
    assert any(op["kind"] == "sell_storage" for op in ops_vis)
    assert clicks_vis == [], f"Expected high-confidence DINOv2 seasonal sell to skip tooltip clicks: {clicks_vis}"
    assert not any("KEEP (visual fast-skip)" in msg for _tag, msg in thoughts_vis)
    assert any("seasonal_storage_clutter" in msg for tag, msg in thoughts_vis if tag == "SELL")

    # 2. OCR tooltip fallback path (no DINOv2 detections) also sells instead of KEEP (protected rarity special).
    sold_ocr, ops_ocr, thoughts_ocr, _drags_ocr, _clicks_ocr = _run_sell_sweep(
        catalog=cat,
        hero="buzz",
        blobs=blob,
        default_ocr=[title, subtitle],
        board_ids=["brambleheart", "honey_bee", "coconut"],
        storage_ids=[item_id],
        dinov2_dets=None,
        monkeypatch=monkeypatch,
    )
    assert sold_ocr == 1, f"Expected OCR fallback seasonal sell for {title}, thoughts={thoughts_ocr}"
    assert any(op["kind"] == "sell_storage" for op in ops_ocr)
    assert not any("KEEP (protected rarity special)" in msg for _tag, msg in thoughts_ocr)
    assert any("seasonal_storage_clutter" in msg for tag, msg in thoughts_ocr if tag == "SELL")


def test_moderate_dinov2_long_present_falls_through_to_ocr_and_sells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Moderate DINOv2 (0.74) Long Present never visual fast-skips; it OCR-confirms and sells cleanly."""
    cat = _compiled_catalog()
    blob = [(90, 1430, 170, 1510, (70, 180, 220))]
    sold, ops, thoughts, _drags, clicks = _run_sell_sweep(
        catalog=cat,
        hero="buzz",
        blobs=blob,
        default_ocr=["Long Present", "Special Accessory"],
        board_ids=["brambleheart", "honey_bee"],
        storage_ids=["long_present"],
        dinov2_dets=[{"x": 130, "y": 1470, "item_id": "long_present", "score": 0.74}],
        monkeypatch=monkeypatch,
    )
    assert sold == 1
    assert any(op["kind"] == "sell_storage" for op in ops)
    assert len(clicks) >= 1
    assert not any("KEEP (visual fast-skip)" in msg for _tag, msg in thoughts)
    assert any("seasonal_storage_clutter" in msg for tag, msg in thoughts if tag == "SELL")


@pytest.mark.parametrize(
    ("item_id", "title", "subtitle", "hero"),
    [
        ("red_dragon_whelpling", "Red Dragon Whelpling", "Special Pet", "skara"),
        ("prismatic_dragon_whelpling", "Prismatic Dragon Whelpling", "Special Pet", "buzz"),
        ("shinobi_nutmeg", "Shinobi Nutmeg", "Special Pet", "sage"),
        ("indomitable_snowman", "Indomitable Snowman", "Special Pet", "buzz"),
        ("golden_eggnog", "Golden Eggnog", "Special Potion", "ronan"),
        ("egg_bunny", "Egg Bunny", "Special Pet", "buzz"),
        ("bargain_of_blinding_fortunes", "Bargain of Blinding Fortunes", "Special Accessory", "zahir"),
    ],
)
def test_protected_special_carries_remain_strictly_kept(
    monkeypatch: pytest.MonkeyPatch,
    item_id: str,
    title: str,
    subtitle: str,
    hero: str,
) -> None:
    """Hero-specific `special` items and strong shared carries stay strictly protected on DINOv2 and OCR."""
    cat = _compiled_catalog()
    idef = cat.items[item_id]
    mask = _full_unlocked_mask()
    state = GameState(
        screen=ScreenState.SHOP,
        hero=hero,
        round_num=14,
        gold=14,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask, storage_items=[item_id]),
    )
    ev = evaluate_storage_item_for_hero(
        idef,
        hero=hero,
        policy=get_hero_policy(hero),
        current_state=state,
        tracker=None,
        catalog=cat,
        storage_item_count=7,
    )
    assert ev.should_sell is False
    assert ev.is_protected is True
    assert ev.protection_reason == "protected rarity special"

    blob = [(90, 1430, 170, 1510, (70, 180, 220))]
    # DINOv2 path must KEEP (visual fast-skip) with 0 clicks and 0 sells.
    sold_vis, ops_vis, thoughts_vis, _drags_vis, clicks_vis = _run_sell_sweep(
        catalog=cat,
        hero=hero,
        blobs=blob,
        default_ocr=[title, subtitle],
        board_ids=["wooden_sword"],
        storage_ids=[item_id],
        dinov2_dets=[{"x": 130, "y": 1470, "item_id": item_id, "score": 0.90}],
        monkeypatch=monkeypatch,
    )
    assert sold_vis == 0 and ops_vis == [] and clicks_vis == []
    assert any("KEEP (visual fast-skip)" in msg for tag, msg in thoughts_vis if tag == "INSPECT")

    # OCR fallback path must KEEP with 0 sells (and log protected rarity special whenever title parses cleanly).
    sold_ocr, ops_ocr, thoughts_ocr, _drags_ocr, _clicks_ocr = _run_sell_sweep(
        catalog=cat,
        hero=hero,
        blobs=blob,
        default_ocr=[title, subtitle],
        board_ids=["wooden_sword"],
        storage_ids=[item_id],
        dinov2_dets=None,
        monkeypatch=monkeypatch,
    )
    assert sold_ocr == 0 and ops_ocr == []
    if len(title) <= 24:
        assert any("KEEP (protected rarity special)" in msg for tag, msg in thoughts_ocr if tag == "INSPECT")
    else:
        assert any("KEEP (" in msg for tag, msg in thoughts_ocr if tag == "INSPECT")


def test_giant_1x3_long_present_is_prioritized_ahead_of_small_non_seasonal_blobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Giant 1x3 Long Present sorts BEFORE smaller 1x1 blobs so max_sells drains seasonal clutter first."""
    cat = _compiled_catalog()
    # Left @(130, 1470): small 1x1 non-seasonal blob (Sunflower - junk, would otherwise sell first!)
    # Right @(450, 1470): giant 3x1 Long Present (220px wide x 75px tall -> est_width_cells >= 3)
    blobs = [
        (95, 1435, 165, 1505, (70, 200, 90)),    # small 1x1 blob @ (130, 1470)
        (340, 1435, 560, 1505, (210, 110, 70)),  # giant 3x1 Long Present @ (450, 1470)
    ]
    sold, ops, thoughts, drags, clicks = _run_sell_sweep(
        catalog=cat,
        hero="buzz",
        blobs=blobs,
        ocr_by_point={
            (130, 1470): ["Nightshade", "Common Food"],
            (450, 1470): ["Long Present", "Special Accessory"],
        },
        board_ids=["brambleheart", "honey_bee"],
        storage_ids=["nightshade", "long_present"],
        dinov2_dets=[
            {"x": 130, "y": 1470, "item_id": "nightshade", "score": 0.88},
            {"x": 450, "y": 1470, "item_id": "long_present", "score": 0.85},
        ],
        max_sells=1,
        monkeypatch=monkeypatch,
    )
    assert sold == 1
    assert len(drags) == 1
    assert drags[0][0] > 350, f"Expected giant Long Present @(450,1470) sold first, got drag={drags[0]}"
    assert clicks == [], f"Expected direct DINOv2 seasonal sell before inspecting small blob, clicks={clicks}"
    assert any("Long Present" in msg and "seasonal_storage_clutter" in msg for tag, msg in thoughts if tag == "SELL")
    assert len(ops) == 1 and ops[0]["kind"] == "sell_storage"


def test_rescue_storage_sweep_skips_seasonal_clutter_on_empty_board(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_rescue_storage_sweep` must NOT waste empty board cells seating Love Letter / Magic Wrapping Paper / Long Present."""
    monkeypatch.setattr("backpack_brawl_bot.automation.storage_ops.time.sleep", lambda _s: None)
    cat = _compiled_catalog()
    cal = _make_cal()
    mask = _full_unlocked_mask()

    frame = _make_storage_frame(
        [
            (90, 1430, 170, 1510, (200, 140, 180)),   # Love Letter @(130, 1470)
            (290, 1430, 370, 1510, (140, 200, 180)),  # Magic Wrapping Paper @(330, 1470)
        ]
    )
    ctrl = DryRunController(frames=[frame] * 4, resolution=(720, 1600))
    all_cells = {Coord(row=r, col=c) for r in range(6) for c in range(9)}
    occ_two_empty = all_cells - {Coord(row=0, col=0), Coord(row=0, col=1)}

    class _EmptyBoardRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat)

        def detect_occupied_cells(self, _img: np.ndarray, _mask: list[list[bool]]) -> set[Coord]:
            return set(occ_two_empty)

    tracker = PersistentBoardTracker(unlocked_mask=mask, gold=14, round_num=14)
    state = GameState(
        screen=ScreenState.SHOP,
        hero="buzz",
        round_num=14,
        gold=14,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=mask,
            storage_items=["love_letter", "magic_wrapping_paper"],
        ),
    )
    act = BackpackShopTurnAction(
        recognizer=_EmptyBoardRec(),
        catalog=cat,
        calibration=cal,
        controller=ctrl,
        tracker=tracker,
        settle_delay_s=0.0,
        hero="buzz",
    )
    act._last_visual_sync = {
        "storage_detections": [
            {"x": 130, "y": 1470, "item_id": "love_letter", "score": 0.90},
            {"x": 330, "y": 1470, "item_id": "magic_wrapping_paper", "score": 0.89},
        ]
    }
    ops: list[dict[str, Any]] = []
    act._rescue_storage_sweep(frame, state, cal, dy_off=0, executed_ops=ops)
    assert [g for g in ctrl.gesture_log if g["op"] == "drag"] == []
    assert ops == []


def test_all_hero_policies_validate_cleanly_and_do_not_protect_filled_chocolates() -> None:
    """All hero policies pass `validate_hero_policy` and never falsely protect Filled Chocolate Clover/Shield."""
    cat = _compiled_catalog()
    heroes = (
        "ronan",
        "chana",
        "nymphedora",
        "buzz",
        "enoch",
        "tink",
        "harkon",
        "sage",
        "celeste",
        "morrow",
        "dorf",
        "pepper",
        "hobgang",
        "skara",
        "zahir",
        "mycella",
        "default",
    )
    for hero in heroes:
        pol = get_hero_policy(hero)
        assert validate_hero_policy(pol, catalog=cat) == [], f"Policy contradiction for {hero}"
        for choc in ("Filled Chocolate Clover", "Filled Chocolate Shield"):
            assert pol.is_tier_s(choc) is False
            assert pol.is_tier_a(choc) is False
            assert pol.is_protected_storage(choc) is False
