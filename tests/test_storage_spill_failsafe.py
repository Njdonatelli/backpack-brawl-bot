"""Unit tests for the Critical Board/Storage Spill Failsafe and Rescue Circuit-Breaker."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.storage_ops import (
    FAILSAFE_TARGET_STORAGE_BLOBS,
    assess_critical_storage_failsafe,
)
from backpack_brawl_bot.models import Catalog, Coord, ScreenState
from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog
from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker, TrackedItem
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    CalibrationConfig,
    TemplateLibrary,
    load_calibration,
)


@lru_cache(maxsize=1)
def _catalog() -> Catalog:
    cat = load_compiled_catalog()
    assert cat is not None
    return cat


def _cal() -> CalibrationConfig:
    return load_calibration().scale_to(1600, 720)


def _full_mask() -> list[list[bool]]:
    return [[True] * 9 for _ in range(6)]


def _make_storage_frame(
    blobs: list[tuple[int, int, int, int, tuple[int, int, int]]],
) -> np.ndarray:
    frame = np.full((1600, 720, 3), (24, 22, 20), dtype=np.uint8)
    for x1, y1, x2, y2, bgr in blobs:
        frame[y1:y2, x1:x2] = bgr
    return frame


def test_assess_critical_storage_failsafe_triggers_and_stays_quiet_when_healthy() -> None:
    """Healthy Storage never trips failsafe; spill, extreme overflow, full-board jam, and persistent jam do."""
    # Healthy states -> False.
    assert assess_critical_storage_failsafe(storage_blob_count=0, empty_cells=0, round_num=14) == (False, "")
    assert assess_critical_storage_failsafe(storage_blob_count=5, empty_cells=0, round_num=14) == (False, "")
    assert assess_critical_storage_failsafe(storage_blob_count=7, empty_cells=6, round_num=14) == (False, "")
    assert assess_critical_storage_failsafe(storage_blob_count=7, empty_cells=0, round_num=2) == (False, "")

    # Critical board spill flag.
    ok, why = assess_critical_storage_failsafe(
        storage_blob_count=4,
        empty_cells=8,
        critical_spill_detected=True,
        board_occ_drop=5,
        round_num=13,
    )
    assert ok and "board_spill(" in why

    # Net occupancy collapse >= 4 cells.
    ok, why = assess_critical_storage_failsafe(
        storage_blob_count=3,
        empty_cells=6,
        board_occ_drop=4,
        round_num=13,
    )
    assert ok and "board_occ_collapse(" in why

    # Extreme Storage overflow (>= 9 blobs regardless of empty cells).
    ok, why = assess_critical_storage_failsafe(
        storage_blob_count=11,
        empty_cells=10,
        round_num=13,
    )
    assert ok and "extreme_storage_overflow(" in why

    # Jammed Storage (>= 7 blobs) on nearly full board (<= 2 empty cells) at R4+.
    ok, why = assess_critical_storage_failsafe(
        storage_blob_count=7,
        empty_cells=1,
        round_num=14,
    )
    assert ok and "jammed_storage_full_board(" in why

    # Persistent multi-turn jam (>= 6 blobs across >= 2 consecutive jammed turns).
    ok, why = assess_critical_storage_failsafe(
        storage_blob_count=6,
        empty_cells=5,
        consecutive_jammed_turns=2,
        round_num=15,
    )
    assert ok and "persistent_storage_jam(" in why


def test_rescue_circuit_breaker_halts_spiral_and_skips_net_loss_revert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When rescue drops knock out larger board items (occ drops), do NOT revert-shred and halt via circuit-breaker."""
    monkeypatch.setattr("backpack_brawl_bot.automation.storage_ops.time.sleep", lambda _s: None)
    cat = _catalog()
    cal = _cal()
    mask = _full_mask()

    # 6 distinct 1x1 blobs across Storage tray.
    blobs_rects = [
        (70, 1440, 125, 1495, (70, 190, 220)),
        (165, 1440, 220, 1495, (70, 190, 220)),
        (260, 1440, 315, 1495, (70, 190, 220)),
        (465, 1440, 520, 1495, (70, 190, 220)),
        (560, 1440, 615, 1495, (70, 190, 220)),
        (640, 1440, 695, 1495, (70, 190, 220)),
    ]
    frame = _make_storage_frame(blobs_rects)

    # Simulate Buzz R13 death spiral: board starts at 30 occupied cells, each rescue drop
    # displaces a 2-cell board item so occupied drops 30 -> 28 -> 26 -> 24.
    base_cells = [Coord(row=r, col=c) for r in range(5) for c in range(6)]  # 30 cells
    occ_seq = [
        set(base_cells),  # before attempt 1 (30)
        set(base_cells[2:]) | {Coord(row=5, col=0)},  # after attempt 1: 29 (< 30, displaced 2!)
        set(base_cells[2:]) | {Coord(row=5, col=0)},  # before attempt 2 (29)
        set(base_cells[4:]) | {Coord(row=5, col=1)},  # after attempt 2: 27 (< 29, drop=3)
        set(base_cells[4:]) | {Coord(row=5, col=1)},  # before attempt 3 (27)
        set(base_cells[6:]) | {Coord(row=5, col=2)},  # after attempt 3: 25 (< 27, drop=5 & consec_ko=3!)
    ]

    class _Rec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat)
            self.idx = 0

        def detect_occupied_cells(self, _img: np.ndarray, _m: list[list[bool]]) -> set[Coord]:
            val = occ_seq[min(self.idx, len(occ_seq) - 1)]
            self.idx += 1
            return set(val)

    class _Ctrl:
        def __init__(self) -> None:
            self.drags: list[tuple[int, int, int, int]] = []

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 260) -> None:
            del duration_ms
            self.drags.append((x1, y1, x2, y2))

        def screencap(self) -> np.ndarray:
            return frame

    ctrl = _Ctrl()
    act = BackpackShopTurnAction(
        recognizer=_Rec(),
        catalog=cat,
        calibration=cal,
        controller=ctrl,  # type: ignore[arg-type]
        settle_delay_s=0.01,
        hero="buzz",
    )
    thoughts: list[tuple[str, str]] = []
    act._think = lambda tag, msg, **_kw: thoughts.append((tag, msg))  # type: ignore[method-assign]
    state = PersistentBoardTracker(
        hero="buzz", unlocked_mask=mask, gold=5, round_num=13
    ).to_game_state(screen=ScreenState.SHOP)
    ops: list[dict[str, Any]] = []

    act._rescue_storage_sweep(frame, state, cal, dy_off=160, executed_ops=ops)

    kinds = [op["kind"] for op in ops]
    # Anti-shred: net-negative drops (after_occ < before_occ) must NEVER emit revert drags.
    assert "revert_storage_bag" not in kinds
    # Circuit-breaker must trip by attempt 3 (6 blobs available, stopped at <= 3 rescues).
    assert "rescue_circuit_breaker" in kinds
    assert kinds.count("rescue_storage") <= 3
    assert act._critical_spill_detected is True
    assert act._critical_spill_occ_drop >= 4
    assert any(tag == "ALERT" and "Rescue circuit-breaker tripped" in msg for tag, msg in thoughts)


def test_failsafe_sell_clears_unplaceable_rare_bag_and_overflow_while_protecting_legendary_and_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In failsafe mode, unplaceable Rare bags & common/rare overflow drain to target while Legendary & unreadable stay safe."""
    monkeypatch.setattr("backpack_brawl_bot.automation.storage_ops.time.sleep", lambda _s: None)
    monkeypatch.setattr("backpack_brawl_bot.vision.tooltip.time.sleep", lambda _s: None)
    cat = _catalog()
    cal = _cal()
    mask = _full_mask()  # Full 54/54 unlocked -> ZERO locked pockets for Armor Pack!

    # 7 distinct blobs in Storage (coords spaced > skip_radius=42px):
    # - (100,1450) 2x2 dark-grey Armor Pack (bag, rare, unplaceable)
    # - (230,1460) 1x1 Sunflower (common, food)
    # - (320,1460) 1x1 Arcanefly (common, weapon)
    # - (460,1460) 1x1 Honey Bee (common, weapon)
    # - (550,1460) 1x1 Tender Sausage (rare, food)
    # - (640,1460) 1x1 Serpent's Tongue (legendary, weapon — MUST KEEP!)
    # - (170,1545) 1x1 Unreadable OCR item (MUST KEEP fail-closed!)
    active_blobs: list[tuple[int, int, int, int, tuple[int, int, int]]] = [
        (55, 1395, 165, 1505, (54, 58, 64)),      # Armor Pack (dark bag)
        (205, 1435, 255, 1485, (70, 200, 220)),   # Sunflower
        (295, 1435, 345, 1485, (70, 200, 220)),   # Arcanefly
        (435, 1435, 485, 1485, (70, 200, 220)),   # Honey Bee
        (525, 1435, 575, 1485, (70, 200, 220)),   # Tender Sausage
        (615, 1435, 665, 1485, (70, 200, 220)),   # Serpent's Tongue
        (145, 1525, 195, 1575, (70, 200, 220)),   # Unreadable
    ]
    ocr_by_point: dict[tuple[int, int], list[str]] = {
        (110, 1450): ["Armor Pack", "Rare Bag"],
        (230, 1460): ["Sunflower", "Common Food"],
        (320, 1460): ["Arcanefly", "Common Weapon"],
        (460, 1460): ["Honey Bee", "Common Weapon"],
        (550, 1460): ["Tender Sausage", "Rare Food"],
        (640, 1460): ["Serpent's Tongue", "Legendary Weapon"],
        (170, 1550): ["???", "Garbled OCR"],
    }
    last_clicked: list[tuple[int, int]] = []

    class _FakeOCR:
        def detect_boxes(self, _img: np.ndarray) -> list[SimpleNamespace]:
            if not last_clicked:
                return []
            cx, cy = last_clicked[-1]
            best_pt = min(ocr_by_point, key=lambda pt: max(abs(pt[0] - cx), abs(pt[1] - cy)))
            return [SimpleNamespace(text=t) for t in ocr_by_point[best_pt]]

    class _FakeRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat, ocr_fn=_FakeOCR())

        def parse_hud_int(self, _img: np.ndarray, field: str) -> int | None:
            return ctrl.gold if field == "gold" else None

        def detect_occupied_cells(self, _img: np.ndarray, _m: list[list[bool]]) -> set[Coord]:
            # Full 54/54 board -> 0 empty cells.
            return {Coord(row=r, col=c) for r in range(6) for c in range(9)}

    class _FakeCtrl:
        def __init__(self) -> None:
            self.modal_open = False
            self.gold = 10
            self.sold_centers: list[tuple[int, int]] = []

        def click(self, x: int, y: int) -> None:
            if x > 50 and y > 1300:
                last_clicked.append((x, y))
                self.modal_open = True
            else:
                self.modal_open = False

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 260) -> None:
            del x2, y2, duration_ms
            self.sold_centers.append((x1, y1))
            for idx, (bx1, by1, bx2, by2, _bgr) in enumerate(active_blobs):
                bcx = (bx1 + bx2) // 2
                bcy = (by1 + by2) // 2
                if max(abs(bcx - x1), abs(bcy - y1)) <= 65:
                    del active_blobs[idx]
                    self.gold += 2
                    break
            self.modal_open = False

        def screencap(self) -> np.ndarray:
            frame = _make_storage_frame(active_blobs)
            if self.modal_open:
                frame[250:750, 100:620] = (180, 180, 180)
            return frame

    ctrl = _FakeCtrl()
    tracker = PersistentBoardTracker(hero="buzz", unlocked_mask=mask, gold=10, round_num=14)
    tracker.placed_items = [
        TrackedItem(instance_id="b1", item_id="honey_bee", origin=Coord(row=0, col=0)),
    ]
    act = BackpackShopTurnAction(
        recognizer=_FakeRec(),
        catalog=cat,
        calibration=cal,
        controller=ctrl,  # type: ignore[arg-type]
        tracker=tracker,
        settle_delay_s=0.01,
        hero="buzz",
    )
    # Pre-populate normal skip list with Armor Pack & Sunflower to prove failsafe ignores stale skips.
    act._turn_skipped_storage_xy = [(110, 1450), (230, 1460)]
    thoughts: list[tuple[str, str]] = []
    act._think = lambda tag, msg, **_kw: thoughts.append((tag, msg))  # type: ignore[method-assign]
    state = tracker.to_game_state(screen=ScreenState.SHOP)
    ops: list[dict[str, Any]] = []

    _, _, report = act._run_critical_storage_failsafe(
        _make_storage_frame(active_blobs),
        state,
        cal,
        dy_off=160,
        executed_ops=ops,
        reason="pre_shop:jammed_storage_full_board(blobs=7,empty=0)",
    )

    assert report["engaged"] is True
    assert report["blobs_before"] == 7
    assert report["blobs_after"] <= FAILSAFE_TARGET_STORAGE_BLOBS
    assert report["sold"] >= 4
    # Unplaceable Armor Pack was sold.
    assert any(tag == "SELL" and "Armor Pack" in msg for tag, msg in thoughts)
    # Legendary Serpent's Tongue and unreadable OCR blob MUST NEVER be sold!
    assert not any(tag == "SELL" and "Serpent's Tongue" in msg for tag, msg in thoughts)
    assert not any(tag == "SELL" and "Garbled" in msg for tag, msg in thoughts)
    assert any(tag == "ALERT" and "CRITICAL FAILSAFE engaged" in msg for tag, msg in thoughts)
    assert any(tag == "ALERT" and "CRITICAL FAILSAFE complete" in msg for tag, msg in thoughts)
    assert any(op.get("kind") == "critical_storage_failsafe" for op in ops)
