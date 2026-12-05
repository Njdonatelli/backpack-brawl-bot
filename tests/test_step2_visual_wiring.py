"""Verification tests for Step 2 closed-loop CUDA visual sync + live craft reconciliation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.models.catalog_builder import load_full_catalog
from backpack_brawl_bot.models.schemas import Coord, GameState, GridState, PlacedItem, ScreenState
from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker, TrackedItem
from backpack_brawl_bot.vision.calibration import load_calibration
from backpack_brawl_bot.vision.dinov2_item_matcher import DEFAULT_INDEX_NPZ
from backpack_brawl_bot.vision.recognizer import BoardRecognizer
from backpack_brawl_bot.vision.templates import TemplateLibrary


def test_tracker_apply_pending_crafts_handles_multi_recipes() -> None:
    cat = load_full_catalog()
    # Pick first 3-ingredient multi-recipe whose ingredients and result are all in catalog
    chosen = None
    for ings, res_id in cat.multi_recipes:
        if len(ings) == 3 and res_id in cat.items and all(i in cat.items for i in ings):
            chosen = (ings, res_id)
            break
    assert chosen is not None
    ings, res_id = chosen

    mask = [[True] * 9 for _ in range(6)]
    tracker = PersistentBoardTracker(rows=6, cols=9, unlocked_mask=mask)
    # Place the 3 ingredients side-by-side touching each other
    col_cursor = 0
    for idx, iid in enumerate(ings):
        it = cat.get_item(iid)
        w = max(c.col for c in it.cells) + 1
        tracker.placed_items.append(
            TrackedItem(
                instance_id=f"test_{idx}_{iid}",
                item_id=iid,
                origin=Coord(row=0, col=col_cursor),
                rotation=0,
            )
        )
        col_cursor += w

    crafted = tracker.apply_pending_crafts(cat)
    assert any(r == res_id for _, _, r in crafted)
    assert any(ti.item_id == res_id for ti in tracker.placed_items) or res_id in tracker.storage_items


def test_reconcile_observation_visual_authoritative_syncs_moves_and_clears_storage() -> None:
    cat = load_full_catalog()
    mask = [[True] * 9 for _ in range(6)]
    tracker = PersistentBoardTracker(rows=6, cols=9, unlocked_mask=mask)
    tracker.placed_items.append(
        TrackedItem(
            instance_id="ti_1",
            item_id="wooden_sword",
            origin=Coord(row=0, col=0),
            rotation=0,
        )
    )
    tracker.storage_items = ["stale_rock"]

    # Vision sees wooden_sword rotated to 90 at (0, 0) and empty storage
    obs_grid = GridState(
        rows=6,
        cols=9,
        unlocked_mask=mask,
        placed_items=[
            PlacedItem(instance_id="vis_1", item_id="wooden_sword", origin=Coord(row=0, col=0), rotation=90)
        ],
        storage_items=[],
    )
    tracker.reconcile_observation(
        obs_grid,
        occupied_cells={Coord(row=0, col=0), Coord(row=0, col=1)},
        catalog=cat,
        visual_authoritative=True,
        storage_scanned=True,
    )
    assert len(tracker.placed_items) == 1
    assert tracker.placed_items[0].rotation == 90
    assert tracker.storage_items == []


def test_live_visual_sync_populates_board_and_storage_on_real_shop_frame() -> None:
    if not DEFAULT_INDEX_NPZ.exists():
        return
    repo = Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot")
    prefights = [
        p
        for p in sorted(
            Path(r"C:\Users\nicol\.gemini\antigravity\brain\6c25336f-0752-4d5f-872a-6a4d3e592605").rglob(
                "*_prefight.jpg"
            )
        )
        if "v0_9_4" in str(p)
    ]
    if not prefights:
        return
    frame = cv2.imread(str(prefights[-1]), cv2.IMREAD_COLOR)
    assert frame is not None

    cat = load_full_catalog()
    cal = load_calibration(repo / "config" / "calibration_1080x2400.yaml")
    rec = BoardRecognizer(cal, TemplateLibrary(), catalog=cat)
    tracker = PersistentBoardTracker.for_hero("ronan", catalog=cat)

    action = BackpackShopTurnAction(
        recognizer=rec,
        catalog=cat,
        calibration=cal,
        controller=MagicMock(),
        settle_delay_s=0.1,
        hero="ronan",
        tracker=tracker,
    )
    assert action._dinov2_matcher is not None
    assert action._obb_detector is not None

    obs = GameState(
        screen=ScreenState.SHOP,
        round_num=6,
        gold=12,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=[[True] * 9 for _ in range(6)],
            placed_items=[],
            storage_items=[],
        ),
    )
    merged, _wpns = action._reconcile_tracker_state(obs, frame)
    assert action._last_visual_sync.get("scanned_storage") is True
    assert len(merged.grid.placed_items) >= 3
    assert all(p.item_id in cat.items for p in merged.grid.placed_items)


def test_enoch_strategy_word_boundary_does_not_ban_wrath_or_regenerating() -> None:
    from backpack_brawl_bot.solver.enoch_strategy import score_enoch_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    for name in ("Wrath Potion", "Regenerating Shield", "Soulharvester"):
        tip = ItemTooltip(name=name, category="weapon", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=False)
        sc, reason = score_enoch_offer(
            tip, None, cost=6, on_sale=False, round_num=5, unlocked_cells=24, weapons_count=1, empty_cells=8
        )
        assert sc > 0.0, f"{name} falsely rejected: {sc} ({reason})"
