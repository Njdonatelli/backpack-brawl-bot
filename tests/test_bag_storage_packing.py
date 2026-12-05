"""Unit tests for v54 bag expansion, 2x2 pocket preservation, and Storage contiguous-pocket filtering."""

from __future__ import annotations

import numpy as np

from backpack_brawl_bot.automation.actions import (
    _bag_candidate_targets,
    _bag_min_dims,
    _board_candidate_targets,
    _cell_center,
    _find_storage_item_blobs,
    _has_contiguous_pocket,
    _is_dimmed_modal_open,
    _is_storage_drawer_open,
)
from backpack_brawl_bot.models.schemas import Coord, ItemDef
from backpack_brawl_bot.solver.board_optimizer import rank_star_optimal_targets
from backpack_brawl_bot.vision import CalibrationConfig, load_calibration


def _make_cal() -> CalibrationConfig:
    return load_calibration()


def test_has_contiguous_pocket_handles_rotations_and_fragmented_boards() -> None:
    # 11 scattered empty cells: a 1x2 vertical, a 1x2 horizontal, and isolated 1x1s — NO 2x2 or 2x3!
    fragmented = [
        Coord(row=0, col=0),
        Coord(row=1, col=0),  # 2x1
        Coord(row=0, col=2),
        Coord(row=0, col=3),  # 1x2
        Coord(row=2, col=2),
        Coord(row=2, col=4),
        Coord(row=3, col=1),
        Coord(row=4, col=0),
        Coord(row=4, col=2),
        Coord(row=4, col=4),
        Coord(row=5, col=3),
    ]
    assert _has_contiguous_pocket(fragmented, 1, 1) is True
    assert _has_contiguous_pocket(fragmented, 1, 2) is True
    assert _has_contiguous_pocket(fragmented, 2, 1) is True
    assert _has_contiguous_pocket(fragmented, 2, 2) is False
    assert _has_contiguous_pocket(fragmented, 2, 3) is False

    # Add a rotated 2x3 (3 cols x 2 rows) pocket
    with_pocket = [
        Coord(row=r, col=c) for r in (0, 1) for c in (0, 1, 2)
    ]
    assert _has_contiguous_pocket(with_pocket, 2, 3) is True
    assert _has_contiguous_pocket(with_pocket, 3, 2) is True
    assert _has_contiguous_pocket(with_pocket, 2, 2) is True
    assert _has_contiguous_pocket(with_pocket, 3, 3) is False


def test_bag_candidate_targets_prefers_closing_l_corner_over_dangling_edge() -> None:
    cal = _make_cal()
    # Unlock rows 0..3 cols 4..6 (including Champion's Bag 2..3, 4..6) plus rows 0..1 cols 2..3:
    # creates an L-corner at rows 2..3 cols 2..3 (4 shared edges) vs rows 0..1 cols 7..8 (2 shared edges).
    mask = [[False] * 9 for _ in range(6)]
    for r in range(4):
        for c in (4, 5, 6):
            mask[r][c] = True
    for r in (0, 1):
        for c in (2, 3):
            mask[r][c] = True

    targets = _bag_candidate_targets(cal, mask)
    assert targets
    pts = [
        _cell_center(cal, Coord(row=rr, col=cc))
        for rr in (2, 3)
        for cc in (2, 3)
    ]
    expected_xy = (round(sum(p[0] for p in pts) / 4), round(sum(p[1] for p in pts) / 4))
    assert targets[0] == expected_xy


def test_bag_candidate_targets_protects_ronan_champion_bag_cols_4_to_6() -> None:
    cal = _make_cal()
    # Even if OCR misses Champion's Bag cells (2..3, 4..6), they must never be targeted by a 2x2 bag.
    mask = [[False] * 9 for _ in range(6)]
    targets = _bag_candidate_targets(cal, mask)
    for forbidden_c in (3, 4, 5, 6):
        pts = [
            _cell_center(cal, Coord(row=rr, col=cc))
            for rr in (2, 3)
            for cc in (forbidden_c, forbidden_c + 1)
        ]
        bad_xy = (round(sum(p[0] for p in pts) / 4), round(sum(p[1] for p in pts) / 4))
        assert bad_xy not in targets


def test_find_storage_item_blobs_tags_dark_green_champion_bag() -> None:
    cal = _make_cal().scale_to(1600, 720)
    frame = np.full((1600, 720, 3), (25, 22, 20), dtype=np.uint8)
    # Dark green 2x3 Champion's Bag blob in Storage (BGR=(35, 78, 38) -> H~62, S~140, V~78)
    frame[1380:1540, 260:470] = (35, 78, 38)
    blobs = _find_storage_item_blobs(frame, cal)
    assert blobs and blobs[0]["is_likely_bag"] is True


def test_board_candidate_targets_1x1_fills_scrap_before_breaking_2x2_pocket() -> None:
    cal = _make_cal()
    mask = [[True] * 9 for _ in range(6)]
    # Open 2x2 pocket at rows 2..3 cols 4..5, plus one isolated 1x1 scrap at (0, 0)
    empty = [
        Coord(row=2, col=4),
        Coord(row=2, col=5),
        Coord(row=3, col=4),
        Coord(row=3, col=5),
        Coord(row=0, col=0),
    ]
    targets = _board_candidate_targets(cal, mask, empty, is_2x2=False, is_1x1=True)
    assert targets[0] == _cell_center(cal, Coord(row=0, col=0))


def test_rank_star_optimal_targets_packs_1x1_into_alcove_preserving_2x2() -> None:
    mask = [[True] * 6 for _ in range(5)]
    # Open 2x2 pocket at rows 1..2 cols 2..3, plus tight 1x1 alcove at (0, 0)
    empty = [
        Coord(row=1, col=2),
        Coord(row=1, col=3),
        Coord(row=2, col=2),
        Coord(row=2, col=3),
        Coord(row=0, col=0),
    ]
    item_1x1 = ItemDef(
        id="sun_orb",
        name="Sun Orb",
        category="accessory",
        rarity="common",
        cost=3,
        sell_value=1,
        tags=("accessory",),
        base_power=2.0,
        cells=(Coord(row=0, col=0),),
        stars=(),
    )
    ranked = rank_star_optimal_targets(
        item_def=item_1x1,
        unlocked_mask=mask,
        empty_cells=empty,
        placed_items=[],
        catalog=None,
    )
    assert ranked
    assert ranked[0].origin == Coord(row=0, col=0)


def test_ronan_buys_bag_at_42_cells_when_board_cramped() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    bag_tip = ItemTooltip(
        name="Leather Bag",
        category="bag",
        rarity="common",
        is_bag=True,
        stamina_cost=0.0,
        has_craft=False,
    )
    sc, reason = score_ronan_offer(
        tooltip=bag_tip,
        item_id="leather_bag",
        cost=3,
        on_sale=False,
        round_num=16,
        unlocked_cells=42,
        weapons_count=2,
        empty_cells=0,
        target_bag_cells=52,
        bag_priority_until_round=10,
    )
    assert sc > 15.0, f"Expected bag expansion at 42/42 full board, got {sc} ({reason})"


def test_sell_untracked_weak_board_cell_sells_rat_but_protects_shield_and_epic(monkeypatch) -> None:
    from types import SimpleNamespace

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.automation.controller import DryRunController
    from backpack_brawl_bot.models import load_catalog
    from backpack_brawl_bot.state import PersistentBoardTracker
    from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary

    monkeypatch.setattr("backpack_brawl_bot.automation.actions.time.sleep", lambda _s: None)
    cal = _make_cal().scale_to(1600, 720)
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    ctrl = DryRunController(frames=[frame] * 10, resolution=(720, 1600))

    # First cell inspected = Spiked Shield (Rare, protected), second = Knight's Sigil (Epic, protected),
    # third = Rat (Common junk -> SOLD!).
    ocr_responses = [
        [SimpleNamespace(text="Spiked Shield"), SimpleNamespace(text="Rare Armor")],
        [SimpleNamespace(text="Knight's Sigil"), SimpleNamespace(text="Epic Accessory")],
        [SimpleNamespace(text="Rat"), SimpleNamespace(text="Common Pet")],
    ]
    call_idx = {"i": 0}

    class _FakeOCR:
        def detect_boxes(self, _img: np.ndarray) -> list[SimpleNamespace]:
            idx = min(call_idx["i"], len(ocr_responses) - 1)
            call_idx["i"] += 1
            return ocr_responses[idx]

    class _FakeRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_FakeOCR())
            self.occ_calls = 0

        def detect_occupied_cells(self, _img: np.ndarray, _mask: list[list[bool]]) -> set[Coord]:
            self.occ_calls += 1
            # Simulate cell disappearing after drag to Sell Box
            return {Coord(row=0, col=1), Coord(row=0, col=3)}

    tracker = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    action = BackpackShopTurnAction(
        recognizer=_FakeRec(),
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        tracker=tracker,
        settle_delay_s=0.01,
        hero="ronan",
    )
    occupied = {Coord(row=0, col=1), Coord(row=0, col=3), Coord(row=4, col=1)}
    ops: list[dict[str, object]] = []
    sold, _ = action._sell_untracked_weak_board_cell(
        frame,
        cal,
        occupied,
        round_num=16,
        offer_rarity="epic",
        executed_ops=ops,
        reason_label="make_room_for:fanged_axe",
    )
    assert sold is True
    assert len(ops) == 1
    assert ops[0]["kind"] == "sell_visual_weak"
    assert ops[0]["name"] == "Rat"


def test_late_carry_weapon_outscores_econ_chest_and_helmet_even_without_ocr_stamina() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    axe_tip = ItemTooltip(
        name="Double Axe",
        category="weapon",
        rarity="epic",
        is_bag=False,
        stamina_cost=0.0,  # Simulate OCR missing stamina text
        has_craft=False,
    )
    chest_tip = ItemTooltip(
        name="Treasure Chest",
        category="accessory",
        rarity="rare",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    sc_axe, _ = score_ronan_offer(
        tooltip=axe_tip,
        item_id="double_axe",
        cost=9,
        on_sale=False,
        round_num=13,
        unlocked_cells=42,
        weapons_count=2,
        empty_cells=4,
    )
    sc_chest, _ = score_ronan_offer(
        tooltip=chest_tip,
        item_id="treasure_chest",
        cost=7,
        on_sale=False,
        round_num=13,
        unlocked_cells=42,
        weapons_count=2,
        empty_cells=4,
    )
    assert sc_axe > 35.0
    assert sc_chest < 0.0
    assert sc_axe > sc_chest + 30.0


def test_sell_storage_sweep_tooltip_guard_protects_rare_weapons_and_sells_clutter(monkeypatch) -> None:
    from types import SimpleNamespace

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.automation.controller import DryRunController
    from backpack_brawl_bot.models import GameState, GridState, ScreenState, load_catalog
    from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary

    monkeypatch.setattr("backpack_brawl_bot.automation.actions.time.sleep", lambda _s: None)
    cal = _make_cal().scale_to(1600, 720)
    catalog = load_catalog()

    # Two Storage blobs: left = Knight's Sigil (Epic, protected!), right = Bow Tie (Common clutter -> SOLD!)
    frame_both = np.full((1600, 720, 3), (30, 26, 22), dtype=np.uint8)
    frame_both[1430:1510, 90:170] = (60, 210, 210)    # left 1x1
    frame_both[1430:1510, 480:560] = (210, 180, 70)   # right 1x1

    frame_after = np.full((1600, 720, 3), (30, 26, 22), dtype=np.uint8)
    frame_after[1430:1510, 90:170] = (60, 210, 210)   # left remains, right sold!

    ocr_seq = [
        [SimpleNamespace(text="Knight's Sigil"), SimpleNamespace(text="Epic Accessory")],
        [SimpleNamespace(text="Bow Tie"), SimpleNamespace(text="Common Accessory")],
    ]
    ocr_idx = {"i": 0}

    class _FakeOCR:
        def detect_boxes(self, _img: np.ndarray) -> list[SimpleNamespace]:
            idx = min(ocr_idx["i"], len(ocr_seq) - 1)
            ocr_idx["i"] += 1
            return ocr_seq[idx]

    class _FakeRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_FakeOCR())

        def parse_hud_int(self, _img: np.ndarray, _field: str) -> int | None:
            return 10

    ctrl = DryRunController(frames=[frame_both, frame_both, frame_after, frame_after], resolution=(720, 1600))
    action = BackpackShopTurnAction(
        recognizer=_FakeRec(),
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.01,
        hero="ronan",
    )
    mask = [[False] * 9 for _ in range(6)]
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=10,
        gold=10,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask),
    )
    ops: list[dict[str, object]] = []
    _, _, sold = action._sell_storage_sweep(frame_both, state, cal, ops, max_sells=2)
    assert sold == 1
    drags = [g for g in ctrl.gesture_log if g["op"] == "drag"]
    assert len(drags) == 1
    assert drags[0]["x1"] > 400  # Sold right blob (Bow Tie), NEVER touched left blob (Knight's Sigil)!


def test_find_storage_item_blobs_treats_curved_banana_as_1x2() -> None:
    cal = _make_cal().scale_to(1600, 720)
    frame = np.full((1600, 720, 3), (25, 22, 20), dtype=np.uint8)
    # Draw an L-shaped / curved bright yellow Banana spanning 130x130 px (~2x2 bbox, fill < 0.50)
    frame[1400:1530, 480:525] = (40, 220, 240)
    frame[1485:1530, 480:610] = (40, 220, 240)
    blobs = _find_storage_item_blobs(frame, cal)
    assert blobs
    assert blobs[0]["est_width_cells"] == 1
    assert blobs[0]["est_height_cells"] == 2


def test_is_storage_drawer_open_distinguishes_flat_storage_canvas_from_grid() -> None:
    open_frame = np.full((1600, 720, 3), (45, 48, 52), dtype=np.uint8)
    assert _is_storage_drawer_open(open_frame) is True

    # Textured board grid has high std (> 25)
    rng = np.random.default_rng(7)
    closed_frame = rng.integers(15, 130, size=(1600, 720, 3), dtype=np.uint8)
    assert _is_storage_drawer_open(closed_frame) is False

    # Blank black test frame should NOT trigger
    blank_frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    assert _is_storage_drawer_open(blank_frame) is False


def test_find_storage_item_blobs_detects_dark_grey_armor_pack_without_shattering() -> None:
    cal = _make_cal().scale_to(1600, 720)
    frame = np.full((1600, 720, 3), (24, 22, 20), dtype=np.uint8)
    # Dark grey 2x2 Armor Pack (V~64, S~35) with bright inner rivets
    frame[1380:1510, 420:560] = (54, 58, 64)
    frame[1410:1425, 450:465] = (90, 95, 102)
    frame[1460:1475, 510:525] = (90, 95, 102)
    blobs = _find_storage_item_blobs(frame, cal)
    assert len(blobs) == 1
    assert blobs[0]["is_likely_bag"] is True
    assert blobs[0]["est_width_cells"] == 2
    assert blobs[0]["est_height_cells"] == 2


def test_ronan_buys_bags_past_r8_under_46_cells_and_prioritizes_shield_when_zero_shields() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    bag_tip = ItemTooltip(
        name="Utility Pouch",
        category="bag",
        rarity="common",
        is_bag=True,
        stamina_cost=0.0,
        has_craft=False,
    )
    sc_bag, _ = score_ronan_offer(
        tooltip=bag_tip,
        item_id="utility_pouch",
        cost=1,
        on_sale=True,
        round_num=11,
        unlocked_cells=32,
        weapons_count=2,
        empty_cells=6,
        target_bag_cells=52,
        bag_priority_until_round=8,
    )
    assert sc_bag > 25.0

    buckler_tip = ItemTooltip(
        name="Wooden Buckler",
        category="armor",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc_sh, _ = score_ronan_offer(
        tooltip=buckler_tip,
        item_id="wooden_buckler",
        cost=4,
        on_sale=False,
        round_num=6,
        unlocked_cells=32,
        weapons_count=2,
        empty_cells=4,
        board_item_ids=["wooden_sword", "cactus"],
    )
    assert sc_sh > 25.0


def test_bag_candidate_targets_rejects_2x2_bag_when_only_1x2_strips_remain() -> None:
    cal = _make_cal()
    # Unlock rows 1..4 cols 0..8 (36 cells) plus row 0 cols 0..6 and row 5 cols 0..6 ->
    # only 1x2 horizontal strips remain at row 0 cols 7..8 and row 5 cols 7..8 (NO 2x2 locked block!).
    mask = [[False] * 9 for _ in range(6)]
    for r in range(1, 5):
        for c in range(9):
            mask[r][c] = True
    for c in range(7):
        mask[0][c] = True
        mask[5][c] = True

    assert _bag_candidate_targets(cal, mask, min_w=2, min_h=2) == []
    assert len(_bag_candidate_targets(cal, mask, min_w=1, min_h=2)) == 2
    assert len(_bag_candidate_targets(cal, mask, min_w=1, min_h=1)) >= 2

    assert _bag_min_dims("Medium Bag") == (2, 2)
    assert _bag_min_dims("Armor Pack") == (2, 2)
    assert _bag_min_dims("Utility Pouch") == (2, 2)
    assert _bag_min_dims("Fanny Pack") == (1, 2)
    assert _bag_min_dims("Stamina Sack") == (1, 3)
    assert _bag_min_dims("Pouch") == (1, 1)


def test_dimmed_modal_detector_distinguishes_recipe_overlay_from_normal_shop() -> None:
    normal_shop = np.full((1600, 720, 3), 138, dtype=np.uint8)
    assert _is_dimmed_modal_open(normal_shop) is False

    dimmed_modal = np.full((1600, 720, 3), 34, dtype=np.uint8)
    assert _is_dimmed_modal_open(dimmed_modal) is True

    blank_frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    assert _is_dimmed_modal_open(blank_frame) is False


def test_storage_detector_catches_olive_green_1x2_stamina_sack() -> None:
    cal = _make_cal().scale_to(1600, 720)
    frame = np.full((1600, 720, 3), (24, 22, 20), dtype=np.uint8)
    # Dark olive-green 1x2 Stamina Sack (BGR=(45, 72, 68) -> H~26, S~96, V~72)
    frame[1440:1515, 380:530] = (45, 72, 68)
    blobs = _find_storage_item_blobs(frame, cal)
    assert len(blobs) == 1
    assert blobs[0]["is_likely_bag"] is True
    assert blobs[0]["est_width_cells"] == 1
    assert blobs[0]["est_height_cells"] == 2


def test_bag_candidate_targets_matches_exact_1x3_locked_strips() -> None:
    cal = _make_cal()
    # Unlock rows 0..3 cols 0..8 (36 cells) + row 4 cols 0..5 -> leaves exact 1x3 horizontal strip
    # at row 4 cols 6..8, and row 5 cols 0..8.
    mask = [[False] * 9 for _ in range(6)]
    for r in range(4):
        for c in range(9):
            mask[r][c] = True
    for c in range(6):
        mask[4][c] = True

    cands_1x3 = _bag_candidate_targets(cal, mask, min_w=3, min_h=1)
    assert cands_1x3
    # Row 4 cols 6..8 center is cell (4, 7)
    assert _cell_center(cal, Coord(row=4, col=7)) in cands_1x3

    # Now leave ONLY 1x2 strips (no 1x3 or 3x1 contiguous locked strip) -> must return []!
    mask_no_1x3 = [[True] * 9 for _ in range(6)]
    mask_no_1x3[0][0] = False
    mask_no_1x3[0][1] = False
    assert _bag_candidate_targets(cal, mask_no_1x3, min_w=3, min_h=1) == []


def test_live_repacker_slides_single_cactus_to_open_2x2_pocket_like_image_2() -> None:
    from backpack_brawl_bot.solver.live_repacker import plan_minimum_move_repack
    from backpack_brawl_bot.vision.obb_detector import BoardObbObject

    # Approximate Image 2 board: unlocked rows 0..3 cols 1..8, empty = (0,5),(0,6) + L at (2,8),(3,7),(3,8)
    mask = [[False] * 9 for _ in range(6)]
    for r in range(4):
        for c in range(1, 9):
            mask[r][c] = True

    empty = {Coord(row=0, col=5), Coord(row=0, col=6), Coord(row=2, col=8), Coord(row=3, col=7), Coord(row=3, col=8)}
    occ_all = {Coord(row=r, col=c) for r in range(4) for c in range(1, 9)} - empty

    # Only cactus at (2,7) is needed as a movable OBB object; all other occupied cells are pinned walls!
    cactus_obj = BoardObbObject(
        obj_id="obb_cactus",
        class_name="item_1x1",
        confidence=0.92,
        cx=420,
        cy=750,
        cells=(Coord(row=2, col=7),),
        w_cells=1,
        h_cells=1,
        is_crooked=False,
    )
    plan = plan_minimum_move_repack(
        mask,
        [cactus_obj],
        occupied_all=occ_all,
        target_w=2,
        target_h=2,
        max_moves=2,
    )
    assert plan is not None
    assert len(plan.moves) == 1
    assert plan.moves[0].obj_id == "obb_cactus"
    assert plan.moves[0].dst_cells[0] in (Coord(row=0, col=5), Coord(row=0, col=6))
    assert set(plan.target_cells) == {
        Coord(row=2, col=7),
        Coord(row=2, col=8),
        Coord(row=3, col=7),
        Coord(row=3, col=8),
    }


def test_exact_pocket_targets_rotates_1x3_item_into_horizontal_3x1_strip() -> None:
    from backpack_brawl_bot.automation.board_geometry import _exact_pocket_targets

    cal = _make_cal()
    empty = [Coord(row=0, col=3), Coord(row=0, col=4), Coord(row=0, col=5)]
    targets = _exact_pocket_targets(cal, empty, w=1, h=3)
    assert len(targets) == 1
    xy, rot_steps, row_span = targets[0]
    assert rot_steps == 1
    assert row_span == 1
    expected_mid = cal.cell_center(0, 4)
    assert abs(xy[0] - expected_mid[0]) <= 2
    assert abs(xy[1] - expected_mid[1]) <= 2


def test_ronan_upgrades_to_fanged_axe_when_only_starter_weapons_on_board() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    fanged_tip = ItemTooltip(
        name="Fanged Axe",
        category="weapon",
        rarity="common",  # OCR rarity drop fallback
        is_bag=False,
        stamina_cost=1.0,
        has_craft=True,
    )
    sc, reason = score_ronan_offer(
        fanged_tip,
        "fanged_axe",
        cost=4,
        on_sale=False,
        round_num=5,
        unlocked_cells=26,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["wooden_sword", "training_blade", "cactus", "tusk"],
    )
    assert sc >= 15.0, f"Expected Fanged Axe carry upgrade to score strongly, got {sc} ({reason})"
    assert "upgrade_to_carry_weapon" in reason


def test_leather_belt_is_not_classified_as_bag_and_cache_sanitizes_old_belt_entries(tmp_path) -> None:
    import json

    from backpack_brawl_bot.vision.tooltip import load_tooltip_cache, parse_tooltip_texts

    tip = parse_tooltip_texts(["Leather Belt", "Common, Accessory", "Boosts potions"])
    assert not tip.is_bag
    assert tip.category != "bag"

    cache_file = tmp_path / "tooltip_cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "abc123": {
                    "name": "Leather Belt",
                    "category": "bag",
                    "rarity": "common",
                    "is_bag": True,
                    "stamina_cost": 0.0,
                    "has_craft": True,
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_tooltip_cache(cache_file)
    assert loaded["abc123"].is_bag is False
    assert loaded["abc123"].category == "accessory"


def test_live_footprint_item_def_synthesizes_valid_platemail() -> None:
    from backpack_brawl_bot.automation.board_geometry import _live_footprint_item_def

    pm = _live_footprint_item_def("platemail", None)
    assert pm is not None
    assert len(pm.cells) == 6
    assert len({c.col for c in pm.cells}) == 2
    assert len({c.row for c in pm.cells}) == 3


def test_live_reconcile_strips_legacy_template_phantom_weapons() -> None:
    from unittest.mock import MagicMock

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.models import (
        GameState,
        GridState,
        PlacedItem,
        ScreenState,
        load_catalog,
    )
    from backpack_brawl_bot.state import PersistentBoardTracker

    cal = _make_cal()
    cat = load_catalog()
    tracker = PersistentBoardTracker()
    act = BackpackShopTurnAction(
        controller=MagicMock(),
        recognizer=MagicMock(),
        catalog=cat,
        calibration=cal,
        settle_delay_s=0.35,  # live run
        tracker=tracker,
    )
    mask = [[True] * 6 + [False] * 3 for _ in range(4)] + [[False] * 9 for _ in range(2)]
    phantom_items = [
        PlacedItem(instance_id="p1", item_id="wooden_sword", origin=Coord(row=2, col=2), rotation=0),
        PlacedItem(instance_id="p2", item_id="wooden_sword", origin=Coord(row=2, col=4), rotation=0),
        PlacedItem(instance_id="p3", item_id="wooden_sword", origin=Coord(row=2, col=5), rotation=0),
    ]
    obs = GameState(
        screen=ScreenState.SHOP,
        hero="ronan",
        round_num=8,
        gold=20,
        lives=3,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask, placed_items=phantom_items),
        shop_offers=[],
    )
    act._reconcile_tracker_state(obs, frame=None)
    assert len(tracker.placed_items) == 0
    assert tracker.stamina_weapon_count(cat) == 0


def test_sell_visual_weak_never_sells_unrecognized_ocr_fragment() -> None:
    from unittest.mock import MagicMock

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.models import load_catalog
    from backpack_brawl_bot.vision.ocr import OcrBox

    cal = _make_cal().scale_to(1600, 720)
    ctrl = MagicMock()
    ctrl.screencap.return_value = np.zeros((1600, 720, 3), dtype=np.uint8)
    rec = MagicMock()
    rec.detect_occupied_cells.return_value = {Coord(row=1, col=2)}
    # Simulate a partial OCR tooltip read on a Jagged Blade (returns "Damage" with default common rarity)
    rec.ocr_fn.detect_boxes.return_value = [
        OcrBox(text="Damage", score=0.95, x=10, y=10, w=80, h=30)
    ]
    act = BackpackShopTurnAction(
        controller=ctrl,
        recognizer=rec,
        catalog=load_catalog(),
        calibration=cal,
        settle_delay_s=0.01,
    )
    act._sleep = lambda _s: None  # type: ignore[method-assign]
    ops: list[dict] = []
    sold, _ = act._sell_untracked_weak_board_cell(
        np.zeros((1600, 720, 3), dtype=np.uint8),
        cal,
        {Coord(row=1, col=2)},
        round_num=14,
        offer_rarity="epic",
        reason_label="test",
        executed_ops=ops,
    )
    assert sold is False
    assert ops == []
    ctrl.drag.assert_not_called()


def test_ronan_rich_gold_scores_mythic_cleansing_crown_and_speed_essence_strongly() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    crown = ItemTooltip(
        name="Cleansing Crown",
        category="accessory",
        rarity="mythic",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    sc_crown, reason_crown = score_ronan_offer(
        crown,
        "cleansing_crown",
        cost=15,
        on_sale=False,
        round_num=14,
        unlocked_cells=45,
        weapons_count=3,
        empty_cells=5,
        gold=40,
    )
    assert sc_crown >= 25.0, f"Expected Cleansing Crown strong buy at 40g, got {sc_crown} ({reason_crown})"
    assert "rich_spend_upgrade" in reason_crown

    spd = ItemTooltip(
        name="Speed Essence",
        category="accessory",
        rarity="epic",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    sc_spd, _ = score_ronan_offer(
        spd,
        "speed_essence",
        cost=8,
        on_sale=False,
        round_num=12,
        unlocked_cells=42,
        weapons_count=3,
        empty_cells=6,
        gold=30,
    )
    assert sc_spd >= 20.0


def test_ronan_forge_iron_bar_scores_with_jagged_blade_and_rejects_orphan_or_witd_rose() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    bar = ItemTooltip(
        name="Iron Bar",
        category="accessory",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc_partner, r_partner = score_ronan_offer(
        bar,
        "iron_bar",
        cost=5,
        on_sale=False,
        round_num=10,
        unlocked_cells=40,
        weapons_count=3,
        empty_cells=4,
        board_item_ids=["jagged_blade", "leather_armor", "banana"],
        gold=25,
    )
    assert sc_partner >= 25.0, f"Expected Iron Bar + Jagged Blade strong forge buy, got {sc_partner} ({r_partner})"
    assert "forge_upgrade_bar" in r_partner

    sc_orphan, r_orphan = score_ronan_offer(
        bar,
        "iron_bar",
        cost=5,
        on_sale=False,
        round_num=10,
        unlocked_cells=40,
        weapons_count=3,
        empty_cells=4,
        board_item_ids=["banana", "lucky_clover"],
        gold=25,
    )
    assert sc_orphan < 0.0 and "orphan_forge_bar" in r_orphan

    rose = ItemTooltip(
        name="Witd Rose",
        category="accessory",
        rarity="rare",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    sc_rose, _ = score_ronan_offer(
        rose,
        "witd_rose",
        cost=4,
        on_sale=False,
        round_num=14,
        unlocked_cells=45,
        weapons_count=3,
        empty_cells=4,
        gold=40,
    )
    assert sc_rose <= -20.0


def test_ronan_rejects_broom_and_orphan_armor_kit_and_caps_carry_without_sustain() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    broom = ItemTooltip(
        name="Broom",
        category="weapon",
        rarity="common",
        is_bag=False,
        stamina_cost=1.2,
        has_craft=True,
    )
    sc_broom, _ = score_ronan_offer(
        broom,
        "broom",
        cost=4,
        on_sale=False,
        round_num=1,
        unlocked_cells=10,
        weapons_count=1,
        empty_cells=4,
        board_item_ids=["wooden_sword", "cactus"],
        gold=8,
    )
    assert sc_broom <= -20.0

    kit = ItemTooltip(
        name="Armor Kit",
        category="armor",
        rarity="rare",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc_orphan_kit, r_kit = score_ronan_offer(
        kit,
        "armor_kit",
        cost=6,
        on_sale=False,
        round_num=5,
        unlocked_cells=30,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["wooden_sword", "fanged_axe", "cactus"],
        gold=12,
    )
    assert sc_orphan_kit <= -16.0 and "orphan_armor_kit" in r_kit

    # With 0 sustain and already 2 stamina weapons on R4, a 3rd Fanged Axe must not bypass stamina cap.
    axe = ItemTooltip(
        name="Fanged Axe",
        category="weapon",
        rarity="common",
        is_bag=False,
        stamina_cost=1.3,
        has_craft=True,
    )
    sc_axe, r_axe = score_ronan_offer(
        axe,
        "fanged_axe",
        cost=5,
        on_sale=False,
        round_num=4,
        unlocked_cells=22,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["wooden_sword", "fanged_axe", "cactus"],
        gold=10,
    )
    assert "stamina_cap" in r_axe and sc_axe < 5.0


def test_sell_visual_weak_protects_last_wooden_sword_even_when_ocr_category_is_accessory() -> None:
    from unittest.mock import MagicMock

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.models import load_catalog
    from backpack_brawl_bot.state import PersistentBoardTracker
    from backpack_brawl_bot.vision.ocr import OcrBox

    cal = _make_cal().scale_to(1600, 720)
    cat = load_catalog()
    tracker = PersistentBoardTracker()
    tracker.record_buy("wooden_sword", origin=Coord(row=1, col=2), cost=3, catalog=cat)
    ctrl = MagicMock()
    ctrl.screencap.return_value = np.zeros((1600, 720, 3), dtype=np.uint8)
    rec = MagicMock()
    rec.detect_occupied_cells.return_value = {Coord(row=1, col=2)}
    # Partial OCR reads "Wooden Sword" without "Damage"/"Weapon" -> category defaults to "accessory"
    rec.ocr_fn.detect_boxes.return_value = [
        OcrBox(text="Wooden Sword", score=0.95, x=10, y=10, w=120, h=30)
    ]
    act = BackpackShopTurnAction(
        controller=ctrl,
        recognizer=rec,
        catalog=cat,
        calibration=cal,
        settle_delay_s=0.01,
        tracker=tracker,
    )
    act._sleep = lambda _s: None  # type: ignore[method-assign]
    ops: list[dict] = []
    sold, _ = act._sell_untracked_weak_board_cell(
        np.zeros((1600, 720, 3), dtype=np.uint8),
        cal,
        {Coord(row=1, col=2)},
        round_num=9,
        offer_rarity="epic",
        reason_label="test",
        executed_ops=ops,
    )
    assert sold is False
    assert ops == []
    ctrl.drag.assert_not_called()


def test_ronan_rejects_frost_emblem_pitahaya_and_orphan_amethyst_pendant() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    for name in ("Frost Emblem", "Pitahaya"):
        tip = ItemTooltip(
            name=name, category="accessory", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=True
        )
        sc, _ = score_ronan_offer(
            tip, name.lower().replace(" ", "_"), cost=5, on_sale=False, round_num=14,
            unlocked_cells=48, weapons_count=2, empty_cells=3, gold=40,
        )
        assert sc <= -20.0

    pendant = ItemTooltip(
        name="Amethyst Pendant", category="accessory", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    sc_orphan, r_orphan = score_ronan_offer(
        pendant, "amethyst_pendant", cost=7, on_sale=False, round_num=14,
        unlocked_cells=48, weapons_count=2, empty_cells=3,
        board_item_ids=["fanged_axe", "jagged_blade", "banana"], gold=40,
    )
    assert sc_orphan <= -14.0 and "orphan_amethyst_pendant" in r_orphan

    sc_pair, _ = score_ronan_offer(
        pendant, "amethyst_pendant", cost=7, on_sale=False, round_num=14,
        unlocked_cells=48, weapons_count=2, empty_cells=3,
        board_item_ids=["fine_sword", "banana"], gold=40,
    )
    assert sc_pair > 10.0


def test_sell_storage_sweep_refuses_to_sell_unknown_or_partial_ocr_gear() -> None:
    from unittest.mock import MagicMock

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.models import GameState, GridState, ScreenState, load_catalog
    from backpack_brawl_bot.vision.ocr import OcrBox

    cal = _make_cal().scale_to(1600, 720)
    frame = np.full((1600, 720, 3), (24, 22, 20), dtype=np.uint8)
    # Place a bright 2x2 item blob in Storage (e.g. Knight's Aegis / Hooked Blade)
    frame[1440:1540, 120:240] = (90, 160, 210)
    ctrl = MagicMock()
    ctrl.screencap.return_value = frame
    rec = MagicMock()
    # Partial tooltip OCR returns "Damage" with default "common" rarity -> MUST NOT SELL!
    rec.ocr_fn.detect_boxes.return_value = [
        OcrBox(text="Damage", score=0.95, x=40, y=40, w=80, h=30)
    ]
    act = BackpackShopTurnAction(
        controller=ctrl,
        recognizer=rec,
        catalog=load_catalog(),
        calibration=cal,
        settle_delay_s=0.01,
    )
    state = GameState(
        screen=ScreenState.SHOP,
        hero="ronan",
        round_num=10,
        gold=15,
        lives=3,
        grid=GridState(rows=6, cols=9, unlocked_mask=[[True] * 6 + [False] * 3 for _ in range(4)] + [[False] * 9 for _ in range(2)]),
        shop_offers=[],
    )
    ops: list[dict] = []
    _, _, sold = act._sell_storage_sweep(frame, state, cal, ops, max_sells=2)
    assert sold == 0
    ctrl.drag.assert_not_called()


def test_ronan_dagger_never_hits_stamina_cap_and_rare_carry_swaps_over_starters() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    # OCR misread stamina_cost=1.0 on Dagger must still be treated as 0-stamina free DPS weapon!
    dagger = ItemTooltip(
        name="Dagger", category="weapon", rarity="rare", is_bag=False, stamina_cost=1.0, has_craft=False
    )
    sc_dag, r_dag = score_ronan_offer(
        dagger, "dagger", cost=4, on_sale=False, round_num=9,
        unlocked_cells=40, weapons_count=3, empty_cells=4,
        board_item_ids=["fanged_axe", "wooden_sword", "banana"], gold=18,
    )
    assert sc_dag > 15.0 and "stamina_cap" not in r_dag

    # R1 Fanged Axe must cleanly outscore a duplicate Wooden Sword
    axe = ItemTooltip(name="Fanged Axe", category="weapon", rarity="common", is_bag=False, stamina_cost=1.3, has_craft=True)
    sword = ItemTooltip(name="Wooden Sword", category="weapon", rarity="common", is_bag=False, stamina_cost=1.0, has_craft=True)
    sc_axe_r1, _ = score_ronan_offer(axe, "fanged_axe", cost=4, on_sale=False, round_num=1, unlocked_cells=10, weapons_count=1, empty_cells=4)
    sc_sw_r1, _ = score_ronan_offer(sword, "wooden_sword", cost=3, on_sale=False, round_num=1, unlocked_cells=10, weapons_count=1, empty_cells=4)
    assert sc_axe_r1 > sc_sw_r1 + 10.0

    # R6 Rare Jagged Blade swaps over starter Wooden Sword when holding Banana + Leather Boots (sustain=2)
    jb = ItemTooltip(name="Jagged Blade", category="weapon", rarity="rare", is_bag=False, stamina_cost=1.3, has_craft=True)
    sc_jb, r_jb = score_ronan_offer(
        jb, "jagged_blade", cost=6, on_sale=False, round_num=6,
        unlocked_cells=36, weapons_count=3, empty_cells=5,
        board_item_ids=["wooden_sword", "fanged_axe", "banana", "leather_boots"], gold=16,
    )
    assert sc_jb >= 40.0 and "stamina_cap" not in r_jb


def test_ronan_weapon_first_discipline_and_two_shield_cap() -> None:
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    cloak = ItemTooltip(
        name="Ethereal Cloak", category="armor", rarity="legendary", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    sc_cloak_starved, r_cloak = score_ronan_offer(
        cloak, "ethereal_cloak", cost=13, on_sale=False, round_num=12,
        unlocked_cells=45, weapons_count=1, empty_cells=4,
        board_item_ids=["spiked_shield", "banana", "wooden_sword"], gold=29,
    )
    assert "need_weapons_first" in r_cloak
    assert sc_cloak_starved < 10.0

    # 3rd Shield when already holding 2 shields must be penalized with enough_shields(-12)
    buckler = ItemTooltip(
        name="Spiked Shield", category="armor", rarity="rare", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    sc_3rd_sh, r_3rd_sh = score_ronan_offer(
        buckler, "spiked_shield", cost=7, on_sale=False, round_num=10,
        unlocked_cells=42, weapons_count=2, empty_cells=4,
        board_item_ids=["spiked_shield", "knight_s_aegis", "fanged_axe", "jagged_blade", "banana"], gold=18,
    )
    assert "enough_shields" in r_3rd_sh
    assert sc_3rd_sh < 15.0

    # Essential chest armor and tier-S gloves must NOT be blocked by need_weapons_first
    for name, cid, cat_s, rar, cost in (
        ("Leather Armor", "leather_armor", "armor", "common", 5),
        ("Platemail", "platemail", "armor", "legendary", 11),
        ("Gloves of Power", "gloves_of_power", "accessory", "epic", 7),
    ):
        tip = ItemTooltip(name=name, category=cat_s, rarity=rar, is_bag=False, stamina_cost=0.0, has_craft=False)
        sc_ess, r_ess = score_ronan_offer(
            tip, cid, cost=cost, on_sale=False, round_num=10,
            unlocked_cells=42, weapons_count=1, empty_cells=4,
            board_item_ids=["spiked_shield", "banana", "wooden_sword"], gold=20,
        )
        assert "need_weapons_first" not in r_ess, f"{name} hit need_weapons_first: {r_ess}"
        assert sc_ess >= 12.0


def test_live_bypassed_placement_solution_validates_with_craft_pairs() -> None:
    from backpack_brawl_bot.models import PlacementSolution

    sol = PlacementSolution(
        status="LIVE_BYPASSED",
        placements=[],
        unplaced_instance_ids=[],
        objective_value=0.0,
        active_star_hits=0,
        craft_pairs=[("wooden_sword", "whetstone")],
        solve_ms=0.0,
    )
    assert sol.status == "LIVE_BYPASSED"
    assert sol.craft_pairs == [("wooden_sword", "whetstone")]


def test_ronan_v0924_rejects_late_chest_clutter_and_boots_as_stamina_sustain() -> None:
    from backpack_brawl_bot.models import load_catalog
    from backpack_brawl_bot.solver.ronan_strategy import score_ronan_offer
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    cat = load_catalog()
    # R16 Treasure Chest must be hard-rejected (-18), never sneaking through at +4.5
    chest = ItemTooltip(
        name="Treasure Chest", category="accessory", rarity="legendary", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    sc_chest, r_chest = score_ronan_offer(
        chest, "treasure_chest", cost=10, on_sale=False, round_num=16,
        unlocked_cells=48, weapons_count=3, empty_cells=2, gold=24, catalog=cat,
    )
    assert sc_chest <= -18.0 and "late_econ_trap" in r_chest

    # Off-class Mythic/Legendary traps must hard-reject even if OCR says category="weapon"
    for name in ("Emerald Scarab", "Bite Trap", "Discordant Harp", "Ancient Vessel", "Serpent's Tongue"):
        tip = ItemTooltip(
            name=name, category="weapon", rarity="mythic", is_bag=False, stamina_cost=0.0, has_craft=True
        )
        sc_off, _ = score_ronan_offer(
            tip, name.lower().replace(" ", "_"), cost=8, on_sale=False, round_num=14,
            unlocked_cells=48, weapons_count=2, empty_cells=3, gold=30, catalog=cat,
        )
        assert sc_off <= -20.0, f"{name} was not rejected: {sc_off}"

    # Leather Boots do NOT generate stamina: with 2 stamina weapons and 0 Bananas, a 3rd stamina weapon is capped!
    lance = ItemTooltip(
        name="Tournament Lance", category="weapon", rarity="rare", is_bag=False, stamina_cost=1.5, has_craft=True
    )
    sc_lance, r_lance = score_ronan_offer(
        lance, "tournament_lance", cost=7, on_sale=False, round_num=12,
        unlocked_cells=40, weapons_count=2, empty_cells=4,
        board_item_ids=["jagged_blade", "fanged_axe", "leather_boots", "steadfast_boots"],
        gold=20, catalog=cat,
    )
    assert sc_lance <= -14.0 and ("stamina_cap" in r_lance or "stamina_overdraft" in r_lance)


def test_enoch_sell_storage_sweep_sells_overflow_harvest_pumpkin() -> None:
    """Enoch sells excess Harvest Pumpkins clogging Storage once >=2 sit on board, but keeps them when <2."""
    from types import SimpleNamespace

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.models import GameState, GridState, ScreenState, load_catalog
    from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker, TrackedItem

    cal = _make_cal().scale_to(1600, 720)
    cat = load_catalog(include_unlocked=True)
    # Frame with one bright orange 2x1 Harvest Pumpkin blob in Storage strip (x=200..300, y=1450..1510)
    frame_with_pumpkin = np.full((1600, 720, 3), (24, 22, 20), dtype=np.uint8)
    frame_with_pumpkin[1450:1510, 200:310] = (30, 120, 220)
    frame_empty_storage = np.full((1600, 720, 3), (24, 22, 20), dtype=np.uint8)

    class _FakeOcr:
        def detect_boxes(self, _img: np.ndarray) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(text="Harvest Pumpkin", cx=300.0, cy=300.0),
                SimpleNamespace(text="Common", cx=300.0, cy=340.0),
            ]

    class _FakeRec:
        ocr_fn = _FakeOcr()

        def __init__(self) -> None:
            self.gold = 20

        def parse_hud_int(self, _img: np.ndarray, key: str) -> int | None:
            return self.gold if key == "gold" else None

    class _FakeCtrl:
        def __init__(self, rec: _FakeRec) -> None:
            self.rec = rec
            self.drags: list[tuple[int, int, int, int]] = []
            self.sold = False

        def click(self, _x: int, _y: int) -> None:
            return None

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 200) -> None:
            self.drags.append((x1, y1, x2, y2))
            self.sold = True
            self.rec.gold += 1

        def screencap(self) -> np.ndarray:
            return frame_empty_storage if self.sold else frame_with_pumpkin

    mask = [[True] * 9 for _ in range(6)]
    state = GameState(
        screen=ScreenState.SHOP,
        gold=20,
        round_num=5,
        grid=GridState(unlocked_mask=mask, placed_items=[]),
    )

    # Case 1: Only 1 Harvest Pumpkin on board -> keep Storage pumpkin (0 drags).
    rec1 = _FakeRec()
    ctrl1 = _FakeCtrl(rec1)
    tr1 = PersistentBoardTracker(unlocked_mask=mask, gold=20)
    tr1.placed_items = [TrackedItem(instance_id="p1", item_id="harvest_pumpkin", origin=Coord(row=2, col=4))]
    act1 = BackpackShopTurnAction(
        controller=ctrl1,  # type: ignore[arg-type]
        recognizer=rec1,  # type: ignore[arg-type]
        catalog=cat,
        calibration=cal,
        hero="enoch",
        tracker=tr1,
        settle_delay_s=0.01,
    )
    _, _, sold1 = act1._sell_storage_sweep(frame_with_pumpkin, state, cal, [])
    assert sold1 == 0 and len(ctrl1.drags) == 0

    # Case 2: 2 Harvest Pumpkins on board -> sell overflow Storage pumpkin cleanly!
    rec2 = _FakeRec()
    ctrl2 = _FakeCtrl(rec2)
    tr2 = PersistentBoardTracker(unlocked_mask=mask, gold=20)
    tr2.placed_items = [
        TrackedItem(instance_id="p1", item_id="harvest_pumpkin", origin=Coord(row=2, col=4)),
        TrackedItem(instance_id="p2", item_id="harvest_pumpkin", origin=Coord(row=3, col=4)),
    ]
    act2 = BackpackShopTurnAction(
        controller=ctrl2,  # type: ignore[arg-type]
        recognizer=rec2,  # type: ignore[arg-type]
        catalog=cat,
        calibration=cal,
        hero="enoch",
        tracker=tr2,
        settle_delay_s=0.01,
    )
    _, _, sold2 = act2._sell_storage_sweep(frame_with_pumpkin, state, cal, [])
    assert sold2 == 1 and len(ctrl2.drags) == 1
