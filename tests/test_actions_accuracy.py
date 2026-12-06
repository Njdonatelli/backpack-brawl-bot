"""Targeted accuracy unit tests for automation/actions.py and controller.py."""

from __future__ import annotations

import numpy as np

from backpack_brawl_bot.automation.actions import (
    BackpackShopTurnAction,
    _drag_offset_y,
    _find_storage_item_blobs,
    _rotate_tap_xy,
    _sell_drop_xy,
)
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.models import Coord, GameState, GridState, ScreenState, load_catalog
from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration


def test_height_aware_drag_offset_and_sell_drop_xy() -> None:
    cal_1080 = load_calibration()
    assert _drag_offset_y(cal_1080, 1) == 180
    assert _drag_offset_y(cal_1080, 2) == 240
    assert _drag_offset_y(cal_1080, 3) == 300

    sx, sy = _sell_drop_xy(cal_1080)
    assert sx == 540
    assert sy == int(2400 * 0.37) + 240

    cal_720 = cal_1080.scale_to(1600, 720)
    assert _drag_offset_y(cal_720, 1) == 120
    assert _drag_offset_y(cal_720, 2) == 160
    assert _drag_offset_y(cal_720, 3) == 200

    sx7, sy7 = _sell_drop_xy(cal_720)
    assert sx7 == 360
    assert sy7 == int(1600 * 0.37) + 160

    tx7, ty7 = _rotate_tap_xy(cal_720)
    assert 0 < tx7 < 720
    assert 0 < ty7 < 1600


def test_find_storage_item_blobs_masks_pill_and_tags_leather_bag() -> None:
    cal = load_calibration().scale_to(1600, 720)
    frame = np.full((1600, 720, 3), (38, 30, 25), dtype=np.uint8)

    # Bright pill inside the masked "Storage ▲" region (x=39%..61%, y<=86.8%) — must be ignored.
    frame[1352:1386, 290:430] = (220, 220, 220)

    # Dark reddish-brown 2x2 leather bag on bottom-left (BGR [22, 26, 62] -> HSV H~5, S~165, V~62).
    frame[1400:1555, 60:215] = (22, 26, 62)

    # Bright non-bag item on bottom-right (e.g. gold/green cactus/gem).
    frame[1450:1530, 560:640] = (40, 200, 180)

    blobs = _find_storage_item_blobs(frame, cal)
    assert len(blobs) == 2
    bag_blobs = [b for b in blobs if b["is_likely_bag"]]
    item_blobs = [b for b in blobs if not b["is_likely_bag"]]
    assert len(bag_blobs) == 1
    assert len(item_blobs) == 1
    assert 60 <= bag_blobs[0]["x"] <= 215
    assert 560 <= item_blobs[0]["x"] <= 640
    assert item_blobs[0]["est_height_cells"] == 1


def test_try_place_item_passes_in_bounds_rotate_tap_and_stops_when_gold_drops() -> None:
    cal_base = load_calibration()
    cal = cal_base.scale_to(1600, 720)
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _NoPlaceRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal_base, templates=TemplateLibrary(), catalog=catalog)
            self.gold_calls = 0

        def detect_occupied_cells(self, image: np.ndarray, unlocked_mask: list[list[bool]]) -> set[Coord]:
            del image, unlocked_mask
            return {Coord(row=2, col=4)}

        def parse_hud_int(self, image: np.ndarray, key: str) -> int | None:
            del image
            if key == "gold":
                self.gold_calls += 1
                return 3  # Dropped from before_gold=6 -> bought & bounced to Storage!
            return None

    # First verify rotation tap_x stays strictly inside 720px width when rotating on attempt 2.
    ctrl_rot = DryRunController(frames=[frame, frame, frame], resolution=(720, 1600))
    rec_rot = _NoPlaceRec()
    action_rot = BackpackShopTurnAction(
        recognizer=rec_rot,
        catalog=catalog,
        calibration=cal_base,
        controller=ctrl_rot,
        settle_delay_s=0.0,
        hero="ronan",
    )
    mask = [[False] * 9 for _ in range(6)]
    for r in (1, 2):
        for c in (2, 3, 4):
            mask[r][c] = True
    empty = [Coord(row=1, col=2), Coord(row=2, col=2), Coord(row=1, col=3), Coord(row=2, col=3)]
    action_rot._try_place_item(
        180, 400, cal, mask, empty, dy_off=160, before_frame=frame, is_2x2=False
    )
    rot_ops = [g for g in ctrl_rot.gesture_log if g["op"] == "drag_and_rotate"]
    assert rot_ops, "Expected a 90-degree rotation retry on attempt 2"
    assert 0 < rot_ops[0]["tap_x"] < 720

    # Now verify early stop on live mode when gold drops on attempt 1 (item bounced to Storage).
    ctrl_gold = DryRunController(frames=[frame, frame], resolution=(720, 1600))
    rec_gold = _NoPlaceRec()
    action_gold = BackpackShopTurnAction(
        recognizer=rec_gold,
        catalog=catalog,
        calibration=cal_base,
        controller=ctrl_gold,
        settle_delay_s=0.01,
        hero="ronan",
    )
    ok, after_f, _ = action_gold._try_place_item(
        180, 400, cal, mask, empty, dy_off=160, before_frame=frame, before_gold=6
    )
    assert not ok
    assert after_f is not None
    assert len(ctrl_gold.gesture_log) == 1


def test_rescue_storage_sweep_rotates_and_continues_after_bag_revert() -> None:
    cal_base = load_calibration()
    cal = cal_base.scale_to(1600, 720)
    catalog = load_catalog()

    # Two bright elongated 1x2 items in Storage: left item (same area, tie-broken left-first)
    # triggers bag-revert guard, right item succeeds on 90° rotation!
    frame_start = np.full((1600, 720, 3), (35, 30, 26), dtype=np.uint8)
    frame_start[1420:1560, 80:145] = (50, 210, 200)   # blob A (left, elongated 1x2)
    frame_start[1440:1500, 480:630] = (200, 190, 50)  # blob B (right, elongated 2x1)

    frame_done = np.full((1600, 720, 3), (35, 30, 26), dtype=np.uint8)
    frame_done[1420:1560, 80:145] = (50, 210, 200)    # blob A still skipped, blob B rescued!

    occ_sequence = [
        {Coord(row=2, col=4), Coord(row=2, col=5)},  # before blob A (len=2)
        {Coord(row=2, col=4)},                        # after blob A drag -> dropped (len=1 < 2 -> bag revert!)
        {Coord(row=2, col=4), Coord(row=2, col=5)},  # before blob B (len=2)
        {Coord(row=2, col=4), Coord(row=2, col=5)},  # blob B attempt 1 upright fails (len=2)
        {Coord(row=2, col=4), Coord(row=2, col=5), Coord(row=1, col=2)},  # blob B attempt 2 rotated succeeds! (len=3)
        {Coord(row=2, col=4), Coord(row=2, col=5), Coord(row=1, col=2)},  # loop check
    ]

    class _SeqRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal_base, templates=TemplateLibrary(), catalog=catalog)
            self.idx = 0

        def detect_occupied_cells(self, image: np.ndarray, unlocked_mask: list[list[bool]]) -> set[Coord]:
            del image, unlocked_mask
            res = occ_sequence[min(self.idx, len(occ_sequence) - 1)]
            self.idx += 1
            return set(res)

    ctrl = DryRunController(
        frames=[frame_start, frame_start, frame_start, frame_done, frame_done],
        resolution=(720, 1600),
    )
    action = BackpackShopTurnAction(
        recognizer=_SeqRec(),
        catalog=catalog,
        calibration=cal_base,
        controller=ctrl,
        settle_delay_s=0.0,
        hero="ronan",
    )
    mask = [[False] * 9 for _ in range(6)]
    for r in (1, 2):
        for c in (2, 3, 4, 5):
            mask[r][c] = True
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=3,
        gold=5,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask),
    )
    ops: list[dict[str, object]] = []
    action._rescue_storage_sweep(frame_start, state, cal, dy_off=160, executed_ops=ops)

    kinds = [op["kind"] for op in ops]
    assert "revert_storage_bag" in kinds
    assert any(op.get("rotated") for op in ops), "Expected rotation retry after upright failure"
    rot_gestures = [g for g in ctrl.gesture_log if g["op"] == "drag_and_rotate"]
    assert rot_gestures and 0 < rot_gestures[0]["tap_x"] < 720


def test_ronan_live_start_and_trust_live_mask_sync() -> None:
    from backpack_brawl_bot.state import PersistentBoardTracker

    catalog = load_catalog()
    tracker = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    assert tracker.unlocked_cell_count() == 10
    # Locked stone rows 1 and 4 must NOT be phantom-unlocked on live start.
    assert not tracker.unlocked_mask[1][3]
    assert not tracker.unlocked_mask[4][3]

    # Mid-match resume with 22 real unlocked cells (including top-left 2x2 at 0..1, 1..2):
    live_mask = [[False] * 9 for _ in range(6)]
    for r in (0, 1):
        for c in (1, 2, 7, 8):
            live_mask[r][c] = True
    for r in (2, 3):
        for c in range(2, 9):
            live_mask[r][c] = True
    tracker.reconcile_observation(
        GridState(rows=6, cols=9, unlocked_mask=live_mask),
        catalog=catalog,
        trust_live_mask=True,
    )
    assert tracker.unlocked_cell_count() == 22
    assert tracker.unlocked_mask[0][1] and tracker.unlocked_mask[1][2]
    assert not tracker.unlocked_mask[1][4] and not tracker.unlocked_mask[4][4]

    # Occluded tooltip frame (<10 cells) must NOT overwrite the synced 22-cell mask.
    occluded = [[False] * 9 for _ in range(6)]
    occluded[2][4] = True
    tracker.reconcile_observation(
        GridState(rows=6, cols=9, unlocked_mask=occluded),
        catalog=catalog,
        trust_live_mask=True,
    )
    assert tracker.unlocked_cell_count() == 22


def test_live_cpsat_repack_skips_visually_occupied_destination() -> None:
    from backpack_brawl_bot.models import PlacedItem, PlacementSolution
    from backpack_brawl_bot.solver import PlacementSolver, ShopPolicy

    cal_base = load_calibration()
    catalog = load_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _CollidingRec(BoardRecognizer):
        def detect_occupied_cells(self, image: np.ndarray, unlocked_mask: list[list[bool]]) -> set[Coord]:
            del image, unlocked_mask
            # Both (2, 2) [src] and (2, 4) [dst] are visually occupied on the live board!
            return {Coord(row=2, col=2), Coord(row=2, col=4)}

        def detect_unlocked_mask(self, image: np.ndarray) -> list[list[bool]]:
            del image
            m = [[False] * 9 for _ in range(6)]
            for r in (2, 3):
                for c in range(2, 7):
                    m[r][c] = True
            return m

    class _NoopPolicy(ShopPolicy):
        def choose_actions(self, state: GameState, catalog_arg: object, **kwargs: object) -> list[object]:
            del state, catalog_arg, kwargs
            return []

    class _MoveOntoOccupiedSolver(PlacementSolver):
        def solve(self, grid: GridState, catalog_arg: object, **kwargs: object) -> PlacementSolution:
            del grid, catalog_arg, kwargs
            # Propose moving cactus from (2, 2) onto visually occupied (2, 4) with +5 stars!
            return PlacementSolution(
                status="OPTIMAL",
                objective_value=99.0,
                placements=[
                    PlacedItem(
                        instance_id="cactus_1",
                        item_id="cactus",
                        origin=Coord(row=2, col=4),
                        rotation=0,
                    )
                ],
                unplaced_instance_ids=[],
                active_star_hits=5,
                craft_pairs=[("cactus_1", "wooden_sword_1")],
                solve_ms=1.0,
            )

    ctrl = DryRunController(frames=[frame, frame, frame], resolution=(720, 1600))
    mask = [[False] * 9 for _ in range(6)]
    for r in (2, 3):
        for c in range(2, 7):
            mask[r][c] = True
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=2,
        gold=0,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=mask,
            placed_items=[
                PlacedItem(instance_id="cactus_1", item_id="cactus", origin=Coord(row=2, col=2), rotation=0)
            ],
        ),
    )
    action = BackpackShopTurnAction(
        recognizer=_CollidingRec(cal=cal_base, templates=TemplateLibrary(), catalog=catalog),
        catalog=catalog,
        calibration=cal_base,
        controller=ctrl,
        solver=_MoveOntoOccupiedSolver(),
        shop_policy=_NoopPolicy(),
        settle_delay_s=0.0,
        hero="ronan",
    )
    action.execute_turn(state, frame_shape=(1600, 720), allow_unknown_buys=False, initial_frame=frame)
    drag_ops = [g for g in ctrl.gesture_log if g["op"] in ("drag", "drag_and_rotate")]
    assert not drag_ops, f"Expected colliding live CP-SAT move to be skipped, got {drag_ops}"


def test_l_shape_bbox_center_matches_unity_pivot_without_centroid_drift() -> None:
    from backpack_brawl_bot.automation.board_geometry import _cell_center, _cells_bbox_center

    cal = load_calibration().scale_to(1600, 720)
    # 3-cell L-shape occupying (2,4), (3,4), (3,5) inside a 2x2 bbox (rows 2..3, cols 4..5)
    l_cells = (Coord(row=2, col=4), Coord(row=3, col=4), Coord(row=3, col=5))
    cx, cy = _cells_bbox_center(cal, l_cells)
    p_tl = _cell_center(cal, Coord(row=2, col=4))
    p_br = _cell_center(cal, Coord(row=3, col=5))
    assert cx == round((p_tl[0] + p_br[0]) / 2)
    assert cy == round((p_tl[1] + p_br[1]) / 2)


def test_verified_occupied_cells_protects_thin_handles_without_ghost_blocking() -> None:
    from backpack_brawl_bot.automation.board_geometry import _verified_occupied_cells
    from backpack_brawl_bot.models import PlacedItem

    catalog = load_catalog()
    mask = [[False] * 9 for _ in range(6)]
    for r in range(1, 5):
        for c in range(2, 7):
            mask[r][c] = True

    # Seated wooden_sword (1x2 at rows 2..3, col 4): vision only sees top cell (2,4), misses thin handle (3,4)
    seated = PlacedItem(instance_id="sw1", item_id="wooden_sword", origin=Coord(row=2, col=4), rotation=0)
    # Stale ghost item at col 2: vision sees NONE of its cells -> must NOT be added
    ghost = PlacedItem(instance_id="sw2", item_id="wooden_sword", origin=Coord(row=2, col=2), rotation=0)

    merged = _verified_occupied_cells(
        {Coord(row=2, col=4)},
        [seated, ghost],
        catalog,
        mask,
    )
    assert Coord(row=2, col=4) in merged
    assert Coord(row=3, col=4) in merged, "Expected thin handle of confirmed seated weapon to be protected"
    assert Coord(row=2, col=2) not in merged, "Stale ghost item must not block empty cells"
    assert Coord(row=3, col=2) not in merged


def test_bag_candidate_plans_selects_exact_rotation_for_horizontal_1x3_pocket() -> None:
    from backpack_brawl_bot.automation.board_geometry import _bag_candidate_plans

    cal = load_calibration().scale_to(1600, 720)
    mask = [[True] * 9 for _ in range(6)]
    # Carve ONLY a horizontal 3x1 locked strip at row 1, cols 4..6 adjacent to unlocked cells
    for c in (4, 5, 6):
        mask[1][c] = False

    plans = _bag_candidate_plans(cal, mask, min_w=1, min_h=3)
    assert len(plans) == 1
    _xy, rot_steps, target_cells = plans[0]
    assert rot_steps == 1, "Vertical 1x3 bag must rotate 90° for horizontal 3x1 locked pocket"
    assert set(target_cells) == {Coord(row=1, col=4), Coord(row=1, col=5), Coord(row=1, col=6)}


def test_try_place_item_pre_filters_occupied_targets_and_reverts_net_knockout() -> None:
    from backpack_brawl_bot.models import PlacedItem

    cal_base = load_calibration()
    cal = cal_base.scale_to(1600, 720)
    catalog = load_catalog()
    frame = np.full((1600, 720, 3), (35, 30, 26), dtype=np.uint8)

    mask = [[False] * 9 for _ in range(6)]
    for r in (2, 3):
        for c in (2, 3, 4, 5, 6):
            mask[r][c] = True
    empty = [Coord(row=2, col=2), Coord(row=3, col=2)]

    # 1. Pre-drop filter rejects target_cells that overlap visually occupied (2,4)
    class _StaticRec(BoardRecognizer):
        def detect_occupied_cells(self, image: np.ndarray, unlocked_mask: list[list[bool]]) -> set[Coord]:
            del image, unlocked_mask
            return {Coord(row=2, col=4), Coord(row=3, col=4)}

    ctrl_pre = DryRunController(frames=[frame], resolution=(720, 1600))
    act_pre = BackpackShopTurnAction(
        recognizer=_StaticRec(cal=cal_base, templates=TemplateLibrary(), catalog=catalog),
        catalog=catalog,
        calibration=cal_base,
        controller=ctrl_pre,
        settle_delay_s=0.01,
        hero="ronan",
    )
    ok_pre, _, _ = act_pre._try_place_item(
        180,
        400,
        cal,
        mask,
        empty,
        dy_off=160,
        before_frame=frame,
        preferred_targets=[((360, 1000), 0)],
        target_cells_list=[(Coord(row=2, col=4),)],
        placed_items=[PlacedItem(instance_id="sw1", item_id="wooden_sword", origin=Coord(row=2, col=4), rotation=0)],
    )
    assert not ok_pre
    assert not ctrl_pre.gesture_log, "Pre-drop knock-out filter must prevent dragging onto occupied cell"

    # 2. Post-drop knock-out revert: if dropping a 1x1 knocks out a 2x2 shield (net occupied drops 4 -> 1),
    # _try_place_item must reject (False) AND pull the misplaced item back to Storage!
    occ_seq = [
        {Coord(row=2, col=4), Coord(row=2, col=5), Coord(row=3, col=4), Coord(row=3, col=5)},  # before (4)
        {Coord(row=2, col=2)},  # after drop: 4-cell shield knocked out, only 1 cell left!
    ]

    class _KnockoutRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal_base, templates=TemplateLibrary(), catalog=catalog)
            self.idx = 0

        def detect_occupied_cells(self, image: np.ndarray, unlocked_mask: list[list[bool]]) -> set[Coord]:
            del image, unlocked_mask
            res = occ_seq[min(self.idx, len(occ_seq) - 1)]
            self.idx += 1
            return set(res)

    ctrl_ko = DryRunController(frames=[frame, frame], resolution=(720, 1600))
    act_ko = BackpackShopTurnAction(
        recognizer=_KnockoutRec(),
        catalog=catalog,
        calibration=cal_base,
        controller=ctrl_ko,
        settle_delay_s=0.01,
        hero="ronan",
    )
    ok_ko, after_ko, _ = act_ko._try_place_item(
        180,
        400,
        cal,
        mask,
        empty,
        dy_off=160,
        before_frame=frame,
        preferred_targets=[((220, 1000), 0)],
        target_cells_list=[(Coord(row=2, col=2),)],
    )
    assert not ok_ko
    assert after_ko is not None
    assert act_ko._last_placement_knocked_out is True
    assert len(ctrl_ko.gesture_log) == 2, "Expected 1 placement drag + 1 revert-to-Storage drag"
    assert ctrl_ko.gesture_log[1]["y2"] > 1400, "Second gesture must revert misplaced item to Storage"


def test_storage_rescue_tolerates_1cell_shimmer_when_board_grows_and_reverts_real_1x1_knockout() -> None:
    cal_base = load_calibration()
    cal = cal_base.scale_to(1600, 720)
    catalog = load_catalog()

    frame_with_blob = np.full((1600, 720, 3), (35, 30, 26), dtype=np.uint8)
    frame_with_blob[1420:1540, 200:265] = (50, 210, 200)  # 1x2 item in Storage
    frame_empty_st = np.full((1600, 720, 3), (35, 30, 26), dtype=np.uint8)

    mask = [[False] * 9 for _ in range(6)]
    for r in (1, 2, 3):
        for c in (2, 3, 4, 5):
            mask[r][c] = True

    # Case 1: Clean 1x2 rescue lands on (1,2),(2,2) while 1 distant cell (3,5) shimmers off ->
    # after_occ (4) > before_occ (3) and after_st_cnt (0) <= before_st_cnt (1): MUST NOT revert!
    occ_shimmer = [
        {Coord(row=2, col=4), Coord(row=2, col=5), Coord(row=3, col=5)},  # before (3)
        {Coord(row=2, col=4), Coord(row=2, col=5), Coord(row=1, col=2), Coord(row=2, col=2)},  # after (4, 1 shimmer)
    ]

    class _ShimmerRec(BoardRecognizer):
        def __init__(self, seq: list[set[Coord]]) -> None:
            super().__init__(cal=cal_base, templates=TemplateLibrary(), catalog=catalog)
            self.seq = seq
            self.idx = 0

        def detect_occupied_cells(self, image: np.ndarray, unlocked_mask: list[list[bool]]) -> set[Coord]:
            del image, unlocked_mask
            res = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            return set(res)

    ctrl1 = DryRunController(frames=[frame_empty_st, frame_empty_st], resolution=(720, 1600))
    act1 = BackpackShopTurnAction(
        recognizer=_ShimmerRec(occ_shimmer),
        catalog=catalog,
        calibration=cal_base,
        controller=ctrl1,
        settle_delay_s=0.01,
        hero="ronan",
    )
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=5,
        gold=5,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask),
    )
    ops1: list[dict[str, object]] = []
    act1._rescue_storage_sweep(frame_with_blob, state, cal, dy_off=160, executed_ops=ops1)
    assert "revert_storage_bag" not in [op["kind"] for op in ops1]
    assert any(op["kind"] == "rescue_storage" for op in ops1)

    # Case 2: Real 1x1-for-1x1 knock-out (after_occ == before_occ == 3, 1 displaced) -> MUST revert!
    occ_swap = [
        {Coord(row=2, col=4), Coord(row=2, col=5), Coord(row=3, col=5)},  # before (3)
        {Coord(row=2, col=4), Coord(row=2, col=5), Coord(row=1, col=2)},  # after (3, swapped out (3,5))
    ]
    ctrl2 = DryRunController(frames=[frame_with_blob, frame_with_blob], resolution=(720, 1600))
    act2 = BackpackShopTurnAction(
        recognizer=_ShimmerRec(occ_swap),
        catalog=catalog,
        calibration=cal_base,
        controller=ctrl2,
        settle_delay_s=0.01,
        hero="ronan",
    )
    ops2: list[dict[str, object]] = []
    act2._rescue_storage_sweep(frame_with_blob, state, cal, dy_off=160, executed_ops=ops2)
    assert "revert_storage_bag" in [op["kind"] for op in ops2]


def test_runner_detects_implicit_match_reset_when_unlocked_cells_collapse(tmp_path: Any) -> None:
    import json
    from pathlib import Path

    from backpack_brawl_bot.automation.runner import BotRunner

    cal = load_calibration()
    catalog = load_catalog()
    frame_36 = np.full((1600, 720, 3), 36, dtype=np.uint8)
    frame_16 = np.full((1600, 720, 3), 16, dtype=np.uint8)

    # 3 turns at 36 unlocked cells, then turn 4 suddenly drops to 16 unlocked cells (fresh Match 2 R1!)
    mask_36 = [[False] * 9 for _ in range(6)]
    for r in range(4):
        for c in range(9):
            mask_36[r][c] = True
    mask_16 = [[False] * 9 for _ in range(6)]
    for r in (2, 3):
        for c in range(1, 9):
            mask_16[r][c] = True

    class _CollapseRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=catalog)

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.SHOP, 0.99

        def detect_unlocked_mask(self, image: np.ndarray) -> list[list[bool]]:
            use_16 = int(image[0, 0, 0]) == 16
            return [list(r) for r in (mask_16 if use_16 else mask_36)]

        def detect_occupied_cells(self, image: np.ndarray, unlocked_mask: list[list[bool]]) -> set[Coord]:
            del image, unlocked_mask
            return {Coord(row=2, col=4)}

        def detect_live_shop_offers(self, image: np.ndarray) -> list[object]:
            del image
            return []

    frames = [frame_36.copy() for _ in range(9)] + [frame_16.copy() for _ in range(15)]
    ctrl = DryRunController(frames=frames, resolution=(720, 1600))
    runner = BotRunner(
        recognizer=_CollapseRec(),
        catalog=catalog,
        calibration=cal,
        runs_dir=tmp_path,
    )
    rep = runner.run_live(
        controller=ctrl,
        max_matches=2,
        max_turns=5,
        poll_delay_s=0.0,
        collect_rewards=False,
        daily_revenue=False,
        reassess_every_matches=0,
        reassess_every_turns=0,
    )
    events = [json.loads(line) for line in Path(rep.log_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    reset_events = [e for e in events if e.get("event") == "implicit_match_reset"]
    assert reset_events, "Expected implicit_match_reset when unlocked cells collapsed 36 -> 16"
    assert reset_events[0]["prev_unlocked"] == 36
    assert reset_events[0]["cur_unlocked"] == 16
    shop_rounds = [e["round_num"] for e in events if "unlocked_cells" in e]
    assert 1 in shop_rounds[3:], f"Expected round_num to reset to 1 after collapse, got {shop_rounds}"




