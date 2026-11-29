"""MaaFramework CustomRecognition and CustomAction implementations."""

from __future__ import annotations

import json
import time
from typing import Any

from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from backpack_brawl_bot.automation.controller import DeviceController
from backpack_brawl_bot.models import (
    Catalog,
    Coord,
    GameState,
    GridState,
    ItemDef,
    MoveOp,
    PlacedItem,
    Rotation,
    ScreenState,
)
from backpack_brawl_bot.solver import PlacementSolver, ShopPolicy, build_move_plan
from backpack_brawl_bot.vision import BoardRecognizer, CalibrationConfig


def _recognize_game_state(recognizer: BoardRecognizer, image: Any) -> GameState:
    """Assemble a full GameState from BoardRecognizer sub-parsers."""
    screen, _ = recognizer.classify_screen(image)
    hud = recognizer.parse_hud(image)
    return GameState(
        screen=screen,
        round_num=hud.get("round"),
        gold=hud.get("gold"),
        lives=hud.get("lives"),
        trophies=hud.get("trophies"),
        grid=recognizer.parse_grid(image),
        shop_offers=recognizer.parse_shop(image),
    )


def _cell_center(calibration: CalibrationConfig, cell: Coord) -> tuple[int, int]:
    """Convert a board (row, col) coordinate to pixel (x, y) center."""
    return calibration.cell_center(cell.row, cell.col)


def _footprint_center(
    calibration: CalibrationConfig,
    origin: Coord,
    item_def: ItemDef | None,
    rotation: Rotation = 0,
) -> tuple[int, int]:
    """Return the geometric pixel center of an item's occupied cells."""
    if item_def is None:
        return _cell_center(calibration, origin)
    cells = PlacedItem(
        instance_id="_tmp", item_id=item_def.id, origin=origin, rotation=rotation
    ).occupied_cells(item_def)
    pts = [_cell_center(calibration, c) for c in cells]
    return round(sum(p[0] for p in pts) / len(pts)), round(sum(p[1] for p in pts) / len(pts))


def _storage_center(calibration: CalibrationConfig, index: int = 0) -> tuple[int, int]:
    """Return pixel center of a storage slot."""
    if calibration.storage_slots:
        roi = calibration.storage_slots[index % len(calibration.storage_slots)]
        return roi.x + roi.width // 2, roi.y + roi.height // 2
    return calibration.board_grid.x + 80, calibration.board_grid.y - 120


def _shop_center(calibration: CalibrationConfig, slot_index: int) -> tuple[int, int]:
    """Return pixel center of a shop slot."""
    if calibration.shop_slots and 0 <= slot_index < len(calibration.shop_slots):
        roi = calibration.shop_slots[slot_index]
        return roi.x + roi.width // 2, roi.y + roi.height // 2
    return 200 + slot_index * 160, 1900


def _button_center(calibration: CalibrationConfig, name: str) -> tuple[int, int] | None:
    """Return pixel center of a named calibration button, or None if missing."""
    roi = calibration.buttons.get(name)
    if roi is None:
        return None
    return roi.x + roi.width // 2, roi.y + roi.height // 2


def _find_bag_target_xy(
    cal: CalibrationConfig, unlocked_mask: list[list[bool]]
) -> tuple[int, int] | None:
    """Find the geometric center of a locked 2x2 block (or 1x1 cell) adjacent to unlocked cells."""
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    best: tuple[int, tuple[int, int]] | None = None
    for r in range(rows):
        for c in range(cols):
            if unlocked_mask[r][c]:
                continue
            adj_unlocked = any(
                0 <= r + dr < rows and 0 <= c + dc < cols and unlocked_mask[r + dr][c + dc]
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
            if not adj_unlocked:
                continue
            block_2x2 = (
                r + 1 < rows
                and c + 1 < cols
                and not unlocked_mask[r + 1][c]
                and not unlocked_mask[r][c + 1]
                and not unlocked_mask[r + 1][c + 1]
            )
            if block_2x2:
                pts = [
                    _cell_center(cal, Coord(row=r, col=c)),
                    _cell_center(cal, Coord(row=r + 1, col=c)),
                    _cell_center(cal, Coord(row=r, col=c + 1)),
                    _cell_center(cal, Coord(row=r + 1, col=c + 1)),
                ]
                xy = (round(sum(p[0] for p in pts) / 4), round(sum(p[1] for p in pts) / 4))
                return xy
            if best is None:
                best = (1, _cell_center(cal, Coord(row=r, col=c)))
    return best[1] if best is not None else None


def _find_item_origin(
    unlocked_mask: list[list[bool]],
    occupied: set[Coord],
    item_def: ItemDef,
    rotation: Rotation = 0,
) -> Coord | None:
    """Find an unlocked, unoccupied origin where `item_def` fits completely."""
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    for r in range(rows):
        for c in range(cols):
            origin = Coord(row=r, col=c)
            cells = PlacedItem(
                instance_id="_tmp", item_id=item_def.id, origin=origin, rotation=rotation
            ).occupied_cells(item_def)
            if all(
                0 <= cell.row < rows
                and 0 <= cell.col < cols
                and unlocked_mask[cell.row][cell.col]
                and cell not in occupied
                for cell in cells
            ):
                return origin
    return None


def _best_generic_target_xy(
    cal: CalibrationConfig,
    unlocked_mask: list[list[bool]],
    empty_cells: list[Coord],
) -> tuple[int, int]:
    """Return vertical-pair midpoint if available, else first empty cell center."""
    c0 = empty_cells[0]
    rows = len(unlocked_mask)
    if c0.row + 1 < rows and Coord(row=c0.row + 1, col=c0.col) in empty_cells:
        p1 = _cell_center(cal, c0)
        p2 = _cell_center(cal, Coord(row=c0.row + 1, col=c0.col))
        return (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
    return _cell_center(cal, c0)


def _find_empty_unlocked_cells(
    unlocked_mask: list[list[bool]],
    occupied: set[Coord],
) -> list[Coord]:
    """Return empty unlocked cells, prioritizing cells with a vertical empty neighbor."""
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    tall_first: list[Coord] = []
    singles: list[Coord] = []
    for r in range(rows):
        for c in range(cols):
            coord = Coord(row=r, col=c)
            if not unlocked_mask[r][c] or coord in occupied:
                continue
            below = Coord(row=r + 1, col=c)
            if r + 1 < rows and unlocked_mask[r + 1][c] and below not in occupied:
                tall_first.append(coord)
            else:
                singles.append(coord)
    return tall_first + singles


class BackpackStateRecognition(CustomRecognition):
    """CustomRecognition that classifies the current Backpack Brawl screen state."""

    def __init__(self, recognizer: BoardRecognizer) -> None:
        super().__init__()
        self._recognizer = recognizer

    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult | None:
        """Analyze screenshot and match optional expected_screen parameter."""
        del context
        params: dict[str, Any] = {}
        if argv.custom_recognition_param:
            try:
                params = json.loads(argv.custom_recognition_param)
            except json.JSONDecodeError:
                params = {}

        state = _recognize_game_state(self._recognizer, argv.image)
        expected = params.get("expected_screen")
        if expected is not None and state.screen.value != expected:
            return None

        h, w = argv.image.shape[:2]
        return CustomRecognition.AnalyzeResult(
            box=(0, 0, w, h),
            detail={
                "screen": state.screen.value,
                "round_num": state.round_num,
                "gold": state.gold,
                "lives": state.lives,
                "trophies": state.trophies,
            },
        )


class BackpackShopTurnAction(CustomAction):
    """CustomAction that runs vision -> shop policy -> CP-SAT solver -> gestures."""

    def __init__(
        self,
        recognizer: BoardRecognizer,
        catalog: Catalog,
        calibration: CalibrationConfig,
        controller: DeviceController,
        shop_policy: ShopPolicy | None = None,
        solver: PlacementSolver | None = None,
        max_shop_steps: int = 8,
        settle_delay_s: float = 0.0,
    ) -> None:
        super().__init__()
        self._recognizer = recognizer
        self._catalog = catalog
        self._calibration = calibration
        self._controller = controller
        self._shop_policy = shop_policy or ShopPolicy()
        self._solver = solver or PlacementSolver()
        self._max_shop_steps = max_shop_steps
        self._settle_delay_s = settle_delay_s
        self.last_turn_summary: dict[str, Any] | None = None

    def _free_storage_or_board_xy(
        self,
        state: GameState,
        cal: CalibrationConfig | None = None,
    ) -> tuple[int, int]:
        """Return pixel (x, y) of the first free storage slot, or first free unlocked cell."""
        active_cal = cal or self._calibration
        n_storage = len(active_cal.storage_slots)
        used = len(state.grid.storage_items)
        if n_storage > 0 and used < n_storage:
            return _storage_center(active_cal, used)

        occupied: set[Coord] = set()
        for p in state.grid.placed_items:
            if p.item_id in self._catalog.items:
                occupied.update(p.occupied_cells(self._catalog.get_item(p.item_id)))
            else:
                occupied.add(p.origin)
        for r, row_mask in enumerate(state.grid.unlocked_mask):
            for c, is_unlocked in enumerate(row_mask):
                coord = Coord(row=r, col=c)
                if is_unlocked and coord not in occupied:
                    return _cell_center(active_cal, coord)
        return _storage_center(active_cal, 0)

    def execute_turn(
        self,
        state: GameState,
        frame_shape: tuple[int, int] | None = None,
        allow_unknown_buys: bool = True,
        initial_frame: Any = None,
    ) -> dict[str, Any]:
        """Plan and execute an iterative shop turn for the given GameState."""
        cal = (
            self._calibration.scale_to(frame_shape[0], frame_shape[1])
            if frame_shape is not None
            else self._calibration
        )
        current_state = state
        last_frame: Any = initial_frame
        executed_ops: list[dict[str, Any]] = []
        buys = 0
        rerolls = 0
        tried_slots: set[int] = set()

        # Handle in-shop Boon / Relic choice ("Choose a Boon" / "Choose a Relic").
        dy_off = round(120 * cal.resolution.height / 2400)
        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        if last_frame is not None and detect_boxes is not None:
            fh_top = int(last_frame.shape[0] * 0.5)
            top_boxes = detect_boxes(last_frame[:fh_top, :])
            top_joined = " ".join(b.text.lower() for b in top_boxes)
            if "relic" in top_joined:
                fw_f, fh_f = int(last_frame.shape[1]), int(last_frame.shape[0])
                occ_r = (
                    self._recognizer.detect_occupied_cells(
                        last_frame, current_state.grid.unlocked_mask
                    )
                    if hasattr(self._recognizer, "detect_occupied_cells")
                    else set()
                )
                empty_r = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_r)
                if empty_r:
                    dx_r, dy_r = _best_generic_target_xy(
                        cal, current_state.grid.unlocked_mask, empty_r
                    )
                    self._controller.drag(
                        int(fw_f * 0.25), int(fh_f * 0.315), dx_r, dy_r + dy_off, duration_ms=550
                    )
                    executed_ops.append({"kind": "choose_relic"})
                    if self._settle_delay_s > 0:
                        time.sleep(1.0)
                    last_frame = self._controller.screencap()
                    refreshed = _recognize_game_state(self._recognizer, last_frame)
                    if refreshed.screen == ScreenState.SHOP:
                        current_state = refreshed
            elif any("boon" in b.text.lower() or b.text.strip().lower() == "choose" for b in top_boxes):
                choose_btn = next(
                    (b for b in top_boxes if b.text.strip().lower() == "choose"), None
                )
                if choose_btn is not None:
                    self._controller.click(choose_btn.cx, choose_btn.cy)
                    executed_ops.append({"kind": "choose_boon"})
                    if self._settle_delay_s > 0:
                        time.sleep(0.8)
                    last_frame = self._controller.screencap()
                    refreshed = _recognize_game_state(self._recognizer, last_frame)
                    if refreshed.screen == ScreenState.SHOP:
                        current_state = refreshed

        # Rescue items sitting in Storage onto empty unlocked board cells before shopping.
        if last_frame is not None and cal.storage_slots:
            for s_idx, s_roi in enumerate(cal.storage_slots):
                if hasattr(self._recognizer, "detect_occupied_cells"):
                    occ_now = self._recognizer.detect_occupied_cells(
                        last_frame, current_state.grid.unlocked_mask
                    )
                else:
                    occ_now = set()
                empty_now = _find_empty_unlocked_cells(
                    current_state.grid.unlocked_mask, occ_now
                )
                if not empty_now:
                    break
                mx, my = max(2, int(s_roi.width * 0.2)), max(2, int(s_roi.height * 0.2))
                scrop = last_frame[
                    s_roi.y + my : s_roi.y + s_roi.height - my,
                    s_roi.x + mx : s_roi.x + s_roi.width - mx,
                ]
                if scrop.size == 0 or float(scrop.std()) < 18.0:
                    continue
                sx, sy = _storage_center(cal, s_idx)
                dx, dy = _best_generic_target_xy(
                    cal, current_state.grid.unlocked_mask, empty_now
                )
                self._controller.drag(sx, sy, dx, dy + dy_off, duration_ms=450)
                executed_ops.append({"kind": "rescue_storage", "slot_index": s_idx})
                if self._settle_delay_s > 0:
                    time.sleep(self._settle_delay_s)
                last_frame = self._controller.screencap()
                refreshed = _recognize_game_state(self._recognizer, last_frame)
                if refreshed.screen == ScreenState.SHOP:
                    current_state = refreshed

        for _ in range(self._max_shop_steps):
            if last_frame is not None and hasattr(self._recognizer, "detect_occupied_cells"):
                occupied = self._recognizer.detect_occupied_cells(
                    last_frame, current_state.grid.unlocked_mask
                )
            else:
                occupied = set()
                for p in current_state.grid.placed_items:
                    if p.item_id in self._catalog.items:
                        occupied.update(p.occupied_cells(self._catalog.get_item(p.item_id)))
                    else:
                        occupied.add(p.origin)

            empty_cells = _find_empty_unlocked_cells(
                current_state.grid.unlocked_mask, occupied
            )
            gold = current_state.gold if current_state.gold is not None else 0

            # Priority 1: Buy affordable known bag onto locked stone cell adjacent to unlocked area.
            bag_offer = next(
                (
                    o
                    for o in current_state.shop_offers
                    if o.slot_index not in tried_slots
                    and o.item_id in self._catalog.items
                    and self._catalog.get_item(o.item_id).is_bag
                    and (o.cost if o.cost is not None else self._catalog.get_item(o.item_id).cost)
                    <= gold
                ),
                None,
            )
            bag_target_xy = _find_bag_target_xy(cal, current_state.grid.unlocked_mask)
            did_shop_op = False

            if bag_offer is not None and bag_target_xy is not None:
                sx, sy = bag_offer.drag_xy or _shop_center(cal, bag_offer.slot_index)
                dx, dy = bag_target_xy
                self._controller.drag(sx, sy, dx, dy, duration_ms=450)
                executed_ops.append(
                    {"kind": "buy_bag", "slot_index": bag_offer.slot_index, "item_id": bag_offer.item_id}
                )
                buys += 1
                tried_slots.add(bag_offer.slot_index)
                cost = (
                    bag_offer.cost
                    if bag_offer.cost is not None
                    else self._catalog.get_item(bag_offer.item_id or "").cost
                )
                if current_state.gold is not None:
                    current_state.gold = max(0, current_state.gold - cost)
                did_shop_op = True

            if not did_shop_op:
                shop_actions = self._shop_policy.choose_actions(current_state, self._catalog)
                buy_actions = [
                    a
                    for a in shop_actions
                    if a.op.kind == "buy"
                    and a.op.slot_index is not None
                    and a.op.slot_index not in tried_slots
                ]
                if buy_actions:
                    op = buy_actions[0].op
                    offer = next(
                        (o for o in current_state.shop_offers if o.slot_index == op.slot_index),
                        None,
                    )
                    sx, sy = (
                        offer.drag_xy
                        if offer is not None and offer.drag_xy is not None
                        else _shop_center(cal, op.slot_index or 0)
                    )
                    item_def = (
                        self._catalog.get_item(op.item_id)
                        if op.item_id is not None and op.item_id in self._catalog.items
                        else None
                    )
                    fit_origin = (
                        _find_item_origin(
                            current_state.grid.unlocked_mask, occupied, item_def, rotation=0
                        )
                        if item_def is not None
                        else None
                    )
                    if fit_origin is not None and item_def is not None:
                        dx, dy = _footprint_center(cal, fit_origin, item_def, rotation=0)
                    elif empty_cells:
                        dx, dy = _best_generic_target_xy(
                            cal, current_state.grid.unlocked_mask, empty_cells
                        )
                    else:
                        dx, dy = self._free_storage_or_board_xy(current_state, cal)
                    self._controller.drag(sx, sy, dx, dy + dy_off, duration_ms=450)
                    executed_ops.append(
                        {"kind": "buy", "slot_index": op.slot_index, "item_id": op.item_id}
                    )
                    buys += 1
                    tried_slots.add(op.slot_index or 0)
                    if op.item_id is not None and not empty_cells:
                        current_state.grid.storage_items.append(op.item_id)
                    if current_state.gold is not None and op.item_id in self._catalog.items:
                        current_state.gold = max(
                            0, current_state.gold - self._catalog.get_item(op.item_id).cost
                        )
                    did_shop_op = True

            if not did_shop_op and allow_unknown_buys and empty_cells:
                generic_offers = [
                    o
                    for o in current_state.shop_offers
                    if o.slot_index not in tried_slots
                    and o.drag_xy is not None
                    and o.cost is not None
                    and o.cost <= gold
                ]
                generic_offers.sort(key=lambda o: (not o.on_sale, o.cost or 99))
                if generic_offers:
                    go = generic_offers[0]
                    sx, sy = go.drag_xy  # type: ignore[misc]
                    dx, dy = _best_generic_target_xy(
                        cal, current_state.grid.unlocked_mask, empty_cells
                    )
                    self._controller.drag(sx, sy, dx, dy + dy_off, duration_ms=450)
                    executed_ops.append(
                        {"kind": "buy_generic", "slot_index": go.slot_index, "cost": go.cost}
                    )
                    buys += 1
                    tried_slots.add(go.slot_index)
                    if current_state.gold is not None and go.cost is not None:
                        current_state.gold = max(0, current_state.gold - go.cost)
                    did_shop_op = True

            if not did_shop_op:
                if gold >= 4 and len(empty_cells) >= 2 and rerolls < 2:
                    btn = _button_center(cal, "reroll")
                    if btn is None:
                        break
                    self._controller.click(*btn)
                    executed_ops.append({"kind": "reroll"})
                    rerolls += 1
                    tried_slots.clear()
                    if current_state.gold is not None:
                        current_state.gold = max(0, current_state.gold - 1)
                else:
                    break

            if self._settle_delay_s > 0:
                time.sleep(self._settle_delay_s)
            frame = self._controller.screencap()
            last_frame = frame
            refreshed = _recognize_game_state(self._recognizer, frame)
            if refreshed.screen == ScreenState.SHOP and refreshed.shop_offers:
                if not refreshed.grid.storage_items and current_state.grid.storage_items:
                    refreshed.grid.storage_items.extend(current_state.grid.storage_items)
                current_state = refreshed
                if did_shop_op and not executed_ops[-1]["kind"].startswith("buy"):
                    tried_slots.clear()

        # Mask out unrecognized occupied cells so CP-SAT never collides with unknown items.
        solve_grid = current_state.grid
        if last_frame is not None and hasattr(self._recognizer, "detect_occupied_cells"):
            live_occ = self._recognizer.detect_occupied_cells(
                last_frame, current_state.grid.unlocked_mask
            )
            known_occ: set[Coord] = set()
            for p in current_state.grid.placed_items:
                if p.item_id in self._catalog.items:
                    known_occ.update(p.occupied_cells(self._catalog.get_item(p.item_id)))
                else:
                    known_occ.add(p.origin)
            unknown_occ = live_occ - known_occ
            if unknown_occ:
                masked = [list(row) for row in current_state.grid.unlocked_mask]
                for uc in unknown_occ:
                    masked[uc.row][uc.col] = False
                solve_grid = GridState(
                    rows=current_state.grid.rows,
                    cols=current_state.grid.cols,
                    unlocked_mask=masked,
                    bag_bonuses=current_state.grid.bag_bonuses,
                    placed_items=current_state.grid.placed_items,
                    storage_items=current_state.grid.storage_items,
                )

        solution = self._solver.solve(solve_grid, self._catalog)
        moves = build_move_plan(
            solve_grid,
            solution,
            self._catalog,
            max_storage_slots=max(1, len(cal.storage_slots)),
        )

        src_rot_by_cell: dict[tuple[str, Coord], Rotation] = {
            (p.item_id, p.origin): p.rotation for p in solve_grid.placed_items
        }
        for op in moves:
            src_rot: Rotation = (
                src_rot_by_cell.get((op.item_id, op.src_cell), 0)
                if op.src_cell is not None
                else 0
            )
            self._execute_move_op(op, cal, src_rotation=src_rot)
            executed_ops.append({"kind": op.kind, "item_id": op.item_id})

        fight_btn = _button_center(cal, "fight")
        if fight_btn is not None:
            self._controller.click(*fight_btn)
            executed_ops.append({"kind": "fight"})
            if self._settle_delay_s > 0:
                time.sleep(1.2)
                post_fight = self._controller.screencap()
                p_screen, _ = self._recognizer.classify_screen(post_fight)
                if p_screen == ScreenState.POPUP or (
                    p_screen == ScreenState.SHOP
                    and self._recognizer.parse_hud_int(post_fight, "gold") is None
                ):
                    p_cal = self._calibration.scale_to(
                        int(post_fight.shape[0]), int(post_fight.shape[1])
                    )
                    pbtn = _button_center(p_cal, "popup_fight")
                    if pbtn is not None:
                        self._controller.click(*pbtn)
                        executed_ops.append({"kind": "popup_fight"})

        summary = {
            "screen": current_state.screen.value,
            "round_num": current_state.round_num,
            "gold": current_state.gold,
            "buys": buys,
            "rerolls": rerolls,
            "solver_status": solution.status,
            "objective_value": solution.objective_value,
            "active_star_hits": solution.active_star_hits,
            "craft_pairs": solution.craft_pairs,
            "solve_ms": solution.solve_ms,
            "ops_count": len(executed_ops),
        }
        self.last_turn_summary = summary
        return summary

    def _execute_move_op(
        self,
        op: MoveOp,
        cal: CalibrationConfig | None = None,
        src_rotation: Rotation = 0,
    ) -> None:
        """Translate a MoveOp into controller gestures."""
        active_cal = cal or self._calibration
        slot_idx = op.slot_index if op.slot_index is not None else 0
        item_def = self._catalog.items.get(op.item_id)
        dst_rotation: Rotation = ((src_rotation + op.rotation_steps * 90) % 360)  # type: ignore[assignment]
        dy_off = round(120 * active_cal.resolution.height / 2400)
        if op.src_cell is not None and op.dst_cell is not None:
            x1, y1 = _footprint_center(active_cal, op.src_cell, item_def, src_rotation)
            x2, y2 = _footprint_center(active_cal, op.dst_cell, item_def, dst_rotation)
            y2 += dy_off
            if op.rotation_steps % 4 != 0:
                tap_x = int(active_cal.resolution.width * 0.85)
                tap_y = int(active_cal.resolution.height * 0.55)
                self._controller.drag_and_rotate(
                    x1, y1, x2, y2, op.rotation_steps, tap_x=tap_x, tap_y=tap_y, duration_ms=450
                )
            else:
                self._controller.drag(x1, y1, x2, y2, duration_ms=450)
        elif op.kind == "move_to_storage" and op.src_cell is not None:
            x1, y1 = _footprint_center(active_cal, op.src_cell, item_def, src_rotation)
            x2, y2 = _storage_center(active_cal, slot_idx)
            self._controller.drag(x1, y1, x2, y2, duration_ms=450)
        elif op.kind == "move_from_storage" and op.dst_cell is not None:
            x1, y1 = _storage_center(active_cal, slot_idx)
            x2, y2 = _footprint_center(active_cal, op.dst_cell, item_def, dst_rotation)
            y2 += dy_off
            if op.rotation_steps % 4 != 0:
                tap_x = int(active_cal.resolution.width * 0.85)
                tap_y = int(active_cal.resolution.height * 0.55)
                self._controller.drag_and_rotate(
                    x1, y1, x2, y2, op.rotation_steps, tap_x=tap_x, tap_y=tap_y, duration_ms=450
                )
            else:
                self._controller.drag(x1, y1, x2, y2, duration_ms=450)

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> CustomAction.RunResult:
        """Execute a shop turn from the current device screenshot."""
        del context, argv
        frame = self._controller.screencap()
        state = _recognize_game_state(self._recognizer, frame)
        if state.screen not in (ScreenState.SHOP, ScreenState.UNKNOWN):
            return CustomAction.RunResult(success=False)
        self.execute_turn(
            state,
            frame_shape=(int(frame.shape[0]), int(frame.shape[1])),
            initial_frame=frame,
        )
        return CustomAction.RunResult(success=True)


class BackpackMenuAction(CustomAction):
    """CustomAction that taps a named calibration button."""

    def __init__(
        self,
        calibration: CalibrationConfig,
        controller: DeviceController,
    ) -> None:
        super().__init__()
        self._calibration = calibration
        self._controller = controller

    def run(
        self,
        context: Context,
        argv: CustomAction.RunArg,
    ) -> CustomAction.RunResult:
        """Click the button specified in custom_action_param."""
        del context
        button = "play_ranked"
        if argv.custom_action_param:
            try:
                params = json.loads(argv.custom_action_param)
                button = str(params.get("button", button))
            except json.JSONDecodeError:
                pass
        frame = self._controller.screencap()
        cal = self._calibration.scale_to(int(frame.shape[0]), int(frame.shape[1]))
        center = _button_center(cal, button)
        if center is None:
            return CustomAction.RunResult(success=False)
        ok = self._controller.click(*center)
        return CustomAction.RunResult(success=ok)
