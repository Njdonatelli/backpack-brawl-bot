"""MaaFramework CustomRecognition and CustomAction implementations."""

from __future__ import annotations

import json
import time
from typing import Any

from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from backpack_brawl_bot.automation.controller import DeviceController
from backpack_brawl_bot.models import Catalog, Coord, GameState, MoveOp, ScreenState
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
    ) -> dict[str, Any]:
        """Plan and execute an iterative shop turn for the given GameState."""
        cal = (
            self._calibration.scale_to(frame_shape[0], frame_shape[1])
            if frame_shape is not None
            else self._calibration
        )
        current_state = state
        executed_ops: list[dict[str, Any]] = []
        buys = 0
        rerolls = 0
        bought_slots: set[int] = set()

        for _ in range(self._max_shop_steps):
            shop_actions = self._shop_policy.choose_actions(current_state, self._catalog)
            actionable = [
                a for a in shop_actions
                if a.op.kind in ("buy", "sell", "reroll", "lock")
                and not (a.op.kind == "buy" and a.op.slot_index in bought_slots)
            ]
            if not actionable:
                break
            op = actionable[0].op
            if op.kind == "buy" and op.slot_index is not None:
                sx, sy = _shop_center(cal, op.slot_index)
                dx, dy = self._free_storage_or_board_xy(current_state, cal)
                self._controller.drag(sx, sy, dx, dy)
                executed_ops.append({"kind": "buy", "slot_index": op.slot_index, "item_id": op.item_id})
                buys += 1
                bought_slots.add(op.slot_index)
                if op.item_id is not None:
                    current_state.grid.storage_items.append(op.item_id)
                if current_state.gold is not None and op.item_id in self._catalog.items:
                    current_state.gold = max(
                        0, current_state.gold - self._catalog.get_item(op.item_id).cost
                    )
            elif op.kind == "reroll":
                btn = _button_center(cal, "reroll")
                if btn is None:
                    break
                self._controller.click(*btn)
                executed_ops.append({"kind": "reroll"})
                rerolls += 1
                bought_slots.clear()
                if current_state.gold is not None:
                    current_state.gold = max(0, current_state.gold - 1)
            else:
                break

            if self._settle_delay_s > 0:
                time.sleep(self._settle_delay_s)
            frame = self._controller.screencap()
            refreshed = _recognize_game_state(self._recognizer, frame)
            if refreshed.screen == ScreenState.SHOP and refreshed.shop_offers:
                if not refreshed.grid.storage_items and current_state.grid.storage_items:
                    refreshed.grid.storage_items.extend(current_state.grid.storage_items)
                current_state = refreshed
                bought_slots.clear()

        solution = self._solver.solve(current_state.grid, self._catalog)
        moves = build_move_plan(
            current_state.grid,
            solution,
            self._catalog,
            max_storage_slots=max(1, len(cal.storage_slots)),
        )

        for op in moves:
            self._execute_move_op(op, cal)
            executed_ops.append({"kind": op.kind, "item_id": op.item_id})

        fight_btn = _button_center(cal, "fight")
        if fight_btn is not None:
            self._controller.click(*fight_btn)
            executed_ops.append({"kind": "fight"})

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
    ) -> None:
        """Translate a MoveOp into controller gestures."""
        active_cal = cal or self._calibration
        slot_idx = op.slot_index if op.slot_index is not None else 0
        if op.src_cell is not None and op.dst_cell is not None:
            x1, y1 = _cell_center(active_cal, op.src_cell)
            x2, y2 = _cell_center(active_cal, op.dst_cell)
            if op.rotation_steps % 4 != 0:
                self._controller.drag_and_rotate(x1, y1, x2, y2, op.rotation_steps)
            else:
                self._controller.drag(x1, y1, x2, y2)
        elif op.kind == "move_to_storage" and op.src_cell is not None:
            x1, y1 = _cell_center(active_cal, op.src_cell)
            x2, y2 = _storage_center(active_cal, slot_idx)
            self._controller.drag(x1, y1, x2, y2)
        elif op.kind == "move_from_storage" and op.dst_cell is not None:
            x1, y1 = _storage_center(active_cal, slot_idx)
            x2, y2 = _cell_center(active_cal, op.dst_cell)
            if op.rotation_steps % 4 != 0:
                self._controller.drag_and_rotate(x1, y1, x2, y2, op.rotation_steps)
            else:
                self._controller.drag(x1, y1, x2, y2)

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
        self.execute_turn(state, frame_shape=(int(frame.shape[0]), int(frame.shape[1])))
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
