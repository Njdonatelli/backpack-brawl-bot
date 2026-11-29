"""Collision-free move planner from current GridState to target PlacementSolution."""

from __future__ import annotations

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    GridState,
    MoveOp,
    PlacedItem,
    PlacementSolution,
)


def _rotation_steps(src_rot: int, dst_rot: int) -> int:
    """Compute exact 90-degree clockwise rotation steps from `src_rot` to `dst_rot`."""
    return ((dst_rot - src_rot) % 360) // 90


def build_move_plan(
    current: GridState,
    target: PlacementSolution,
    catalog: Catalog,
    max_storage_slots: int = 5,
) -> list[MoveOp]:
    """Compute a collision-free sequence of MoveOps from `current` to `target`."""
    ops: list[MoveOp] = []
    current_by_id: dict[str, PlacedItem] = {p.instance_id: p for p in current.placed_items}
    target_by_id: dict[str, PlacedItem] = {p.instance_id: p for p in target.placements}

    used_storage_slots: set[int] = set(range(min(len(current.storage_items), max_storage_slots)))

    def _alloc_storage_slot() -> int:
        for idx in range(max_storage_slots):
            if idx not in used_storage_slots:
                used_storage_slots.add(idx)
                return idx
        return 0

    occupied: dict[Coord, str] = {}
    for p in current.placed_items:
        item_def = catalog.get_item(p.item_id)
        for cell in p.occupied_cells(item_def):
            occupied[cell] = p.instance_id

    # 1. Evict items that are no longer placed on the board.
    for inst_id, src in current_by_id.items():
        if inst_id not in target_by_id:
            item_def = catalog.get_item(src.item_id)
            slot_idx = _alloc_storage_slot()
            ops.append(
                MoveOp(
                    kind="move_to_storage",
                    item_id=src.item_id,
                    src_cell=src.origin,
                    slot_index=slot_idx,
                )
            )
            for cell in src.occupied_cells(item_def):
                if occupied.get(cell) == inst_id:
                    del occupied[cell]

    pending_board: dict[str, tuple[PlacedItem, PlacedItem]] = {}
    pending_storage: list[tuple[PlacedItem, int, int]] = []

    for inst_id, dst in target_by_id.items():
        src = current_by_id.get(inst_id)
        if src is None:
            slot_idx = 0
            if inst_id.startswith("storage_"):
                parts = inst_id.split("_", 2)
                if len(parts) >= 2 and parts[1].isdigit():
                    slot_idx = int(parts[1])
            pending_storage.append((dst, _rotation_steps(0, dst.rotation), slot_idx))
        elif src.origin != dst.origin or src.rotation != dst.rotation:
            pending_board[inst_id] = (src, dst)

    # 2. Execute board-to-board moves, breaking swap cycles via storage.
    while pending_board:
        moved_id: str | None = None
        for inst_id, (src, dst) in pending_board.items():
            item_def = catalog.get_item(dst.item_id)
            dst_cells = dst.occupied_cells(item_def)
            if all(occupied.get(c) in (None, inst_id) for c in dst_cells):
                moved_id = inst_id
                break

        if moved_id is not None:
            src, dst = pending_board.pop(moved_id)
            item_def = catalog.get_item(dst.item_id)
            for cell in src.occupied_cells(item_def):
                if occupied.get(cell) == moved_id:
                    del occupied[cell]
            for cell in dst.occupied_cells(item_def):
                occupied[cell] = moved_id
            ops.append(
                MoveOp(
                    kind="move_on_board",
                    item_id=dst.item_id,
                    src_cell=src.origin,
                    dst_cell=dst.origin,
                    rotation_steps=_rotation_steps(src.rotation, dst.rotation),
                )
            )
        else:
            # Break cycle: stage one item to storage.
            victim_id = next(iter(pending_board))
            src, dst = pending_board.pop(victim_id)
            item_def = catalog.get_item(src.item_id)
            for cell in src.occupied_cells(item_def):
                if occupied.get(cell) == victim_id:
                    del occupied[cell]
            slot_idx = _alloc_storage_slot()
            ops.append(
                MoveOp(
                    kind="move_to_storage",
                    item_id=src.item_id,
                    src_cell=src.origin,
                    slot_index=slot_idx,
                )
            )
            pending_storage.append((dst, _rotation_steps(src.rotation, dst.rotation), slot_idx))

    # 3. Place items from storage onto the board.
    for dst, rot_steps, slot_idx in pending_storage:
        item_def = catalog.get_item(dst.item_id)
        for cell in dst.occupied_cells(item_def):
            occupied[cell] = dst.instance_id
        ops.append(
            MoveOp(
                kind="move_from_storage",
                item_id=dst.item_id,
                dst_cell=dst.origin,
                rotation_steps=rot_steps,
                slot_index=slot_idx,
            )
        )

    return ops
