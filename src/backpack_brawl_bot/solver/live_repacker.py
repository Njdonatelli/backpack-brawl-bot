"""Minimum-move OR-Tools CP-SAT live board repacker to carve contiguous pockets for Storage items."""

from __future__ import annotations

from dataclasses import dataclass

from ortools.sat.python import cp_model

from backpack_brawl_bot.models.schemas import Coord
from backpack_brawl_bot.vision.obb_detector import BoardObbObject


@dataclass(frozen=True)
class RepackMove:
    """Single verified board-to-board drag to consolidate scattered empty pockets."""

    obj_id: str
    src_cells: tuple[Coord, ...]
    dst_cells: tuple[Coord, ...]
    src_cx: int
    src_cy: int
    rotation_steps: int


@dataclass(frozen=True)
class RepackPlan:
    """Minimum-move board reorganization plan that opens a contiguous `(target_w, target_h)` pocket."""

    moves: tuple[RepackMove, ...]
    target_cells: tuple[Coord, ...]
    target_rotation_steps: int


def _rect_orientations(w: int, h: int) -> list[tuple[int, int, int]]:
    """Return unique `(ew, eh, rot_steps)` orientations for a `(w, h)` rectangle."""
    if w == h:
        return [(w, h, 0)]
    return [(w, h, 0), (h, w, 1)]


def plan_minimum_move_repack(
    unlocked_mask: list[list[bool]],
    board_objects: list[BoardObbObject],
    *,
    occupied_all: set[Coord],
    target_w: int,
    target_h: int,
    max_moves: int = 3,
    time_limit_s: float = 0.35,
) -> RepackPlan | None:
    """Solve via OR-Tools CP-SAT for `<= max_moves` board slides that open a `(target_w, target_h)` pocket.

    Any occupied cell NOT covered by a confident `BoardObbObject` is pinned as an immovable obstacle,
    guaranteeing the solver NEVER drags onto or collides with an unrecognized item or bag.
    """
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    if rows == 0 or cols == 0 or not board_objects:
        return None

    unlocked = {
        Coord(row=r, col=c)
        for r in range(rows)
        for c in range(cols)
        if unlocked_mask[r][c]
    }
    needed = target_w * target_h
    if len(unlocked) - len(occupied_all) < needed:
        return None

    # Pin any occupied cell not owned by a confident BoardObbObject as an immovable wall!
    known_cells: set[Coord] = set()
    for obj in board_objects:
        known_cells.update(obj.cells)
    pinned_obstacles = occupied_all - known_cells
    usable = unlocked - pinned_obstacles

    # Only allow moving non-crooked objects cleanly inside `usable`.
    movable = [
        obj
        for obj in board_objects
        if all(c in usable for c in obj.cells) and len(obj.cells) == obj.w_cells * obj.h_cells
    ]
    if not movable:
        return None

    model = cp_model.CpModel()
    cell_vars: dict[Coord, list[cp_model.IntVar]] = {u: [] for u in usable}
    stay_vars: list[cp_model.IntVar] = []
    obj_vars: dict[str, list[tuple[cp_model.IntVar, tuple[Coord, ...], int, bool]]] = {}

    for obj in movable:
        orig_set = frozenset(obj.cells)
        ivs: list[tuple[cp_model.IntVar, tuple[Coord, ...], int, bool]] = []
        for ew, eh, rot_steps in _rect_orientations(obj.w_cells, obj.h_cells):
            for r in range(rows - eh + 1):
                for c in range(cols - ew + 1):
                    cand = tuple(
                        Coord(row=rr, col=cc)
                        for rr in range(r, r + eh)
                        for cc in range(c, c + ew)
                    )
                    if not all(p in usable for p in cand):
                        continue
                    is_stay = rot_steps == 0 and frozenset(cand) == orig_set
                    v = model.NewBoolVar(f"o_{obj.obj_id}_{r}_{c}_{rot_steps}")
                    ivs.append((v, cand, rot_steps, is_stay))
                    for p in cand:
                        cell_vars[p].append(v)
                    if is_stay:
                        stay_vars.append(v)
        if not ivs:
            return None
        model.Add(sum(v for v, _, _, _ in ivs) == 1)
        obj_vars[obj.obj_id] = ivs

    # Target Storage item MUST fit into the repacked board!
    target_vars: list[tuple[cp_model.IntVar, tuple[Coord, ...], int]] = []
    for ew, eh, rot_steps in _rect_orientations(target_w, target_h):
        for r in range(rows - eh + 1):
            for c in range(cols - ew + 1):
                cand = tuple(
                    Coord(row=rr, col=cc)
                    for rr in range(r, r + eh)
                    for cc in range(c, c + ew)
                )
                if not all(p in usable for p in cand):
                    continue
                v = model.NewBoolVar(f"t_{r}_{c}_{rot_steps}")
                target_vars.append((v, cand, rot_steps))
                for p in cand:
                    cell_vars[p].append(v)
    if not target_vars:
        return None
    model.Add(sum(v for v, _, _ in target_vars) == 1)

    for vs in cell_vars.values():
        if len(vs) > 1:
            model.Add(sum(vs) <= 1)

    # Hard budget: move at most `max_moves` existing board items!
    num_stay = sum(stay_vars)
    model.Add(num_stay >= len(movable) - max_moves)
    model.Maximize(num_stay)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    chosen_target: tuple[tuple[Coord, ...], int] | None = None
    for v, cand, rot_steps in target_vars:
        if solver.Value(v):
            chosen_target = (cand, rot_steps)
            break
    if chosen_target is None:
        return None

    # Extract only the objects that actually moved, then topologically order collision-free drags!
    pending: dict[str, tuple[BoardObbObject, tuple[Coord, ...], int]] = {}
    occ_map: dict[Coord, str] = {}
    for p in pinned_obstacles:
        occ_map[p] = "__pinned__"
    for obj in movable:
        for p in obj.cells:
            occ_map[p] = obj.obj_id
        for v, cand, rot_steps, is_stay in obj_vars[obj.obj_id]:
            if solver.Value(v) and not is_stay:
                pending[obj.obj_id] = (obj, cand, rot_steps)
                break

    ordered: list[RepackMove] = []
    while pending:
        ready_id: str | None = None
        for oid, (obj, dst_cells, _rot) in pending.items():
            if all(occ_map.get(p) in (None, oid) for p in dst_cells):
                ready_id = oid
                break
        if ready_id is None:
            # Cycle requires temporary Storage staging — skip cyclic plans for zero-unseat safety.
            return None
        obj, dst_cells, rot_steps = pending.pop(ready_id)
        for p in obj.cells:
            if occ_map.get(p) == ready_id:
                del occ_map[p]
        for p in dst_cells:
            occ_map[p] = ready_id
        ordered.append(
            RepackMove(
                obj_id=obj.obj_id,
                src_cells=obj.cells,
                dst_cells=dst_cells,
                src_cx=obj.cx,
                src_cy=obj.cy,
                rotation_steps=rot_steps,
            )
        )

    return RepackPlan(
        moves=tuple(ordered),
        target_cells=chosen_target[0],
        target_rotation_steps=chosen_target[1],
    )
