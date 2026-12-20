"""Board configuration optimality assessment, star-orientation ranking, and bag reconfiguration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    GridState,
    ItemDef,
    PlacedItem,
    Rotation,
    rotate_cells,
    rotate_stars,
    unique_rotations,
)

# Champion / Hero starter bag (2x3) sits in rows 2..3, cols 4..6 — keep anchored.
_ANCHOR_CELLS: frozenset[tuple[int, int]] = frozenset(
    (r, c) for r in (2, 3) for c in (4, 5, 6)
)


@dataclass(frozen=True)
class StarPlacementCandidate:
    """Scored legal `(origin, rotation)` placement for an item on the current board."""

    origin: Coord
    rotation: Rotation
    cells: tuple[Coord, ...]
    outgoing_star_hits: int
    incoming_star_hits: int
    unlocked_star_slots: int
    craft_adj_hits: int
    bag_bonus_hits: int
    total_score: float


@dataclass(frozen=True)
class StarOptimizationMove:
    """Recommended surgical move/rotation for an already-placed star-bearing item."""

    instance_id: str
    item_id: str
    src_origin: Coord
    src_rotation: Rotation
    dst_origin: Coord
    dst_rotation: Rotation
    current_star_hits: int
    target_star_hits: int
    star_gain: int


@dataclass(frozen=True)
class BagReconfigMove:
    """Safe bag move executed via Storage -> Backpack Layer toggle to unlock contiguous space."""

    src_cells: tuple[Coord, ...]
    dst_cells: tuple[Coord, ...]
    rotation_steps: int
    bag_height_cells: int
    new_2x2_pockets: int
    largest_pocket_before: int
    largest_pocket_after: int
    reason: str


@dataclass
class BoardConfigAssessment:
    """Confirmation check summarizing board star optimality and bag-layout readiness."""

    items_optimally_placed: bool
    active_star_hits: int
    max_achievable_star_hits: int
    star_efficiency: float
    empty_unlocked_cells: int
    contiguous_2x2_pockets: int
    largest_empty_component: int
    star_moves: list[StarOptimizationMove] = field(default_factory=list)
    bag_reconfig: BagReconfigMove | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize assessment for turn summary JSONL telemetry."""
        return {
            "items_optimally_placed": self.items_optimally_placed,
            "active_star_hits": self.active_star_hits,
            "max_achievable_star_hits": self.max_achievable_star_hits,
            "star_efficiency": round(self.star_efficiency, 3),
            "empty_unlocked_cells": self.empty_unlocked_cells,
            "contiguous_2x2_pockets": self.contiguous_2x2_pockets,
            "largest_empty_component": self.largest_empty_component,
            "star_moves_recommended": len(self.star_moves),
            "bag_reconfig_recommended": self.bag_reconfig is not None,
        }


def _tags_match(required: tuple[str, ...], item_tags: tuple[str, ...]) -> bool:
    """Return True if `required` is empty or shares at least one tag with `item_tags`."""
    if not required:
        return True
    low_tags = {t.lower() for t in item_tags}
    return any(req.lower() in low_tags for req in required)


def _count_2x2_pockets(unlocked_mask: list[list[bool]], empty_set: set[Coord]) -> int:
    """Count distinct unlocked, empty 2x2 pockets available on the board."""
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    cnt = 0
    for r in range(rows - 1):
        for c in range(cols - 1):
            block = (
                Coord(row=r, col=c),
                Coord(row=r + 1, col=c),
                Coord(row=r, col=c + 1),
                Coord(row=r + 1, col=c + 1),
            )
            if all(unlocked_mask[b.row][b.col] and b in empty_set for b in block):
                cnt += 1
    return cnt


def _largest_empty_component(empty_set: set[Coord]) -> int:
    """Return the size of the largest 4-connected component of empty unlocked cells."""
    visited: set[Coord] = set()
    best = 0
    for start in empty_set:
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        size = 0
        while stack:
            cur = stack.pop()
            size += 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nxt = Coord(row=cur.row + dr, col=cur.col + dc)
                if nxt in empty_set and nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        best = max(best, size)
    return best


def _mask_is_connected(mask: list[list[bool]]) -> bool:
    """Verify all unlocked cells form a single 4-connected component (Backpack Brawl bag rule)."""
    coords = [
        (r, c)
        for r, row in enumerate(mask)
        for c, val in enumerate(row)
        if val
    ]
    if not coords:
        return True
    coord_set = set(coords)
    visited = {coords[0]}
    stack = [coords[0]]
    while stack:
        cr, cc = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (cr + dr, cc + dc)
            if nxt in coord_set and nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return len(visited) == len(coord_set)


def rank_star_optimal_targets(
    unlocked_mask: list[list[bool]],
    empty_cells: list[Coord],
    item_def: ItemDef,
    *,
    catalog: Catalog | None = None,
    placed_items: list[PlacedItem] | None = None,
    occupied_cells: set[Coord] | None = None,
    bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] | None = None,
    partner_cells: set[Coord] | None = None,
    ignore_instance_id: str | None = None,
    limit: int = 5,
) -> list[StarPlacementCandidate]:
    """Rank all legal `(origin, rotation)` footprints by craft adjacency, stars, and bag bonuses."""
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    empty_set = set(empty_cells)
    occ_set: set[Coord] = set(occupied_cells) if occupied_cells is not None else set()

    # Precompute empty cells belonging to any open 2x2 pocket so 1x1/1x2 items fill tight scraps first.
    cells_in_2x2: set[Coord] = set()
    for cell in empty_cells:
        c_b = Coord(row=cell.row + 1, col=cell.col)
        c_r = Coord(row=cell.row, col=cell.col + 1)
        c_br = Coord(row=cell.row + 1, col=cell.col + 1)
        if c_b in empty_set and c_r in empty_set and c_br in empty_set:
            cells_in_2x2.update((cell, c_b, c_r, c_br))

    # Map occupied cells -> (PlacedItem, ItemDef) and precompute existing incoming star targets.
    cell_item_map: dict[Coord, tuple[PlacedItem, ItemDef]] = {}
    incoming_star_map: dict[Coord, list[tuple[tuple[str, ...], float]]] = {}
    if placed_items and catalog is not None:
        for pi in placed_items:
            if ignore_instance_id is not None and pi.instance_id == ignore_instance_id:
                continue
            pdef = catalog.items.get(pi.item_id)
            if pdef is None:
                occ_set.add(pi.origin)
                continue
            for cell in pi.occupied_cells(pdef):
                cell_item_map[cell] = (pi, pdef)
                occ_set.add(cell)
            for scell, star in pi.star_cells(pdef):
                if 0 <= scell.row < rows and 0 <= scell.col < cols:
                    incoming_star_map.setdefault(scell, []).append((star.tag_filter, star.bonus))

    candidates: list[StarPlacementCandidate] = []
    for rot in unique_rotations(item_def.cells, item_def.stars):
        rcells = rotate_cells(item_def.cells, rot)
        rstars = rotate_stars(item_def.cells, item_def.stars, rot)
        if not rcells:
            continue
        max_r = max(c.row for c in rcells)
        max_c = max(c.col for c in rcells)
        for r in range(rows - max_r):
            for c in range(cols - max_c):
                abs_cells = tuple(Coord(row=r + dc.row, col=c + dc.col) for dc in rcells)
                if not all(
                    unlocked_mask[cell.row][cell.col] and cell in empty_set
                    for cell in abs_cells
                ):
                    continue
                abs_set = set(abs_cells)

                # 1. Craft partner adjacency
                craft_hits = 0
                if partner_cells:
                    for cell in abs_cells:
                        if any(
                            Coord(row=cell.row + dr, col=cell.col + dc) in partner_cells
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        ):
                            craft_hits += 1

                # 2. Outgoing stars from `item_def` at `(r, c, rot)`
                out_hits = 0
                out_bonus = 0.0
                unlocked_stars = 0
                for s_idx, star_rel in enumerate(rstars):
                    sr = r + star_rel.row
                    sc = c + star_rel.col
                    if not (0 <= sr < rows and 0 <= sc < cols):
                        continue
                    scell = Coord(row=sr, col=sc)
                    if scell in abs_set:
                        continue
                    if unlocked_mask[sr][sc]:
                        unlocked_stars += 1
                    star_def = item_def.stars[s_idx]
                    target_entry = cell_item_map.get(scell)
                    if target_entry is not None:
                        _t_pi, t_def = target_entry
                        if _tags_match(star_def.tag_filter, t_def.tags):
                            out_hits += 1
                            out_bonus += max(1.0, star_def.bonus)
                    elif scell in occ_set:
                        # Untracked visually occupied item still activates untagged/generic stars.
                        out_hits += 1
                        out_bonus += max(0.65, star_def.bonus * 0.65)

                # 3. Incoming stars from existing board items onto `abs_cells`
                in_hits = 0
                in_bonus = 0.0
                for cell in abs_cells:
                    for req_tags, bonus in incoming_star_map.get(cell, ()):
                        if _tags_match(req_tags, item_def.tags):
                            in_hits += 1
                            in_bonus += max(1.0, bonus)

                # 4. Bag bonus cells (distinct special-bag value + straddle bonus; Hero Bag default)
                bag_hits = 0
                bag_bonus_score = 0.0
                matched_bag_sigs: dict[tuple[str, ...], float] = {}
                for cell in abs_cells:
                    if bag_bonuses and (cell.row, cell.col) in bag_bonuses:
                        b_tags, b_val = bag_bonuses[(cell.row, cell.col)]
                        if _tags_match(b_tags, item_def.tags):
                            bag_hits += 1
                            prev_v = matched_bag_sigs.get(b_tags, 0.0)
                            eff_v = float(b_val) if b_val > 0.0 else 2.0
                            if eff_v > prev_v:
                                matched_bag_sigs[b_tags] = eff_v
                    elif cell.row in (2, 3) and cell.col in (4, 5, 6):
                        bag_hits += 1
                        matched_bag_sigs.setdefault(("__hero_default__",), 2.0)
                if matched_bag_sigs:
                    bag_bonus_score = sum(matched_bag_sigs.values())
                    if len(matched_bag_sigs) >= 2:
                        bag_bonus_score += 1.5 * (len(matched_bag_sigs) - 1)

                # 5. Bin-packing compactness: hug walls/neighbors and preserve open 2x2 pockets for big gear.
                wall_contact = 0
                for cell in abs_cells:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cell.row + dr, cell.col + dc
                        nb = Coord(row=nr, col=nc)
                        if nb in abs_set:
                            continue
                        if (
                            not (0 <= nr < rows and 0 <= nc < cols)
                            or not unlocked_mask[nr][nc]
                            or nb not in empty_set
                        ):
                            wall_contact += 1
                breaks_2x2_penalty = (
                    -1.6
                    if len(abs_cells) <= 2 and any(cell in cells_in_2x2 for cell in abs_cells)
                    else 0.0
                )
                # Unlock row-5/row-0 perimeter packing for large non-Hero-Bag weapons/armor
                # (keeps central Hero Bag open for high-synergy hubs on crowded boards).
                total_unlocked = sum(sum(row_m) for row_m in unlocked_mask)
                fill_ratio = len(occ_set) / max(1, total_unlocked)
                safe_row_tie = (
                    (0.10 if fill_ratio >= 0.75 else 0.25)
                    if max(cell.row for cell in abs_cells) <= 4
                    else 0.0
                )
                perimeter_big_bonus = (
                    1.2
                    if len(abs_cells) >= 3
                    and bag_hits == 0
                    and any(cell.row in (0, rows - 1) for cell in abs_cells)
                    else 0.0
                )
                upright_tie = 0.05 if rot == 0 else 0.0

                total_score = (
                    craft_hits * 18.0
                    + out_bonus * 6.0
                    + in_bonus * 5.0
                    + unlocked_stars * 1.1
                    + bag_bonus_score
                    + wall_contact * 0.45
                    + breaks_2x2_penalty
                    + safe_row_tie
                    + perimeter_big_bonus
                    + upright_tie
                )
                candidates.append(
                    StarPlacementCandidate(
                        origin=Coord(row=r, col=c),
                        rotation=rot,
                        cells=abs_cells,
                        outgoing_star_hits=out_hits,
                        incoming_star_hits=in_hits,
                        unlocked_star_slots=unlocked_stars,
                        craft_adj_hits=craft_hits,
                        bag_bonus_hits=bag_hits,
                        total_score=round(total_score, 3),
                    )
                )

    candidates.sort(
        key=lambda cand: (
            cand.total_score,
            cand.outgoing_star_hits + cand.incoming_star_hits,
            cand.unlocked_star_slots,
            cand.bag_bonus_hits,
        ),
        reverse=True,
    )
    return candidates[:limit]


def _can_fit_shape(
    unlocked_mask: list[list[bool]],
    empty_set: set[Coord],
    shape_cells: tuple[Coord, ...],
) -> bool:
    """Return True if `shape_cells` fits in any 90-degree rotation inside `empty_set`."""
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    for rot in unique_rotations(shape_cells, ()):
        rcells = rotate_cells(shape_cells, rot)
        max_r = max(c.row for c in rcells)
        max_c = max(c.col for c in rcells)
        for r in range(rows - max_r):
            for c in range(cols - max_c):
                if all(
                    unlocked_mask[r + dc.row][c + dc.col]
                    and Coord(row=r + dc.row, col=c + dc.col) in empty_set
                    for dc in rcells
                ):
                    return True
    return False


def plan_bag_reconfiguration(
    unlocked_mask: list[list[bool]],
    occupied_cells: set[Coord],
    *,
    target_shape: tuple[Coord, ...] | None = None,
) -> BagReconfigMove | None:
    """Plan a safe empty-bag move (via Backpack Layer toggle) to open contiguous space.

    Only considers moving 100% empty bag footprints (`2x2`, `1x3`, `3x1`, `1x2`, `2x1`) outside
    the anchored Champion Bag so zero items are displaced. If `target_shape` is supplied (e.g.
    a 2x2 Knight's Aegis or S-shaped Hooked Blade), stops as soon as a move makes it fit;
    otherwise selects the move that creates the most new 2x2 pockets / largest contiguous empty area.
    """
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    if rows == 0 or cols == 0:
        return None

    empty_set = {
        Coord(row=r, col=c)
        for r in range(rows)
        for c in range(cols)
        if unlocked_mask[r][c] and Coord(row=r, col=c) not in occupied_cells
    }
    if len(empty_set) < 2:
        return None

    if target_shape is not None and _can_fit_shape(unlocked_mask, empty_set, target_shape):
        return None  # Already fits cleanly without moving any bag.

    base_2x2 = _count_2x2_pockets(unlocked_mask, empty_set)
    base_comp = _largest_empty_component(empty_set)

    # Identify candidate empty movable bags (prefer 1x3/3x1 Fanny Packs, then 2x2 bags, then 1x2/2x1).
    bag_shapes: list[tuple[tuple[tuple[int, int], ...], bool]] = [
        (((0, 0), (0, 1), (0, 2)), True),   # 1x3 horizontal Fanny Pack
        (((0, 0), (1, 0), (2, 0)), True),   # 3x1 vertical Fanny Pack
        (((0, 0), (0, 1), (1, 0), (1, 1)), False),  # 2x2 Leather/Medium Bag
        (((0, 0), (0, 1)), True),           # 1x2 Pouch
        (((0, 0), (1, 0)), True),           # 2x1 Pouch
    ]

    movable_bags: list[tuple[tuple[Coord, ...], bool]] = []
    seen_bags: set[frozenset[Coord]] = set()
    for rel_cells, can_rotate in bag_shapes:
        max_r = max(dr for dr, _ in rel_cells)
        max_c = max(dc for _, dc in rel_cells)
        for r in range(rows - max_r):
            for c in range(cols - max_c):
                abs_coords = tuple(Coord(row=r + dr, col=c + dc) for dr, dc in rel_cells)
                if any((ac.row, ac.col) in _ANCHOR_CELLS for ac in abs_coords):
                    continue
                if not all(unlocked_mask[ac.row][ac.col] and ac in empty_set for ac in abs_coords):
                    continue
                key = frozenset(abs_coords)
                if key in seen_bags:
                    continue
                # Verify removing this bag does not disconnect the remaining unlocked board.
                stripped = [list(row) for row in unlocked_mask]
                for ac in abs_coords:
                    stripped[ac.row][ac.col] = False
                if _mask_is_connected(stripped):
                    seen_bags.add(key)
                    movable_bags.append((abs_coords, can_rotate))

    best_move: BagReconfigMove | None = None
    best_score: tuple[int, int, int] = (0, 0, 0)

    for src_coords, can_rotate in movable_bags:
        src_set = set(src_coords)
        src_min_r = min(c.row for c in src_coords)
        src_min_c = min(c.col for c in src_coords)
        norm_shape = tuple(Coord(row=c.row - src_min_r, col=c.col - src_min_c) for c in src_coords)
        src_h = len({c.row for c in src_coords})

        stripped_mask = [list(row) for row in unlocked_mask]
        for ac in src_coords:
            stripped_mask[ac.row][ac.col] = False
        stripped_empty = empty_set - src_set

        rots: tuple[Rotation, ...] = (0, 90) if can_rotate else (0,)
        for rot in rots:
            rshape = rotate_cells(norm_shape, rot)
            max_r = max(c.row for c in rshape)
            max_c = max(c.col for c in rshape)
            for r in range(rows - max_r):
                for c in range(cols - max_c):
                    dst_coords = tuple(Coord(row=r + dc.row, col=c + dc.col) for dc in rshape)
                    dst_set = set(dst_coords)
                    if dst_set == src_set:
                        continue
                    # Destination must be 100% locked stone (in the stripped mask) and adjacent to unlocked cells.
                    if any(stripped_mask[dc.row][dc.col] for dc in dst_coords):
                        continue
                    if not any(
                        0 <= dc.row + dr < rows
                        and 0 <= dc.col + dcol < cols
                        and stripped_mask[dc.row + dr][dc.col + dcol]
                        for dc in dst_coords
                        for dr, dcol in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    ):
                        continue

                    new_mask = [list(row) for row in stripped_mask]
                    for dc in dst_coords:
                        new_mask[dc.row][dc.col] = True
                    new_empty = stripped_empty | dst_set

                    fits_target = (
                        1
                        if (target_shape is not None and _can_fit_shape(new_mask, new_empty, target_shape))
                        else 0
                    )
                    new_2x2 = _count_2x2_pockets(new_mask, new_empty)
                    new_comp = _largest_empty_component(new_empty)

                    gain_2x2 = new_2x2 - base_2x2
                    gain_comp = new_comp - base_comp
                    if target_shape is not None and not fits_target and gain_2x2 <= 0 and gain_comp <= 0:
                        continue
                    if target_shape is None and gain_2x2 <= 0 and gain_comp < 2:
                        continue

                    cand_score = (fits_target, gain_2x2, gain_comp)
                    if cand_score > best_score:
                        best_score = cand_score
                        reason = (
                            "fits_target_item"
                            if fits_target
                            else f"expands_pockets(+{gain_2x2}_2x2,+{gain_comp}_comp)"
                        )
                        best_move = BagReconfigMove(
                            src_cells=src_coords,
                            dst_cells=dst_coords,
                            rotation_steps=(rot // 90) % 4,
                            bag_height_cells=src_h,
                            new_2x2_pockets=new_2x2,
                            largest_pocket_before=base_comp,
                            largest_pocket_after=new_comp,
                            reason=reason,
                        )

    return best_move


def assess_board_configuration(
    grid: GridState,
    catalog: Catalog,
    *,
    occupied_cells: set[Coord] | None = None,
    has_unplaced_storage_items: bool = False,
    target_shape: tuple[Coord, ...] | None = None,
) -> BoardConfigAssessment:
    """Confirm whether items are in optimal star positions and whether bags should be rearranged."""
    rows = len(grid.unlocked_mask)
    cols = len(grid.unlocked_mask[0]) if rows else 0
    live_occ: set[Coord] = set(occupied_cells) if occupied_cells is not None else set()
    if not live_occ:
        for pi in grid.placed_items:
            pdef = catalog.items.get(pi.item_id)
            if pdef is not None:
                live_occ.update(pi.occupied_cells(pdef))
            else:
                live_occ.add(pi.origin)

    empty_cells = [
        Coord(row=r, col=c)
        for r in range(rows)
        for c in range(cols)
        if grid.unlocked_mask[r][c] and Coord(row=r, col=c) not in live_occ
    ]
    empty_set = set(empty_cells)

    total_active_stars = 0
    total_max_stars = 0
    star_moves: list[StarOptimizationMove] = []

    for pi in grid.placed_items:
        item_def = catalog.items.get(pi.item_id)
        if item_def is None or not item_def.stars:
            continue
        cur_cells = set(pi.occupied_cells(item_def))
        # Candidate empty pool for relocating THIS item includes its own current cells.
        pool_empty = list(empty_set | cur_cells)
        pool_occ = live_occ - cur_cells
        ranked = rank_star_optimal_targets(
            grid.unlocked_mask,
            pool_empty,
            item_def,
            catalog=catalog,
            placed_items=grid.placed_items,
            occupied_cells=pool_occ,
            bag_bonuses=grid.bag_bonuses,
            ignore_instance_id=pi.instance_id,
            limit=3,
        )
        # Measure current star hits at `(pi.origin, pi.rotation)`
        cur_match = next(
            (cand for cand in ranked if cand.origin == pi.origin and cand.rotation == pi.rotation),
            None,
        )
        if cur_match is None:
            # Evaluate current pose directly if it ranked below top 3.
            all_ranked = rank_star_optimal_targets(
                grid.unlocked_mask,
                pool_empty,
                item_def,
                catalog=catalog,
                placed_items=grid.placed_items,
                occupied_cells=pool_occ,
                bag_bonuses=grid.bag_bonuses,
                ignore_instance_id=pi.instance_id,
                limit=64,
            )
            cur_match = next(
                (cand for cand in all_ranked if cand.origin == pi.origin and cand.rotation == pi.rotation),
                None,
            )
        cur_hits = (
            cur_match.outgoing_star_hits + cur_match.incoming_star_hits
            if cur_match is not None
            else 0
        )
        best = ranked[0] if ranked else None
        best_hits = (best.outgoing_star_hits + best.incoming_star_hits) if best is not None else cur_hits

        total_active_stars += cur_hits
        total_max_stars += max(cur_hits, best_hits)

        if (
            best is not None
            and best_hits > cur_hits
            and (best.origin != pi.origin or best.rotation != pi.rotation)
            and all(c not in pool_occ for c in best.cells)
        ):
            star_moves.append(
                StarOptimizationMove(
                    instance_id=pi.instance_id,
                    item_id=pi.item_id,
                    src_origin=pi.origin,
                    src_rotation=pi.rotation,
                    dst_origin=best.origin,
                    dst_rotation=best.rotation,
                    current_star_hits=cur_hits,
                    target_star_hits=best_hits,
                    star_gain=best_hits - cur_hits,
                )
            )

    star_moves.sort(key=lambda m: m.star_gain, reverse=True)

    bag_reconfig: BagReconfigMove | None = None
    if has_unplaced_storage_items or target_shape is not None:
        bag_reconfig = plan_bag_reconfiguration(
            grid.unlocked_mask, live_occ, target_shape=target_shape
        )

    star_eff = (total_active_stars / total_max_stars) if total_max_stars > 0 else 1.0
    is_optimal = (len(star_moves) == 0) and (bag_reconfig is None)

    return BoardConfigAssessment(
        items_optimally_placed=is_optimal,
        active_star_hits=total_active_stars,
        max_achievable_star_hits=total_max_stars,
        star_efficiency=star_eff,
        empty_unlocked_cells=len(empty_set),
        contiguous_2x2_pockets=_count_2x2_pockets(grid.unlocked_mask, empty_set),
        largest_empty_component=_largest_empty_component(empty_set),
        star_moves=star_moves,
        bag_reconfig=bag_reconfig,
    )
