"""Board coordinate geometry, bag-target selection, and pocket-preserving placement helpers."""

from __future__ import annotations

from typing import Any

from backpack_brawl_bot.models import Coord, ItemDef, PlacedItem, Rotation
from backpack_brawl_bot.models.schemas import rotate_cells
from backpack_brawl_bot.vision import CalibrationConfig

# Verified Ronan crafting adjacency pairs from wiki.gg guides & wikigg_recipes.json.
_RONAN_CRAFT_PARTNERS: dict[str, tuple[str, ...]] = {
    "wooden_sword": ("wooden_sword", "cactus", "iron_bar"),
    "iron_sword": ("whetstone", "iron_bar"),
    "whetstone": ("iron_sword", "fine_sword", "training_blade", "dagger"),
    "iron_bar": ("jagged_blade", "wooden_sword", "leather_armor", "heater_shield", "leather_cap"),
    "cactus": ("wooden_sword", "cactus", "spiked_shield", "heater_shield"),
    "cactrio": ("spiked_shield",),
    "jagged_blade": ("iron_bar", "training_blade", "fanged_axe"),
    "training_blade": ("whetstone", "jagged_blade"),
    "fanged_axe": ("jagged_blade", "double_ender"),
    "fanged_blade": ("tournament_lance", "fanged_blade"),
    "tournament_lance": ("fanged_blade",),
    "knight_s_razor": ("hooked_blade",),
    "hooked_blade": ("knight_s_razor",),
    "champion_s_ripper": ("knight_s_sigil",),
    "errant_lance": ("knight_s_sigil",),
    "knight_s_sigil": ("champion_s_ripper", "errant_lance", "jagged_blade"),
    "wooden_buckler": ("wooden_buckler", "tusk"),
    "tusk": ("wooden_buckler",),
    "spiked_shield": ("cactrio",),
    "heater_shield": ("iron_bar", "cactus"),
    "defender_s_shield": ("knight_s_aegis",),
    "knight_s_aegis": ("defender_s_shield",),
    "armor_kit": ("leather_armor", "chainmail", "platemail", "scalemail", "thornwall", "skull_cap", "leather_belt"),
    "leather_armor": ("iron_bar", "armor_kit"),
    "chainmail": ("armor_kit",),
    "platemail": ("armor_kit", "thornwall"),
    "scalemail": ("armor_kit", "thornwall"),
    "thornwall": ("armor_kit", "platemail", "scalemail"),
    "skull_cap": ("armor_kit",),
    "leather_belt": ("armor_kit",),
}


# Live 8.0.1 rectangular footprint overrides ONLY where wiki.gg/enrichment lags an in-game resize.
# L-shaped and T-shaped items (Leather Boots, Steadfast Boots, Woodsman's Axe) come directly from
# canonical `Catalog` cells so their open notches remain available for 1x1 placement.
_LIVE_FOOTPRINT_OVERRIDES: dict[str, tuple[int, int]] = {
    "jagged_blade": (1, 3),
    "knight_s_razor": (1, 3),
    "plate_armor": (2, 3),
    "platemail": (2, 3),
}


def _live_footprint_item_def(resolved_id: str, cat_item: ItemDef | None) -> ItemDef | None:
    """Return an ItemDef carrying the verified live in-game cell rectangle for placement & CP-SAT."""
    dims = _LIVE_FOOTPRINT_OVERRIDES.get(resolved_id)
    if dims is None:
        return cat_item
    w, h = dims
    rect_cells = tuple(Coord(row=r, col=c) for r in range(h) for c in range(w))
    if cat_item is not None:
        return cat_item.model_copy(update={"cells": rect_cells})
    return ItemDef(
        id=resolved_id,
        name=resolved_id.replace("_", " ").title(),
        cost=8,
        sell_value=4,
        rarity="epic",
        tags=["armor"],
        base_power=10.0,
        cells=rect_cells,
    )


def _cell_center(calibration: CalibrationConfig, cell: Coord) -> tuple[int, int]:
    """Convert a board (row, col) coordinate to pixel (x, y) center."""
    return calibration.cell_center(cell.row, cell.col)


def _cells_bbox_center(
    calibration: CalibrationConfig,
    cells: tuple[Coord, ...] | list[Coord] | set[Coord],
) -> tuple[int, int]:
    """Return the bounding-box pixel midpoint of `cells` (matches Unity RectTransform pivot 0.5,0.5).

    Identical to cell-average centroid for rectangles, and exact (no 20-30px drift) for L/T/Z shapes
    such as Fanged Axe, Steadfast Boots, Simple Sickle, and Grim Scythe.
    """
    pts = [_cell_center(calibration, c) for c in cells]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return round((min(xs) + max(xs)) / 2), round((min(ys) + max(ys)) / 2)


def _verified_occupied_cells(
    visual_occ: set[Coord],
    placed_items: list[PlacedItem] | None,
    catalog: Any,
    unlocked_mask: list[list[bool]] | None = None,
) -> set[Coord]:
    """Union visual occupancy with footprints of confirmed seated items (prevents thin-art knock-outs).

    Only adds a tracked item's full footprint when >= 1 of its cells is already visually occupied,
    protecting thin handles/stems (e.g. Fanged Axe, Jagged Blade, Starbloom) without ghost-blocking
    cells from sold or crafted items.
    """
    merged: set[Coord] = set(visual_occ)
    if not placed_items or catalog is None or not visual_occ:
        return merged
    rows = len(unlocked_mask) if unlocked_mask else 0
    cols = len(unlocked_mask[0]) if rows else 0
    items_map = getattr(catalog, "items", None) or {}
    for pi in placed_items:
        pdef = items_map.get(pi.item_id)
        if pdef is None:
            continue
        fp = set(pi.occupied_cells(pdef))
        if not (fp & visual_occ):
            continue
        for c in fp:
            if unlocked_mask is None or (
                0 <= c.row < rows and 0 <= c.col < cols and unlocked_mask[c.row][c.col]
            ):
                merged.add(c)
    return merged


def _predict_knockout_items(
    target_cells: tuple[Coord, ...] | set[Coord],
    placed_items: list[PlacedItem] | None,
    catalog: Any,
    occupied_cells: set[Coord] | None = None,
) -> tuple[set[Coord], list[PlacedItem]]:
    """Predict which occupied cells and tracked items would be knocked out by dropping on `target_cells`."""
    tset = set(target_cells)
    occ_overlap = (tset & set(occupied_cells)) if occupied_cells else set()
    hit_items: list[PlacedItem] = []
    if placed_items and catalog is not None:
        items_map = getattr(catalog, "items", None) or {}
        for pi in placed_items:
            pdef = items_map.get(pi.item_id)
            fp = set(pi.occupied_cells(pdef)) if pdef is not None else {pi.origin}
            if fp & tset:
                hit_items.append(pi)
                occ_overlap.update(fp & tset)
    return occ_overlap, hit_items


def _assess_drop_knockout(
    before_occ: set[Coord],
    after_occ: set[Coord],
    *,
    is_live: bool,
    before_storage_count: int | None = None,
    after_storage_count: int | None = None,
) -> tuple[bool, set[Coord], set[Coord]]:
    """Single source of truth for shimmer-safe drop knock-out detection across buy, rescue, and repack.

    Returns `(knocked_out, new_cells, displaced_cells)`:
    - Always flags net board cell loss (`len(after_occ) < len(before_occ)`).
    - On live runs, also flags Storage growth, `>= 2` displaced cells, or a 1-for-1 swap
      (`len(displaced_cells) == 1 and len(after_occ) <= len(before_occ)`), while tolerating
      1 distant glowing/shimmering cell when net board occupancy clearly grew.
    """
    new_cells = after_occ - before_occ
    displaced_cells = before_occ - after_occ
    storage_grew = (
        is_live
        and before_storage_count is not None
        and after_storage_count is not None
        and after_storage_count > before_storage_count
    )
    knocked_out = len(after_occ) < len(before_occ) or (
        is_live
        and (
            storage_grew
            or len(displaced_cells) >= 2
            or (len(displaced_cells) == 1 and len(after_occ) <= len(before_occ))
        )
    )
    return knocked_out, new_cells, displaced_cells


def _safe_revert_pickup_xy(
    calibration: CalibrationConfig,
    new_cells: set[Coord],
    fallback_xy: tuple[int, int],
    *,
    allow_blind_fallback: bool = False,
) -> tuple[int, int] | None:
    """Pick a confirmed newly occupied cell center to drag back to Storage on knock-out revert.

    Avoids dragging from an L/T-shape's empty inner bbox notch or dragging an innocent neighbor
    when the misplaced drop bounced back to Storage (`new_cells` empty on live runs).
    """
    if new_cells:
        fx, fy = fallback_xy
        best_cell = min(
            new_cells,
            key=lambda c: (
                (_cell_center(calibration, c)[0] - fx) ** 2
                + (_cell_center(calibration, c)[1] - fy) ** 2,
                c.row,
                c.col,
            ),
        )
        return _cell_center(calibration, best_cell)
    return fallback_xy if allow_blind_fallback else None


def _footprint_center(
    calibration: CalibrationConfig,
    origin: Coord,
    item_def: ItemDef | None,
    rotation: Rotation = 0,
) -> tuple[int, int]:
    """Return the bounding-box pixel center of an item's occupied cells (clamped to grid bounds)."""
    rows, cols = calibration.board_grid.rows, calibration.board_grid.cols
    clamped_origin = Coord(
        row=max(0, min(rows - 1, origin.row)),
        col=max(0, min(cols - 1, origin.col)),
    )
    if item_def is None:
        return _cell_center(calibration, clamped_origin)
    cells = PlacedItem(
        instance_id="_tmp", item_id=item_def.id, origin=origin, rotation=rotation
    ).occupied_cells(item_def)
    valid = [c for c in cells if 0 <= c.row < rows and 0 <= c.col < cols]
    if not valid:
        return _cell_center(calibration, clamped_origin)
    return _cells_bbox_center(calibration, valid)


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


def _drag_offset_y(calibration: CalibrationConfig, height_cells: int = 2) -> int:
    """Return vertical finger offset compensating for in-game 'Enable drag offset'.

    On 9:20 phones/emulators (aspect <= 0.55) Unity shifts items up by ~(1.0 + 0.5*h) cells.
    On wide 16:10 tablets (e.g. Tab S8+ 1752x2800 / 720x1151, aspect ~0.626), physical cells
    are ~2x larger so Unity's DPI-based drag offset is ~0.5*h cells (empirically verified:
    +0.5*cell_h snaps 1x1 dead-center, +1.0*cell_h snaps 2x2 dead-center).
    """
    h_clamped = max(1, min(4, int(height_cells)))
    cell_h = calibration.board_grid.height / max(1, calibration.board_grid.rows)
    aspect = calibration.resolution.width / max(1, calibration.resolution.height)
    base_cells = 0.0 if aspect > 0.55 else 1.0
    return round((base_cells + 0.5 * h_clamped) * cell_h)


def _item_row_span(item_def: ItemDef | None, rotation: Rotation = 0) -> int:
    """Return the number of board rows spanned by `item_def` at `rotation`."""
    if item_def is None or not item_def.cells:
        return 2
    rcells = rotate_cells(item_def.cells, rotation)
    return max(1, len({c.row for c in rcells})) if rcells else 2


def _rotate_tap_xy(calibration: CalibrationConfig) -> tuple[int, int]:
    """Return a safe in-bounds second-finger tap point outside board cells & HUD buttons."""
    return int(calibration.resolution.width * 0.10), int(calibration.resolution.height * 0.22)


def _sell_drop_xy(calibration: CalibrationConfig) -> tuple[int, int]:
    """Return finger drop target centered inside 'Drag here to sell'."""
    return (
        int(calibration.resolution.width * 0.50),
        int(calibration.resolution.height * 0.37) + _drag_offset_y(calibration, 2),
    )


def _banish_drop_xy(calibration: CalibrationConfig, height_cells: int = 2) -> tuple[int, int]:
    """Return finger drop target centered inside the Banishing Stone vortex."""
    fh = calibration.resolution.height
    max_y = fh - max(60, round(110 * fh / 2400))
    return (
        int(calibration.resolution.width * 0.50),
        min(max_y, int(fh * 0.66) + _drag_offset_y(calibration, height_cells)),
    )


def _button_center(calibration: CalibrationConfig, name: str) -> tuple[int, int] | None:
    """Return pixel center of a named calibration button, or None if missing."""
    roi = calibration.buttons.get(name)
    if roi is None:
        return None
    return roi.x + roi.width // 2, roi.y + roi.height // 2


def _diff_newly_unlocked(
    before_mask: list[list[bool]],
    after_mask: list[list[bool]],
) -> list[Coord]:
    """Return coordinates that transitioned from locked to unlocked."""
    newly: list[Coord] = []
    rows = min(len(before_mask), len(after_mask))
    for r in range(rows):
        cols = min(len(before_mask[r]), len(after_mask[r]))
        for c in range(cols):
            if after_mask[r][c] and not before_mask[r][c]:
                newly.append(Coord(row=r, col=c))
    return newly


def _find_bag_target_xy(
    cal: CalibrationConfig, unlocked_mask: list[list[bool]]
) -> tuple[int, int] | None:
    """Find the geometric center of a locked 2x2 block (or 1x1 cell) adjacent to unlocked cells."""
    rows = min(len(unlocked_mask), cal.board_grid.rows)
    cols = min(len(unlocked_mask[0]), cal.board_grid.cols) if rows else 0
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
            if (
                r + 1 < rows
                and c + 1 < cols
                and not unlocked_mask[r + 1][c]
                and not unlocked_mask[r][c + 1]
                and not unlocked_mask[r + 1][c + 1]
            ):
                pts = [
                    _cell_center(cal, Coord(row=rr, col=cc))
                    for rr in (r, r + 1)
                    for cc in (c, c + 1)
                ]
                return round(sum(p[0] for p in pts) / 4), round(sum(p[1] for p in pts) / 4)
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
    """Return empty unlocked cells: Champion Bag first, then vertical pairs, then singles."""
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0
    champ_first: list[Coord] = []
    tall_first: list[Coord] = []
    singles: list[Coord] = []
    for r in range(rows):
        for c in range(cols):
            coord = Coord(row=r, col=c)
            if not unlocked_mask[r][c] or coord in occupied:
                continue
            if r in (2, 3) and c in (4, 5, 6):
                champ_first.append(coord)
                continue
            below = Coord(row=r + 1, col=c)
            if r + 1 < rows and unlocked_mask[r + 1][c] and below not in occupied:
                tall_first.append(coord)
            else:
                singles.append(coord)
    return champ_first + tall_first + singles


def _bag_min_dims(label: str, cat_item: ItemDef | None = None) -> tuple[int, int]:
    """Return minimum locked-block (w, h) required to place a bag without overlapping occupied bags."""
    if cat_item is not None and cat_item.cells:
        w = max(1, len({c.col for c in cat_item.cells}))
        h = max(1, len({c.row for c in cat_item.cells}))
        return (w, h)
    low = (label or "").lower()
    if "utility pouch" in low or "utility" in low:
        return (2, 2)
    if "pouch" in low:
        return (1, 1)
    if any(k in low for k in ("stamina sack", "quiver")):
        return (1, 3)
    if any(k in low for k in ("fanny", "belt")):
        return (1, 2)
    return (2, 2)


def _shared_unlocked_edges(
    safe_mask: list[list[bool]],
    cells: tuple[tuple[int, int], ...],
    rows: int,
    cols: int,
) -> int:
    return sum(
        1
        for rr, cc in cells
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= rr + dr < rows and 0 <= cc + dc < cols and safe_mask[rr + dr][cc + dc]
    )


def _holes_left(
    safe_mask: list[list[bool]],
    cells: tuple[tuple[int, int], ...],
    rows: int,
    cols: int,
) -> int:
    """Count floor cells next to `cells` that a bag there would seal off into 1-cell holes.

    A 1-cell hole only takes a 1x1 bag, which almost never shows up, so it is wasted space.
    """
    placed = set(cells)
    holes = 0
    seen: set[tuple[int, int]] = set()
    for rr, cc in cells:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            fr, fc = rr + dr, cc + dc
            if not (0 <= fr < rows and 0 <= fc < cols) or (fr, fc) in placed or (fr, fc) in seen:
                continue
            if safe_mask[fr][fc]:
                continue
            seen.add((fr, fc))
            open_nbrs = sum(
                1
                for er, ec in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= fr + er < rows
                and 0 <= fc + ec < cols
                and not safe_mask[fr + er][fc + ec]
                and (fr + er, fc + ec) not in placed
            )
            if open_nbrs == 0:
                holes += 1
    return holes


def _locked_2x2_cells(safe_mask: list[list[bool]], rows: int, cols: int) -> set[tuple[int, int]]:
    """Return locked coordinates belonging to at least one locked 2x2 block."""
    in_2x2: set[tuple[int, int]] = set()
    for r in range(rows - 1):
        for c in range(cols - 1):
            block = ((r, c), (r + 1, c), (r, c + 1), (r + 1, c + 1))
            if not any(safe_mask[rr][cc] for rr, cc in block):
                in_2x2.update(block)
    return in_2x2


def _bag_1x3_plans(
    cal: CalibrationConfig,
    safe_mask: list[list[bool]],
    rows: int,
    cols: int,
    *,
    default_horizontal: bool = False,
) -> list[tuple[tuple[int, int], int, tuple[Coord, ...]]]:
    """Return up to 4 `((cx, cy), rot_steps, target_cells)` plans for 1x3/3x1 bags.

    PM-033: Prefer 1-wide strips outside locked 2x2 blocks so 1x3 bags never shatter
    future 2x2 bag expansion pockets.
    """
    in_2x2 = _locked_2x2_cells(safe_mask, rows, cols)
    scored: list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], int, tuple[Coord, ...]]]] = []
    for r in range(rows):
        for c in range(cols - 2):
            strip = ((r, c), (r, c + 1), (r, c + 2))
            if any(safe_mask[rr][cc] for rr, cc in strip):
                continue
            shared = _shared_unlocked_edges(safe_mask, strip, rows, cols)
            if shared > 0:
                rot_steps = 0 if default_horizontal else 1
                cells = tuple(Coord(row=rr, col=cc) for rr, cc in strip)
                preserves_2x2 = sum(1 for rc in strip if rc not in in_2x2)
                holes = _holes_left(safe_mask, strip, rows, cols)
                scored.append(
                    (
                        (1 if r <= 4 else 0, -holes, shared, preserves_2x2),
                        (_cell_center(cal, Coord(row=r, col=c + 1)), rot_steps, cells),
                    )
                )
    for r in range(rows - 2):
        for c in range(cols):
            strip = ((r, c), (r + 1, c), (r + 2, c))
            if any(safe_mask[rr][cc] for rr, cc in strip):
                continue
            shared = _shared_unlocked_edges(safe_mask, strip, rows, cols)
            if shared > 0:
                rot_steps = 1 if default_horizontal else 0
                cells = tuple(Coord(row=rr, col=cc) for rr, cc in strip)
                preserves_2x2 = sum(1 for rc in strip if rc not in in_2x2)
                holes = _holes_left(safe_mask, strip, rows, cols)
                scored.append(
                    (
                        (1 if r <= 3 else 0, -holes, shared, preserves_2x2),
                        (_cell_center(cal, Coord(row=r + 1, col=c)), rot_steps, cells),
                    )
                )
    scored.sort(key=lambda pair: pair[0], reverse=True)
    # Pick non-overlapping 1x3 strips first so tries cover distinct board regions (not shifted copies).
    picked: list[tuple[tuple[int, int], int, tuple[Coord, ...]]] = []
    used_cells: set[tuple[int, int]] = set()
    for _, plan in scored:
        plan_rc = {(c.row, c.col) for c in plan[2]}
        if not (plan_rc & used_cells):
            picked.append(plan)
            used_cells.update(plan_rc)
            if len(picked) >= 4:
                break
    if len(picked) < 4:
        for _, plan in scored:
            if plan not in picked:
                picked.append(plan)
                if len(picked) >= 4:
                    break
    return picked


def _bag_1x3_targets(
    cal: CalibrationConfig, safe_mask: list[list[bool]], rows: int, cols: int
) -> list[tuple[int, int]]:
    return [xy for xy, _rot, _cells in _bag_1x3_plans(cal, safe_mask, rows, cols)]


def _bag_candidate_plans(
    cal: CalibrationConfig,
    unlocked_mask: list[list[bool]],
    *,
    min_w: int = 1,
    min_h: int = 1,
) -> list[tuple[tuple[int, int], int, tuple[Coord, ...]]]:
    """Return up to 4 `((cx, cy), required_rot_steps, target_cells)` plans for placing a bag."""
    rows = min(len(unlocked_mask), cal.board_grid.rows)
    cols = min(len(unlocked_mask[0]), cal.board_grid.cols) if rows else 0
    # Starting-bag cells are forced to bag only when the mask shows none of them, which means the
    # read failed. Otherwise trust the mask: players move bags, and a hole such as (2, 4)/(3, 4)
    # must stay a valid target so the bag group closes up.
    hero_bag_cells = {(2, 4), (2, 5), (2, 6), (3, 4), (3, 5), (3, 6)}
    safe_mask = [list(row) for row in unlocked_mask]
    if not any(sr < rows and sc < cols and safe_mask[sr][sc] for sr, sc in hero_bag_cells):
        for sr, sc in hero_bag_cells:
            if sr < rows and sc < cols:
                safe_mask[sr][sc] = True

    default_horiz = min_w > min_h
    if max(min_w, min_h) >= 3 and min(min_w, min_h) == 1:
        return _bag_1x3_plans(cal, safe_mask, rows, cols, default_horizontal=default_horiz)

    is_strict_1x2 = max(min_w, min_h) == 2 and min(min_w, min_h) == 1
    if not is_strict_1x2:
        scored_2x2: list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], int, tuple[Coord, ...]]]] = []
        for r in range(min(rows - 1, 5)):
            for c in range(cols - 1):
                block = ((r, c), (r + 1, c), (r, c + 1), (r + 1, c + 1))
                if any(safe_mask[rr][cc] for rr, cc in block):
                    continue
                shared = _shared_unlocked_edges(safe_mask, block, rows, cols)
                if shared <= 0:
                    continue
                holes = _holes_left(safe_mask, block, rows, cols)
                coords = tuple(Coord(row=rr, col=cc) for rr, cc in block)
                xy = _cells_bbox_center(cal, coords)
                center_pref = 1 if (2 <= c <= 6) else 0
                # Reward tightly wrapping around the central 2x3 Hero Bag (rows 2..3, cols 4..6)
                # and strictly prioritize avoiding fragmented holes over arbitrary r <= 3 bias.
                hero_ring_adj = sum(
                    1
                    for rr, cc in block
                    if any((rr + dr, cc + dc) in hero_bag_cells for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))
                )
                scored_2x2.append(
                    ((-holes, shared, hero_ring_adj, 1 if r <= 4 else 0, center_pref), (xy, 0, coords))
                )
        if scored_2x2:
            scored_2x2.sort(key=lambda pair: pair[0], reverse=True)
            return [plan for _, plan in scored_2x2[:4]]

    if min_w >= 2 and min_h >= 2:
        return []

    in_2x2 = _locked_2x2_cells(safe_mask, rows, cols)
    scored_1x2: list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], int, tuple[Coord, ...]]]] = []
    scored_1x1: list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], int, tuple[Coord, ...]]]] = []
    for r in range(rows):
        for c in range(cols):
            if safe_mask[r][c]:
                continue
            adj_c = _shared_unlocked_edges(safe_mask, ((r, c),), rows, cols)
            if adj_c <= 0:
                continue
            safe_row = 1 if r <= 4 else 0
            added_pair = False
            if r + 1 < rows and not safe_mask[r + 1][c]:
                pair_v = ((r, c), (r + 1, c))
                adj_b = _shared_unlocked_edges(safe_mask, ((r + 1, c),), rows, cols)
                holes = _holes_left(safe_mask, pair_v, rows, cols)
                preserves_2x2 = sum(1 for rc in pair_v if rc not in in_2x2)
                coords = (Coord(row=r, col=c), Coord(row=r + 1, col=c))
                rot_v = 1 if default_horiz else 0
                scored_1x2.append(
                    (
                        (safe_row, -holes, adj_c + adj_b, preserves_2x2),
                        (_cells_bbox_center(cal, coords), rot_v, coords),
                    )
                )
                added_pair = True
            if c + 1 < cols and not safe_mask[r][c + 1]:
                pair_h = ((r, c), (r, c + 1))
                adj_r = _shared_unlocked_edges(safe_mask, ((r, c + 1),), rows, cols)
                holes = _holes_left(safe_mask, pair_h, rows, cols)
                preserves_2x2 = sum(1 for rc in pair_h if rc not in in_2x2)
                coords = (Coord(row=r, col=c), Coord(row=r, col=c + 1))
                rot_h = 0 if default_horiz else 1
                scored_1x2.append(
                    (
                        (safe_row, -holes, adj_c + adj_r, preserves_2x2),
                        (_cells_bbox_center(cal, coords), rot_h, coords),
                    )
                )
                added_pair = True
            if not added_pair:
                preserves_2x2 = 1 if (r, c) not in in_2x2 else 0
                coords = (Coord(row=r, col=c),)
                scored_1x1.append(
                    ((safe_row, 0, adj_c, preserves_2x2), (_cell_center(cal, coords[0]), 0, coords))
                )
    scored_1x2.sort(key=lambda pair: pair[0], reverse=True)
    if min_w * min_h >= 2:
        return [plan for _, plan in scored_1x2[:4]]
    scored_1x1.sort(key=lambda pair: pair[0], reverse=True)
    return ([plan for _, plan in scored_1x2] + [plan for _, plan in scored_1x1])[:4]


def _bag_candidate_targets(
    cal: CalibrationConfig,
    unlocked_mask: list[list[bool]],
    *,
    min_w: int = 1,
    min_h: int = 1,
) -> list[tuple[int, int]]:
    """Return up to 4 candidate locked targets matching exact bag footprint (2x2, 1x3, 1x2, or 1x1)."""
    return [
        xy
        for xy, _rot, _cells in _bag_candidate_plans(
            cal, unlocked_mask, min_w=min_w, min_h=min_h
        )
    ]


def _has_placement_room(
    cal: CalibrationConfig,
    unlocked_mask: list[list[bool]],
    empty_cells: list[Coord] | tuple[Coord, ...],
) -> bool:
    """True when a reroll could still pay off: an empty bag cell, or floor for a new bag.

    Bag room means a 1x2 floor pocket touching the current bag area (the smallest bag size
    that shows up in practice; Fanny Pack, Toolbox). Without either, extra rerolls only find
    items the bot cannot seat.
    """
    if empty_cells:
        return True
    return bool(_bag_candidate_targets(cal, unlocked_mask, min_w=2, min_h=1))


def _has_contiguous_pocket(empty_cells: list[Coord], w: int, h: int) -> bool:
    """Return True if empty_cells contains a contiguous w×h (or rotated h×w) rectangle."""
    w = max(1, int(w))
    h = max(1, int(h))
    if len(empty_cells) < w * h:
        return False
    if w == 1 and h == 1:
        return bool(empty_cells)
    empty_set = set(empty_cells)
    for r_span, c_span in {(h, w), (w, h)}:
        for c0 in empty_cells:
            if all(
                Coord(row=c0.row + dr, col=c0.col + dc) in empty_set
                for dr in range(r_span)
                for dc in range(c_span)
            ):
                return True
    return False


def _exact_pocket_plans(
    cal: CalibrationConfig,
    empty_cells: list[Coord],
    w: int,
    h: int,
    *,
    limit: int = 4,
) -> list[tuple[tuple[int, int], int, int, tuple[Coord, ...]]]:
    """Return up to `limit` exact `((cx, cy), rot_steps, row_span, target_cells)` plans for a `w×h` item."""
    w = max(1, int(w))
    h = max(1, int(h))
    if len(empty_cells) < w * h:
        return []
    empty_set = set(empty_cells)

    cells_in_2x2: set[Coord] = set()
    if w * h < 4:
        for c0 in empty_cells:
            blk = (
                c0,
                Coord(row=c0.row + 1, col=c0.col),
                Coord(row=c0.row, col=c0.col + 1),
                Coord(row=c0.row + 1, col=c0.col + 1),
            )
            if all(c in empty_set for c in blk[1:]):
                cells_in_2x2.update(blk)

    orientations: list[tuple[int, int, int]] = [(h, w, 0)]
    if w != h:
        orientations.append((w, h, 1))

    scored: list[
        tuple[tuple[int, int, int, int], tuple[tuple[int, int], int, int, tuple[Coord, ...]]]
    ] = []
    seen: set[tuple[tuple[int, int], int]] = set()
    for r_span, c_span, rot_steps in orientations:
        for c0 in empty_cells:
            rect = tuple(
                Coord(row=c0.row + dr, col=c0.col + dc)
                for dr in range(r_span)
                for dc in range(c_span)
            )
            if not all(c in empty_set for c in rect):
                continue
            xy = _cells_bbox_center(cal, rect)
            key = (xy, rot_steps)
            if key in seen:
                continue
            seen.add(key)
            rect_set = set(rect)
            wall_contact = sum(
                1
                for c in rect
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if Coord(row=c.row + dr, col=c.col + dc) not in empty_set
                and Coord(row=c.row + dr, col=c.col + dc) not in rect_set
            )
            preserves_2x2 = 1 if (w * h >= 4 or not any(c in cells_in_2x2 for c in rect)) else 0
            safe_row = 1 if max(c.row for c in rect) <= 4 else 0
            prefer_upright = 1 if rot_steps == 0 else 0
            scored.append(
                (
                    (preserves_2x2, safe_row, wall_contact, prefer_upright),
                    (xy, rot_steps, r_span, rect),
                )
            )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in scored[:limit]]


def _exact_pocket_targets(
    cal: CalibrationConfig,
    empty_cells: list[Coord],
    w: int,
    h: int,
    *,
    limit: int = 4,
) -> list[tuple[tuple[int, int], int, int]]:
    """Return up to `limit` exact `((cx, cy), rot_steps, row_span)` targets for a `w×h` item.

    Supports upright `(w, h)` (`rot_steps=0`) and 90°-rotated `(h, w)` (`rot_steps=1`)
    rectangles of any dimension (including `1×3`, `3×1`, `2×2`, `2×3`, `1×2`, `2×1`).
    """
    return [
        (xy, rot_steps, r_span)
        for xy, rot_steps, r_span, _rect in _exact_pocket_plans(
            cal, empty_cells, w, h, limit=limit
        )
    ]


def _board_candidate_targets(
    cal: CalibrationConfig,
    unlocked_mask: list[list[bool]],
    empty_cells: list[Coord],
    is_2x2: bool = False,
    partner_cells: set[Coord] | None = None,
    is_1x1: bool = False,
) -> list[tuple[int, int]]:
    """Return up to 5 candidate board targets, packing small items against walls to preserve 2x2 pockets."""
    empty_set = set(empty_cells)
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0

    cells_in_2x2: set[Coord] = set()
    for c0 in empty_cells:
        block = (
            c0,
            Coord(row=c0.row + 1, col=c0.col),
            Coord(row=c0.row, col=c0.col + 1),
            Coord(row=c0.row + 1, col=c0.col + 1),
        )
        if all(c in empty_set for c in block[1:]):
            cells_in_2x2.update(block)

    def _adj_score(cells: tuple[Coord, ...]) -> int:
        if not partner_cells:
            return 0
        return sum(
            1
            for cell in cells
            if any(
                Coord(row=cell.row + dr, col=cell.col + dc) in partner_cells
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
        )

    def _wall_contact(cells: tuple[Coord, ...]) -> int:
        cell_set = set(cells)
        return sum(
            1
            for cell in cells
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if Coord(row=cell.row + dr, col=cell.col + dc) not in empty_set
            and Coord(row=cell.row + dr, col=cell.col + dc) not in cell_set
        )

    def _preserves_2x2(cells: tuple[Coord, ...]) -> int:
        return 0 if any(c in cells_in_2x2 for c in cells) else 1

    def _safe_row(cells: tuple[Coord, ...]) -> int:
        return 1 if max(c.row for c in cells) <= 4 else 0

    scored_2x2: list[tuple[tuple[int, int, int, int], tuple[int, int]]] = []
    scored_v: list[tuple[tuple[int, int, int, int, int], tuple[int, int]]] = []
    scored_h: list[tuple[tuple[int, int, int, int, int], tuple[int, int]]] = []
    scored_1x1: list[tuple[tuple[int, int, int, int, int], tuple[int, int]]] = []
    seen: set[tuple[int, int]] = set()

    if is_2x2:
        for c0 in empty_cells:
            block = (
                c0,
                Coord(row=c0.row + 1, col=c0.col),
                Coord(row=c0.row, col=c0.col + 1),
                Coord(row=c0.row + 1, col=c0.col + 1),
            )
            if c0.row + 1 < rows and c0.col + 1 < cols and all(c in empty_set for c in block[1:]):
                pts = [_cell_center(cal, c) for c in block]
                xy = (round(sum(p[0] for p in pts) / 4), round(sum(p[1] for p in pts) / 4))
                if xy not in seen:
                    seen.add(xy)
                    scored_2x2.append(((_adj_score(block), _safe_row(block), _wall_contact(block), 3), xy))

    for c0 in empty_cells:
        c_b = Coord(row=c0.row + 1, col=c0.col)
        if c0.row + 1 < rows and c_b in empty_set:
            p1, p2 = _cell_center(cal, c0), _cell_center(cal, c_b)
            xy = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            if xy not in seen:
                seen.add(xy)
                pair = (c0, c_b)
                scored_v.append(((_adj_score(pair), _preserves_2x2(pair), _safe_row(pair), _wall_contact(pair), 2), xy))

    for c0 in empty_cells:
        c_r = Coord(row=c0.row, col=c0.col + 1)
        if c0.col + 1 < cols and c_r in empty_set:
            p1, p2 = _cell_center(cal, c0), _cell_center(cal, c_r)
            xy = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            if xy not in seen:
                seen.add(xy)
                pair = (c0, c_r)
                scored_h.append(((_adj_score(pair), _preserves_2x2(pair), _safe_row(pair), _wall_contact(pair), 2), xy))

    for c0 in empty_cells:
        xy = _cell_center(cal, c0)
        if xy not in seen:
            seen.add(xy)
            scored_1x1.append(((_adj_score((c0,)), _preserves_2x2((c0,)), _safe_row((c0,)), _wall_contact((c0,)), 1), xy))

    for bucket in (scored_2x2, scored_v, scored_h, scored_1x1):
        bucket.sort(key=lambda pair: pair[0], reverse=True)

    out: list[tuple[int, int]] = []
    buckets: list[Any] = [scored_1x1, scored_v, scored_h] if is_1x1 else [scored_2x2, scored_v, scored_h, scored_1x1]
    max_len = max((len(b) for b in buckets), default=0)
    for idx in range(max_len):
        for bucket in buckets:
            if idx < len(bucket):
                xy = bucket[idx][1]
                if xy not in out:
                    out.append(xy)
                    if len(out) >= 5:
                        return out
    return out
