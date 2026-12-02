"""MaaFramework CustomRecognition and CustomAction implementations."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from backpack_brawl_bot.automation.controller import DeviceController
from backpack_brawl_bot.models import (
    Catalog,
    Coord,
    GameState,
    GridState,
    HeroDef,
    ItemDef,
    MoveOp,
    PlacedItem,
    PlacementSolution,
    Rotation,
    ScreenState,
    load_heroes,
    slugify_name,
)
from backpack_brawl_bot.models.guide_rules import load_optimized_strategy, reroll_cost
from backpack_brawl_bot.solver import (
    BagReconfigMove,
    PlacementSolver,
    ShopAction,
    ShopPolicy,
    assess_board_configuration,
    build_move_plan,
    compute_board_stats,
    plan_bag_reconfiguration,
    rank_star_optimal_targets,
)
from backpack_brawl_bot.solver.enoch_strategy import (
    ENOCH_ENABLE_SELL_WEAK,
    ENOCH_MAX_REROLLS_PER_ROUND,
    ENOCH_STAMINA_OVERDRAFT_PENALTY,
    score_enoch_boon,
    score_enoch_offer,
)
from backpack_brawl_bot.solver.live_repacker import plan_minimum_move_repack
from backpack_brawl_bot.solver.ronan_strategy import score_ronan_boon, score_ronan_offer
from backpack_brawl_bot.solver.synergy import get_dynamic_craft_partners
from backpack_brawl_bot.state import PersistentBoardTracker, TrackedItem
from backpack_brawl_bot.vision import BoardRecognizer, CalibrationConfig
from backpack_brawl_bot.vision.board_matcher import BoardItemRecognizer
from backpack_brawl_bot.vision.obb_detector import get_default_obb_detector
from backpack_brawl_bot.vision.shop_matcher import ShopMatcher
from backpack_brawl_bot.vision.tooltip import (
    ItemTooltip,
    inspect_shop_offer_tooltip,
    load_tooltip_cache,
    parse_tooltip_texts,
)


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
    """Return the geometric pixel center of an item's occupied cells (clamped to grid bounds)."""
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
    pts = [_cell_center(calibration, c) for c in valid]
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


def _drag_offset_y(calibration: CalibrationConfig, height_cells: int = 2) -> int:
    """Return vertical finger offset compensating for in-game 'Enable drag offset'.

    Empirically verified on 720x1600 / 1080x2400: the game lifts the bottom edge of the held
    item ~1 cell above the finger, so item center sits ~(1.0 + 0.5 * height_cells) cells above
    the finger (180px for 1-row, 240px for 2-row, 300px for 3-row at 2400px height).
    """
    h_clamped = max(1, min(4, int(height_cells)))
    return round((120 + 60 * h_clamped) * calibration.resolution.height / 2400)


def _item_row_span(item_def: ItemDef | None, rotation: Rotation = 0) -> int:
    """Return the number of board rows spanned by `item_def` at `rotation`."""
    if item_def is None or not item_def.cells:
        return 2
    from backpack_brawl_bot.models.schemas import rotate_cells

    rcells = rotate_cells(item_def.cells, rotation)
    return max(1, len({c.row for c in rcells})) if rcells else 2


def _rotate_tap_xy(calibration: CalibrationConfig) -> tuple[int, int]:
    """Return a safe in-bounds second-finger tap point for drag_and_rotate."""
    return int(calibration.resolution.width * 0.85), int(calibration.resolution.height * 0.55)


def _sell_drop_xy(calibration: CalibrationConfig) -> tuple[int, int]:
    """Return finger drop target so held items land centered inside 'Drag here to sell'.

    The in-game sell box spans x=10%..90%, y=30.5%..43.5% (center 50%, 37%). Adding a 2-row
    drag offset (+240/2400) places 1-row, 2-row, and 3-row items cleanly inside the sell box.
    """
    return (
        int(calibration.resolution.width * 0.50),
        int(calibration.resolution.height * 0.37) + _drag_offset_y(calibration, 2),
    )


def _find_storage_item_blobs(
    frame: Any,
    calibration: CalibrationConfig,
) -> list[dict[str, Any]]:
    """Detect item blobs in the dark Storage tray using HSV foreground + distance transform.

    Uses the deepest interior pixel (`distanceTransform` argmax) of each connected component
    so pickup hits solid item pixels even on L-shaped or diagonal items, masks out the
    `Storage ▲` pill, and tags dark reddish-brown 2x2 leather bags so rescue can place them
    on locked stone cells instead of unseating unlocked board items.
    """
    if frame is None or not hasattr(frame, "shape") or frame.ndim < 3:
        return []
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 64 or fw < 64:
        return []
    y0 = int(fh * 0.844)
    y1 = int(fh * 0.990)
    roi = frame[y0:y1, :]
    if roi.size == 0 or float(roi.std()) < 8.0:
        return []

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Mask out the "Storage ▲" toggle pill (x=36%..64%, y<=88.0%) so Storage rescue and
    # tooltip clicks can never accidentally tap open the Storage drawer.
    pill_y1 = max(0, int(fh * 0.880) - y0)
    pill_x0, pill_x1 = int(fw * 0.36), int(fw * 0.64)

    cell_w = max(12.0, float(calibration.board_grid.width) / max(1, calibration.board_grid.cols))
    cell_h = max(12.0, float(calibration.board_grid.height) / max(1, calibration.board_grid.rows))

    # Pass 0 (Trained YOLO11-OBB ONNX Detector): exact oriented bounding boxes for rotated
    # Storage bags (1x1..2x3) and items (1x1..1x4) on live phone frames (~15ms on CPU).
    obb_blobs: list[dict[str, Any]] = []
    obb_det = get_default_obb_detector()
    if obb_det.is_available and float(frame[: int(fh * 0.45)].std()) >= 12.0:
        obb_blobs = obb_det.detect_storage_blobs(frame, calibration)
        if obb_blobs:
            return obb_blobs

    # Pass 1 (Dedicated Bag Detector): detect dark brown leather bags (Medium Bag, Leather Belt),
    # dark grey steel bags (Armor Pack), and dark green bags (Champion's Bag / Stamina Sack)
    # without merging adjacent bright items or shattering dark grey bags into inner stitching specks.
    bag_fg = (
        (v_ch >= 42)
        & (v_ch <= 96)
        & (
            (h_ch <= 22)
            | (h_ch >= 165)
            | (s_ch <= 55)
            | ((h_ch >= 23) & (h_ch <= 85) & (s_ch <= 120) & (v_ch <= 88))
            | ((h_ch >= 38) & (h_ch <= 85))
        )
    ).astype(np.uint8) * 255
    bag_fg[:pill_y1, pill_x0:pill_x1] = 0
    bag_fg = cv2.morphologyEx(
        bag_fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    bag_fg = cv2.morphologyEx(
        bag_fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    n_bag, bag_labels, bag_stats, _ = cv2.connectedComponentsWithStats(bag_fg)
    blobs: list[dict[str, Any]] = []
    bag_boxes: list[tuple[int, int, int, int]] = []
    bag_min_area = int(cell_h * cell_h * 0.82)
    for b_idx in range(1, n_bag):
        b_area = int(bag_stats[b_idx, cv2.CC_STAT_AREA])
        if b_area < bag_min_area:
            continue
        bx = int(bag_stats[b_idx, cv2.CC_STAT_LEFT])
        by = int(bag_stats[b_idx, cv2.CC_STAT_TOP]) + y0
        bw = int(bag_stats[b_idx, cv2.CC_STAT_WIDTH])
        bh = int(bag_stats[b_idx, cv2.CC_STAT_HEIGHT])
        pts_xy = np.argwhere(bag_labels == b_idx)[:, ::-1].astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts_xy)
        rot_fill = float(b_area) / max(1.0, float(rw * rh))
        if rot_fill < 0.63:
            continue
        short_cells = min(float(rw), float(rh)) / cell_h
        long_cells = max(float(rw), float(rh)) / cell_h
        b_mask = (bag_labels == b_idx).astype(np.uint8)
        b_pad = cv2.copyMakeBorder(b_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        b_dist = cv2.distanceTransform(b_pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        _, _, _, b_loc = cv2.minMaxLoc(b_dist)
        px = int(b_loc[0])
        py = int(b_loc[1]) + y0
        bag_boxes.append((bx, by, bx + bw, by + bh))
        blobs.append(
            {
                "x": px,
                "y": py,
                "bx": bx,
                "by": by,
                "w": bw,
                "h": bh,
                "area": b_area,
                "is_likely_bag": True,
                "est_width_cells": 2 if short_cells >= 1.45 else 1,
                "est_height_cells": 2 if long_cells >= 1.45 else 1,
            }
        )

    # Pass 2 (Standard Item Detector): crisp bright/saturated item segmentation.
    fg = ((v_ch > 62) | ((s_ch > 100) & (v_ch > 42))).astype(np.uint8) * 255
    fg[:pill_y1, pill_x0:pill_x1] = 0

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    min_area = max(250, int(fw * fh * 0.00045))

    for idx in range(1, n_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        bx = int(stats[idx, cv2.CC_STAT_LEFT])
        by = int(stats[idx, cv2.CC_STAT_TOP]) + y0
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        comp_mask = (labels == idx).astype(np.uint8)
        comp_pad = cv2.copyMakeBorder(comp_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dist = cv2.distanceTransform(comp_pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        _, _, _, max_loc = cv2.minMaxLoc(dist)
        px = int(max_loc[0])
        py = int(max_loc[1]) + y0
        # Suppress inner stitching specks or duplicate detections already claimed by Pass 1 bags.
        if any(x1 <= px <= x2 and y1b <= py <= y2b for x1, y1b, x2, y2b in bag_boxes):
            continue

        comp_h = h_ch[labels == idx]
        comp_s = s_ch[labels == idx]
        comp_v = v_ch[labels == idx]
        mean_v = float(np.mean(comp_v))
        p90_v = float(np.percentile(comp_v, 90))
        fill = float(area) / max(1, bw * bh)
        red_brown_frac = float(
            np.mean(((comp_h <= 20) | (comp_h >= 165)) & (comp_v < 115) & (comp_s >= 50))
        )
        green_bag_frac = float(
            np.mean((comp_h >= 38) & (comp_h <= 85) & (comp_v < 115) & (comp_s >= 35))
        )
        grey_bag_frac = float(
            np.mean((comp_s <= 48) & (comp_v >= 38) & (comp_v < 112))
        )
        is_likely_bag = (
            area >= int(cell_h * cell_h * 1.4)
            and p90_v < 120.0
            and mean_v < 90.0
            and fill >= 0.55
            and (red_brown_frac >= 0.70 or green_bag_frac >= 0.55 or grey_bag_frac >= 0.65)
        )
        est_width_cells = 1 if bw < 1.35 * cell_w else 2
        est_height_cells = 1 if bh < 1.35 * cell_h else 2
        # Curved/L-shaped items (e.g. Banana, Tusk, Sickle) have hollow 2x2 bounding boxes
        # (fill < 0.62) and fit into 1x2 pockets; don't over-constrain them to 2x2 squares.
        if (
            not is_likely_bag
            and est_width_cells == 2
            and est_height_cells == 2
            and fill < 0.62
        ):
            est_width_cells = 1
        blobs.append(
            {
                "x": px,
                "y": py,
                "bx": bx,
                "by": by,
                "w": bw,
                "h": bh,
                "area": area,
                "is_likely_bag": is_likely_bag,
                "est_width_cells": est_width_cells,
                "est_height_cells": est_height_cells,
            }
        )
    blobs.sort(key=lambda b: (b["x"], b["y"]))
    return blobs


def _is_storage_drawer_open(frame: Any) -> bool:
    """Return True if the expandable Storage drawer is open (shifting the Inventory grid upward).

    When Storage is expanded, y=64%..79%, x=20%..80% is the uniform dark-brown Storage canvas
    (std ~8.5, mean ~49), versus the textured board grid (std ~30) when Storage is closed.
    """
    if frame is None or not hasattr(frame, "shape") or frame.ndim < 3:
        return False
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 200 or fw < 200:
        return False
    roi = frame[int(fh * 0.64) : int(fh * 0.79), int(fw * 0.20) : int(fw * 0.80)]
    if roi.size == 0:
        return False
    mean_val = float(roi.mean())
    std_val = float(roi.std())
    return 10.0 < mean_val < 72.0 and std_val < 15.0


def _is_dimmed_modal_open(frame: Any) -> bool:
    """Return True if a dimmed popup/craft-recipe modal covers the Shop (mean ~33 vs ~136 normal)."""
    if frame is None or not hasattr(frame, "shape") or frame.ndim < 3:
        return False
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 200 or fw < 200:
        return False
    top_right = frame[int(fh * 0.13) : int(fh * 0.20), int(fw * 0.88) : int(fw * 0.97)]
    left_strip = frame[int(fh * 0.18) : int(fh * 0.35), int(fw * 0.02) : int(fw * 0.10)]
    if top_right.size == 0 or left_strip.size == 0:
        return False
    tr_mean = float(top_right.mean())
    ls_mean = float(left_strip.mean())
    return 10.0 < tr_mean < 65.0 and 10.0 < ls_mean < 65.0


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


def _call_shop_policy(
    policy: ShopPolicy,
    state: GameState,
    catalog: Catalog,
    hero_def: HeroDef | None,
    stamina_overdraft_penalty: float | None = None,
) -> list[ShopAction]:
    """Invoke `policy.choose_actions`, passing `hero` and `stamina_overdraft_penalty` when supported."""
    params = inspect.signature(policy.choose_actions).parameters
    kwargs: dict[str, Any] = {}
    if "hero" in params:
        kwargs["hero"] = hero_def
    if "stamina_overdraft_penalty" in params and stamina_overdraft_penalty is not None:
        kwargs["stamina_overdraft_penalty"] = stamina_overdraft_penalty
    return policy.choose_actions(state, catalog, **kwargs)


def _call_solver(
    solver: PlacementSolver,
    grid: GridState,
    catalog: Catalog,
    hero_def: HeroDef | None,
    prior_placements: list[PlacedItem] | None,
    stamina_overdraft_penalty: float | None = None,
) -> PlacementSolution:
    """Invoke `solver.solve`, passing stamina/prior kwargs when supported."""
    params = inspect.signature(solver.solve).parameters
    kwargs: dict[str, Any] = {}
    if "stamina_regen" in params and hero_def is not None:
        kwargs["stamina_regen"] = hero_def.stamina_regen
    if "prior_placements" in params and prior_placements is not None:
        kwargs["prior_placements"] = prior_placements
    if "stamina_overdraft_penalty" in params and stamina_overdraft_penalty is not None:
        kwargs["stamina_overdraft_penalty"] = stamina_overdraft_penalty
    return solver.solve(grid, catalog, **kwargs)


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


def _bag_candidate_targets(
    cal: CalibrationConfig,
    unlocked_mask: list[list[bool]],
    *,
    min_w: int = 1,
    min_h: int = 1,
) -> list[tuple[int, int]]:
    """Return up to 4 candidate locked targets matching exact bag footprint (2x2, 1x3, 1x2, or 1x1)."""
    rows = min(len(unlocked_mask), cal.board_grid.rows)
    cols = min(len(unlocked_mask[0]), cal.board_grid.cols) if rows else 0
    # Never place a new bag over Ronan's permanent center Champion's Bag (rows 2..3, cols 4..6).
    safe_mask = [list(row) for row in unlocked_mask]
    for sr in (2, 3):
        for sc in (4, 5, 6):
            if sr < rows and sc < cols:
                safe_mask[sr][sc] = True
    scored_2x2: list[tuple[tuple[int, int, int], tuple[int, int]]] = []
    scored_1x3: list[tuple[tuple[int, int], tuple[int, int]]] = []
    scored_1x2: list[tuple[tuple[int, int], tuple[int, int]]] = []
    scored_1x1: list[tuple[tuple[int, int], tuple[int, int]]] = []

    # Exact 1x3 / 3x1 contiguous locked strips (for 3-cell straight bags like Stamina Sack / Leather Belt).
    if max(min_w, min_h) >= 3 and min(min_w, min_h) == 1:
        for r in range(rows):
            for c in range(cols - 2):
                strip = ((r, c), (r, c + 1), (r, c + 2))
                if any(safe_mask[rr][cc] for rr, cc in strip):
                    continue
                shared = sum(
                    1
                    for rr, cc in strip
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= rr + dr < rows and 0 <= cc + dc < cols and safe_mask[rr + dr][cc + dc]
                )
                if shared <= 0:
                    continue
                safe_row = 1 if r <= 4 else 0
                xy = _cell_center(cal, Coord(row=r, col=c + 1))
                scored_1x3.append(((safe_row, shared), xy))
        for r in range(rows - 2):
            for c in range(cols):
                strip = ((r, c), (r + 1, c), (r + 2, c))
                if any(safe_mask[rr][cc] for rr, cc in strip):
                    continue
                shared = sum(
                    1
                    for rr, cc in strip
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= rr + dr < rows and 0 <= cc + dc < cols and safe_mask[rr + dr][cc + dc]
                )
                if shared <= 0:
                    continue
                safe_row = 1 if r <= 3 else 0
                xy = _cell_center(cal, Coord(row=r + 1, col=c))
                scored_1x3.append(((safe_row, shared), xy))
        scored_1x3.sort(key=lambda pair: pair[0], reverse=True)
        return [xy for _, xy in scored_1x3[:4]]

    for r in range(min(rows - 1, 5)):
        for c in range(cols - 1):
            block = ((r, c), (r + 1, c), (r, c + 1), (r + 1, c + 1))
            if any(safe_mask[rr][cc] for rr, cc in block):
                continue
            shared_edges = sum(
                1
                for rr, cc in block
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= rr + dr < rows
                and 0 <= cc + dc < cols
                and safe_mask[rr + dr][cc + dc]
            )
            if shared_edges <= 0:
                continue
            pts = [_cell_center(cal, Coord(row=rr, col=cc)) for rr, cc in block]
            xy = (round(sum(p[0] for p in pts) / 4), round(sum(p[1] for p in pts) / 4))
            # Prefer safe upper/side rows (r<=3), then maximize shared unlocked edges so bags
            # expand into a contiguous rectangle with zero internal locked trenches.
            safe_row = 1 if r <= 3 else 0
            side_pref = 3 if c >= 7 else (2 if c <= 1 else 1)
            scored_2x2.append(((safe_row, shared_edges, side_pref), xy))

    if scored_2x2:
        scored_2x2.sort(key=lambda pair: pair[0], reverse=True)
        return [xy for _, xy in scored_2x2[:4]]

    # 2x2 bags MUST NOT fall back to 1x2 or 1x1 strips (would overlap & unseat existing occupied bags!).
    if min_w >= 2 and min_h >= 2:
        return []

    for r in range(rows):
        for c in range(cols):
            if safe_mask[r][c]:
                continue
            adj_c = sum(
                1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= r + dr < rows and 0 <= c + dc < cols and safe_mask[r + dr][c + dc]
            )
            if adj_c <= 0:
                continue
            safe_row = 1 if r <= 4 else 0
            if r + 1 < rows and not safe_mask[r + 1][c]:
                adj_b = sum(
                    1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= r + 1 + dr < rows
                    and 0 <= c + dc < cols
                    and safe_mask[r + 1 + dr][c + dc]
                )
                p1 = _cell_center(cal, Coord(row=r, col=c))
                p2 = _cell_center(cal, Coord(row=r + 1, col=c))
                scored_1x2.append(((safe_row, adj_c + adj_b), ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)))
            elif c + 1 < cols and not safe_mask[r][c + 1]:
                adj_r = sum(
                    1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= r + dr < rows
                    and 0 <= c + 1 + dc < cols
                    and safe_mask[r + dr][c + 1 + dc]
                )
                p1 = _cell_center(cal, Coord(row=r, col=c))
                p2 = _cell_center(cal, Coord(row=r, col=c + 1))
                scored_1x2.append(((safe_row, adj_c + adj_r), ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)))
            else:
                scored_1x1.append(((safe_row, adj_c), _cell_center(cal, Coord(row=r, col=c))))
    scored_1x2.sort(key=lambda pair: pair[0], reverse=True)
    if min_w * min_h >= 2:
        return [xy for _, xy in scored_1x2[:4]]
    scored_1x1.sort(key=lambda pair: pair[0], reverse=True)
    return ([xy for _, xy in scored_1x2] + [xy for _, xy in scored_1x1])[:4]


# Verified Ronan crafting adjacency pairs from wiki.gg guides & wikigg_recipes.json.
# Note: For 3+ item recipes (Basic_Guide), the first (hub) item must connect to all other ingredients.
_RONAN_CRAFT_PARTNERS: dict[str, tuple[str, ...]] = {
    "wooden_sword": ("wooden_sword", "cactus", "whetstone"),
    "iron_sword": ("whetstone",),
    "whetstone": ("iron_sword", "wooden_sword", "fine_sword", "dagger"),
    "cactus": ("wooden_sword", "cactus", "spiked_shield"),
    "cactrio": ("spiked_shield",),
    "jagged_blade": ("training_blade", "fanged_axe"),
    "training_blade": ("jagged_blade",),
    "fanged_axe": ("jagged_blade", "double_ender"),
    "fanged_blade": ("tournament_lance", "fanged_blade"),
    "tournament_lance": ("fanged_blade",),
    "knight_s_razor": ("hooked_blade",),
    "hooked_blade": ("knight_s_razor",),
    "champion_s_ripper": ("knight_s_sigil",),
    "errant_lance": ("knight_s_sigil",),
    "knight_s_sigil": ("champion_s_ripper", "errant_lance"),
    "wooden_buckler": ("wooden_buckler", "tusk"),
    "tusk": ("wooden_buckler",),
    "spiked_shield": ("cactrio",),
    "defender_s_shield": ("knight_s_aegis",),
    "knight_s_aegis": ("defender_s_shield",),
    "armor_kit": ("leather_armor", "chainmail", "platemail", "scalemail", "thornwall", "skull_cap", "leather_belt"),
    "leather_armor": ("armor_kit",),
    "chainmail": ("armor_kit",),
    "platemail": ("armor_kit", "thornwall"),
    "scalemail": ("armor_kit", "thornwall"),
    "thornwall": ("armor_kit", "platemail", "scalemail"),
    "skull_cap": ("armor_kit",),
    "leather_belt": ("armor_kit",),
}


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


def _board_candidate_targets(
    cal: CalibrationConfig,
    unlocked_mask: list[list[bool]],
    empty_cells: list[Coord],
    is_2x2: bool = False,
    partner_cells: set[Coord] | None = None,
    is_1x1: bool = False,
) -> list[tuple[int, int]]:
    """Return up to 5 distinct candidate board targets, packing small items against walls
    and non-2x2 scraps so open 2x2 pockets stay intact for Shields, Armor, and Weapons."""
    empty_set = set(empty_cells)
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0

    cells_in_2x2: set[Coord] = set()
    for c0 in empty_cells:
        c_b = Coord(row=c0.row + 1, col=c0.col)
        c_r = Coord(row=c0.row, col=c0.col + 1)
        c_br = Coord(row=c0.row + 1, col=c0.col + 1)
        if c_b in empty_set and c_r in empty_set and c_br in empty_set:
            cells_in_2x2.update((c0, c_b, c_r, c_br))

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

    scored_2x2: list[tuple[tuple[int, int, int, int], tuple[int, int]]] = []
    scored_v: list[tuple[tuple[int, int, int, int, int], tuple[int, int]]] = []
    scored_h: list[tuple[tuple[int, int, int, int, int], tuple[int, int]]] = []
    scored_1x1: list[tuple[tuple[int, int, int, int, int], tuple[int, int]]] = []
    seen: set[tuple[int, int]] = set()

    def _safe_row(cells: tuple[Coord, ...]) -> int:
        # Prefer rows 0..4 slightly over row 5 so drag-offset finger never dips deep into Storage.
        return 1 if max(c.row for c in cells) <= 4 else 0

    if is_2x2:
        for c0 in empty_cells:
            c_b = Coord(row=c0.row + 1, col=c0.col)
            c_r = Coord(row=c0.row, col=c0.col + 1)
            c_br = Coord(row=c0.row + 1, col=c0.col + 1)
            if (
                c0.row + 1 < rows
                and c0.col + 1 < cols
                and c_b in empty_set
                and c_r in empty_set
                and c_br in empty_set
            ):
                block = (c0, c_b, c_r, c_br)
                pts = [_cell_center(cal, c) for c in block]
                xy = (round(sum(p[0] for p in pts) / 4), round(sum(p[1] for p in pts) / 4))
                if xy not in seen:
                    seen.add(xy)
                    scored_2x2.append(
                        ((_adj_score(block), _safe_row(block), _wall_contact(block), 3), xy)
                    )
    for c0 in empty_cells:
        c_b = Coord(row=c0.row + 1, col=c0.col)
        if c0.row + 1 < rows and c_b in empty_set:
            p1 = _cell_center(cal, c0)
            p2 = _cell_center(cal, c_b)
            xy = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            if xy not in seen:
                seen.add(xy)
                pair = (c0, c_b)
                scored_v.append(
                    (
                        (
                            _adj_score(pair),
                            _preserves_2x2(pair),
                            _safe_row(pair),
                            _wall_contact(pair),
                            2,
                        ),
                        xy,
                    )
                )
    for c0 in empty_cells:
        c_r = Coord(row=c0.row, col=c0.col + 1)
        if c0.col + 1 < cols and c_r in empty_set:
            p1 = _cell_center(cal, c0)
            p2 = _cell_center(cal, c_r)
            xy = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            if xy not in seen:
                seen.add(xy)
                pair = (c0, c_r)
                scored_h.append(
                    (
                        (
                            _adj_score(pair),
                            _preserves_2x2(pair),
                            _safe_row(pair),
                            _wall_contact(pair),
                            2,
                        ),
                        xy,
                    )
                )
    for c0 in empty_cells:
        xy = _cell_center(cal, c0)
        if xy not in seen:
            seen.add(xy)
            scored_1x1.append(
                (
                    (
                        _adj_score((c0,)),
                        _preserves_2x2((c0,)),
                        _safe_row((c0,)),
                        _wall_contact((c0,)),
                        1,
                    ),
                    xy,
                )
            )

    for bucket in (scored_2x2, scored_v, scored_h, scored_1x1):
        bucket.sort(key=lambda pair: pair[0], reverse=True)

    # Interleave best pocket from each geometry (2x2, 2x1, 1x2, 1x1) so rotation retries
    # always have a complementary orientation target available; 1x1 items lead with 1x1 alcoves.
    out: list[tuple[int, int]] = []
    buckets: list[Any] = (
        [scored_1x1, scored_v, scored_h]
        if is_1x1
        else [scored_2x2, scored_v, scored_h, scored_1x1]
    )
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


def is_crafting_hammer_ready(frame: Any, cal: CalibrationConfig) -> bool:
    """Return True when the Crafting Hammer button is colored/lit (craft ready on board)."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return False
    roi = cal.buttons.get("crafting_hammer")
    if roi is None:
        return False
    import cv2
    import numpy as np

    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    x1 = max(0, roi.x + int(roi.width * 0.15))
    y1 = max(0, roi.y + int(roi.height * 0.12))
    x2 = min(fw, roi.x + int(roi.width * 0.85))
    y2 = min(fh, roi.y + int(roi.height * 0.78))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return False
    crop = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    hue = hsv[:, :, 0]
    val = hsv[:, :, 2]
    # Lit hammer glows warm gold/orange (hue 8..36, high saturation & value) vs grey/brown unlit.
    warm_lit = (hue >= 8) & (hue <= 36) & (sat >= 130) & (val >= 120)
    return float(sat.mean()) >= 112.0 and float(np.mean(warm_lit)) >= 0.14


def _safe_live_cpsat_slice(moves: list[MoveOp], max_ops: int = 4) -> list[MoveOp]:
    """Select up to `max_ops` live CP-SAT moves without ever stranding an item in Storage."""
    selected: list[MoveOp] = []
    idx = 0
    while idx < len(moves) and len(selected) < max_ops:
        op = moves[idx]
        if op.kind == "move_on_board" and op.src_cell is not None and op.dst_cell is not None:
            selected.append(op)
            idx += 1
            continue
        if op.kind == "move_to_storage" and op.src_cell is not None:
            # Only allow staging to Storage if a matching `move_from_storage` lands within budget.
            match_idx = next(
                (
                    j
                    for j in range(idx + 1, len(moves))
                    if moves[j].kind == "move_from_storage" and moves[j].item_id == op.item_id
                ),
                None,
            )
            if match_idx is not None and (match_idx - idx + 1) <= (max_ops - len(selected)):
                block = moves[idx : match_idx + 1]
                if all(
                    b.kind in ("move_on_board", "move_to_storage", "move_from_storage")
                    for b in block
                ):
                    selected.extend(block)
                    idx = match_idx + 1
                    continue
        idx += 1
    return selected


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
        hero: str = "ronan",
        tracker: PersistentBoardTracker | None = None,
        hero_def: HeroDef | None = None,
        rank: str = "silver",
        shop_matcher: ShopMatcher | None = None,
        board_matcher: BoardItemRecognizer | None = None,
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
        self._hero = hero.lower()
        self._rank = rank.lower()
        self._tracker: PersistentBoardTracker | None = tracker
        if hero_def is not None:
            self._hero_def: HeroDef | None = hero_def
        else:
            try:
                self._hero_def = load_heroes().get(self._hero)
            except (FileNotFoundError, OSError, ValueError):
                self._hero_def = None
        self._opt_strategy: dict[str, Any] = (
            load_optimized_strategy(self._hero, self._rank) or {}
        )
        self._shop_matcher: ShopMatcher | None = (
            shop_matcher
            if shop_matcher is not None
            else (
                ShopMatcher(
                    allowed_ids=set(self._catalog.items),
                    confidence_threshold=0.70,
                )
                if settle_delay_s > 0
                else None
            )
        )
        self._board_matcher: BoardItemRecognizer | None = (
            board_matcher
            if board_matcher is not None
            else (BoardItemRecognizer(catalog=self._catalog) if settle_delay_s > 0 else None)
        )
        self._tooltip_cache_path: Path | None = (
            Path("data/tooltip_cache.json") if settle_delay_s > 0 else None
        )
        self._tooltip_cache: dict[str, ItemTooltip] = (
            load_tooltip_cache(self._tooltip_cache_path)
            if self._tooltip_cache_path is not None
            else {}
        )
        self.last_turn_summary: dict[str, Any] | None = None
        self.last_prefight_frame: Any = None
        self._match_buy_counts: dict[str, int] = {}
        self._hammer_uses: int = 0
        self._banish_uses: int = 0
        self._locked_item_names: set[str] = set()
        self._last_landed_rotation: Rotation = 0
        self._last_landed_cells: set[Coord] = set()

    @property
    def tracker(self) -> PersistentBoardTracker | None:
        """Return the active persistent board tracker, if any."""
        return self._tracker

    def set_tracker(self, tracker: PersistentBoardTracker | None) -> None:
        """Attach or reset the persistent board tracker (called at new match start)."""
        self._tracker = tracker
        self._match_buy_counts.clear()
        self._hammer_uses = 0
        self._banish_uses = 0
        self._locked_item_names.clear()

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

    def _try_place_bag(
        self,
        sx: int,
        sy: int,
        cal: CalibrationConfig,
        unlocked_mask: list[list[bool]],
        dy_off: int,
        before_gold: int | None = None,
        min_w: int = 1,
        min_h: int = 1,
    ) -> tuple[bool, Any]:
        """Drag a bag onto candidate locked cells matching its size and verify unlocked count increases."""
        before_cnt = sum(sum(r) for r in unlocked_mask)
        cands = _bag_candidate_targets(cal, unlocked_mask, min_w=min_w, min_h=min_h)
        if not cands:
            return False, None
        cur_sx, cur_sy = sx, sy
        can_rotate = min_w != min_h and hasattr(self._controller, "drag_and_rotate")
        tap_x, tap_y = _rotate_tap_xy(cal)
        rot_plan = (0, 1) if can_rotate else (0,)
        for dx, dy in cands:
            dst_y = min(cal.resolution.height - 110, dy + dy_off)
            for rot_steps in rot_plan:
                if rot_steps > 0:
                    self._controller.drag_and_rotate(
                        cur_sx,
                        cur_sy,
                        dx,
                        dst_y,
                        rotation_steps=rot_steps,
                        tap_x=tap_x,
                        tap_y=tap_y,
                        duration_ms=280,
                    )
                else:
                    self._controller.drag(cur_sx, cur_sy, dx, dst_y, duration_ms=260)
                if self._settle_delay_s > 0:
                    time.sleep(0.25)
                frame = self._controller.screencap()
                new_mask = self._recognizer.detect_unlocked_mask(frame)
                newly = _diff_newly_unlocked(unlocked_mask, new_mask)
                if 1 <= len(newly) <= 6 and sum(sum(r) for r in new_mask) > before_cnt:
                    return True, frame
                # Only switch pickup to Storage if the bag left the shop (gold dropped) or came from Storage.
                left_shop = False
                if before_gold is not None and hasattr(self._recognizer, "parse_hud_int"):
                    after_gold = self._recognizer.parse_hud_int(frame, "gold")
                    if after_gold is not None and after_gold < before_gold:
                        left_shop = True
                if left_shop:
                    blobs = _find_storage_item_blobs(frame, cal)
                    bag_blob = next((b for b in blobs if b["is_likely_bag"]), None)
                    if bag_blob is not None:
                        cur_sx, cur_sy = int(bag_blob["x"]), int(bag_blob["y"])
                    else:
                        cur_sx = int(cal.resolution.width * 0.50)
                        cur_sy = int(cal.resolution.height * 2220 / 2400)
        return False, None

    def _resolve_catalog_item_id(self, item_id: str | None, label: str) -> str:
        """Resolve a tooltip label or raw item_id against the full catalog via slugify_name."""
        if item_id is not None and item_id in self._catalog.items:
            return item_id
        if item_id is not None:
            slug_id = slugify_name(item_id)
            if slug_id in self._catalog.items:
                return slug_id
        slug_label = slugify_name(label)
        if slug_label in self._catalog.items:
            return slug_label
        if slug_label:
            for cid, idef in self._catalog.items.items():
                if slugify_name(idef.name) == slug_label:
                    return cid
        return item_id or slug_label or "item"

    def _reconcile_tracker_state(
        self,
        observed: GameState,
        frame: Any,
    ) -> tuple[GameState, int]:
        """Reconcile an observed GameState into self._tracker and return (merged_state, stamina_weapons)."""
        assert self._tracker is not None
        rows = self._tracker.rows
        cols = self._tracker.cols
        obs_rows = min(rows, len(observed.grid.unlocked_mask))
        obs_cnt = sum(
            1
            for r in range(obs_rows)
            for c in range(min(cols, len(observed.grid.unlocked_mask[r])))
            if observed.grid.unlocked_mask[r][c]
        )
        anchor_ok = (
            obs_rows > 2
            and len(observed.grid.unlocked_mask[2]) > 4
            and observed.grid.unlocked_mask[2][4]
        )
        use_live_mask = self._settle_delay_s > 0 and 10 <= obs_cnt <= 48 and anchor_ok
        if use_live_mask:
            union_mask = [[False] * cols for _ in range(rows)]
            for r in range(obs_rows):
                obs_cols = min(cols, len(observed.grid.unlocked_mask[r]))
                for c in range(obs_cols):
                    union_mask[r][c] = bool(observed.grid.unlocked_mask[r][c])
        else:
            union_mask = [list(r) for r in self._tracker.unlocked_mask]
            for r in range(obs_rows):
                obs_cols = min(cols, len(observed.grid.unlocked_mask[r]))
                for c in range(obs_cols):
                    if observed.grid.unlocked_mask[r][c]:
                        union_mask[r][c] = True
        occ = (
            self._recognizer.detect_occupied_cells(frame, union_mask)
            if frame is not None and hasattr(self._recognizer, "detect_occupied_cells")
            else None
        )
        observed_grid = observed.grid
        if (
            frame is not None
            and occ
            and self._board_matcher is not None
            and self._board_matcher.sprite_count > 0
        ):
            scoped: set[str] = {ti.item_id for ti in self._tracker.placed_items}
            scoped.update(self._match_buy_counts.keys())
            # Include all 1-step craft results of currently tracked/bought items.
            for rec in self._catalog.recipes.values():
                if rec.ingredients[0] in scoped or rec.ingredients[1] in scoped:
                    scoped.add(rec.result_id)
            hits = self._board_matcher.recognize_board_items(
                frame,
                self._calibration,
                union_mask,
                occ,
                allowed_ids=scoped if scoped else None,
            )
            if hits:
                vis_placed = self._board_matcher.to_placed_items(hits)
                existing_origins = {p.origin for p in observed_grid.placed_items}
                merged_placed = list(observed_grid.placed_items) + [
                    vp for vp in vis_placed if vp.origin not in existing_origins
                ]
                observed_grid = GridState(
                    rows=observed_grid.rows,
                    cols=observed_grid.cols,
                    unlocked_mask=observed_grid.unlocked_mask,
                    bag_bonuses=observed_grid.bag_bonuses,
                    placed_items=merged_placed,
                    storage_items=observed_grid.storage_items,
                )
        self._tracker.reconcile_observation(
            observed_grid,
            occupied_cells=occ,
            # On live frames, never overwrite exact match_turns with HUD rank-shield OCR (e.g. Silver 14/32).
            round_num=observed.round_num if self._settle_delay_s <= 0 else None,
            gold=observed.gold,
            lives=observed.lives,
            trophies=observed.trophies,
            catalog=self._catalog,
            trust_live_mask=use_live_mask,
        )
        merged = self._tracker.to_game_state(
            screen=observed.screen,
            shop_offers=observed.shop_offers,
        )
        return merged, self._tracker.stamina_weapon_count(self._catalog)

    def _find_weakest_common_filler(
        self,
        *,
        round_num: int = 1,
        allow_uncommon: bool = False,
    ) -> TrackedItem | None:
        """Find the weakest filler item on the tracked board safe to sell for an upgrade."""
        if self._tracker is None or not self._tracker.placed_items:
            return None
        weapon_cnt = self._tracker.weapon_count(self._catalog)
        board_ids = {ti.item_id for ti in self._tracker.placed_items}
        # Protect at most 1 instance per active recipe ingredient (never lock duplicate copies).
        protected_instance_ids: set[str] = set()
        protected_item_ids: set[str] = set()
        for recipe in self._catalog.recipes.values():
            ing_a, ing_b = recipe.ingredients
            if ing_a in board_ids and ing_b in board_ids:
                protected_item_ids.add(ing_a)
                protected_item_ids.add(ing_b)
        if round_num < 10:
            seen_prot: set[str] = set()
            for ti in self._tracker.placed_items:
                if ti.item_id in protected_item_ids and ti.item_id not in seen_prot:
                    protected_instance_ids.add(ti.instance_id)
                    seen_prot.add(ti.item_id)

        allowed_rarities = ("common", "uncommon") if allow_uncommon else ("common",)
        candidates: list[tuple[tuple[int, int, float, int], TrackedItem]] = []
        for ti in self._tracker.placed_items:
            item_def = self._catalog.items.get(ti.item_id)
            rarity = item_def.rarity.lower() if item_def is not None else "common"
            if rarity not in allowed_rarities:
                continue
            if item_def is not None and item_def.is_bag:
                continue
            if ti.instance_id in protected_instance_ids:
                continue
            low_id = ti.item_id.lower()
            if any(k in low_id for k in ("shield", "buckler", "aegis", "armor", "belt", "banana", "clover")):
                continue
            is_wpn = ti.is_weapon(self._catalog)
            if is_wpn and weapon_cnt <= 1:
                continue
            base_power = float(item_def.base_power) if item_def is not None else 1.0
            sell_val = int(item_def.sell_value) if item_def is not None else 1
            is_junk = any(
                k in low_id
                for k in ("rock", "pebble", "coal", "rat", "stick", "hook", "sausage", "torch", "skull")
            )
            candidates.append(
                ((0 if is_junk else 1, 0 if rarity == "common" else 1, base_power, sell_val), ti)
            )
        if not candidates:
            return None
        candidates.sort(key=lambda pair: pair[0])
        return candidates[0][1]

    def _sell_untracked_weak_board_cell(
        self,
        last_frame: Any,
        cal: CalibrationConfig,
        occupied: set[Coord],
        *,
        round_num: int,
        offer_rarity: str,
        executed_ops: list[dict[str, Any]],
        reason_label: str,
        preferred_cell: Coord | None = None,
        empty_cells: list[Coord] | None = None,
        already_scanned: set[Coord] | None = None,
        max_inspect: int = 5,
    ) -> tuple[bool, Any]:
        """Inspect occupied board cells via tooltip and sell weak junk/common filler.

        Prioritizes cells orthogonally adjacent to existing empty cells so selling clutter
        (Snowballs, Rocks, Skulls, Apples, Cacti) carves contiguous 2x2 / 1x3 pockets for
        Epic/Mythic weapons & armor. Always verifies live tooltip OCR before dragging.
        """
        if last_frame is None or self._settle_delay_s <= 0 or not occupied:
            return False, last_frame
        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        if detect_boxes is None:
            return False, last_frame

        tracked_occ: set[Coord] = set()
        if self._tracker is not None:
            for ti in self._tracker.placed_items:
                if ti.item_id in self._catalog.items:
                    tracked_occ.update(ti.occupied_cells(self._catalog))
                else:
                    tracked_occ.add(ti.origin)

        empty_set = set(empty_cells or [])
        scanned = already_scanned if already_scanned is not None else set()

        def _adj_empty(c: Coord) -> int:
            return sum(
                1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if Coord(row=c.row + dr, col=c.col + dc) in empty_set
            )

        # Scan all occupied cells not yet inspected this turn (preferring cells adjacent to empty
        # pockets, untracked boon spawns like Snowballs/Rocks, outside Champion's Bag, bottom rows first).
        pool = sorted(
            [c for c in occupied if c not in scanned],
            key=lambda c: (
                -_adj_empty(c),
                0 if c not in tracked_occ else 1,
                1 if (c.row in (2, 3) and c.col in (4, 5, 6)) else 0,
                -c.row,
                c.col,
            ),
        )
        sampled: list[Coord] = []
        if preferred_cell is not None and preferred_cell in occupied and preferred_cell not in scanned:
            sampled.append(preferred_cell)
        for cell in pool:
            if cell in sampled:
                continue
            min_dist = 1 if _adj_empty(cell) > 0 else 2
            if all(abs(cell.row - s.row) + abs(cell.col - s.col) >= min_dist for s in sampled):
                sampled.append(cell)
                if len(sampled) >= max_inspect:
                    break

        _PROTECTED_WORDS = (
            "shield",
            "buckler",
            "aegis",
            "thornwall",
            "armor",
            "platemail",
            "scalemail",
            "chainmail",
            "helmet",
            "helm",
            "sigil",
            "cactrio",
            "excalibur",
            "champion",
            "knight",
            "fanged",
            "axe",
            "lance",
            "banner",
            "clover",
            "banana",
            "belt",
            "crown",
            "vanguard",
            "quiver",
        )
        _JUNK_BOARD_WORDS = (
            "snowball",
            "coconut",
            "rat",
            "sausage",
            "rock",
            "pebble",
            "coal",
            "torch",
            "wooden stick",
            "broom",
            "skull",
            "fish",
            "carp",
            "cheese",
            "garlic",
            "apple",
            "flytrap",
            "nightshade",
            "leaf",
            "feather",
            "jellybeans",
            "bone",
            "slime",
            "mushroom",
            "flower",
            "herb",
            "petal",
            "seed",
            "branch",
        )
        # Safe empty left wood margin (outside all shop/board tooltips & Craft Recipe icons).
        dismiss_xy = (
            int(cal.resolution.width * 0.05),
            int(cal.resolution.height * 0.22),
        )
        sell_x, sell_y = _sell_drop_xy(cal)
        scan_deadline = time.monotonic() + 5.5

        for cell in sampled:
            if time.monotonic() >= scan_deadline:
                break
            scanned.add(cell)
            cx, cy = _cell_center(cal, cell)
            self._controller.click(cx, cy)
            time.sleep(0.15)
            tip_frame = self._controller.screencap()
            th, tw = tip_frame.shape[:2]
            overlay = tip_frame[int(th * 0.06) : int(th * 0.56), int(tw * 0.04) : int(tw * 0.96)]
            boxes = detect_boxes(overlay)
            tip = parse_tooltip_texts([b.text for b in boxes])
            self._controller.click(*dismiss_xy)
            time.sleep(0.08)

            low_name = tip.name.lower()
            if tip.is_bag or low_name in ("unknown", ""):
                continue
            if tip.rarity.lower() in ("epic", "legendary", "mythic", "unique"):
                continue
            if any(pw in low_name for pw in _PROTECTED_WORDS):
                continue

            is_known_junk = any(jw in low_name for jw in _JUNK_BOARD_WORDS) or (
                round_num >= 9
                and any(
                    w in low_name
                    for w in ("wooden sword", "dagger", "cactus", "whetstone", "treasure chest", "tusk")
                )
            )
            is_sellable_tier = tip.rarity.lower() == "common" or (
                round_num >= 9
                and tip.rarity.lower() == "uncommon"
                and offer_rarity in ("rare", "epic", "legendary", "mythic")
            )
            if not (is_known_junk or is_sellable_tier):
                continue

            before_occ_cnt = len(occupied)
            self._controller.drag(cx, cy, sell_x, sell_y, duration_ms=280)
            time.sleep(0.28)
            after_frame = self._controller.screencap()
            last_frame = after_frame
            executed_ops.append(
                {
                    "kind": "sell_visual_weak",
                    "name": tip.name,
                    "rarity": tip.rarity,
                    "cell": (cell.row, cell.col),
                    "reason": reason_label,
                }
            )
            if hasattr(self._recognizer, "detect_occupied_cells"):
                after_occ_cnt = len(
                    self._recognizer.detect_occupied_cells(
                        after_frame, self._tracker.unlocked_mask if self._tracker is not None else []
                    )
                )
                if after_occ_cnt < before_occ_cnt:
                    scanned.discard(cell)
                    return True, after_frame
            else:
                scanned.discard(cell)
                return True, after_frame
        return False, last_frame

    def _find_fitting_targets_for_item(
        self,
        cal: CalibrationConfig,
        unlocked_mask: list[list[bool]],
        empty_cells: list[Coord],
        item_def: ItemDef,
        partner_cells: set[Coord] | None = None,
        placed_items: list[PlacedItem] | None = None,
        occupied_cells: set[Coord] | None = None,
        bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] | None = None,
    ) -> list[tuple[tuple[int, int], Rotation]]:
        """Return up to 3 star- & craft-optimal `((x, y), rotation)` footprints across 4-way rotations."""
        ranked = rank_star_optimal_targets(
            unlocked_mask,
            empty_cells,
            item_def,
            catalog=self._catalog,
            placed_items=placed_items,
            occupied_cells=occupied_cells,
            bag_bonuses=bag_bonuses,
            partner_cells=partner_cells,
            limit=6,
        )
        out: list[tuple[tuple[int, int], Rotation]] = []
        seen: set[tuple[tuple[int, int], Rotation]] = set()
        for cand in ranked:
            pts = [_cell_center(cal, cell) for cell in cand.cells]
            xy = (
                round(sum(p[0] for p in pts) / len(pts)),
                round(sum(p[1] for p in pts) / len(pts)),
            )
            key = (xy, cand.rotation)
            if key not in seen:
                seen.add(key)
                out.append(key)
                if len(out) >= 3:
                    break
        return out

    def _execute_bag_reconfig(
        self,
        move: BagReconfigMove,
        last_frame: Any,
        current_state: GameState,
        cal: CalibrationConfig,
        executed_ops: list[dict[str, Any]],
    ) -> tuple[bool, Any, GameState]:
        """Move an empty bag via Storage ▲ -> Backpack Layer toggle without displacing items."""
        if last_frame is None:
            return False, last_frame, current_state
        fh, fw = int(last_frame.shape[0]), int(last_frame.shape[1])
        open_btn = _button_center(cal, "storage_open") or (int(fw * 0.50), int(fh * 0.853))
        close_btn = _button_center(cal, "storage_close") or (int(fw * 0.50), int(fh * 0.553))
        toggle_btn = _button_center(cal, "bag_layer_toggle") or (int(fw * 0.835), int(fh * 0.575))

        # When Storage is open, the Inventory grid shifts upward by exact 720px on 2400px height.
        y_shift = round(720 * fh / 2400)
        src_pts = [_cell_center(cal, c) for c in move.src_cells]
        dst_pts = [_cell_center(cal, c) for c in move.dst_cells]
        src_x = round(sum(p[0] for p in src_pts) / len(src_pts))
        src_y = round(sum(p[1] for p in src_pts) / len(src_pts)) - y_shift
        dst_x = round(sum(p[0] for p in dst_pts) / len(dst_pts))
        dst_h = max(1, len({c.row for c in move.dst_cells}))
        dst_y_raw = round(sum(p[1] for p in dst_pts) / len(dst_pts)) - y_shift
        dst_y = min(fh - max(60, round(110 * fh / 2400)), dst_y_raw + _drag_offset_y(cal, dst_h))

        before_occ = (
            len(self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask))
            if hasattr(self._recognizer, "detect_occupied_cells")
            else 0
        )
        toggled = False
        opened = False
        try:
            # 1. Open Storage drawer
            self._controller.click(*open_btn)
            opened = True
            if self._settle_delay_s > 0:
                time.sleep(0.65)
            # 2. Enable Backpack Layer toggle
            self._controller.click(*toggle_btn)
            toggled = True
            if self._settle_delay_s > 0:
                time.sleep(0.45)
            # 3. Drag (and optionally rotate) the empty bag in the shifted open-Storage board
            if move.rotation_steps % 4 != 0 and hasattr(self._controller, "drag_and_rotate"):
                tap_x, tap_y = _rotate_tap_xy(cal)
                self._controller.drag_and_rotate(
                    src_x,
                    src_y,
                    dst_x,
                    dst_y,
                    rotation_steps=move.rotation_steps,
                    tap_x=tap_x,
                    tap_y=tap_y,
                    duration_ms=340,
                )
            else:
                self._controller.drag(src_x, src_y, dst_x, dst_y, duration_ms=340)
            if self._settle_delay_s > 0:
                time.sleep(0.45)
        finally:
            if toggled:
                self._controller.click(*toggle_btn)
                if self._settle_delay_s > 0:
                    time.sleep(0.35)
            if opened:
                self._controller.click(*close_btn)
                if self._settle_delay_s > 0:
                    time.sleep(0.55)

        after_frame = self._controller.screencap()
        new_mask = self._recognizer.detect_unlocked_mask(after_frame)
        new_cnt = sum(sum(r) for r in new_mask)
        old_cnt = sum(sum(r) for r in current_state.grid.unlocked_mask)
        dst_unlocked = all(
            0 <= c.row < len(new_mask) and 0 <= c.col < len(new_mask[0]) and new_mask[c.row][c.col]
            for c in move.dst_cells
        )
        after_occ = (
            len(self._recognizer.detect_occupied_cells(after_frame, new_mask))
            if hasattr(self._recognizer, "detect_occupied_cells")
            else before_occ
        )
        ok = dst_unlocked and 10 <= new_cnt <= 48 and new_cnt >= old_cnt - 1 and after_occ >= before_occ - 1
        executed_ops.append(
            {
                "kind": "reconfig_bag",
                "reason": move.reason,
                "rotated": bool(move.rotation_steps % 4),
                "ok": ok,
            }
        )
        if ok:
            if self._tracker is not None:
                self._tracker.unlocked_mask = [list(r) for r in new_mask]
                current_state = self._tracker.to_game_state(
                    screen=current_state.screen,
                    shop_offers=current_state.shop_offers,
                )
            else:
                current_state.grid.unlocked_mask = new_mask
            return True, after_frame, current_state
        return False, after_frame, current_state

    def _confirm_and_optimize_board_config(
        self,
        last_frame: Any,
        current_state: GameState,
        cal: CalibrationConfig,
        dy_off: int,
        executed_ops: list[dict[str, Any]],
        *,
        deadline_ts: float | None = None,
    ) -> tuple[Any, GameState, dict[str, Any]]:
        """Confirm optimal star positions/orientations and rearrange empty bags if Storage items remain."""
        if last_frame is None:
            return last_frame, current_state, {}

        live_occ = (
            self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
            if hasattr(self._recognizer, "detect_occupied_cells")
            else None
        )
        storage_blobs = _find_storage_item_blobs(last_frame, cal)
        non_bag_storage = [b for b in storage_blobs if not b["is_likely_bag"]]
        assessment = assess_board_configuration(
            current_state.grid,
            self._catalog,
            occupied_cells=live_occ,
            has_unplaced_storage_items=bool(non_bag_storage),
        )

        star_opts_applied = 0
        # 1. Reposition / rotate up to 2 sub-optimally placed star items in offline/dry-run tests only.
        # Disabled on live runs because stale tracker coordinates can drag an empty bag cell and unseat bags.
        for sm in (assessment.star_moves[:2] if self._settle_delay_s <= 0 else ()):
            if deadline_ts is not None and time.monotonic() >= deadline_ts:
                break
            item_def = self._catalog.items.get(sm.item_id)
            if item_def is None:
                continue
            occ_now = (
                self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                if hasattr(self._recognizer, "detect_occupied_cells")
                else set()
            )
            src_fp = set(
                PlacedItem(
                    instance_id="_s", item_id=sm.item_id, origin=sm.src_origin, rotation=sm.src_rotation
                ).occupied_cells(item_def)
            )
            dst_fp = set(
                PlacedItem(
                    instance_id="_d", item_id=sm.item_id, origin=sm.dst_origin, rotation=sm.dst_rotation
                ).occupied_cells(item_def)
            )
            if not (src_fp & occ_now) or ((dst_fp - src_fp) & occ_now):
                continue
            rot_steps = ((sm.dst_rotation - sm.src_rotation) % 360) // 90
            mv_op = MoveOp(
                kind="move_on_board",
                item_id=sm.item_id,
                src_cell=sm.src_origin,
                dst_cell=sm.dst_origin,
                rotation_steps=rot_steps,
            )
            pre_cnt = len(occ_now)
            self._execute_move_op(mv_op, cal, src_rotation=sm.src_rotation)
            executed_ops.append(
                {
                    "kind": "optimize_star_item",
                    "item_id": sm.item_id,
                    "star_gain": sm.star_gain,
                    "rotation_steps": rot_steps,
                }
            )
            if self._settle_delay_s > 0:
                time.sleep(0.22)
            post_f = self._controller.screencap()
            post_cnt = (
                len(self._recognizer.detect_occupied_cells(post_f, current_state.grid.unlocked_mask))
                if hasattr(self._recognizer, "detect_occupied_cells")
                else pre_cnt
            )
            last_frame = post_f
            if post_cnt < pre_cnt:
                break
            star_opts_applied += 1
            if self._tracker is not None:
                self._tracker.record_move(sm.instance_id, sm.dst_origin, dst_rotation=sm.dst_rotation)
                current_state = self._tracker.to_game_state(
                    screen=current_state.screen,
                    shop_offers=current_state.shop_offers,
                )

        # 2. If items are still stranded in Storage and moving an empty bag opens a larger pocket,
        # use the Storage ▲ Backpack Layer toggle in dry-run/offline tests only (disabled on live
        # runs to prevent unseating Ronan's starting Green Champion's Bag into Storage).
        bag_reconfigs_applied = 0
        if (
            self._settle_delay_s <= 0
            and assessment.bag_reconfig is not None
            and bool(non_bag_storage)
            and (deadline_ts is None or time.monotonic() < deadline_ts)
        ):
            ok_bg, last_frame, current_state = self._execute_bag_reconfig(
                assessment.bag_reconfig, last_frame, current_state, cal, executed_ops
            )
            if ok_bg:
                bag_reconfigs_applied += 1
                last_frame, current_state = self._rescue_storage_sweep(
                    last_frame, current_state, cal, dy_off, executed_ops, deadline_ts=deadline_ts
                )

        final_occ = (
            self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
            if hasattr(self._recognizer, "detect_occupied_cells")
            else live_occ
        )
        final_assess = assess_board_configuration(
            current_state.grid,
            self._catalog,
            occupied_cells=final_occ,
            has_unplaced_storage_items=bool(
                [b for b in _find_storage_item_blobs(last_frame, cal) if not b["is_likely_bag"]]
            ),
        )
        report = final_assess.to_dict()
        report["star_optimizations_applied"] = star_opts_applied
        report["bag_reconfigs_applied"] = bag_reconfigs_applied
        return last_frame, current_state, report

    def _try_place_item(
        self,
        sx: int,
        sy: int,
        cal: CalibrationConfig,
        unlocked_mask: list[list[bool]],
        empty_cells: list[Coord],
        dy_off: int,
        before_frame: Any = None,
        is_2x2: bool = False,
        preferred_targets: list[tuple[int, int]] | list[tuple[tuple[int, int], Rotation]] | None = None,
        partner_cells: set[Coord] | None = None,
        item_def: ItemDef | None = None,
        before_gold: int | None = None,
    ) -> tuple[bool, Any, Coord | None]:
        """Drag an item onto candidate board cells (with 4-way rotation), verify occupied count increases."""
        norm_cands: list[tuple[tuple[int, int], Rotation]] = []
        if preferred_targets is not None:
            for item in preferred_targets:
                if (
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[0], tuple)
                ):
                    norm_cands.append((item[0], item[1]))  # type: ignore[arg-type]
                else:
                    norm_cands.append((item, 0))  # type: ignore[arg-type]
        else:
            for xy in _board_candidate_targets(
                cal, unlocked_mask, empty_cells, is_2x2=is_2x2, partner_cells=partner_cells
            ):
                norm_cands.append((xy, 0))
        if not norm_cands:
            return False, None, None
        before_occ_set: set[Coord] = (
            self._recognizer.detect_occupied_cells(before_frame, unlocked_mask)
            if before_frame is not None and hasattr(self._recognizer, "detect_occupied_cells")
            else set()
        )
        before_occ = len(before_occ_set)
        cur_sx, cur_sy = sx, sy
        tap_x, tap_y = _rotate_tap_xy(cal)
        self._last_landed_rotation = 0
        self._last_landed_cells = set()
        for idx, ((dx, dy), target_rot) in enumerate(norm_cands[:3]):
            rot_steps = (target_rot // 90) % 4
            if rot_steps == 0 and idx == 1 and preferred_targets is None:
                rot_steps = 1
            eff_rot: Rotation = ((rot_steps * 90) % 360)  # type: ignore[assignment]
            eff_dy_off = (
                _drag_offset_y(cal, _item_row_span(item_def, eff_rot))
                if item_def is not None
                else dy_off
            )
            dst_y = min(cal.resolution.height - 110, dy + eff_dy_off)
            if rot_steps > 0 and hasattr(self._controller, "drag_and_rotate"):
                self._controller.drag_and_rotate(
                    cur_sx,
                    cur_sy,
                    dx,
                    dst_y,
                    rotation_steps=rot_steps,
                    tap_x=tap_x,
                    tap_y=tap_y,
                    duration_ms=280,
                )
            else:
                self._controller.drag(cur_sx, cur_sy, dx, dst_y, duration_ms=260)
            if self._settle_delay_s > 0:
                time.sleep(0.22)
            frame = self._controller.screencap()
            if hasattr(self._recognizer, "detect_occupied_cells"):
                occ_now_set = self._recognizer.detect_occupied_cells(frame, unlocked_mask)
                if len(occ_now_set) > before_occ:
                    new_cells = occ_now_set - before_occ_set
                    origin = (
                        Coord(
                            row=min(c.row for c in new_cells),
                            col=min(c.col for c in new_cells),
                        )
                        if new_cells
                        else (empty_cells[0] if empty_cells else None)
                    )
                    self._last_landed_rotation = eff_rot
                    self._last_landed_cells = set(new_cells)
                    return True, frame, origin
            else:
                self._last_landed_rotation = eff_rot
                return True, frame, (empty_cells[0] if empty_cells else None)
            # If gold already dropped, the shop item was purchased and bounced into Storage;
            # stop dragging the now-empty shop slot so end-of-turn Storage rescue places it.
            if (
                before_gold is not None
                and self._settle_delay_s > 0
                and hasattr(self._recognizer, "parse_hud_int")
            ):
                after_gold = self._recognizer.parse_hud_int(frame, "gold")
                if after_gold is not None and after_gold < before_gold:
                    return False, frame, None
            if idx == 0:
                # Retry once slightly lower on the shop sprite in case it is tall (1x2/1x3).
                cur_sx, cur_sy = sx, sy + max(12, round(25 * cal.resolution.height / 2400))
        return False, None, None

    def _try_banish_junk(
        self,
        offer: Any,
        cal: CalibrationConfig,
        gold: int,
        executed_ops: list[dict[str, Any]],
    ) -> tuple[bool, int]:
        """Spend a cheap 1g-2g Banishing Stone on a junk shop item to thin the run pool."""
        banish_cost = 1 + self._banish_uses
        if self._banish_uses >= 2 or gold < banish_cost + 5 or offer.drag_xy is None:
            return False, 0
        btn = _button_center(cal, "banish")
        if btn is None:
            return False, 0
        self._controller.click(*btn)
        if self._settle_delay_s > 0:
            time.sleep(0.22)
        sx, sy = offer.drag_xy
        vx = int(cal.resolution.width * 0.50)
        vy = int(cal.resolution.height * 0.66)
        self._controller.drag(int(sx), int(sy), vx, vy, duration_ms=300)
        if self._settle_delay_s > 0:
            time.sleep(0.32)
            # Verify banish closed the overlay (gold dropped); if gold unreadable (dimmed overlay)
            # or unchanged, toggle Banish button off so the vortex never stays stuck over the board.
            chk_frame = self._controller.screencap()
            after_g = (
                self._recognizer.parse_hud_int(chk_frame, "gold")
                if hasattr(self._recognizer, "parse_hud_int")
                else None
            )
            if after_g is None or after_g >= gold:
                self._controller.click(*btn)
                time.sleep(0.25)
                return False, 0
        self._banish_uses += 1
        executed_ops.append(
            {"kind": "banish", "slot_index": offer.slot_index, "cost": banish_cost}
        )
        return True, banish_cost

    def _try_lock_offer(
        self,
        offer: Any,
        label: str,
        cal: CalibrationConfig,
        executed_ops: list[dict[str, Any]],
    ) -> bool:
        """Open a high-value unaffordable offer's tooltip and tap Lock/Reserve if present."""
        if offer.drag_xy is None or label.lower() in self._locked_item_names:
            return False
        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        if detect_boxes is None:
            return False
        sx, sy = offer.drag_xy
        self._controller.click(int(sx), int(sy))
        if self._settle_delay_s > 0:
            time.sleep(0.18)
        tip_frame = self._controller.screencap()
        boxes = detect_boxes(tip_frame)
        lock_box = next(
            (
                b
                for b in boxes
                if any(kw in b.text.lower() for kw in ("reserve", "lock"))
                and "unlock" not in b.text.lower()
                and "unreserve" not in b.text.lower()
            ),
            None,
        )
        locked = False
        if lock_box is not None:
            self._controller.click(int(lock_box.cx), int(lock_box.cy))
            if self._settle_delay_s > 0:
                time.sleep(0.15)
            self._locked_item_names.add(label.lower())
            executed_ops.append(
                {"kind": "lock_offer", "slot_index": offer.slot_index, "name": label}
            )
            locked = True
        # Dismiss tooltip cleanly via safe left wood margin (outside all tooltips & Craft Recipe icons).
        self._controller.click(
            int(cal.resolution.width * 0.05), int(cal.resolution.height * 0.22)
        )
        if self._settle_delay_s > 0:
            time.sleep(0.10)
        return locked

    def _try_use_crafting_hammer(
        self,
        frame: Any,
        cal: CalibrationConfig,
        gold: int,
        round_num: int,
        lives: int | None,
        has_planned_craft: bool,
        executed_ops: list[dict[str, Any]],
    ) -> tuple[bool, int]:
        """Trigger Crafting Hammer before Fight! when lit and high-impact (5g, +5g/use)."""
        hammer_cost = 5 * (1 + self._hammer_uses)
        if gold < hammer_cost or hammer_cost > 10:
            return False, 0
        # RareCroqs rule: save 5g when at high hearts (4-5) instead of rushing crafts.
        if lives is not None and lives >= 4 and round_num < 13:
            return False, 0
        if not (round_num >= 6 or (lives is not None and lives <= 2) or has_planned_craft):
            return False, 0
        if not is_crafting_hammer_ready(frame, cal):
            return False, 0
        btn = _button_center(cal, "crafting_hammer")
        if btn is None:
            return False, 0
        self._controller.click(*btn)
        if self._settle_delay_s > 0:
            time.sleep(0.45)
        self._hammer_uses += 1
        executed_ops.append({"kind": "crafting_hammer", "cost": hammer_cost})
        return True, hammer_cost

    def _rescue_storage_sweep(
        self,
        last_frame: Any,
        current_state: GameState,
        cal: CalibrationConfig,
        dy_off: int,
        executed_ops: list[dict[str, Any]],
        deadline_ts: float | None = None,
    ) -> tuple[Any, GameState]:
        """Rescue Storage bags (onto locked stone) and items (onto empty cells with 90° retry)."""
        if last_frame is None:
            return last_frame, current_state
        fh, fw = int(last_frame.shape[0]), int(last_frame.shape[1])
        y_bot = int(2245 * fh / 2400)
        tap_x, tap_y = _rotate_tap_xy(cal)
        skip_radius = max(24, int(42 * fw / 720))

        def _is_skipped(px: int, py: int, skipped: list[tuple[int, int]]) -> bool:
            return any(abs(px - sx) <= skip_radius and abs(py - sy) <= skip_radius for sx, sy in skipped)

        # Phase 1: Rescue likely Leather Bags / Armor Packs / Green Bags onto LOCKED stone first.
        skipped_bags: list[tuple[int, int]] = []
        for b_idx in range(4):
            if deadline_ts is not None and time.monotonic() >= deadline_ts:
                break
            if not _bag_candidate_targets(cal, current_state.grid.unlocked_mask):
                break
            blobs = _find_storage_item_blobs(last_frame, cal)
            bag_blobs = [
                b
                for b in blobs
                if b["is_likely_bag"]
                and not _is_skipped(b["x"], b["y"], skipped_bags)
                and _bag_candidate_targets(
                    cal,
                    current_state.grid.unlocked_mask,
                    min_w=int(b.get("est_width_cells", 2)),
                    min_h=int(b.get("est_height_cells", 2)),
                )
            ]
            if not bag_blobs:
                break
            b0 = bag_blobs[0]
            bx, by = int(b0["x"]), int(b0["y"])
            bag_w = int(b0.get("est_width_cells", 2))
            bag_h = int(b0.get("est_height_cells", 2))
            before_mask = [list(r) for r in current_state.grid.unlocked_mask]
            ok_bag, after_bag = self._try_place_bag(
                bx,
                by,
                cal,
                current_state.grid.unlocked_mask,
                _drag_offset_y(cal, bag_h),
                min_w=bag_w,
                min_h=bag_h,
            )
            if ok_bag and after_bag is not None:
                last_frame = after_bag
                new_mask = self._recognizer.detect_unlocked_mask(last_frame)
                newly = _diff_newly_unlocked(before_mask, new_mask)
                if self._tracker is not None and 1 <= len(newly) <= 6:
                    self._tracker.record_bag_expansion(newly, cost=0)
                    current_state = self._tracker.to_game_state(
                        screen=current_state.screen,
                        shop_offers=current_state.shop_offers,
                    )
                else:
                    current_state.grid.unlocked_mask = new_mask
                executed_ops.append({"kind": "rescue_storage_bag", "slot_index": b_idx, "cells": len(newly)})
            else:
                skipped_bags.append((bx, by))
                last_frame = self._controller.screencap()

        # Phase 2: Rescue non-bag Storage items onto empty unlocked board cells (with 90° rotation retry).
        moved = 0
        attempts = 0
        skipped_items: list[tuple[int, int]] = []
        max_moves = 10
        max_attempts = 16

        while moved < max_moves and attempts < max_attempts:
            if deadline_ts is not None and time.monotonic() >= deadline_ts:
                break
            if hasattr(self._recognizer, "detect_occupied_cells"):
                occ_now = self._recognizer.detect_occupied_cells(
                    last_frame, current_state.grid.unlocked_mask
                )
            else:
                occ_now = set()
            empty_now = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_now)
            if not empty_now:
                break

            blobs = _find_storage_item_blobs(last_frame, cal)
            item_blobs = [
                b
                for b in blobs
                if not b["is_likely_bag"]
                and not _is_skipped(b["x"], b["y"], skipped_items)
                and _has_contiguous_pocket(
                    empty_now,
                    int(b.get("est_width_cells", 1)),
                    int(b.get("est_height_cells", 1)),
                )
            ]
            if not item_blobs:
                break

            # Rescue larger fittable items (2x2, 1x2) before tiny 1x1 filler occupies pockets.
            item_blobs.sort(
                key=lambda b: int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1)),
                reverse=True,
            )
            blob = item_blobs[0]
            sx, sy = int(blob["x"]), int(blob["y"])
            est_w = int(blob.get("est_width_cells", 1))
            est_h = int(blob["est_height_cells"])
            is_square_1x1 = est_w == 1 and est_h == 1
            # Every multi-cell Storage item (>= 2 cells) gets open 2x2 pockets FIRST so 2x2 Boots/Shields
            # or 1x3 Swords never get starved by 1x2 scraps; cap each blob at 2 tries (upright + rotated).
            cands = _board_candidate_targets(
                cal,
                current_state.grid.unlocked_mask,
                empty_now,
                is_2x2=(not is_square_1x1),
                is_1x1=is_square_1x1,
            )
            if not cands:
                break

            before_occ = len(occ_now)
            placed_this = False
            if is_square_1x1:
                trial_plan: list[tuple[int, int, int]] = [
                    (0, 0, _drag_offset_y(cal, 1) if dy_off > 0 else 0),
                ]
                if len(cands) >= 2:
                    trial_plan.append((1, 0, _drag_offset_y(cal, 1) if dy_off > 0 else 0))
            else:
                trial_plan = [
                    (0, 0, _drag_offset_y(cal, est_h) if dy_off > 0 else 0),
                    (1 % len(cands), 1, _drag_offset_y(cal, 3 - est_h) if dy_off > 0 else 0),
                ]

            for c_idx, rot_steps, eff_dy in trial_plan:
                if attempts >= max_attempts or (
                    deadline_ts is not None and time.monotonic() >= deadline_ts
                ):
                    break
                dx, dy = cands[c_idx]
                dst_y = min(fh - 110, dy + eff_dy)
                attempts += 1
                if rot_steps > 0 and hasattr(self._controller, "drag_and_rotate"):
                    self._controller.drag_and_rotate(
                        sx,
                        sy,
                        dx,
                        dst_y,
                        rotation_steps=rot_steps,
                        tap_x=tap_x,
                        tap_y=tap_y,
                        duration_ms=280,
                    )
                    executed_ops.append(
                        {"kind": "rescue_storage", "slot_index": attempts - 1, "rotated": True}
                    )
                else:
                    self._controller.drag(sx, sy, dx, dst_y, duration_ms=260)
                    executed_ops.append({"kind": "rescue_storage", "slot_index": attempts - 1})

                if self._settle_delay_s > 0:
                    time.sleep(0.20)
                after_frame = self._controller.screencap()
                if hasattr(self._recognizer, "detect_occupied_cells"):
                    after_occ = len(
                        self._recognizer.detect_occupied_cells(
                            after_frame, current_state.grid.unlocked_mask
                        )
                    )
                    if after_occ < before_occ:
                        # Guard: an undetected Storage bag unseated board items. Pull it back to
                        # Storage (or locked stone), skip this blob, and continue rescuing others.
                        self._controller.drag(dx, dy, int(fw * 0.50), y_bot, duration_ms=260)
                        executed_ops.append({"kind": "revert_storage_bag", "slot_index": attempts - 1})
                        if self._settle_delay_s > 0:
                            time.sleep(0.22)
                        last_frame = self._controller.screencap()
                        skipped_items.append((sx, sy))
                        placed_this = True  # Handled; advance to next distinct blob.
                        break
                    last_frame = after_frame
                    if after_occ > before_occ:
                        moved += 1
                        placed_this = True
                        break
                else:
                    last_frame = after_frame
                    moved += 1
                    placed_this = True
                    break

            if not placed_this:
                skipped_items.append((sx, sy))

        # Phase 2b: Verified OR-Tools CP-SAT minimum-move live repacking when a multi-cell
        # Storage item couldn't fit directly into scattered pockets (e.g., 1x2 + L-shape -> 1x3 or 2x2).
        obb_det = get_default_obb_detector()
        if (
            self._settle_delay_s > 0
            and obb_det.is_available
            and last_frame is not None
            and (deadline_ts is None or time.monotonic() < deadline_ts - 2.0)
            and hasattr(self._recognizer, "detect_occupied_cells")
        ):
            for _repack_round in range(2):
                if deadline_ts is not None and time.monotonic() >= deadline_ts - 1.5:
                    break
                occ_now = self._recognizer.detect_occupied_cells(
                    last_frame, current_state.grid.unlocked_mask
                )
                empty_now = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_now)
                blobs_now = _find_storage_item_blobs(last_frame, cal)
                repack_cands = [
                    b
                    for b in blobs_now
                    if not b["is_likely_bag"]
                    and int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1)) >= 2
                    and len(empty_now) >= int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1))
                ]
                if not repack_cands:
                    break
                repack_cands.sort(
                    key=lambda b: int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1)),
                    reverse=True,
                )
                target_blob = repack_cands[0]
                tw = int(target_blob.get("est_width_cells", 1))
                th = int(target_blob.get("est_height_cells", 2))
                board_objs = obb_det.detect_board_objects(
                    last_frame,
                    cal,
                    current_state.grid.unlocked_mask,
                    occupied_cells=occ_now,
                )
                plan = plan_minimum_move_repack(
                    current_state.grid.unlocked_mask,
                    board_objs,
                    occupied_all=occ_now,
                    target_w=tw,
                    target_h=th,
                    max_moves=3,
                    time_limit_s=0.35,
                )
                if plan is None or not plan.moves:
                    break

                repack_ok = True
                for mv in plan.moves:
                    if deadline_ts is not None and time.monotonic() >= deadline_ts - 1.0:
                        repack_ok = False
                        break
                    dst_pts = [_cell_center(cal, c) for c in mv.dst_cells]
                    dst_x = round(sum(p[0] for p in dst_pts) / len(dst_pts))
                    dst_y_raw = round(sum(p[1] for p in dst_pts) / len(dst_pts))
                    dst_h = max(c.row for c in mv.dst_cells) - min(c.row for c in mv.dst_cells) + 1
                    dst_y = min(fh - 110, dst_y_raw + (_drag_offset_y(cal, dst_h) if dy_off > 0 else 0))
                    occ_before_mv = len(
                        self._recognizer.detect_occupied_cells(
                            last_frame, current_state.grid.unlocked_mask
                        )
                    )
                    if mv.rotation_steps > 0 and hasattr(self._controller, "drag_and_rotate"):
                        self._controller.drag_and_rotate(
                            mv.src_cx,
                            mv.src_cy,
                            dst_x,
                            dst_y,
                            rotation_steps=mv.rotation_steps,
                            tap_x=tap_x,
                            tap_y=tap_y,
                            duration_ms=280,
                        )
                    else:
                        self._controller.drag(mv.src_cx, mv.src_cy, dst_x, dst_y, duration_ms=260)
                    executed_ops.append(
                        {"kind": "cpsat_live_repack_slide", "obj": mv.obj_id, "rot": mv.rotation_steps}
                    )
                    time.sleep(0.22)
                    last_frame = self._controller.screencap()
                    occ_after_mv = len(
                        self._recognizer.detect_occupied_cells(
                            last_frame, current_state.grid.unlocked_mask
                        )
                    )
                    if occ_after_mv < occ_before_mv - 1:
                        repack_ok = False
                        break

                if not repack_ok:
                    break

                # Seat the Storage item directly into the freshly carved contiguous pocket!
                tgt_pts = [_cell_center(cal, c) for c in plan.target_cells]
                tx = round(sum(p[0] for p in tgt_pts) / len(tgt_pts))
                ty_raw = round(sum(p[1] for p in tgt_pts) / len(tgt_pts))
                tgt_h = max(c.row for c in plan.target_cells) - min(c.row for c in plan.target_cells) + 1
                ty = min(fh - 110, ty_raw + (_drag_offset_y(cal, tgt_h) if dy_off > 0 else 0))
                sx_r, sy_r = int(target_blob["x"]), int(target_blob["y"])
                occ_pre_seat = len(
                    self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                )
                if plan.target_rotation_steps > 0 and hasattr(self._controller, "drag_and_rotate"):
                    self._controller.drag_and_rotate(
                        sx_r,
                        sy_r,
                        tx,
                        ty,
                        rotation_steps=plan.target_rotation_steps,
                        tap_x=tap_x,
                        tap_y=tap_y,
                        duration_ms=280,
                    )
                else:
                    self._controller.drag(sx_r, sy_r, tx, ty, duration_ms=260)
                executed_ops.append(
                    {
                        "kind": "cpsat_live_repack_seat",
                        "dims": (tw, th),
                        "rot": plan.target_rotation_steps,
                    }
                )
                time.sleep(0.22)
                last_frame = self._controller.screencap()
                occ_post_seat = len(
                    self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                )
                if occ_post_seat <= occ_pre_seat:
                    break
                moved += 1

        return last_frame, current_state

    def _sell_storage_sweep(
        self,
        last_frame: Any,
        current_state: GameState,
        cal: CalibrationConfig,
        executed_ops: list[dict[str, Any]],
        max_sells: int = 2,
        deadline_ts: float | None = None,
    ) -> tuple[Any, GameState, int]:
        """Sell leftover Storage items into the calibrated Sell Box to earn gold."""
        if last_frame is None:
            return last_frame, current_state, 0
        fw = int(last_frame.shape[1])
        sell_x, sell_y = _sell_drop_xy(cal)
        skip_radius = max(24, int(42 * fw / 720))
        skipped: list[tuple[int, int]] = []
        sold = 0
        attempts = 0

        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        dismiss_xy = (
            int(cal.resolution.width * 0.05),
            int(cal.resolution.height * 0.22),
        )
        _STORAGE_PROTECTED_WORDS = (
            "sword",
            "axe",
            "blade",
            "lance",
            "shield",
            "buckler",
            "aegis",
            "thornwall",
            "armor",
            "platemail",
            "scalemail",
            "chainmail",
            "helmet",
            "helm",
            "sigil",
            "cactrio",
            "boots",
            "belt",
            "clover",
            "banana",
            "harp",
            "hammer",
            "mace",
            "spear",
            "tusk",
            "whetstone",
            "iron bar",
            "steel bar",
            "bag",
            "sack",
            "pack",
            "pouch",
            "satchel",
            "quiver",
        )

        while sold < max_sells and attempts < max_sells + 5:
            if deadline_ts is not None and time.monotonic() >= deadline_ts:
                break
            blobs = _find_storage_item_blobs(last_frame, cal)
            # Only protect a Storage bag if a locked block of its size actually exists on the board.
            sell_blobs = [
                b
                for b in blobs
                if not (
                    b["is_likely_bag"]
                    and bool(
                        _bag_candidate_targets(
                            cal,
                            current_state.grid.unlocked_mask,
                            min_w=int(b.get("est_width_cells", 2)),
                            min_h=int(b.get("est_height_cells", 2)),
                        )
                    )
                )
                and not any(
                    abs(b["x"] - sx) <= skip_radius and abs(b["y"] - sy) <= skip_radius
                    for sx, sy in skipped
                )
            ]
            if not sell_blobs:
                break
            # Sell smallest 1x1 clutter (e.g. spawned Cacti/junk) first so big Shields/Armor stay safe.
            sell_blobs.sort(
                key=lambda b: int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1))
            )
            b0 = sell_blobs[0]
            sx, sy = int(b0["x"]), int(b0["y"])

            # Tooltip guard on live runs: never blindly sell Rare+/Epic+/Unique gear, weapons, shields, or bags!
            if self._settle_delay_s > 0 and detect_boxes is not None:
                fh_s = int(last_frame.shape[0])
                # Never click inside the "Storage ▲" toggle pill zone (would expand Storage drawer).
                if int(fw * 0.35) <= sx <= int(fw * 0.65) and sy <= int(fh_s * 0.885):
                    skipped.append((sx, sy))
                    attempts += 1
                    continue
                self._controller.click(sx, sy)
                time.sleep(0.14)
                tip_frame = self._controller.screencap()
                th, tw = tip_frame.shape[:2]
                overlay = tip_frame[int(th * 0.14) : int(th * 0.84), int(tw * 0.04) : int(tw * 0.96)]
                tip = parse_tooltip_texts([b.text for b in detect_boxes(overlay)])
                self._controller.click(*dismiss_xy)
                time.sleep(0.08)
                low_name = tip.name.lower()
                low_rar = tip.rarity.lower()
                if tip.is_bag:
                    bmw, bmh = _bag_min_dims(tip.name)
                    # Protect a bag ONLY if a locked block of its exact minimum footprint exists;
                    # otherwise allow selling unfittable bags (e.g. 2x2 Armor Pack with only 1x2 strips left).
                    if _bag_candidate_targets(
                        cal,
                        current_state.grid.unlocked_mask,
                        min_w=bmw,
                        min_h=bmh,
                    ):
                        skipped.append((sx, sy))
                        attempts += 1
                        continue
                else:
                    is_protected_tier = low_rar in ("rare", "epic", "legendary", "mythic", "unique")
                    is_protected_gear = any(pw in low_name for pw in _STORAGE_PROTECTED_WORDS)
                    if is_protected_tier or is_protected_gear:
                        skipped.append((sx, sy))
                        attempts += 1
                        continue

            before_count = len(blobs)
            before_gold = (
                self._recognizer.parse_hud_int(last_frame, "gold")
                if self._settle_delay_s > 0 and hasattr(self._recognizer, "parse_hud_int")
                else None
            )
            attempts += 1
            self._controller.drag(sx, sy, sell_x, sell_y, duration_ms=280)
            executed_ops.append({"kind": "sell_storage", "slot_index": attempts - 1})
            if self._settle_delay_s > 0:
                time.sleep(0.25)
            after_frame = self._controller.screencap()
            if self._settle_delay_s > 0:
                after_gold = (
                    self._recognizer.parse_hud_int(after_frame, "gold")
                    if hasattr(self._recognizer, "parse_hud_int")
                    else None
                )
                after_blobs = _find_storage_item_blobs(after_frame, cal)
                gold_up = (
                    before_gold is not None and after_gold is not None and after_gold > before_gold
                )
                blob_gone = len(after_blobs) < before_count or not any(
                    abs(b["x"] - sx) <= skip_radius and abs(b["y"] - sy) <= skip_radius
                    for b in after_blobs
                )
                if gold_up or blob_gone:
                    sold += 1
                else:
                    skipped.append((sx, sy))
            else:
                sold += 1
            last_frame = after_frame

        if sold > 0 and hasattr(self._recognizer, "parse_hud_int"):
            new_gold = self._recognizer.parse_hud_int(last_frame, "gold")
            cur_gold = current_state.gold if current_state.gold is not None else 0
            if new_gold is not None and new_gold >= cur_gold:
                current_state.gold = new_gold
                if self._tracker is not None:
                    self._tracker.gold = new_gold
        return last_frame, current_state, sold

    def _close_storage_drawer_if_open(
        self,
        last_frame: Any,
        cal: CalibrationConfig,
        executed_ops: list[dict[str, Any]],
    ) -> Any:
        """Close the expanded Storage drawer immediately if accidentally opened on a live run."""
        if self._settle_delay_s <= 0 or not _is_storage_drawer_open(last_frame):
            return last_frame
        fh, fw = int(last_frame.shape[0]), int(last_frame.shape[1])
        close_btn = _button_center(cal, "storage_close") or (int(fw * 0.50), int(fh * 0.553))
        self._controller.click(*close_btn)
        executed_ops.append({"kind": "close_storage_drawer"})
        time.sleep(0.45)
        return self._controller.screencap()

    def _dismiss_dimmed_modal_if_open(
        self,
        last_frame: Any,
        executed_ops: list[dict[str, Any]],
    ) -> Any:
        """Dismiss any dimmed popup/craft-recipe modal before inspecting or clicking Fight!."""
        if self._settle_delay_s <= 0 or not _is_dimmed_modal_open(last_frame):
            return last_frame
        fh, fw = int(last_frame.shape[0]), int(last_frame.shape[1])
        # First tap safe dimmed left margin; if modal remains open, tap its top-right X button.
        self._controller.click(int(fw * 0.05), int(fh * 0.22))
        executed_ops.append({"kind": "dismiss_dimmed_modal"})
        time.sleep(0.22)
        refreshed = self._controller.screencap()
        if _is_dimmed_modal_open(refreshed):
            self._controller.click(int(fw * 0.785), int(fh * 0.298))
            time.sleep(0.22)
            refreshed = self._controller.screencap()
        return refreshed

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
        sells = 0
        rerolls = 0
        weapons_bought = 0
        bought_names: list[str] = []
        tried_slots: set[int] = set()
        slot_tooltips: dict[int, ItemTooltip | None] = {}
        scanned_board_cells: set[Coord] = set()

        # Dismiss dimmed modals (e.g. Craft Recipe) & close expanded Storage drawer at start of turn.
        if last_frame is not None and _is_dimmed_modal_open(last_frame):
            last_frame = self._dismiss_dimmed_modal_if_open(last_frame, executed_ops)
            refreshed_m = _recognize_game_state(self._recognizer, last_frame)
            if refreshed_m.screen == ScreenState.SHOP:
                current_state = refreshed_m
        if last_frame is not None and _is_storage_drawer_open(last_frame):
            last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)
            refreshed_st = _recognize_game_state(self._recognizer, last_frame)
            if refreshed_st.screen == ScreenState.SHOP:
                current_state = refreshed_st

        # Tooltip-open safety guard: if <6 unlocked cells detected, dismiss stray overlay.
        if last_frame is not None and sum(sum(r) for r in current_state.grid.unlocked_mask) < 6:
            fw_g, fh_g = int(last_frame.shape[1]), int(last_frame.shape[0])
            self._controller.click(int(fw_g * 0.05), int(fh_g * 0.22))
            if self._settle_delay_s > 0:
                time.sleep(0.4)
            last_frame = self._controller.screencap()
            refreshed_g = _recognize_game_state(self._recognizer, last_frame)
            if refreshed_g.screen == ScreenState.SHOP:
                current_state = refreshed_g

        # Reconcile persistent multi-turn board state before shopping.
        if self._tracker is not None:
            current_state, weapons_bought = self._reconcile_tracker_state(current_state, last_frame)

        bag_dy_off = round(240 * cal.resolution.height / 2400)
        dy_off = round(240 * cal.resolution.height / 2400)

        # Round 1 live Enoch: immediately place the free starter 2x2 Leather Bag from Storage center.
        if (
            initial_frame is not None
            and self._hero == "enoch"
            and (current_state.round_num or 1) == 1
            and last_frame is not None
            and sum(sum(r) for r in current_state.grid.unlocked_mask) <= 12
        ):
            fw_b, fh_b = int(last_frame.shape[1]), int(last_frame.shape[0])
            before_b = [list(r) for r in current_state.grid.unlocked_mask]
            ok_bag, after_bag = self._try_place_bag(
                int(fw_b * 0.50),
                int(fh_b * 2220 / 2400),
                cal,
                current_state.grid.unlocked_mask,
                bag_dy_off,
            )
            if ok_bag and after_bag is not None:
                last_frame = after_bag
                new_b = self._recognizer.detect_unlocked_mask(last_frame)
                newly_b = _diff_newly_unlocked(before_b, new_b)
                if self._tracker is not None and 1 <= len(newly_b) <= 6:
                    self._tracker.record_bag_expansion(newly_b, cost=0)
                    current_state = self._tracker.to_game_state(
                        screen=current_state.screen,
                        shop_offers=current_state.shop_offers,
                    )
                else:
                    current_state.grid.unlocked_mask = new_b
                executed_ops.append({"kind": "place_starter_bag", "cells": len(newly_b)})

        # Handle in-shop Boon / Relic / Unique choice.
        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        if last_frame is not None and detect_boxes is not None:
            fh_top = int(last_frame.shape[0] * 0.5)
            fw_f, fh_f = int(last_frame.shape[1]), int(last_frame.shape[0])
            top_boxes = detect_boxes(last_frame[:fh_top, :])
            top_joined = " ".join(b.text.lower() for b in top_boxes)
            if "relic" in top_joined or "unique" in top_joined:
                x_fracs = (
                    (0.50, 0.67, 0.33, 0.76, 0.41, 0.24, 0.59)
                    if "unique" in top_joined
                    else (0.76, 0.41, 0.24, 0.59, 0.50, 0.67, 0.33)
                )
                for r_try, x_frac in enumerate(x_fracs):
                    occ_r = (
                        self._recognizer.detect_occupied_cells(
                            last_frame, current_state.grid.unlocked_mask
                        )
                        if hasattr(self._recognizer, "detect_occupied_cells")
                        else set()
                    )
                    empty_r = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_r)
                    # Relics are 1x1; use 1-row drag offset on first 2 tries, then fall back directly
                    # to Storage so the Choose-a-Relic overlay always closes and reveals the normal shop.
                    if empty_r and r_try < 2:
                        dx_r, dy_r = _board_candidate_targets(
                            cal,
                            current_state.grid.unlocked_mask,
                            empty_r,
                            is_2x2=False,
                            is_1x1=True,
                        )[0]
                        drop_x = dx_r
                        drop_y = min(fh_f - 110, dy_r + _drag_offset_y(cal, 1))
                    else:
                        drop_x, drop_y = int(fw_f * 0.50), int(fh_f * 0.90)
                    self._controller.drag(
                        int(fw_f * x_frac), int(fh_f * 0.315), drop_x, drop_y, duration_ms=300
                    )
                    executed_ops.append({"kind": "choose_relic"})
                    if self._settle_delay_s > 0:
                        time.sleep(0.55)
                    last_frame = self._controller.screencap()
                    chk_boxes = detect_boxes(last_frame[:fh_top, :])
                    chk_joined = " ".join(b.text.lower() for b in chk_boxes)
                    if "relic" not in chk_joined and "unique" not in chk_joined:
                        if self._tracker is not None:
                            self._tracker.record_relic(f"relic_r{current_state.round_num or 1}")
                        refreshed = _recognize_game_state(self._recognizer, last_frame)
                        if refreshed.screen == ScreenState.SHOP:
                            if self._tracker is not None:
                                current_state, weapons_bought = self._reconcile_tracker_state(
                                    refreshed, last_frame
                                )
                            else:
                                current_state = refreshed
                        break
            elif any(
                "boon" in b.text.lower() or b.text.strip().lower() == "choose" for b in top_boxes
            ):
                choose_btns = sorted(
                    (b for b in top_boxes if b.text.strip().lower() == "choose"),
                    key=lambda b: b.cx,
                )
                if choose_btns:
                    best_btn = choose_btns[0]
                    best_bscore = float("-inf")
                    for idx_c, btn_c in enumerate(choose_btns):
                        col_x1 = int(fw_f * (idx_c / max(1, len(choose_btns))))
                        col_x2 = int(fw_f * ((idx_c + 1) / max(1, len(choose_btns))))
                        col_txt = " ".join(
                            b.text for b in top_boxes if col_x1 <= b.cx <= col_x2
                        )
                        boon_fn = (
                            score_enoch_boon if self._hero == "enoch" else score_ronan_boon
                        )
                        sc = boon_fn(col_txt)
                        if sc > best_bscore:
                            best_bscore = sc
                            best_btn = btn_c
                    self._controller.click(best_btn.cx, best_btn.cy)
                    executed_ops.append({"kind": "choose_boon"})
                    if self._tracker is not None:
                        self._tracker.record_boon(f"boon_r{current_state.round_num or 1}")
                    if self._settle_delay_s > 0:
                        time.sleep(0.8)
                    last_frame = self._controller.screencap()
                    refreshed = _recognize_game_state(self._recognizer, last_frame)
                    if refreshed.screen == ScreenState.SHOP:
                        if self._tracker is not None:
                            current_state, weapons_bought = self._reconcile_tracker_state(
                                refreshed, last_frame
                            )
                        else:
                            current_state = refreshed

        init_gold = current_state.gold if current_state.gold is not None else 0
        turn_budget_s = 60.0 if init_gold >= 25 else 50.0
        turn_deadline = time.monotonic() + turn_budget_s if self._settle_delay_s > 0 else float("inf")

        # Rescue items and bags sitting in Storage before shopping (capped at 14s).
        pre_rescue_dl = (
            min(turn_deadline, time.monotonic() + 14.0) if self._settle_delay_s > 0 else None
        )
        last_frame, current_state = self._rescue_storage_sweep(
            last_frame, current_state, cal, dy_off, executed_ops, deadline_ts=pre_rescue_dl
        )
        last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        # Sell leftover Storage clutter ONLY when Storage is actually crowded (>= 5 blobs),
        # capped at 5s so tooltip OCR never eats the shopping budget on rich turns.
        storage_sells = 0
        if self._settle_delay_s > 0 and (current_state.round_num or 1) >= 2 and last_frame is not None:
            rem_storage_blobs = _find_storage_item_blobs(last_frame, cal)
            if len(rem_storage_blobs) >= 5:
                sell_st_dl = min(turn_deadline, time.monotonic() + 5.0)
                last_frame, current_state, storage_sells = self._sell_storage_sweep(
                    last_frame, current_state, cal, executed_ops, deadline_ts=sell_st_dl
                )
                sells += storage_sells
                last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        for _ in range(self._max_shop_steps):
            if time.monotonic() >= turn_deadline:
                break
            if last_frame is not None and hasattr(self._recognizer, "detect_occupied_cells"):
                occupied = self._recognizer.detect_occupied_cells(
                    last_frame, current_state.grid.unlocked_mask
                )
                if self._tracker is not None:
                    for ti in self._tracker.placed_items:
                        fp = ti.occupied_cells(self._catalog)
                        if any(cell in occupied for cell in fp):
                            occupied.update(fp)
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
            use_unified_hero_scorer = (
                allow_unknown_buys
                and initial_frame is not None
                and self._hero in ("enoch", "ronan")
            )
            bag_offer = (
                None
                if use_unified_hero_scorer
                else next(
                    (
                        o
                        for o in current_state.shop_offers
                        if o.slot_index not in tried_slots
                        and o.item_id in self._catalog.items
                        and self._catalog.get_item(o.item_id).is_bag
                        and (
                            o.cost
                            if o.cost is not None
                            else self._catalog.get_item(o.item_id).cost
                        )
                        <= gold
                    ),
                    None,
                )
            )
            bag_target_xy = _find_bag_target_xy(cal, current_state.grid.unlocked_mask)
            did_shop_op = False
            banish_candidates: list[tuple[float, Any]] = []
            lock_candidates: list[tuple[float, Any, str]] = []

            if bag_offer is not None and bag_target_xy is not None:
                sx, sy = bag_offer.drag_xy or _shop_center(cal, bag_offer.slot_index)
                dx, dy = bag_target_xy
                self._controller.drag(
                    sx, sy, dx, min(cal.resolution.height - 110, dy + bag_dy_off), duration_ms=450
                )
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

            if not did_shop_op and not use_unified_hero_scorer:
                enoch_penalty = (
                    ENOCH_STAMINA_OVERDRAFT_PENALTY if self._hero == "enoch" else None
                )
                shop_actions = _call_shop_policy(
                    self._shop_policy,
                    current_state,
                    self._catalog,
                    self._hero_def,
                    stamina_overdraft_penalty=enoch_penalty,
                )
                buy_actions = [
                    a
                    for a in shop_actions
                    if a.op.kind == "buy"
                    and a.op.slot_index is not None
                    and a.op.slot_index not in tried_slots
                ]
                sell_actions = [
                    a
                    for a in shop_actions
                    if a.op.kind == "sell" and a.op.src_cell is not None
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
                    buy_dy = (
                        _drag_offset_y(cal, _item_row_span(item_def, 0))
                        if item_def is not None
                        else dy_off
                    )
                    self._controller.drag(
                        sx, sy, dx, min(cal.resolution.height - 110, dy + buy_dy), duration_ms=450
                    )
                    executed_ops.append(
                        {"kind": "buy", "slot_index": op.slot_index, "item_id": op.item_id}
                    )
                    buys += 1
                    tried_slots.add(op.slot_index or 0)
                    buy_cost = (
                        offer.cost
                        if offer is not None and offer.cost is not None
                        else (item_def.cost if item_def is not None else 0)
                    )
                    if self._tracker is not None and op.item_id is not None:
                        to_storage = fit_origin is None and not empty_cells
                        buy_origin = fit_origin or (empty_cells[0] if empty_cells else None)
                        self._tracker.record_buy(
                            op.item_id,
                            origin=buy_origin,
                            cost=buy_cost,
                            catalog=self._catalog,
                            to_storage=to_storage,
                        )
                        current_state = self._tracker.to_game_state(
                            screen=current_state.screen,
                            shop_offers=current_state.shop_offers,
                        )
                        weapons_bought = self._tracker.stamina_weapon_count(self._catalog)
                    else:
                        if op.item_id is not None and not empty_cells:
                            current_state.grid.storage_items.append(op.item_id)
                        if current_state.gold is not None and op.item_id in self._catalog.items:
                            current_state.gold = max(0, current_state.gold - buy_cost)
                    did_shop_op = True
                elif sell_actions and sells < 2:
                    sell_op = sell_actions[0].op
                    src_rot_sell: Rotation = next(
                        (
                            p.rotation
                            for p in current_state.grid.placed_items
                            if p.item_id == sell_op.item_id and p.origin == sell_op.src_cell
                        ),
                        0,
                    )
                    self._execute_move_op(sell_op, cal, src_rotation=src_rot_sell)
                    executed_ops.append({"kind": "sell", "item_id": sell_op.item_id})
                    sells += 1
                    if self._tracker is not None and sell_op.item_id is not None:
                        refund = self._tracker.record_sell(
                            item_id=sell_op.item_id, catalog=self._catalog
                        )
                        current_state = self._tracker.to_game_state(
                            screen=current_state.screen,
                            shop_offers=current_state.shop_offers,
                        )
                        weapons_bought = self._tracker.stamina_weapon_count(self._catalog)
                        if refund == 0 and current_state.gold is not None:
                            current_state.gold += 1
                    did_shop_op = True

            if not did_shop_op and allow_unknown_buys:
                if last_frame is not None and hasattr(self._recognizer, "detect_unlocked_mask"):
                    live_mask_now = self._recognizer.detect_unlocked_mask(last_frame)
                    unlocked_cnt = sum(sum(r) for r in live_mask_now)
                else:
                    unlocked_cnt = sum(sum(r) for r in current_state.grid.unlocked_mask)
                round_num = current_state.round_num if current_state.round_num is not None else 1
                scored_offers: list[tuple[float, Any, ItemTooltip | None, str]] = []
                banish_candidates: list[tuple[float, Any]] = []
                lock_candidates: list[tuple[float, Any, str]] = []
                board_ids_ctx: list[str] = (
                    [ti.item_id for ti in self._tracker.placed_items]
                    if self._tracker is not None
                    else [p.item_id for p in current_state.grid.placed_items]
                )
                for o in current_state.shop_offers:
                    if (
                        o.slot_index in tried_slots
                        or o.drag_xy is None
                        or o.cost is None
                    ):
                        continue
                    is_affordable = o.cost <= gold
                    # Only inspect unaffordable offers if within 5g (potential Lock/Reserve target).
                    if not is_affordable and o.cost > gold + 5:
                        continue
                    tip: ItemTooltip | None = None
                    if o.item_id is None and last_frame is not None:
                        if o.slot_index in slot_tooltips:
                            tip = slot_tooltips[o.slot_index]
                        else:
                            # Fast path: try catalog-filtered ShopMatcher (zero ADB taps!) before tooltip OCR.
                            matched_id: str | None = None
                            if self._shop_matcher is not None and self._shop_matcher.template_count > 0:
                                fh_s, fw_s = int(last_frame.shape[0]), int(last_frame.shape[1])
                                sx_m, sy_m = int(o.drag_xy[0]), int(o.drag_xy[1])
                                win_m = max(64, int(140 * fw_s / 1080))
                                crop_m = last_frame[
                                    max(0, sy_m - win_m // 2) : min(fh_s, sy_m + win_m // 2),
                                    max(0, sx_m - win_m // 2) : min(fw_s, sx_m + win_m // 2),
                                ]
                                m_res = self._shop_matcher.match_slot(crop_m)
                                if m_res.is_confident and m_res.item_id in self._catalog.items:
                                    matched_id = m_res.item_id
                            if matched_id is not None:
                                cat_m = self._catalog.get_item(matched_id)
                                tags_m = {t.lower() for t in cat_m.tags}
                                cat_str_m = (
                                    "bag"
                                    if cat_m.is_bag
                                    else (
                                        "weapon"
                                        if "weapon" in tags_m
                                        else ("armor" if "armor" in tags_m else "accessory")
                                    )
                                )
                                has_craft_m = any(
                                    matched_id in r.ingredients for r in self._catalog.recipes.values()
                                )
                                tip = ItemTooltip(
                                    name=cat_m.name,
                                    rarity=cat_m.rarity.lower(),
                                    category=cat_str_m,
                                    stamina_cost=float(getattr(cat_m, "stamina_cost", 0.0)),
                                    is_bag=cat_m.is_bag,
                                    has_craft=has_craft_m,
                                )
                                slot_tooltips[o.slot_index] = tip
                            elif is_affordable:
                                tip = inspect_shop_offer_tooltip(
                                    self._controller,
                                    self._recognizer,
                                    last_frame,
                                    o.drag_xy,
                                    self._tooltip_cache,
                                    cache_path=self._tooltip_cache_path,
                                )
                                slot_tooltips[o.slot_index] = tip
                            else:
                                # Skip OCR tap on unaffordable uncached slots to preserve round speed.
                                continue
                    elif o.item_id is not None and o.item_id in self._catalog.items:
                        cat_it = self._catalog.get_item(o.item_id)
                        tags_low = {t.lower() for t in cat_it.tags}
                        cat_str = (
                            "bag"
                            if cat_it.is_bag
                            else (
                                "weapon"
                                if "weapon" in tags_low
                                else ("armor" if "armor" in tags_low else "accessory")
                            )
                        )
                        has_craft = any(
                            o.item_id in r.ingredients for r in self._catalog.recipes.values()
                        )
                        tip = ItemTooltip(
                            name=cat_it.name,
                            rarity=cat_it.rarity.lower(),
                            category=cat_str,
                            stamina_cost=float(getattr(cat_it, "stamina_cost", 0.0)),
                            is_bag=cat_it.is_bag,
                            has_craft=has_craft,
                        )
                    if o.item_id is None and tip is not None and not tip.is_bag:
                        chk_id = self._resolve_catalog_item_id(None, tip.name)
                        if chk_id not in self._catalog.items and tip.category != "weapon" and not any(
                            k in tip.name.lower()
                            for k in (
                                "scythe",
                                "sickle",
                                "sword",
                                "dagger",
                                "axe",
                                "bow",
                                "staff",
                                "wand",
                                "spear",
                                "lance",
                                "halberd",
                                "hammer",
                                "mace",
                                "flail",
                                "blade",
                                "claymore",
                                "katana",
                                "broom",
                                "reaper",
                                "cleaver",
                                "excalibur",
                                "twinblade",
                                "twinmaw",
                                "rhongomiant",
                                "ripper",
                                "razor",
                                "sigil",
                                "tusk",
                                "thornwall",
                                "scalemail",
                                "platemail",
                                "cactrio",
                                "present",
                                "eggnog",
                                "snowman",
                                "boulder",
                                "snowball",
                                "aegis",
                                "bloodletter",
                                "abraxas",
                                "kit",
                                "pumpkin",
                                "lantern",
                                "skull",
                                "soul",
                                "bat",
                                "cat",
                                "shield",
                                "buckler",
                                "armor",
                                "chainmail",
                                "plate",
                                "helm",
                                "boots",
                                "gloves",
                                "gauntlet",
                                "ring",
                                "amulet",
                                "ruby",
                                "emerald",
                                "topaz",
                                "sapphire",
                                "amethyst",
                                "whetstone",
                                "iron",
                                "steel",
                                "bar",
                                "cactus",
                                "spiked",
                                "knight",
                                "hero",
                                "champion",
                                "herb",
                                "potion",
                                "clover",
                                "banana",
                                "apple",
                                "bag",
                                "pack",
                                "belt",
                                "pouch",
                            )
                        ):
                            continue
                    if self._hero == "enoch":
                        chk_lbl = (tip.name if tip is not None else None) or o.item_id or ""
                        chk_res = self._resolve_catalog_item_id(o.item_id, chk_lbl)
                        if tip is not None and tip.is_bag and len(empty_cells) >= 8:
                            continue
                        if self._tracker is not None:
                            _enoch_caps = {
                                "wooden_sword": 1,
                                "wooden_buckler": 1,
                                "round_shield": 1,
                                "banana": 1,
                                "apple": 1,
                                "harvest_pumpkin": 2,
                                "lucky_clover": 2,
                            }
                            if chk_res in _enoch_caps:
                                _cnt = sum(
                                    1 for ti in self._tracker.placed_items if ti.item_id == chk_res
                                )
                                if _cnt >= _enoch_caps[chk_res]:
                                    continue
                        if chk_res == "simple_sickle" and (
                            weapons_bought >= 2
                            or (
                                self._tracker is not None
                                and any(ti.item_id == "simple_sickle" for ti in self._tracker.placed_items)
                            )
                        ):
                            continue
                        stam_demand = (
                            self._tracker.stamina_demand_per_sec(self._catalog)
                            if self._tracker is not None
                            else 0.0
                        )
                        stam_regen = (
                            self._hero_def.stamina_regen if self._hero_def is not None else 1.15
                        )
                        sc, reason = score_enoch_offer(
                            tooltip=tip,
                            item_id=o.item_id,
                            cost=o.cost,
                            on_sale=o.on_sale,
                            round_num=round_num,
                            unlocked_cells=unlocked_cnt,
                            weapons_count=weapons_bought,
                            empty_cells=len(empty_cells),
                            stamina_demand_per_sec=stam_demand,
                            stamina_regen=stam_regen,
                        )
                    else:
                        if self._tracker is not None:
                            _ronan_caps = {
                                # Allow pairs/triples for verified wiki.gg Ronan crafts (Iron Sword, Heater Shield, Cactrio).
                                "wooden_sword": 2,
                                "training_blade": 1,
                                "fanged_axe": 2,
                                "jagged_blade": 2,
                                "tournament_lance": 1,
                                "woodsmans_axe": 1,
                                "woodsman_s_axe": 1,
                                "iron_bar": 2,
                                "bronze_bar": 1,
                                "whetstone": 1,
                                "armor_kit": 2,
                                "leather_boots": 1,
                                "leather_armor": 1,
                                "leather_cloak": 1,
                                "gloves_of_power": 1,
                                "berserker_helmet": 1,
                                "wooden_buckler": 2,
                                "tusk": 1,
                                "torch": 1,
                                "broom": 2,
                                "shovel": 1,
                                "rock": 1,
                                "water_potion": 1,
                                "poison_potion": 1,
                                "speed_essence": 1,
                                "sausage": 1,
                                "nightshade": 1,
                                "weathered_skull": 1,
                                "wing_clipper": 2,
                                "cactus": 3,
                                "banana": 2,
                                "apple": 1,
                                "red_apple": 1,
                                "poison_apple": 1,
                                "travelers_hat": 1,
                                "lucky_clover": 2,
                            }
                            chk_lbl_r = (tip.name if tip is not None else None) or o.item_id or ""
                            chk_res_r = self._resolve_catalog_item_id(o.item_id, chk_lbl_r)
                            if chk_res_r in _ronan_caps:
                                _rcnt = max(
                                    sum(
                                        1
                                        for ti in self._tracker.placed_items
                                        if ti.item_id == chk_res_r
                                    ),
                                    self._match_buy_counts.get(chk_res_r, 0),
                                )
                                if _rcnt >= _ronan_caps[chk_res_r]:
                                    continue
                        opt_bag_cells = int(self._opt_strategy.get("target_bag_cells", 38))
                        opt_bag_round = int(self._opt_strategy.get("bag_priority_until_round", 8))
                        opt_stam_ratio = float(self._opt_strategy.get("max_stamina_ratio", 1.25))
                        opt_stam_pen = float(
                            self._opt_strategy.get("stamina_overdraft_penalty", 8.0)
                        )
                        hero_regen_r = (
                            self._hero_def.stamina_regen if self._hero_def is not None else 1.05
                        )
                        chk_lbl_s = (tip.name if tip is not None else None) or o.item_id or ""
                        chk_res_s = self._resolve_catalog_item_id(o.item_id, chk_lbl_s)
                        cat_chk_s = self._catalog.items.get(chk_res_s)
                        is_bag_s = (tip is not None and tip.is_bag) or (
                            cat_chk_s is not None and cat_chk_s.is_bag
                        )
                        # Allow bag expansion up to 46 cells normally and up to 52 cells whenever the
                        # board is cramped (<4 empty cells), ONLY when a locked block matching the
                        # bag's geometry exists (never buy 2x2 bags when only 1x2 strips remain!).
                        eff_bag_cap = 52 if len(empty_cells) < 4 else max(46, opt_bag_cells)
                        bag_min_w, bag_min_h = (
                            _bag_min_dims(chk_lbl_s, cat_chk_s) if is_bag_s else (1, 1)
                        )
                        if is_bag_s and (
                            unlocked_cnt >= 52
                            or (unlocked_cnt >= 46 and len(empty_cells) >= 4)
                            or not _bag_candidate_targets(
                                cal,
                                current_state.grid.unlocked_mask,
                                min_w=bag_min_w,
                                min_h=bag_min_h,
                            )
                        ):
                            continue
                        sc, reason = score_ronan_offer(
                            tooltip=tip,
                            item_id=chk_res_s,
                            cost=o.cost,
                            on_sale=o.on_sale,
                            round_num=round_num,
                            unlocked_cells=unlocked_cnt,
                            weapons_count=weapons_bought,
                            empty_cells=len(empty_cells),
                            board_item_ids=board_ids_ctx if self._tracker is not None else None,
                            catalog=self._catalog,
                            hero_stamina_regen=hero_regen_r,
                            target_bag_cells=eff_bag_cap,
                            bag_priority_until_round=min(10, opt_bag_round),
                            max_stamina_ratio=opt_stam_ratio,
                            stamina_overdraft_penalty=opt_stam_pen,
                        )
                    if (
                        self._tracker is not None
                        and sc > -15.0
                        and "craft_1step" not in reason
                    ):
                        chk_lbl_any = (tip.name if tip is not None else None) or o.item_id or ""
                        chk_res_any = self._resolve_catalog_item_id(o.item_id, chk_lbl_any)
                        is_late_starter = round_num >= 8 and chk_res_any in (
                            "wooden_sword",
                            "wooden_club",
                            "training_blade",
                            "wooden_stick",
                            "rock",
                            "broom",
                        )
                        board_ids_now = {ti.item_id for ti in self._tracker.placed_items}
                        if not is_late_starter and any(
                            (chk_res_any == rec.ingredients[0] and rec.ingredients[1] in board_ids_now)
                            or (chk_res_any == rec.ingredients[1] and rec.ingredients[0] in board_ids_now)
                            for rec in self._catalog.recipes.values()
                        ):
                            sc += 24.0
                            reason = f"{reason} +completes_recipe(+24)"
                    if sc <= -20.0 and is_affordable:
                        banish_candidates.append((sc, o))
                    if not is_affordable:
                        if sc >= 18.0:
                            lbl_lk = (tip.name if tip is not None else None) or o.item_id or ""
                            if lbl_lk:
                                lock_candidates.append((sc, o, lbl_lk))
                        continue
                    min_buy_score = 4.0 if self._hero == "enoch" else 2.5
                    if sc > min_buy_score or (
                        sc > 0
                        and ("bag" in reason or "need_weapons" in reason or "need_stamina_weapon" in reason)
                    ):
                        scored_offers.append((sc, o, tip, reason))
                def _offer_sort_key(
                    entry: tuple[float, Any, ItemTooltip | None, str],
                    _uc: int = unlocked_cnt,
                    _ec: int = len(empty_cells),
                ) -> tuple[int, float]:
                    sc_val, offer_obj, tip_obj, _ = entry
                    lbl = (tip_obj.name if tip_obj is not None else None) or offer_obj.item_id or ""
                    rid = self._resolve_catalog_item_id(offer_obj.item_id, lbl)
                    c_it = self._catalog.items.get(rid)
                    is_bg = 1 if ((tip_obj is not None and tip_obj.is_bag) or (c_it is not None and c_it.is_bag)) else 0
                    # Only force bags ahead of high-scoring weapons/armor when board is still cramped.
                    bag_prio = is_bg if (_uc < 26 and _ec < 6) else 0
                    return (bag_prio, sc_val)

                scored_offers.sort(key=_offer_sort_key, reverse=True)
                for _sc, go, tip, reason in scored_offers:
                    sx, sy = go.drag_xy  # type: ignore[misc]
                    tried_slots.add(go.slot_index)
                    label = (tip.name if tip is not None else None) or go.item_id or "item"
                    resolved_id = self._resolve_catalog_item_id(go.item_id, label)
                    cat_item = self._catalog.items.get(resolved_id)
                    is_bag_offer = (tip is not None and tip.is_bag) or (
                        cat_item is not None and cat_item.is_bag
                    )
                    is_2x2_offer = (
                        cat_item is not None
                        and len({c.row for c in cat_item.cells}) >= 2
                        and len({c.col for c in cat_item.cells}) >= 2
                    )

                    fit_targets: list[tuple[tuple[int, int], Rotation]] | None = None
                    p_cells: set[Coord] = set()
                    if not is_bag_offer:
                        partner_ids: set[str] = set(_RONAN_CRAFT_PARTNERS.get(resolved_id, ()))
                        partner_ids.update(get_dynamic_craft_partners(resolved_id, self._catalog))
                        if partner_ids and self._tracker is not None:
                            for ti in self._tracker.placed_items:
                                if ti.item_id in partner_ids:
                                    p_cells.update(ti.occupied_cells(self._catalog))
                        if cat_item is not None:
                            fit_targets = self._find_fitting_targets_for_item(
                                cal,
                                current_state.grid.unlocked_mask,
                                empty_cells,
                                cat_item,
                                partner_cells=p_cells or None,
                                placed_items=current_state.grid.placed_items,
                                occupied_cells=occupied,
                                bag_bonuses=current_state.grid.bag_bonuses,
                            )
                            # If a high-value item cannot fit in current pockets, check if moving an
                            # empty bag via Storage -> Backpack Layer toggle opens space for it!
                            if (
                                not fit_targets
                                and initial_frame is None
                                and last_frame is not None
                                and len(empty_cells) >= len(cat_item.cells)
                                and _sc >= 8.0
                                and time.monotonic() < turn_deadline - 10.0
                            ):
                                reconfig_mv = plan_bag_reconfiguration(
                                    current_state.grid.unlocked_mask,
                                    occupied,
                                    target_shape=cat_item.cells,
                                )
                                if reconfig_mv is not None:
                                    ok_rc, last_frame, current_state = self._execute_bag_reconfig(
                                        reconfig_mv, last_frame, current_state, cal, executed_ops
                                    )
                                    if ok_rc:
                                        if hasattr(self._recognizer, "detect_occupied_cells"):
                                            occupied = self._recognizer.detect_occupied_cells(
                                                last_frame, current_state.grid.unlocked_mask
                                            )
                                        empty_cells = _find_empty_unlocked_cells(
                                            current_state.grid.unlocked_mask, occupied
                                        )
                                        fit_targets = self._find_fitting_targets_for_item(
                                            cal,
                                            current_state.grid.unlocked_mask,
                                            empty_cells,
                                            cat_item,
                                            partner_cells=p_cells or None,
                                            placed_items=current_state.grid.placed_items,
                                            occupied_cells=occupied,
                                            bag_bonuses=current_state.grid.bag_bonuses,
                                        )

                    # Live sell-weak-item when item cannot fit (or board is full) and a high-value upgrade is offered.
                    sell_weak_cap = 6 if gold >= 30 else (4 if gold >= 20 else (3 if gold >= 10 else 2))
                    if (
                        ENOCH_ENABLE_SELL_WEAK
                        and round_num >= 3
                        and not is_bag_offer
                        and (not empty_cells or (fit_targets is not None and not fit_targets))
                        and self._hero in ("enoch", "ronan")
                        and self._tracker is not None
                        and (sells - storage_sells) < sell_weak_cap
                    ):
                        offer_rarity = (
                            (tip.rarity if tip is not None else None)
                            or (cat_item.rarity if cat_item is not None else "common")
                        ).lower()
                        offer_has_craft = (tip.has_craft if tip is not None else False) or any(
                            resolved_id in r.ingredients for r in self._catalog.recipes.values()
                        )
                        if offer_rarity in ("rare", "epic", "legendary", "mythic") or offer_has_craft or _sc >= 10.0:
                            sold_room = False
                            victim = self._find_weakest_common_filler(
                                round_num=round_num,
                                allow_uncommon=(
                                    round_num >= 8
                                    and offer_rarity in ("epic", "legendary", "mythic")
                                ),
                            )
                            if (
                                self._settle_delay_s <= 0
                                and victim is not None
                                and victim.origin in occupied
                            ):
                                sell_op = MoveOp(
                                    kind="sell",
                                    item_id=victim.item_id,
                                    src_cell=victim.origin,
                                )
                                self._execute_move_op(
                                    sell_op, cal, src_rotation=victim.rotation
                                )
                                executed_ops.append(
                                    {
                                        "kind": "sell",
                                        "item_id": victim.item_id,
                                        "reason": f"make_room_for:{resolved_id}",
                                    }
                                )
                                sells += 1
                                sold_room = True
                                self._tracker.record_sell(
                                    instance_id=victim.instance_id, catalog=self._catalog
                                )
                                current_state = self._tracker.to_game_state(
                                    screen=current_state.screen,
                                    shop_offers=current_state.shop_offers,
                                )
                                weapons_bought = self._tracker.stamina_weapon_count(self._catalog)
                                gold = current_state.gold if current_state.gold is not None else gold
                            elif (
                                last_frame is not None
                                and self._settle_delay_s > 0
                                and (
                                    len(empty_cells) <= 2
                                    or (
                                        fit_targets is not None
                                        and not fit_targets
                                        and len(empty_cells) <= 8
                                    )
                                )
                                and time.monotonic() < turn_deadline - 10.0
                            ):
                                max_carves = 2 if gold >= 20 else 1
                                for carve_i in range(max_carves):
                                    if (sells - storage_sells) >= sell_weak_cap or time.monotonic() >= turn_deadline - 10.0:
                                        break
                                    sold_vis, last_frame = self._sell_untracked_weak_board_cell(
                                        last_frame,
                                        cal,
                                        occupied,
                                        round_num=round_num,
                                        offer_rarity=offer_rarity,
                                        executed_ops=executed_ops,
                                        reason_label=f"make_room_for:{resolved_id}",
                                        preferred_cell=(
                                            victim.origin
                                            if carve_i == 0
                                            and victim is not None
                                            and victim.origin in occupied
                                            else None
                                        ),
                                        empty_cells=empty_cells,
                                        already_scanned=scanned_board_cells,
                                    )
                                    if not sold_vis:
                                        break
                                    sells += 1
                                    sold_room = True
                                    # Refresh occupied/empty/fit_targets immediately so a 2nd carve targets
                                    # cells adjacent to the newly opened space (carving 2x2 / 1x3 pockets).
                                    if last_frame is not None and hasattr(self._recognizer, "detect_occupied_cells"):
                                        occupied = self._recognizer.detect_occupied_cells(
                                            last_frame, current_state.grid.unlocked_mask
                                        )
                                        empty_cells = _find_empty_unlocked_cells(
                                            current_state.grid.unlocked_mask, occupied
                                        )
                                        if cat_item is not None:
                                            fit_targets = self._find_fitting_targets_for_item(
                                                cal, current_state.grid.unlocked_mask, empty_cells, cat_item
                                            )
                                            if fit_targets:
                                                break
                                        elif len(empty_cells) >= 2:
                                            break

                            if sold_room:
                                if last_frame is not None:
                                    last_frame = self._controller.screencap()
                                    if hasattr(self._recognizer, "detect_occupied_cells"):
                                        occupied = self._recognizer.detect_occupied_cells(
                                            last_frame, current_state.grid.unlocked_mask
                                        )
                                    else:
                                        occupied = set()
                                        for p in current_state.grid.placed_items:
                                            if p.item_id in self._catalog.items:
                                                occupied.update(
                                                    p.occupied_cells(
                                                        self._catalog.get_item(p.item_id)
                                                    )
                                                )
                                            else:
                                                occupied.add(p.origin)
                                else:
                                    occupied = set()
                                    for p in current_state.grid.placed_items:
                                        if p.item_id in self._catalog.items:
                                            occupied.update(
                                                p.occupied_cells(self._catalog.get_item(p.item_id))
                                            )
                                        else:
                                            occupied.add(p.origin)
                                empty_cells = _find_empty_unlocked_cells(
                                    current_state.grid.unlocked_mask, occupied
                                )
                                if cat_item is not None:
                                    fit_targets = self._find_fitting_targets_for_item(
                                        cal, current_state.grid.unlocked_mask, empty_cells, cat_item
                                    )

                    landed_origin: Coord | None = None
                    if is_bag_offer:
                        bm_w, bm_h = _bag_min_dims(label, cat_item)
                        ok, after_frame = self._try_place_bag(
                            sx,
                            sy,
                            cal,
                            current_state.grid.unlocked_mask,
                            bag_dy_off,
                            before_gold=gold,
                            min_w=bm_w,
                            min_h=bm_h,
                        )
                    elif fit_targets is not None and not fit_targets:
                        ok, after_frame = False, None
                    elif empty_cells:
                        ok, after_frame, landed_origin = self._try_place_item(
                            sx,
                            sy,
                            cal,
                            current_state.grid.unlocked_mask,
                            empty_cells,
                            dy_off,
                            before_frame=last_frame,
                            is_2x2=is_2x2_offer or (cat_item is None),
                            preferred_targets=fit_targets,
                            partner_cells=p_cells or None,
                            item_def=cat_item,
                            before_gold=gold,
                        )
                    else:
                        ok, after_frame = False, None
                    if not ok and after_frame is not None:
                        # Item left shop and bounced into Storage; refresh frame & gold so loop stays synced.
                        last_frame = after_frame
                        if hasattr(self._recognizer, "parse_hud_int"):
                            g_after = self._recognizer.parse_hud_int(after_frame, "gold")
                            if g_after is not None and g_after < gold:
                                current_state.gold = g_after
                                if self._tracker is not None:
                                    self._tracker.gold = g_after
                    if ok:
                        executed_ops.append(
                            {
                                "kind": f"buy_{self._hero}",
                                "slot_index": go.slot_index,
                                "item_id": resolved_id,
                                "name": label,
                                "reason": reason,
                            }
                        )
                        bought_names.append(label)
                        self._match_buy_counts[resolved_id] = (
                            self._match_buy_counts.get(resolved_id, 0) + 1
                        )
                        if tip is not None and tip.category == "weapon" and tip.stamina_cost > 0:
                            weapons_bought += 1
                        buys += 1
                        if current_state.gold is not None and go.cost is not None:
                            current_state.gold = max(0, current_state.gold - go.cost)
                        before_mask = [list(row) for row in current_state.grid.unlocked_mask]
                        new_mask: list[list[bool]] | None = None
                        if after_frame is not None:
                            last_frame = after_frame
                            new_mask = self._recognizer.detect_unlocked_mask(last_frame)
                        if self._tracker is not None:
                            if is_bag_offer:
                                newly = (
                                    _diff_newly_unlocked(before_mask, new_mask)
                                    if new_mask is not None
                                    else []
                                )
                                self._tracker.record_bag_expansion(newly, cost=go.cost or 0)
                            else:
                                buy_origin = (
                                    landed_origin
                                    if landed_origin is not None
                                    else (empty_cells[0] if empty_cells else Coord(row=0, col=0))
                                )
                                in_catalog = resolved_id in self._catalog.items
                                self._tracker.record_buy(
                                    resolved_id,
                                    origin=buy_origin,
                                    rotation=self._last_landed_rotation,
                                    cost=go.cost or 0,
                                    catalog=self._catalog,
                                    display_name=label,
                                    category=(
                                        None
                                        if in_catalog
                                        else (tip.category if tip is not None else None)
                                    ),
                                    stamina_cost=(
                                        None
                                        if in_catalog
                                        else (tip.stamina_cost if tip is not None else None)
                                    ),
                                )
                                if (
                                    in_catalog
                                    and after_frame is not None
                                    and self._board_matcher is not None
                                    and self._last_landed_cells
                                ):
                                    self._board_matcher.learn_from_board_crop(
                                        resolved_id,
                                        after_frame,
                                        self._last_landed_cells,
                                        cal,
                                        rotation=self._last_landed_rotation,
                                    )
                                weapons_bought = self._tracker.stamina_weapon_count(
                                    self._catalog
                                )
                            current_state = self._tracker.to_game_state(
                                screen=current_state.screen,
                                shop_offers=current_state.shop_offers,
                            )
                        elif new_mask is not None:
                            current_state.grid.unlocked_mask = new_mask
                        did_shop_op = True
                        break

            if not did_shop_op:
                # 1. Reserve/Lock any high-value unaffordable offer (within 5g) before rerolling or ending shop.
                if lock_candidates and initial_frame is not None:
                    lock_candidates.sort(key=lambda item: item[0], reverse=True)
                    _lsc, lock_offer, lock_lbl = lock_candidates[0]
                    if self._try_lock_offer(lock_offer, lock_lbl, cal, executed_ops):
                        tried_slots.add(lock_offer.slot_index)

                # 2. Thin the run pool with a cheap 1g-2g Banishing Stone on hard-rejected junk.
                if banish_candidates and initial_frame is not None:
                    banish_candidates.sort(key=lambda item: item[0])
                    _bsc, b_offer = banish_candidates[0]
                    did_banish, b_cost = self._try_banish_junk(b_offer, cal, gold, executed_ops)
                    if did_banish:
                        if self._tracker is not None:
                            self._tracker.gold = max(0, self._tracker.gold - b_cost)
                        if current_state.gold is not None:
                            current_state.gold = max(0, current_state.gold - b_cost)
                        frame_b = self._controller.screencap()
                        last_frame = frame_b
                        refreshed_b = _recognize_game_state(self._recognizer, frame_b)
                        if refreshed_b.screen == ScreenState.SHOP and refreshed_b.shop_offers:
                            if self._tracker is not None:
                                current_state, weapons_bought = self._reconcile_tracker_state(
                                    refreshed_b, frame_b
                                )
                            else:
                                current_state = refreshed_b
                            tried_slots.discard(b_offer.slot_index)
                            slot_tooltips.pop(b_offer.slot_index, None)
                        continue

                if self._hero == "enoch":
                    max_rr = 4 if gold >= 5 else (3 if gold >= 4 else ENOCH_MAX_REROLLS_PER_ROUND)
                    min_gold = 3
                    should_reroll = (gold >= min_gold or (gold >= 3 and len(empty_cells) >= 3)) and rerolls < max_rr
                else:
                    # Economy discipline for Ronan informed by optimized_strategies.json.
                    opt_rr = int(self._opt_strategy.get("max_rerolls_per_round", 1))
                    max_rr = (
                        max(opt_rr, 5)
                        if gold >= 18
                        else (
                            max(opt_rr, 3)
                            if gold >= 12
                            else (max(opt_rr, 2) if gold >= 8 else max(1, opt_rr))
                        )
                    )
                    min_gold = 4 if (current_state.round_num or 1) <= 2 else 6
                    should_reroll = gold >= min_gold and rerolls < max_rr
                if should_reroll and (
                    self._settle_delay_s <= 0 or time.monotonic() < turn_deadline - 10.0
                ):
                    btn = _button_center(cal, "reroll")
                    if btn is None:
                        break
                    rr_cost = reroll_cost(rerolls + 1)
                    if gold < rr_cost:
                        break
                    self._controller.click(*btn)
                    executed_ops.append({"kind": "reroll", "cost": rr_cost})
                    rerolls += 1
                    tried_slots.clear()
                    slot_tooltips.clear()
                    if self._tracker is not None:
                        self._tracker.gold = max(0, self._tracker.gold - rr_cost)
                    if current_state.gold is not None:
                        current_state.gold = max(0, current_state.gold - rr_cost)
                else:
                    break

            if executed_ops and executed_ops[-1]["kind"] == "reroll":
                if self._settle_delay_s > 0:
                    time.sleep(self._settle_delay_s)
                frame = self._controller.screencap()
                last_frame = frame
                refreshed = _recognize_game_state(self._recognizer, frame)
                if refreshed.screen == ScreenState.SHOP and refreshed.shop_offers:
                    if self._tracker is not None:
                        current_state, weapons_bought = self._reconcile_tracker_state(
                            refreshed, frame
                        )
                    else:
                        if not refreshed.grid.storage_items and current_state.grid.storage_items:
                            refreshed.grid.storage_items.extend(current_state.grid.storage_items)
                        current_state = refreshed
                    tried_slots.clear()
                    slot_tooltips.clear()

        # Mask out unrecognized occupied cells so CP-SAT never collides with unknown items.
        solve_grid = current_state.grid
        unknown_occ: set[Coord] = set()
        if last_frame is not None and hasattr(self._recognizer, "detect_occupied_cells"):
            live_occ = self._recognizer.detect_occupied_cells(
                last_frame, current_state.grid.unlocked_mask
            )
            known_occ: set[Coord] = set()
            for p in current_state.grid.placed_items:
                if p.item_id in self._catalog.items:
                    known_occ.update(p.occupied_cells(self._catalog.get_item(p.item_id)))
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

        known_placed = [p for p in solve_grid.placed_items if p.item_id in self._catalog.items]
        known_storage = [s for s in solve_grid.storage_items if s in self._catalog.items]
        if len(known_placed) != len(solve_grid.placed_items) or len(known_storage) != len(
            solve_grid.storage_items
        ):
            solve_grid = GridState(
                rows=solve_grid.rows,
                cols=solve_grid.cols,
                unlocked_mask=solve_grid.unlocked_mask,
                bag_bonuses=solve_grid.bag_bonuses,
                placed_items=known_placed,
                storage_items=known_storage,
            )

        before_star_hits = compute_board_stats(
            solve_grid, self._catalog, hero=self._hero_def
        ).active_star_hits
        solver_stam_pen: float | None = (
            ENOCH_STAMINA_OVERDRAFT_PENALTY
            if self._hero == "enoch"
            else (
                float(self._opt_strategy["stamina_overdraft_penalty"])
                if "stamina_overdraft_penalty" in self._opt_strategy
                else None
            )
        )
        solution = _call_solver(
            self._solver,
            solve_grid,
            self._catalog,
            self._hero_def,
            prior_placements=solve_grid.placed_items,
            stamina_overdraft_penalty=solver_stam_pen,
        )
        moves = build_move_plan(
            solve_grid,
            solution,
            self._catalog,
            max_storage_slots=max(1, len(cal.storage_slots)),
        )

        # Offline/dry-run CP-SAT repacking only: live runs place items star-optimally at buy time
        # via rank_star_optimal_targets and avoid post-hoc blind tracker drags that can unseat bags.
        should_repack = (
            self._settle_delay_s <= 0
            and (
                (initial_frame is None and (solution.craft_pairs or solution.active_star_hits > 0))
                or (
                    initial_frame is not None
                    and not unknown_occ
                    and (
                        bool(solution.craft_pairs)
                        or solution.active_star_hits >= before_star_hits + 2
                    )
                )
            )
        )
        repacked_any = False
        if should_repack:
            src_rot_by_cell: dict[tuple[str, Coord], Rotation] = {
                (p.item_id, p.origin): p.rotation for p in solve_grid.placed_items
            }
            live_moves = (
                _safe_live_cpsat_slice(moves, max_ops=4)
                if initial_frame is not None
                else moves
            )
            applied_any = False
            for op in live_moves:
                live_occ_before: set[Coord] | None = (
                    self._recognizer.detect_occupied_cells(
                        last_frame, current_state.grid.unlocked_mask
                    )
                    if last_frame is not None
                    and initial_frame is not None
                    and hasattr(self._recognizer, "detect_occupied_cells")
                    else None
                )
                pre_occ = len(live_occ_before) if live_occ_before is not None else None
                src_rot: Rotation = (
                    src_rot_by_cell.get((op.item_id, op.src_cell), 0)
                    if op.src_cell is not None
                    else 0
                )
                # Visual collision guard on live frames: never drag onto visually occupied or locked cells.
                if (
                    initial_frame is not None
                    and live_occ_before is not None
                    and op.kind == "move_on_board"
                    and op.src_cell is not None
                    and op.dst_cell is not None
                ):
                    mv_def = self._catalog.items.get(op.item_id) if op.item_id is not None else None
                    dst_rot_chk: Rotation = ((src_rot + op.rotation_steps * 90) % 360)  # type: ignore[assignment]
                    src_fp = (
                        set(
                            PlacedItem(
                                instance_id="_s",
                                item_id=mv_def.id,
                                origin=op.src_cell,
                                rotation=src_rot,
                            ).occupied_cells(mv_def)
                        )
                        if mv_def is not None
                        else {op.src_cell}
                    )
                    dst_fp = (
                        set(
                            PlacedItem(
                                instance_id="_d",
                                item_id=mv_def.id,
                                origin=op.dst_cell,
                                rotation=dst_rot_chk,
                            ).occupied_cells(mv_def)
                        )
                        if mv_def is not None
                        else {op.dst_cell}
                    )
                    umask = current_state.grid.unlocked_mask
                    u_rows = len(umask)
                    u_cols = len(umask[0]) if u_rows else 0
                    dst_all_unlocked = all(
                        0 <= c.row < u_rows and 0 <= c.col < u_cols and umask[c.row][c.col]
                        for c in dst_fp
                    )
                    src_has_item = bool(src_fp & live_occ_before)
                    dst_collides = bool((dst_fp - src_fp) & live_occ_before)
                    if not dst_all_unlocked or not src_has_item or dst_collides:
                        continue
                self._execute_move_op(op, cal, src_rotation=src_rot)
                executed_ops.append({"kind": op.kind, "item_id": op.item_id})
                applied_any = True
                if initial_frame is not None and op.kind in ("move_on_board", "move_from_storage"):
                    if self._settle_delay_s > 0:
                        time.sleep(0.18)
                    post_mv = self._controller.screencap()
                    last_frame = post_mv
                    if pre_occ is not None and hasattr(self._recognizer, "detect_occupied_cells"):
                        post_occ = len(
                            self._recognizer.detect_occupied_cells(
                                post_mv, current_state.grid.unlocked_mask
                            )
                        )
                        # Guard: abort repacking immediately if any move displaced items off-board.
                        if post_occ < pre_occ:
                            break
            repacked_any = applied_any
            if self._tracker is not None and applied_any:
                self._tracker.apply_solution(solution, catalog=self._catalog)

        # Final storage sweep before Fight! — always run whenever shopping changed the board OR
        # Storage still has bags/items with open board space.
        pre_final_blobs = (
            _find_storage_item_blobs(last_frame, cal)
            if last_frame is not None and self._settle_delay_s > 0
            else []
        )
        if buys > 0 or sells > 0 or repacked_any or bool(pre_final_blobs) or self._settle_delay_s <= 0:
            post_rescue_dl = time.monotonic() + 14.0 if self._settle_delay_s > 0 else None
            last_frame, current_state = self._rescue_storage_sweep(
                last_frame, current_state, cal, dy_off, executed_ops, deadline_ts=post_rescue_dl
            )

        # Post-shop Storage overflow cleanup: if 6+ non-bag items remain stranded in Storage
        # after final rescue, sell up to 2 verified clutter items so Storage never overflows.
        if (
            self._settle_delay_s > 0
            and last_frame is not None
            and sum(
                1
                for b in _find_storage_item_blobs(last_frame, cal)
                if not b["is_likely_bag"]
            )
            >= 6
        ):
            last_frame, current_state, post_storage_sells = self._sell_storage_sweep(
                last_frame,
                current_state,
                cal,
                executed_ops,
                max_sells=2,
                deadline_ts=time.monotonic() + 5.0,
            )
            sells += post_storage_sells

        if last_frame is not None:
            last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        # Board configuration confirmation check: optimize star-bearing items & rearrange empty bags if needed.
        board_config_report: dict[str, Any] = {}
        if initial_frame is not None and last_frame is not None:
            confirm_dl = time.monotonic() + 10.0 if self._settle_delay_s > 0 else None
            last_frame, current_state, board_config_report = self._confirm_and_optimize_board_config(
                last_frame, current_state, cal, dy_off, executed_ops, deadline_ts=confirm_dl
            )

        # Crafting Hammer: instantly forge ready high-impact crafts before Fight! when lit & affordable.
        if initial_frame is not None:
            hammer_gold = current_state.gold if current_state.gold is not None else 0
            did_hammer, h_cost = self._try_use_crafting_hammer(
                last_frame,
                cal,
                gold=hammer_gold,
                round_num=current_state.round_num or 1,
                lives=current_state.lives,
                has_planned_craft=bool(solution.craft_pairs),
                executed_ops=executed_ops,
            )
            if did_hammer:
                if self._tracker is not None:
                    self._tracker.gold = max(0, self._tracker.gold - h_cost)
                if current_state.gold is not None:
                    current_state.gold = max(0, current_state.gold - h_cost)
                last_frame = self._controller.screencap()

        # Capture exact pre-fight Shop + Inventory + Storage frame before tapping Fight!.
        # Pre-Fight Storage Gate: dismiss any stray dimmed modal first, then if >= 2 Storage items
        # remain while >= 3 empty cells exist (or any fittable Storage bag remains), run one final
        # 8s drain sweep BEFORE taking the prefight screenshot and clicking Fight!.
        if self._settle_delay_s > 0 and last_frame is not None:
            last_frame = self._dismiss_dimmed_modal_if_open(last_frame, executed_ops)
            gate_blobs = _find_storage_item_blobs(last_frame, cal)
            gate_occ = (
                self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                if hasattr(self._recognizer, "detect_occupied_cells")
                else set()
            )
            gate_empty = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, gate_occ)
            has_fittable_bag = any(
                b["is_likely_bag"]
                and _bag_candidate_targets(
                    cal,
                    current_state.grid.unlocked_mask,
                    min_w=int(b.get("est_width_cells", 2)),
                    min_h=int(b.get("est_height_cells", 2)),
                )
                for b in gate_blobs
            )
            if (len(gate_blobs) >= 2 and len(gate_empty) >= 3) or has_fittable_bag:
                last_frame, current_state = self._rescue_storage_sweep(
                    last_frame,
                    current_state,
                    cal,
                    dy_off,
                    executed_ops,
                    deadline_ts=time.monotonic() + 8.0,
                )
                last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)
                last_frame = self._dismiss_dimmed_modal_if_open(last_frame, executed_ops)

        if self._settle_delay_s > 0:
            self.last_prefight_frame = self._controller.screencap()
        else:
            self.last_prefight_frame = last_frame
        prefight_storage_blobs = (
            len(_find_storage_item_blobs(self.last_prefight_frame, cal))
            if self.last_prefight_frame is not None
            else 0
        )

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
                    pfh, pfw = int(post_fight.shape[0]), int(post_fight.shape[1])
                    p_cal = self._calibration.scale_to(pfh, pfw)
                    pbtn = _button_center(p_cal, "popup_fight")
                    p_detect = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
                    if p_detect is not None:
                        p_boxes = p_detect(post_fight)
                        p_joined = " ".join(b.text.lower() for b in p_boxes)
                        if "don't show" in p_joined or "gold unspent" in p_joined:
                            self._controller.click(int(pfw * 0.854), int(pfh * 0.538))
                            time.sleep(0.22)
                        fight_b = next(
                            (
                                b
                                for b in p_boxes
                                if b.text.strip().lower() in ("fight!", "fight")
                                and int(pfh * 0.35) <= b.cy <= int(pfh * 0.65)
                            ),
                            None,
                        )
                        if fight_b is not None:
                            pbtn = (int(fight_b.cx), int(fight_b.cy))
                        elif "gold unspent" in p_joined:
                            pbtn = (int(pfw * 0.67), int(pfh * 0.465))
                    if pbtn is not None:
                        self._controller.click(*pbtn)
                        executed_ops.append({"kind": "popup_fight"})

        unlocked_cells = sum(sum(r) for r in current_state.grid.unlocked_mask)
        occupied_cells = (
            len(
                self._recognizer.detect_occupied_cells(
                    last_frame, current_state.grid.unlocked_mask
                )
            )
            if last_frame is not None and hasattr(self._recognizer, "detect_occupied_cells")
            else len(current_state.grid.placed_items)
        )
        stats_grid = self._tracker.to_grid_state() if self._tracker is not None else solve_grid
        cpstat = compute_board_stats(
            stats_grid,
            self._catalog,
            hero=self._hero_def,
            solution=solution,
        )
        summary = {
            "screen": current_state.screen.value,
            "round_num": current_state.round_num,
            "gold": current_state.gold,
            "buys": buys,
            "sells": sells,
            "rerolls": rerolls,
            "weapons_tracked": weapons_bought,
            "unlocked_cells": unlocked_cells,
            "occupied_cells": occupied_cells,
            "storage_blobs": prefight_storage_blobs,
            "bought_names": bought_names,
            "solver_status": solution.status,
            "objective_value": solution.objective_value,
            "active_star_hits": solution.active_star_hits,
            "craft_pairs": solution.craft_pairs,
            "solve_ms": solution.solve_ms,
            "ops_count": len(executed_ops),
            "board_config_assessment": board_config_report,
            "cpstat": cpstat.model_dump(),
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
        item_def = self._catalog.items.get(op.item_id) if op.item_id is not None else None
        dst_rotation: Rotation = ((src_rotation + op.rotation_steps * 90) % 360)  # type: ignore[assignment]
        dy_off = _drag_offset_y(active_cal, _item_row_span(item_def, dst_rotation))
        tap_x, tap_y = _rotate_tap_xy(active_cal)
        if op.kind == "sell" and op.src_cell is not None:
            x1, y1 = _footprint_center(active_cal, op.src_cell, item_def, src_rotation)
            x2, y2 = _sell_drop_xy(active_cal)
            self._controller.drag(x1, y1, x2, y2, duration_ms=450)
        elif op.src_cell is not None and op.dst_cell is not None:
            x1, y1 = _footprint_center(active_cal, op.src_cell, item_def, src_rotation)
            x2, y2 = _footprint_center(active_cal, op.dst_cell, item_def, dst_rotation)
            y2 = min(active_cal.resolution.height - 110, y2 + dy_off)
            if op.rotation_steps % 4 != 0:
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
            y2 = min(active_cal.resolution.height - 110, y2 + dy_off)
            if op.rotation_steps % 4 != 0:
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
