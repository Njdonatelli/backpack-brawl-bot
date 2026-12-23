"""Visual state & Storage detectors for Backpack Brawl shop turns."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.models import MoveOp
from backpack_brawl_bot.vision import CalibrationConfig
from backpack_brawl_bot.vision.obb_detector import get_default_obb_detector, storage_pill_bounds


def _find_storage_item_blobs(
    frame: Any,
    calibration: CalibrationConfig,
) -> list[dict[str, Any]]:
    """Detect item and bag blobs in the Storage tray via YOLO-OBB (live) or two-pass HSV fallback."""
    if frame is None or not hasattr(frame, "shape") or frame.ndim < 3:
        return []
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 64 or fw < 64:
        return []
    scaled_cal = calibration.scale_to(fh, fw)
    cell_w = max(12.0, float(scaled_cal.board_grid.width) / max(1, scaled_cal.board_grid.cols))
    cell_h = max(12.0, float(scaled_cal.board_grid.height) / max(1, scaled_cal.board_grid.rows))
    board_bottom = scaled_cal.board_grid.y + scaled_cal.board_grid.height
    scaled_cell_h = cell_h
    # Clear the bottom gold board frame on wider 16:10 tablets (e.g. Tab S8+ 1752x2800).
    y0 = max(int(fh * 0.844), int(board_bottom + scaled_cell_h * 0.35))
    y1 = int(fh * 0.990)
    roi = frame[y0:y1, :]
    if roi.size == 0 or float(roi.std()) < 8.0:
        return []

    # Pass 0 (Trained YOLO11-OBB ONNX Detector): exact oriented bounding boxes for rotated
    # Storage bags (1x1..2x3) and items (1x1..1x4) on live phone frames (~45ms on CPU).
    obb_blobs: list[dict[str, Any]] = []
    obb_det = get_default_obb_detector()
    if obb_det.is_available and float(frame[: int(fh * 0.45)].std()) >= 12.0:
        obb_blobs = obb_det.detect_storage_blobs(frame, calibration)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Mask out the "Storage ▲" toggle pill using calibrated ROI / play-area center (16:10 safe).
    pill_x0, _pill_y0, pill_x1, pill_y1_abs = storage_pill_bounds(scaled_cal, fh, fw)
    pill_y1 = max(0, pill_y1_abs - y0)

    if obb_blobs:
        # Hybrid OBB + HSV augmentation: run HSV bag detection FIRST so uncovered Storage bags
        # (e.g. Bolstering Bag / Fanny Pack) are tagged is_likely_bag=True and NEVER dragged onto
        # board items as non-bag items (which unseats 4-9 board items into Storage!).
        hsv_bags, hsv_bag_boxes = _detect_hsv_storage_bags(
            h_ch, s_ch, v_ch, y0=y0, cell_h=cell_h, pill_y1=pill_y1, pill_x0=pill_x0, pill_x1=pill_x1
        )
        obb_bag_boxes = [
            (int(b["bx"]), int(b["by"]), int(b["bx"] + b["w"]), int(b["by"] + b["h"]))
            for b in obb_blobs
            if b.get("is_likely_bag")
        ] + list(hsv_bag_boxes)
        hsv_items = _detect_hsv_storage_items(
            h_ch,
            s_ch,
            v_ch,
            fh=fh,
            fw=fw,
            y0=y0,
            cell_w=cell_w,
            cell_h=cell_h,
            pill_y1=pill_y1,
            pill_x0=pill_x0,
            pill_x1=pill_x1,
            bag_boxes=obb_bag_boxes,
        )
        play_w = max(64, int(scaled_cal.board_grid.width))
        pad = max(10, int(14 * play_w / 1080))
        merged = list(obb_blobs)
        for hb in (*hsv_bags, *hsv_items):
            hx, hy = int(hb["x"]), int(hb["y"])
            covered = any(
                (int(ob["bx"]) - pad) <= hx <= (int(ob["bx"]) + int(ob["w"]) + pad)
                and (int(ob["by"]) - pad) <= hy <= (int(ob["by"]) + int(ob["h"]) + pad)
                for ob in merged
            )
            if not covered:
                merged.append(hb)
        merged.sort(key=lambda b: (b["x"], b["y"]))
        return merged

    blobs, bag_boxes = _detect_hsv_storage_bags(
        h_ch, s_ch, v_ch, y0=y0, cell_h=cell_h, pill_y1=pill_y1, pill_x0=pill_x0, pill_x1=pill_x1
    )
    item_blobs = _detect_hsv_storage_items(
        h_ch,
        s_ch,
        v_ch,
        fh=fh,
        fw=fw,
        y0=y0,
        cell_w=cell_w,
        cell_h=cell_h,
        pill_y1=pill_y1,
        pill_x0=pill_x0,
        pill_x1=pill_x1,
        bag_boxes=bag_boxes,
    )
    blobs.extend(item_blobs)
    blobs.sort(key=lambda b: (b["x"], b["y"]))
    return blobs


def _detect_hsv_storage_bags(
    h_ch: np.ndarray,
    s_ch: np.ndarray,
    v_ch: np.ndarray,
    *,
    y0: int,
    cell_h: float,
    pill_y1: int,
    pill_x0: int,
    pill_x1: int,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]]]:
    """Pass 1 HSV fallback: detect dark leather/grey/green/olive Storage bags via minAreaRect."""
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
        # Only 1x1 bag in catalog is red-brown Bolstering Bag; skip grey 1x1 stones (e.g. Whetstone).
        if short_cells < 1.45 and long_cells < 1.45:
            comp_h = h_ch[b_mask > 0]
            comp_s = s_ch[b_mask > 0]
            red_brown_1x1 = float(np.mean(((comp_h <= 22) | (comp_h >= 165)) & (comp_s >= 45)))
            if red_brown_1x1 < 0.45:
                continue
        b_pad = cv2.copyMakeBorder(b_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        b_dist = cv2.distanceTransform(b_pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        _, _, _, b_loc = cv2.minMaxLoc(b_dist)
        bag_boxes.append((bx, by, bx + bw, by + bh))
        blobs.append(
            {
                "x": int(b_loc[0]),
                "y": int(b_loc[1]) + y0,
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
    return blobs, bag_boxes


def _detect_hsv_storage_items(
    h_ch: np.ndarray,
    s_ch: np.ndarray,
    v_ch: np.ndarray,
    *,
    fh: int,
    fw: int,
    y0: int,
    cell_w: float,
    cell_h: float,
    pill_y1: int,
    pill_x0: int,
    pill_x1: int,
    bag_boxes: list[tuple[int, int, int, int]],
) -> list[dict[str, Any]]:
    """Pass 2 HSV fallback: segment bright/saturated Storage items outside Pass 1 bag boxes."""
    fg = ((v_ch > 62) | ((s_ch > 100) & (v_ch > 42))).astype(np.uint8) * 255
    fg[:pill_y1, pill_x0:pill_x1] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    min_area = max(250, int(fw * fh * 0.00045))
    blobs: list[dict[str, Any]] = []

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
        px, py = int(max_loc[0]), int(max_loc[1]) + y0
        if any(x1 <= px <= x2 and y1b <= py <= y2b for x1, y1b, x2, y2b in bag_boxes):
            continue

        comp_h = h_ch[labels == idx]
        comp_s = s_ch[labels == idx]
        comp_v = v_ch[labels == idx]
        fill = float(area) / max(1, bw * bh)
        red_brown = float(np.mean(((comp_h <= 20) | (comp_h >= 165)) & (comp_v < 115) & (comp_s >= 50)))
        green_bag = float(np.mean((comp_h >= 38) & (comp_h <= 85) & (comp_v < 115) & (comp_s >= 35)))
        grey_bag = float(np.mean((comp_s <= 48) & (comp_v >= 38) & (comp_v < 112)))
        is_likely_bag = (
            area >= int(cell_h * cell_h * 1.4)
            and float(np.percentile(comp_v, 90)) < 120.0
            and float(np.mean(comp_v)) < 90.0
            and fill >= 0.55
            and (red_brown >= 0.70 or green_bag >= 0.55 or grey_bag >= 0.65)
        )
        est_w = 1 if bw < 1.35 * cell_w else min(4, max(2, round(bw / cell_w)))
        est_h = 1 if bh < 1.35 * cell_h else min(4, max(2, round(bh / cell_h)))
        if not is_likely_bag and est_w == 2 and est_h == 2 and fill < 0.62:
            est_w = 1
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
                "est_width_cells": est_w,
                "est_height_cells": est_h,
            }
        )
    return blobs


def _is_storage_drawer_open(frame: Any) -> bool:
    """Return True if the expandable Storage drawer is open (shifting the Inventory grid upward)."""
    if frame is None or not hasattr(frame, "shape") or frame.ndim < 3:
        return False
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 200 or fw < 200:
        return False
    roi = frame[int(fh * 0.64) : int(fh * 0.79), int(fw * 0.20) : int(fw * 0.80)]
    if roi.size == 0:
        return False
    if 10.0 < float(roi.mean()) < 72.0 and float(roi.std()) < 15.0:
        return True
    # Upper Storage drawer canvas (just below Storage ▼ pill; items fall to the bottom floor).
    upper = frame[int(fh * 0.59) : int(fh * 0.68), int(fw * 0.20) : int(fw * 0.80)]
    return upper.size > 0 and 10.0 < float(upper.mean()) < 72.0 and float(upper.std()) < 16.0


def _is_dimmed_modal_open(frame: Any, *, max_mean: float = 82.0) -> bool:
    """Return True if a dimmed popup, item tooltip (~67-72), or craft-recipe modal (~33) covers the Shop (vs ~136 normal)."""
    if frame is None or not hasattr(frame, "shape") or frame.ndim < 3:
        return False
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 200 or fw < 200:
        return False
    top_right = frame[int(fh * 0.13) : int(fh * 0.20), int(fw * 0.88) : int(fw * 0.97)]
    left_strip = frame[int(fh * 0.18) : int(fh * 0.35), int(fw * 0.02) : int(fw * 0.10)]
    if top_right.size == 0 or left_strip.size == 0:
        return False
    # PM-059 + Opus R9 W4: Default max_mean=82.0 catches tooltip scrims (~67-72) while callers
    # can pass max_mean=65.0 to gate craft-modal-only X button taps.
    return 10.0 < float(top_right.mean()) < max_mean and 10.0 < float(left_strip.mean()) < max_mean


def is_crafting_hammer_ready(frame: Any, cal: CalibrationConfig) -> bool:
    """Return True when the Crafting Hammer button is colored/lit (craft ready on board)."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return False
    roi = cal.buttons.get("crafting_hammer")
    if roi is None:
        return False
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    x1 = max(0, roi.x + int(roi.width * 0.15))
    y1 = max(0, roi.y + int(roi.height * 0.12))
    x2 = min(fw, roi.x + int(roi.width * 0.85))
    y2 = min(fh, roi.y + int(roi.height * 0.78))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return False
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    warm_lit = (hue >= 8) & (hue <= 36) & (sat >= 130) & (val >= 120)
    return float(sat.mean()) >= 112.0 and float(np.mean(warm_lit)) >= 0.14


def _safe_live_cpsat_slice(
    moves: list[MoveOp],
    max_ops: int = 4,
    *,
    allow_storage_swaps: bool = True,
) -> list[MoveOp]:
    """Select up to `max_ops` live CP-SAT moves without ever stranding an item in Storage.

    On live physics-tray runs (`allow_storage_swaps=False`), only direct `move_on_board`
    moves are emitted because Storage has no fixed slots (`move_to_storage` bounces items
    away from `_storage_center` so `move_from_storage` grabs empty air or wrong items).
    """
    selected: list[MoveOp] = []
    idx = 0
    while idx < len(moves) and len(selected) < max_ops:
        op = moves[idx]
        if op.kind == "move_on_board" and op.src_cell is not None and op.dst_cell is not None:
            selected.append(op)
            idx += 1
            continue
        if allow_storage_swaps and op.kind == "move_to_storage" and op.src_cell is not None:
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
                if all(b.kind in ("move_on_board", "move_to_storage", "move_from_storage") for b in block):
                    selected.extend(block)
                    idx = match_idx + 1
                    continue
        idx += 1
    return selected


def detect_android_anr_dismiss_point(
    frame: np.ndarray, ocr_fn: Any
) -> tuple[int, int, str] | None:
    """Detect a blocking Android system ANR/crash modal overlaid on any game screen.

    Fast-gated (<0.2ms) by checking for a bright neutral-white Material card across the
    center band so normal dark-UI gameplay frames pay zero OCR overhead.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return None
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 100 or fw < 100:
        return None
    band = frame[int(fh * 0.42) : int(fh * 0.58), int(fw * 0.12) : int(fw * 0.88)]
    if band.size == 0:
        return None
    min_c = band.min(axis=2)
    max_c = band.max(axis=2)
    white_frac = float(((min_c >= 215) & ((max_c - min_c) <= 25)).mean())
    if white_frac < 0.55:
        return None

    detect_boxes = getattr(ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        return None
    boxes = [b for b in detect_boxes(frame) if fh * 0.34 <= b.cy <= fh * 0.68]
    if not boxes:
        return None
    joined = " ".join(b.text.strip().lower() for b in boxes)
    is_anr = (
        "isn't responding" in joined
        or "not responding" in joined
        or ("close app" in joined and "wait" in joined)
        or "keeps stopping" in joined
    )
    if not is_anr:
        return None

    # Opus R9 C1: On an ANR ("isn't responding" / "not responding"), ONLY allow exact "wait"
    # — never fall back to "close app" if OCR drops "Wait", which would kill the game mid-run.
    # Only allow ("close app", "ok") on an actual crash ("keeps stopping"), using exact label matches.
    prefer: tuple[str, ...] = ("close app", "ok") if "keeps stopping" in joined else ("wait",)
    for target in prefer:
        for b in boxes:
            if b.text.strip().lower() == target:
                return int(b.cx), int(b.cy), target
    return None
