"""Bag placement, board-configuration optimization, and item-drop gesture helpers."""

from __future__ import annotations

import logging
import time
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.board_geometry import (
    _assess_drop_knockout,
    _bag_candidate_plans,
    _board_candidate_targets,
    _button_center,
    _cell_center,
    _cells_bbox_center,
    _diff_newly_unlocked,
    _drag_offset_y,
    _item_row_span,
    _predict_knockout_items,
    _rotate_tap_xy,
    _safe_revert_pickup_xy,
    _verified_occupied_cells,
)
from backpack_brawl_bot.automation.storage_vision import _find_storage_item_blobs
from backpack_brawl_bot.models import Coord, GameState, ItemDef, MoveOp, PlacedItem, Rotation
from backpack_brawl_bot.solver import (
    BagReconfigMove,
    StarOptimizationMove,
    assess_board_configuration,
    rank_star_optimal_targets,
)
from backpack_brawl_bot.vision import CalibrationConfig

LIVE_STAR_ROTATION_MAX_MOVES = 2
LIVE_STAR_ROTATION_MIN_GAIN = 2


def _extract_confirmed_visual_items(owner: Any) -> list[tuple[str, Coord, Rotation]]:
    """Return DINOv2-confirmed `(item_id, origin, rotation)` board placements from `owner`."""
    vis_placed = getattr(owner, "_last_visual_placed", None)
    if isinstance(vis_placed, list) and vis_placed:
        out: list[tuple[str, Coord, Rotation]] = []
        for vp in vis_placed:
            if hasattr(vp, "item_id") and hasattr(vp, "origin"):
                out.append((str(vp.item_id), vp.origin, getattr(vp, "rotation", 0)))
        return out
    vis_sync = getattr(owner, "_last_visual_sync", None)
    if isinstance(vis_sync, dict) and isinstance(vis_sync.get("board_placements"), list):
        out_sync: list[tuple[str, Coord, Rotation]] = []
        for entry in vis_sync["board_placements"]:
            if not isinstance(entry, dict):
                continue
            iid = entry.get("item_id")
            orig = entry.get("origin")
            rot = int(entry.get("rotation", 0) or 0)
            if isinstance(iid, str) and isinstance(orig, (list, tuple)) and len(orig) == 2:
                out_sync.append((iid, Coord(row=int(orig[0]), col=int(orig[1])), rot))  # type: ignore[arg-type]
        return out_sync
    return []


def _select_safe_live_in_place_star_rotations(
    grid: Any,
    catalog: Any,
    *,
    live_occ: set[Coord] | None,
    visual_items: list[tuple[str, Coord, Rotation]],
    max_moves: int = LIVE_STAR_ROTATION_MAX_MOVES,
    min_star_gain: int = LIVE_STAR_ROTATION_MIN_GAIN,
) -> tuple[list[StarOptimizationMove], set[Coord]]:
    """Return strictly bounded, visually verified 1-item in-place rotations for live runs.

    Every returned move:
    - Targets a DINOv2-confirmed item on the current frame (`visual_items`) at exact origin & footprint.
    - Rotates strictly in place (`dst_origin == src_origin`, `dst_rotation != src_rotation`).
    - Keeps its rotated footprint strictly inside unlocked bag cells and disjoint from `unknown_occ`.
    - Does not collide with any other occupied cell on `live_occ`.
    - Yields `star_gain >= min_star_gain` (default `+2` stars).
    """
    if live_occ is None or not visual_items:
        return [], set()
    unlocked_mask = grid.unlocked_mask
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0

    known_occ: set[Coord] = set()
    for p in grid.placed_items:
        pdef = catalog.items.get(p.item_id)
        if pdef is not None:
            known_occ.update(p.occupied_cells(pdef))
    unknown_occ = set(live_occ) - known_occ

    confirmed_footprints: dict[tuple[str, Coord], list[set[Coord]]] = {}
    for iid, orig, rot in visual_items:
        idef = catalog.items.get(iid)
        if idef is None:
            continue
        fp = set(
            PlacedItem(instance_id="_v", item_id=iid, origin=orig, rotation=rot).occupied_cells(idef)
        )
        confirmed_footprints.setdefault((iid, orig), []).append(fp)

    empty_set = {
        Coord(row=r, col=c)
        for r in range(rows)
        for c in range(cols)
        if unlocked_mask[r][c] and Coord(row=r, col=c) not in live_occ
    }

    candidates: list[StarOptimizationMove] = []
    for pi in grid.placed_items:
        item_def = catalog.items.get(pi.item_id)
        if item_def is None or not item_def.stars:
            continue
        src_fp = set(pi.occupied_cells(item_def))
        if src_fp not in confirmed_footprints.get((pi.item_id, pi.origin), ()):
            continue
        if (src_fp & unknown_occ) or not (src_fp <= live_occ):
            continue

        pool_empty = list(empty_set | src_fp)
        pool_occ = live_occ - src_fp
        ranked = rank_star_optimal_targets(
            unlocked_mask,
            pool_empty,
            item_def,
            catalog=catalog,
            placed_items=grid.placed_items,
            occupied_cells=pool_occ,
            bag_bonuses=grid.bag_bonuses,
            ignore_instance_id=pi.instance_id,
            limit=128,
        )
        in_place = [cand for cand in ranked if cand.origin == pi.origin]
        cur_match = next((cand for cand in in_place if cand.rotation == pi.rotation), None)
        cur_hits = (
            cur_match.outgoing_star_hits + cur_match.incoming_star_hits
            if cur_match is not None
            else 0
        )

        best_rot_move: StarOptimizationMove | None = None
        for cand in in_place:
            if cand.rotation == pi.rotation:
                continue
            cand_hits = cand.outgoing_star_hits + cand.incoming_star_hits
            gain = cand_hits - cur_hits
            if gain < min_star_gain:
                continue
            dst_fp = set(cand.cells)
            if not all(
                0 <= c.row < rows and 0 <= c.col < cols and unlocked_mask[c.row][c.col]
                for c in dst_fp
            ):
                continue
            if (dst_fp & unknown_occ) or ((dst_fp - src_fp) & live_occ):
                continue
            if best_rot_move is None or gain > best_rot_move.star_gain:
                best_rot_move = StarOptimizationMove(
                    instance_id=pi.instance_id,
                    item_id=pi.item_id,
                    src_origin=pi.origin,
                    src_rotation=pi.rotation,
                    dst_origin=pi.origin,
                    dst_rotation=cand.rotation,
                    current_star_hits=cur_hits,
                    target_star_hits=cand_hits,
                    star_gain=gain,
                )
        if best_rot_move is not None:
            candidates.append(best_rot_move)

    candidates.sort(key=lambda m: (-m.star_gain, m.instance_id))
    return candidates[: max(0, int(max_moves))], unknown_occ


def _say(
    owner: Any,
    tag: str,
    message: str,
    *,
    level: str | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Emit a live thought if the host action exposes `_think`."""
    fn = getattr(owner, "_think", None)
    if callable(fn):
        try:
            fn(tag, message, level=level, meta=meta)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logging.getLogger(__name__).debug("Thought emit failed (%s): %s", tag, exc)


class BagOpsMixin:
    """Mixin supplying bag expansion, board-config verification, and item placement gestures."""

    def _try_place_bag(
        self,
        sx: int,
        sy: int,
        cal: CalibrationConfig,
        unlocked_mask: list[list[bool]],
        dy_off: int,
        before_gold: int | None = None,
        bag_cost: int | None = None,
        min_w: int = 1,
        min_h: int = 1,
        max_attempts: int = 4,
        deadline_ts: float | None = None,
        deadline_margin_s: float = 4.0,
        before_frame: Any = None,
    ) -> tuple[bool, Any]:
        """Drag a bag onto up to `max_attempts` candidate locked pockets using pocket-matched rotation."""
        before_cnt = sum(sum(r) for r in unlocked_mask)
        plans = _bag_candidate_plans(cal, unlocked_mask, min_w=min_w, min_h=min_h)
        if not plans:
            return False, None
        # PM-053 + Opus R8 C1(a): Refresh stale before_gold from before_frame ONLY when bounded
        # tightly (<= max(8, 2*bag_cost) and <= +25g) or corroborated by tracker / 2nd live frame,
        # so a single-frame OCR misread (e.g. 7->17 or 12->42) can never weaken PM-044.
        if (
            before_gold is not None
            and before_frame is not None
            and hasattr(self._recognizer, "parse_hud_int")
        ):
            live_pre_g = self._recognizer.parse_hud_int(before_frame, "gold")
            if live_pre_g is not None and before_gold < live_pre_g <= before_gold + 25:
                max_uncorroborated_delta = max(8, int(bag_cost) * 2) if bag_cost is not None else 8
                tracker_g = (
                    getattr(self._tracker, "gold", None)
                    if getattr(self, "_tracker", None) is not None
                    else None
                )
                corroborated = (
                    (tracker_g is not None and tracker_g == live_pre_g)
                    or (live_pre_g - before_gold <= max_uncorroborated_delta)
                )
                if (
                    not corroborated
                    and self._settle_delay_s > 0
                    and type(self._controller).__name__ != "DryRunController"
                ):
                    second_pre = self._controller.screencap()
                    if second_pre is not None:
                        second_pre_g = self._recognizer.parse_hud_int(second_pre, "gold")
                        corroborated = second_pre_g == live_pre_g
                if corroborated:
                    before_gold = live_pre_g
        cur_sx, cur_sy = sx, sy
        can_rotate = min_w != min_h and hasattr(self._controller, "drag_and_rotate")
        tap_x, tap_y = _rotate_tap_xy(cal)
        attempts = 0
        left_shop = False
        last_left_frame: Any = None
        prev_frame: Any = before_frame
        prev_flicker_cells: set[tuple[int, int]] | None = None
        prev_flicker_pocket: frozenset[tuple[int, int]] | None = None
        pre_storage_blobs = (
            _find_storage_item_blobs(before_frame, cal) if before_frame is not None else []
        )
        bounced_blob_xy: tuple[int, int] | None = None
        skip_r_bag = max(28, int(45 * cal.resolution.width / 720))
        for (dx, dy), pref_rot, target_cells in plans:
            rot_plan = (pref_rot, (pref_rot + 1) % 2) if can_rotate else (0,)
            for rot_steps in rot_plan:
                if attempts >= max_attempts:
                    return False, (last_left_frame if left_shop else None)
                if (
                    attempts >= 1
                    and deadline_ts is not None
                    and self._settle_delay_s > 0
                    and time.monotonic() >= deadline_ts - deadline_margin_s
                ):
                    return False, (last_left_frame if left_shop else None)
                attempts += 1
                eff_span_h = (
                    max(1, len({c.row for c in target_cells}))
                    if rot_steps == pref_rot and target_cells
                    else (min_w if (rot_steps % 2 == 1) else min_h)
                )
                eff_dy_off = _drag_offset_y(cal, eff_span_h) if (rot_steps > 0 or dy_off > 0) else dy_off
                dst_y = min(cal.resolution.height - 110, dy + eff_dy_off)
                _say(
                    self,
                    "PLACE",
                    f"Dragging bag ({min_w}x{min_h}, rot={rot_steps * 90}°, try {attempts}/{max_attempts}) "
                    f"@({cur_sx},{cur_sy}) -> ({dx},{dst_y})",
                    level="info",
                )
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
                    time.sleep(0.25)
                frame = self._controller.screencap()
                new_mask = self._recognizer.detect_unlocked_mask(frame)
                newly = _diff_newly_unlocked(unlocked_mask, new_mask)
                if 1 <= len(newly) <= 6 and sum(sum(r) for r in new_mask) > before_cnt:
                    if self._settle_delay_s > 0 and type(self._controller).__name__ != "DryRunController":
                        # Wait for the bag-drop sparkle/flash animation to clear, then re-verify
                        # unlock mask on the settled frame so phantom sparkles never confirm a snap.
                        time.sleep(0.55)
                        settled = self._controller.screencap()
                        if settled is not None:
                            frame = settled
                            new_mask = self._recognizer.detect_unlocked_mask(frame)
                            newly = _diff_newly_unlocked(unlocked_mask, new_mask)
                    if 1 <= len(newly) <= 6 and sum(sum(r) for r in new_mask) > before_cnt:
                        # PM-044: For paid Shop bags (not yet left_shop), require HUD gold to drop
                        # when readable so drag-hover glow over locked stone never confirms a bounce.
                        gold_confirmed = True
                        if (
                            not left_shop
                            and before_gold is not None
                            and (bag_cost is None or bag_cost > 0)
                            and hasattr(self._recognizer, "parse_hud_int")
                        ):
                            snap_gold = self._recognizer.parse_hud_int(frame, "gold")
                            if (
                                snap_gold is not None
                                and snap_gold >= before_gold
                                and self._settle_delay_s > 0
                                and type(self._controller).__name__ != "DryRunController"
                            ):
                                # Opus R7 W3: Re-poll gold once after HUD tween settles so a
                                # delayed gold animation never false-rejects a real bag snap.
                                time.sleep(0.45)
                                recheck_f = self._controller.screencap()
                                if recheck_f is not None:
                                    frame = recheck_f
                                    snap_gold = self._recognizer.parse_hud_int(frame, "gold")
                            if snap_gold is not None and snap_gold >= before_gold:
                                newly_set = {(c.row, c.col) for c in newly}
                                cur_pocket = frozenset((c.row, c.col) for c in target_cells)
                                # PM-053 + Opus R8 C1(b): Key persistence on pocket identity (never
                                # drag coordinates, which shift on perpendicular rotation of the same
                                # pocket!) AND require the Shop slot patch to visibly change when
                                # before_frame is available.
                                shop_slot_changed = True
                                if (
                                    before_frame is not None
                                    and frame is not None
                                    and hasattr(before_frame, "shape")
                                    and hasattr(frame, "shape")
                                    and before_frame.shape == frame.shape
                                    and len(frame.shape) >= 2
                                ):
                                    fh_s, fw_s = int(frame.shape[0]), int(frame.shape[1])
                                    r_s = max(16, int(24 * fw_s / 720))
                                    y0_s, y1_s = max(0, sy - r_s), min(fh_s, sy + r_s)
                                    x0_s, x1_s = max(0, sx - r_s), min(fw_s, sx + r_s)
                                    if y1_s > y0_s and x1_s > x0_s:
                                        slot_diff = float(
                                            np.abs(
                                                frame[y0_s:y1_s, x0_s:x1_s].astype(np.float32)
                                                - before_frame[y0_s:y1_s, x0_s:x1_s].astype(np.float32)
                                            ).mean()
                                        )
                                        shop_slot_changed = slot_diff >= 12.0
                                if (
                                    len(newly_set) >= 2
                                    and shop_slot_changed
                                    and prev_flicker_cells is not None
                                    and newly_set == prev_flicker_cells
                                    and prev_flicker_pocket is not None
                                    and bool(cur_pocket)
                                    and prev_flicker_pocket != cur_pocket
                                ):
                                    gold_confirmed = True
                                else:
                                    gold_confirmed = False
                                    prev_flicker_cells = newly_set
                                    prev_flicker_pocket = cur_pocket
                                    _say(
                                        self,
                                        "PLACE",
                                        f"Bag mask flickered (+{len(newly)}) but HUD gold stayed {snap_gold}g — treating as bounce",
                                        level="muted",
                                    )
                        if gold_confirmed:
                            _say(
                                self,
                                "PLACE",
                                f"Bag placed cleanly (+{len(newly)} cells unlocked -> {sum(sum(r) for r in new_mask)} total)",
                                level="ok",
                            )
                            return True, frame
                # Only switch pickup to Storage if the full bag cost was deducted (or a real Storage
                # bag blob appeared) — never overwrite before_gold so animated HUD drops accumulate.
                if not left_shop and before_gold is not None and hasattr(self._recognizer, "parse_hud_int"):
                    after_gold = self._recognizer.parse_hud_int(frame, "gold")
                    if after_gold is not None and after_gold < before_gold:
                        # Opus R7 W3 + PM-052a: Catch 50%-off SALE bags while rejecting stray
                        # -1g reroll-animation drops on >=3g bags.
                        gold_drop = before_gold - after_gold
                        min_bag_drop = (
                            max(2, int(bag_cost) // 2)
                            if (bag_cost is not None and int(bag_cost) >= 3)
                            else 1
                        )
                        if gold_drop >= min_bag_drop:
                            left_shop = True
                            _say(
                                self,
                                "PLACE",
                                f"Bag bought ({before_gold}g -> {after_gold}g) but bounced into Storage — retrying from Storage",
                                level="warn",
                            )
                if left_shop:
                    last_left_frame = frame
                    blobs = _find_storage_item_blobs(frame, cal)
                    bag_blob = next((b for b in blobs if b["is_likely_bag"]), None)
                    if bag_blob is None and blobs:
                        # PM-050 + Opus R8 C2: Metallic/colored bags (e.g. Armor Pack) can be detected
                        # by YOLO-OBB with is_likely_bag=False; always enforce minimum bag cell area
                        # so 1x1 consumables are never mistaken for a bounced bag.
                        min_bag_cells = max(2, min_w * min_h)
                        new_blobs = [
                            b
                            for b in blobs
                            if (
                                int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1))
                                >= min_bag_cells
                            )
                            and not any(
                                abs(int(b["x"]) - int(pb["x"])) <= skip_r_bag
                                and abs(int(b["y"]) - int(pb["y"])) <= skip_r_bag
                                for pb in pre_storage_blobs
                            )
                        ]
                        if new_blobs:
                            new_blobs.sort(
                                key=lambda b: int(
                                    b.get("area") or (int(b.get("w", 0)) * int(b.get("h", 0)))
                                ),
                                reverse=True,
                            )
                            bag_blob = new_blobs[0]
                    if bag_blob is not None:
                        cur_sx, cur_sy = int(bag_blob["x"]), int(bag_blob["y"])
                        bounced_blob_xy = (cur_sx, cur_sy)
                    else:
                        # PM-028 + Opus R8 C2: Locate seam-bounced floating bags via single connected
                        # component over the board/seam band strictly ABOVE the Storage strip so
                        # Storage item shifts/animations are never mistaken for a floating bag.
                        found_float = False
                        if (
                            prev_frame is not None
                            and frame is not None
                            and hasattr(prev_frame, "shape")
                            and hasattr(frame, "shape")
                            and prev_frame.shape == frame.shape
                            and len(frame.shape) >= 2
                        ):
                            fh_d, fw_d = int(frame.shape[0]), int(frame.shape[1])
                            st_reg = getattr(cal, "storage_region", None)
                            storage_top_y = (
                                int(st_reg.y) - 6
                                if st_reg is not None and int(getattr(st_reg, "y", 0)) > 0
                                else int(fh_d * 0.80)
                            )
                            y0_d = int(fh_d * 0.50)
                            y1_d = max(y0_d + 20, min(int(fh_d * 0.90), storage_top_y))
                            diff_roi = np.abs(
                                frame[y0_d:y1_d, :].astype(np.int16)
                                - prev_frame[y0_d:y1_d, :].astype(np.int16)
                            )
                            diff_max = diff_roi.max(axis=2) if diff_roi.ndim == 3 else diff_roi
                            diff_mask = (diff_max >= 28).astype(np.uint8)
                            n_cc, _lbls, stats, centroids = cv2.connectedComponentsWithStats(diff_mask)
                            min_cc_area = max(120, int(0.0004 * fw_d * fh_d))
                            max_cc_area = max(min_cc_area + 1, int(0.12 * fw_d * fh_d))
                            occ_cells_f = (
                                self._recognizer.detect_occupied_cells(frame, unlocked_mask)
                                if hasattr(self._recognizer, "detect_occupied_cells")
                                else set()
                            )
                            cell_w_f = cal.board_grid.width / max(1, cal.board_grid.cols)
                            cell_h_f = cal.board_grid.height / max(1, cal.board_grid.rows)
                            half_cw = max(10, int(cell_w_f * 0.48))
                            half_ch = max(10, int(cell_h_f * 0.48))
                            occ_centers = [_cell_center(cal, c) for c in occ_cells_f]
                            best_area = 0
                            best_xy: tuple[int, int] | None = None
                            for cc_i in range(1, n_cc):
                                area = int(stats[cc_i, cv2.CC_STAT_AREA])
                                if area < min_cc_area or area > max_cc_area or area <= best_area:
                                    continue
                                cx_f = round(float(centroids[cc_i][0]))
                                cy_f = y0_d + round(float(centroids[cc_i][1]))
                                hits_occ = any(
                                    abs(cx_f - ocx) <= half_cw and abs(cy_f - ocy) <= half_ch
                                    for ocx, ocy in occ_centers
                                )
                                if hits_occ:
                                    continue
                                best_area = area
                                best_xy = (cx_f, cy_f)
                            if best_xy is not None:
                                cur_sx, cur_sy = best_xy
                                found_float = True
                        if not found_float:
                            _say(
                                self,
                                "PLACE",
                                "Floating bag location unconfirmed — aborting retry to protect board items",
                                level="muted",
                            )
                            return False, last_left_frame
                prev_frame = frame
        if left_shop and bounced_blob_xy is not None:
            bounced_list = getattr(self, "_turn_bounced_bag_xy", None)
            if isinstance(bounced_list, list):
                bounced_list.append((bounced_blob_xy[0], bounced_blob_xy[1], min_w, min_h))
        _say(self, "PLACE", f"Bag placement did not snap after {attempts} attempt(s)", level="warn")
        return False, (last_left_frame if left_shop else None)

    def _find_fitting_target_plans_for_item(
        self,
        cal: CalibrationConfig,
        unlocked_mask: list[list[bool]],
        empty_cells: list[Coord],
        item_def: ItemDef,
        partner_cells: set[Coord] | None = None,
        placed_items: list[PlacedItem] | None = None,
        occupied_cells: set[Coord] | None = None,
        bag_bonuses: dict[tuple[int, int], tuple[tuple[str, ...], float]] | None = None,
    ) -> list[tuple[tuple[int, int], Rotation, tuple[Coord, ...]]]:
        """Return up to 3 star- & craft-optimal `((x, y), rotation, target_cells)` plans using bbox center."""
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
        out: list[tuple[tuple[int, int], Rotation, tuple[Coord, ...]]] = []
        seen: set[tuple[tuple[int, int], Rotation]] = set()
        for cand in ranked:
            xy = _cells_bbox_center(cal, cand.cells)
            key = (xy, cand.rotation)
            if key not in seen:
                seen.add(key)
                out.append((xy, cand.rotation, cand.cells))
                if len(out) >= 3:
                    break
        return out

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
        return [
            (xy, rot)
            for xy, rot, _cells in self._find_fitting_target_plans_for_item(
                cal,
                unlocked_mask,
                empty_cells,
                item_def,
                partner_cells=partner_cells,
                placed_items=placed_items,
                occupied_cells=occupied_cells,
                bag_bonuses=bag_bonuses,
            )
        ]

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

        # Derive vertical shift when Storage opens directly from calibrated open/close buttons
        # (exact 722px on 1080x2400 and exact 875px on native Tab S8+ 1752x2800).
        y_shift = max(round(600 * fh / 2400), open_btn[1] - close_btn[1])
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
        _say(
            self,
            "REPACK",
            f"Bag reconfig: opening Storage + Backpack Layer to move empty bag ({move.reason}, rot={move.rotation_steps * 90}°)",
        )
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
        ok = dst_unlocked and 10 <= new_cnt <= 54 and new_cnt >= old_cnt - 1 and after_occ >= before_occ - 1
        executed_ops.append(
            {
                "kind": "reconfig_bag",
                "reason": move.reason,
                "rotated": bool(move.rotation_steps % 4),
                "ok": ok,
            }
        )
        if ok:
            _say(self, "REPACK", f"Bag reconfig succeeded ({old_cnt}->{new_cnt} cells unlocked)", level="ok")
            if self._tracker is not None:
                self._tracker.unlocked_mask = [list(r) for r in new_mask]
                current_state = self._tracker.to_game_state(
                    screen=current_state.screen,
                    shop_offers=current_state.shop_offers,
                )
            else:
                current_state.grid.unlocked_mask = new_mask
            return True, after_frame, current_state
        _say(self, "REPACK", "Bag reconfig did not unlock target pocket", level="warn")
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
        # 1. Offline/dry-run tests allow up to 2 general star moves. On live runs, allow ONLY
        # strictly bounded (<=2/turn), visually verified 1-item in-place rotations for DINOv2-
        # confirmed items whose rotated footprint stays in unlocked bag cells, disjoint from
        # unknown_occ, and yields >= +2 star hits, with post-gesture verification.
        if self._settle_delay_s <= 0:
            candidate_star_moves: list[StarOptimizationMove] = list(assessment.star_moves[:2])
            live_unknown_occ: set[Coord] = set()
        else:
            visual_items = _extract_confirmed_visual_items(self)
            candidate_star_moves, live_unknown_occ = _select_safe_live_in_place_star_rotations(
                current_state.grid,
                self._catalog,
                live_occ=live_occ,
                visual_items=visual_items,
                max_moves=LIVE_STAR_ROTATION_MAX_MOVES,
                min_star_gain=LIVE_STAR_ROTATION_MIN_GAIN,
            )

        u_rows = len(current_state.grid.unlocked_mask)
        u_cols = len(current_state.grid.unlocked_mask[0]) if u_rows else 0
        pre_unlocked_cnt = sum(sum(r) for r in current_state.grid.unlocked_mask)

        for sm in candidate_star_moves:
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
            if self._settle_delay_s > 0:
                if sm.dst_origin != sm.src_origin or sm.dst_rotation == sm.src_rotation:
                    continue
                if sm.star_gain < LIVE_STAR_ROTATION_MIN_GAIN:
                    continue
                if not all(
                    0 <= c.row < u_rows
                    and 0 <= c.col < u_cols
                    and current_state.grid.unlocked_mask[c.row][c.col]
                    for c in dst_fp
                ):
                    continue
                if (src_fp & live_unknown_occ) or (dst_fp & live_unknown_occ):
                    continue
                if not (src_fp <= occ_now) or ((dst_fp - src_fp) & occ_now):
                    continue
            else:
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
            if self._settle_delay_s > 0:
                time.sleep(0.22)
            post_f = self._controller.screencap()
            post_occ = (
                self._recognizer.detect_occupied_cells(post_f, current_state.grid.unlocked_mask)
                if hasattr(self._recognizer, "detect_occupied_cells")
                else set(occ_now)
            )
            post_cnt = len(post_occ)
            last_frame = post_f

            verified_ok = post_cnt >= pre_cnt
            if verified_ok and self._settle_delay_s > 0:
                unintended_displaced = (occ_now - src_fp) - post_occ
                dst_landed = dst_fp <= post_occ
                bag_intact = True
                if hasattr(self._recognizer, "detect_unlocked_mask"):
                    post_mask = self._recognizer.detect_unlocked_mask(post_f)
                    if isinstance(post_mask, list) and post_mask:
                        post_unlocked_cnt = sum(sum(r) for r in post_mask)
                        bag_intact = post_unlocked_cnt >= pre_unlocked_cnt - 1
                verified_ok = dst_landed and len(unintended_displaced) < 2 and bag_intact

            executed_ops.append(
                {
                    "kind": "optimize_star_item",
                    "item_id": sm.item_id,
                    "star_gain": sm.star_gain,
                    "rotation_steps": rot_steps,
                    "in_place": sm.dst_origin == sm.src_origin,
                    "ok": verified_ok,
                }
            )
            if not verified_ok:
                if self._settle_delay_s > 0:
                    _say(
                        self,
                        "REPACK",
                        f"Aborted star rotation of {sm.item_id} @({sm.src_origin.row},{sm.src_origin.col}): "
                        f"post-gesture verification failed (occ {pre_cnt}->{post_cnt})",
                        level="warn",
                    )
                break
            star_opts_applied += 1
            if self._settle_delay_s > 0:
                _say(
                    self,
                    "REPACK",
                    f"Rotated {sm.item_id} in place @({sm.src_origin.row},{sm.src_origin.col}) "
                    f"rot {sm.src_rotation}->{sm.dst_rotation} (+{sm.star_gain} stars)",
                    level="ok",
                )
            if self._tracker is not None:
                self._tracker.record_move(sm.instance_id, sm.dst_origin, dst_rotation=sm.dst_rotation)
                current_state = self._tracker.to_game_state(
                    screen=current_state.screen,
                    shop_offers=current_state.shop_offers,
                )
            vis_placed = getattr(self, "_last_visual_placed", None)
            if isinstance(vis_placed, list):
                for idx_v, vp in enumerate(vis_placed):
                    if vp.item_id == sm.item_id and vp.origin == sm.src_origin:
                        vis_placed[idx_v] = vp.model_copy(
                            update={"origin": sm.dst_origin, "rotation": sm.dst_rotation}
                        )
                        break
            vis_sync = getattr(self, "_last_visual_sync", None)
            if isinstance(vis_sync, dict) and isinstance(vis_sync.get("board_placements"), list):
                for entry in vis_sync["board_placements"]:
                    if (
                        isinstance(entry, dict)
                        and entry.get("item_id") == sm.item_id
                        and entry.get("origin") == [sm.src_origin.row, sm.src_origin.col]
                    ):
                        entry["origin"] = [sm.dst_origin.row, sm.dst_origin.col]
                        entry["rotation"] = int(sm.dst_rotation)
                        break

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
        target_cells_list: list[tuple[Coord, ...]] | None = None,
        placed_items: list[PlacedItem] | None = None,
        item_label: str | None = None,
    ) -> tuple[bool, Any, Coord | None]:
        """Drag an item onto verified empty pockets (with 4-way rotation), checking exact landing & knock-outs."""
        lbl = item_label or (item_def.name if item_def is not None else "item")
        norm_cands: list[tuple[tuple[int, int], Rotation, tuple[Coord, ...] | None]] = []
        if preferred_targets is not None:
            for c_idx, item in enumerate(preferred_targets):
                t_cells = (
                    target_cells_list[c_idx]
                    if target_cells_list is not None and c_idx < len(target_cells_list)
                    else None
                )
                if (
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[0], tuple)
                ):
                    norm_cands.append((item[0], item[1], t_cells))  # type: ignore[arg-type]
                else:
                    norm_cands.append((item, 0, t_cells))  # type: ignore[arg-type]
        else:
            for xy in _board_candidate_targets(
                cal, unlocked_mask, empty_cells, is_2x2=is_2x2, partner_cells=partner_cells
            ):
                norm_cands.append((xy, 0, None))
        if not norm_cands:
            return False, None, None

        raw_before_occ: set[Coord] = (
            self._recognizer.detect_occupied_cells(before_frame, unlocked_mask)
            if before_frame is not None and hasattr(self._recognizer, "detect_occupied_cells")
            else set()
        )
        before_occ_set = _verified_occupied_cells(
            raw_before_occ,
            placed_items,
            getattr(self, "_catalog", None),
            unlocked_mask,
        )
        before_occ = len(raw_before_occ)
        before_st_cnt = (
            len(_find_storage_item_blobs(before_frame, cal))
            if self._settle_delay_s > 0 and before_frame is not None
            else 0
        )

        # Pre-drop knock-out filter: never drop directly onto cells known to be occupied by seated items.
        safe_cands: list[tuple[tuple[int, int], Rotation, tuple[Coord, ...] | None]] = []
        for cand_entry in norm_cands:
            _xy, _rot, t_cells = cand_entry
            if t_cells is not None and before_occ_set:
                overlap, _hit_items = _predict_knockout_items(
                    t_cells, placed_items, getattr(self, "_catalog", None), before_occ_set
                )
                if overlap:
                    continue
            safe_cands.append(cand_entry)
        if (
            not safe_cands
            and before_frame is not None
            and raw_before_occ
            and len(before_occ_set) > len(raw_before_occ)
        ):
            # PM-029: Fall back to pure visual occupancy only when the visual detector actually
            # observed occupied cells (never on empty/failed reads); live post-drop Storage-growth
            # check in _assess_drop_knockout reverts any invisible-item knock-out.
            for cand_entry in norm_cands:
                _xy, _rot, t_cells = cand_entry
                if t_cells is not None and any(c in raw_before_occ for c in t_cells):
                    continue
                safe_cands.append(cand_entry)
        filtered_ko = len(norm_cands) - len(safe_cands)
        norm_cands = safe_cands
        if filtered_ko > 0:
            _say(
                self,
                "PLACE",
                f"Pre-drop guard filtered {filtered_ko} overlapping pocket(s) for {lbl} ({len(norm_cands)} safe left)",
                level="muted",
            )
        if not norm_cands:
            return False, None, None

        # Only queue a perpendicular alt_rot retry when no explicit target_cells restrict the pocket
        # (if target_cells are known, rank_star_optimal_targets already evaluated all legal rotations
        # and forcing a perpendicular orientation at xy0 would collide with adjacent seated items!).
        if (
            len(norm_cands) == 1
            and norm_cands[0][2] is None
            and item_def is not None
            and item_def.cells
            and len({c.col for c in item_def.cells}) != len({c.row for c in item_def.cells})
        ):
            xy0, rot0, _ = norm_cands[0]
            alt_rot: Rotation = (((rot0 // 90 + 1) % 2) * 90)  # type: ignore[assignment]
            norm_cands.append((xy0, alt_rot, None))

        cur_sx, cur_sy = sx, sy
        tap_x, tap_y = _rotate_tap_xy(cal)
        fh = int(cal.resolution.height)
        fw = int(cal.resolution.width)
        y_bot = int(2245 * fh / 2400)
        self._last_landed_rotation = 0
        self._last_landed_cells = set()
        self._last_placement_knocked_out = False
        self._last_displaced_cells = set()
        for idx, ((dx, dy), target_rot, expected_target_cells) in enumerate(norm_cands[:3]):
            rot_steps = (target_rot // 90) % 4
            if rot_steps == 0 and idx == 1 and preferred_targets is None:
                rot_steps = 1
            eff_rot: Rotation = ((rot_steps * 90) % 360)  # type: ignore[assignment]
            eff_dy_off = (
                _drag_offset_y(cal, _item_row_span(item_def, eff_rot))
                if item_def is not None
                else dy_off
            )
            dst_y = min(fh - 110, dy + eff_dy_off)
            tgt_desc = (
                f"({min(c.row for c in expected_target_cells)},{min(c.col for c in expected_target_cells)})"
                if expected_target_cells
                else f"@({dx},{dst_y})"
            )
            _say(
                self,
                "PLACE",
                f"Dragging {lbl} to {tgt_desc} rot={eff_rot}° (try {idx + 1}/{min(3, len(norm_cands))})",
                level="info",
                meta={"name": lbl, "rot": eff_rot, "try": idx + 1},
            )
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
                time.sleep(0.30)
            frame = self._controller.screencap()
            if hasattr(self._recognizer, "detect_occupied_cells"):
                occ_now_set = self._recognizer.detect_occupied_cells(frame, unlocked_mask)
                expected_cells = (
                    len(item_def.cells) if item_def is not None and item_def.cells else 1
                )
                # Strict placement verification: verify expected footprint growth, exact target-cell
                # landing (when known), and check whether ANY seated board item (even 1x1!) was knocked out.
                min_occ_delta = (
                    max(1, expected_cells - 1)
                    if (self._settle_delay_s > 0 and expected_cells >= 2)
                    else 1
                )
                after_st_cnt = (
                    len(_find_storage_item_blobs(frame, cal))
                    if self._settle_delay_s > 0 and frame is not None
                    else None
                )
                knocked_out, new_cells, displaced_cells = _assess_drop_knockout(
                    raw_before_occ,
                    occ_now_set,
                    is_live=(self._settle_delay_s > 0),
                    before_storage_count=(before_st_cnt if self._settle_delay_s > 0 else None),
                    after_storage_count=after_st_cnt,
                )
                expected_tset = set(expected_target_cells) if expected_target_cells else set()
                target_matched = (
                    not expected_tset
                    or len(occ_now_set & expected_tset) >= max(1, min(min_occ_delta, len(expected_tset)))
                )
                if (
                    len(new_cells) >= min_occ_delta
                    and len(occ_now_set) >= before_occ + min_occ_delta
                    and not knocked_out
                    and target_matched
                ):
                    origin = (
                        Coord(
                            row=min(c.row for c in expected_tset),
                            col=min(c.col for c in expected_tset),
                        )
                        if expected_tset
                        else (
                            Coord(
                                row=min(c.row for c in new_cells),
                                col=min(c.col for c in new_cells),
                            )
                            if new_cells
                            else (empty_cells[0] if empty_cells else None)
                        )
                    )
                    self._last_landed_rotation = eff_rot
                    self._last_landed_cells = set(expected_tset or new_cells)
                    _say(
                        self,
                        "PLACE",
                        f"Seated {lbl} at ({origin.row},{origin.col}) rot={eff_rot}° (+{len(new_cells)} cells, 0 knock-outs)"
                        if origin is not None
                        else f"Seated {lbl} cleanly (+{len(new_cells)} cells, 0 knock-outs)",
                        level="ok",
                    )
                    return True, frame, origin
                # Cleanly seated slightly shifted (0 knock-outs, 0 Storage increase): accept and track actual cells.
                if (
                    len(new_cells) >= min_occ_delta
                    and len(occ_now_set) >= before_occ + min_occ_delta
                    and not knocked_out
                ):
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
                    _say(
                        self,
                        "PLACE",
                        f"Seated {lbl} slightly shifted at ({origin.row},{origin.col}) rot={eff_rot}° (+{len(new_cells)} cells, 0 knock-outs)"
                        if origin is not None
                        else f"Seated {lbl} slightly shifted (+{len(new_cells)} cells)",
                        level="ok",
                    )
                    return True, frame, origin
                # Knock-out detected!
                if knocked_out:
                    self._last_placement_knocked_out = True
                    self._last_displaced_cells = set(displaced_cells)
                    if len(occ_now_set) < before_occ:
                        # Net board cells DROPPED (misplaced drop knocked out a larger item!).
                        # Pull ONLY from a confirmed newly occupied cell (never blind bbox notch) into Storage.
                        rev_xy = _safe_revert_pickup_xy(
                            cal,
                            new_cells,
                            (dx, dy),
                            allow_blind_fallback=(self._settle_delay_s <= 0),
                        )
                        if rev_xy is not None:
                            _say(
                                self,
                                "PLACE",
                                f"Knock-out placing {lbl} (occ {before_occ}->{len(occ_now_set)}, displaced={len(displaced_cells)}) — pulling back to Storage",
                                level="warn",
                            )
                            self._controller.drag(rev_xy[0], rev_xy[1], int(fw * 0.50), y_bot, duration_ms=260)
                            if self._settle_delay_s > 0:
                                time.sleep(0.28)
                            reverted = self._controller.screencap()
                            return False, reverted, None
                        _say(
                            self,
                            "PLACE",
                            f"Knock-out placing {lbl} (occ {before_occ}->{len(occ_now_set)}) — no safe revert cell, handing to Storage rescue",
                            level="warn",
                        )
                        return False, frame, None
                    if len(new_cells) >= min_occ_delta and len(occ_now_set) >= before_occ:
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
                        _say(
                            self,
                            "PLACE",
                            f"Seated {lbl} but displaced {len(displaced_cells)} cell(s) (occ {before_occ}->{len(occ_now_set)}) — keeping & rescuing displaced",
                            level="warn",
                        )
                        return True, frame, origin
            else:
                self._last_landed_rotation = eff_rot
                return True, frame, (empty_cells[0] if empty_cells else None)
            # If gold already dropped, the shop item was purchased and bounced into Storage;
            # on attempt #1 for a non-square multi-cell item with a perpendicular alt_rot candidate
            # (e.g. 1x3 Jagged Blade / 1x4 Tournament Lance whose shop sprite differs by 90°),
            # immediately retry dragging it from Storage into norm_cands[1] once before deferring.
            if (
                before_gold is not None
                and self._settle_delay_s > 0
                and hasattr(self._recognizer, "parse_hud_int")
            ):
                after_gold = self._recognizer.parse_hud_int(frame, "gold")
                if after_gold is not None and after_gold < before_gold:
                    if idx == 0 and len(norm_cands) >= 2 and norm_cands[1][1] != target_rot:
                        st_blobs = [
                            b for b in _find_storage_item_blobs(frame, cal) if not b["is_likely_bag"]
                        ]
                        if st_blobs:
                            st_blobs.sort(
                                key=lambda b: int(b.get("est_width_cells", 1))
                                * int(b.get("est_height_cells", 1)),
                                reverse=True,
                            )
                            b_st = st_blobs[0]
                            (adx, ady), alt_rot_deg, alt_tcells = norm_cands[1]
                            alt_steps = (alt_rot_deg // 90) % 4
                            alt_dy_off = (
                                _drag_offset_y(cal, _item_row_span(item_def, alt_rot_deg))
                                if item_def is not None
                                else dy_off
                            )
                            alt_dst_y = min(fh - 110, ady + alt_dy_off)
                            _say(
                                self,
                                "PLACE",
                                f"{lbl} bounced to Storage ({before_gold}g -> {after_gold}g) — retrying perpendicular rot={alt_rot_deg}° from Storage",
                                level="info",
                            )
                            if alt_steps > 0 and hasattr(self._controller, "drag_and_rotate"):
                                self._controller.drag_and_rotate(
                                    int(b_st["x"]),
                                    int(b_st["y"]),
                                    adx,
                                    alt_dst_y,
                                    rotation_steps=alt_steps,
                                    tap_x=tap_x,
                                    tap_y=tap_y,
                                    duration_ms=280,
                                )
                            else:
                                self._controller.drag(
                                    int(b_st["x"]), int(b_st["y"]), adx, alt_dst_y, duration_ms=260
                                )
                            time.sleep(0.28)
                            retry_frame = self._controller.screencap()
                            if hasattr(self._recognizer, "detect_occupied_cells"):
                                occ_retry = self._recognizer.detect_occupied_cells(
                                    retry_frame, unlocked_mask
                                )
                                expected_cells = (
                                    len(item_def.cells)
                                    if item_def is not None and item_def.cells
                                    else 1
                                )
                                min_occ_delta = 2 if expected_cells >= 3 else 1
                                retry_st_cnt = (
                                    len(_find_storage_item_blobs(retry_frame, cal))
                                    if retry_frame is not None
                                    else None
                                )
                                retry_knocked, new_cells, _retry_disp = _assess_drop_knockout(
                                    raw_before_occ,
                                    occ_retry,
                                    is_live=(self._settle_delay_s > 0),
                                    before_storage_count=len(st_blobs),
                                    after_storage_count=retry_st_cnt,
                                )
                                if (
                                    len(occ_retry) >= before_occ + min_occ_delta
                                    and len(new_cells) >= min_occ_delta
                                    and not retry_knocked
                                ):
                                    origin = (
                                        Coord(
                                            row=min(c.row for c in alt_tcells),
                                            col=min(c.col for c in alt_tcells),
                                        )
                                        if alt_tcells
                                        else (
                                            Coord(
                                                row=min(c.row for c in new_cells),
                                                col=min(c.col for c in new_cells),
                                            )
                                            if new_cells
                                            else (empty_cells[0] if empty_cells else None)
                                        )
                                    )
                                    self._last_landed_rotation = alt_rot_deg
                                    self._last_landed_cells = set(alt_tcells or new_cells)
                                    _say(
                                        self,
                                        "PLACE",
                                        f"Seated {lbl} on perpendicular retry rot={alt_rot_deg}° (+{len(new_cells)} cells)",
                                        level="ok",
                                    )
                                    return True, retry_frame, origin
                                frame = retry_frame
                    return False, frame, None
                elif idx == 0 and after_gold is not None and after_gold >= before_gold:
                    # Pickup likely missed a small/offset 1x1 sprite (e.g. Speed Essence, Lucky Clover);
                    # nudge attempt #2 deeper onto the sprite body away from the top-left coin badge.
                    cur_sx = min(fw - 10, sx + max(14, int(26 * fw / 1080)))
                    cur_sy = min(int(fh * 0.50), sy + max(14, int(26 * fh / 2400)))
                    _say(
                        self,
                        "PLACE",
                        f"Pickup missed {lbl} (gold stayed {after_gold}g) — nudging pickup deeper @({cur_sx},{cur_sy})",
                        level="warn",
                    )
            if idx == 0:
                # Retry once slightly lower on the shop sprite in case it is tall (1x2/1x3).
                cur_sx, cur_sy = sx, sy + max(12, round(25 * fh / 2400))
        return False, None, None

