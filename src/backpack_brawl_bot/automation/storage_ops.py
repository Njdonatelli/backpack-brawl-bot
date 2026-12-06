"""Storage rescue, CP-SAT live repacking, Storage selling, and overlay dismissal helpers."""

from __future__ import annotations

import time
from typing import Any

from backpack_brawl_bot.automation.board_geometry import (
    _assess_drop_knockout,
    _bag_candidate_targets,
    _bag_min_dims,
    _board_candidate_targets,
    _button_center,
    _cells_bbox_center,
    _diff_newly_unlocked,
    _drag_offset_y,
    _exact_pocket_plans,
    _find_empty_unlocked_cells,
    _has_contiguous_pocket,
    _rotate_tap_xy,
    _safe_revert_pickup_xy,
    _sell_drop_xy,
    _verified_occupied_cells,
)
from backpack_brawl_bot.automation.storage_vision import (
    _find_storage_item_blobs,
    _is_dimmed_modal_open,
    _is_storage_drawer_open,
)
from backpack_brawl_bot.models import Coord, GameState, ScreenState
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.solver.live_repacker import plan_minimum_move_repack
from backpack_brawl_bot.vision import CalibrationConfig
from backpack_brawl_bot.vision.obb_detector import get_default_obb_detector
from backpack_brawl_bot.vision.tooltip import parse_tooltip_texts


class StorageOpsMixin:
    """Mixin supplying Storage bag/item rescue, CP-SAT live repacking, and Storage sweeps."""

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
        max_moves = 12
        max_attempts = 22

        while moved < max_moves and attempts < max_attempts:
            if deadline_ts is not None and time.monotonic() >= deadline_ts:
                break
            if hasattr(self._recognizer, "detect_occupied_cells"):
                raw_occ_now = self._recognizer.detect_occupied_cells(
                    last_frame, current_state.grid.unlocked_mask
                )
                occ_now = _verified_occupied_cells(
                    raw_occ_now,
                    current_state.grid.placed_items,
                    getattr(self, "_catalog", None),
                    current_state.grid.unlocked_mask,
                )
            else:
                raw_occ_now = set()
                occ_now = set()
            empty_now = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_now)
            if not empty_now:
                break

            blobs = _find_storage_item_blobs(last_frame, cal)
            before_st_cnt = len(blobs)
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
            # Fallback when touching Storage sprites merge into an oversized bbox (e.g. 3x2 / 4x2):
            # retry with clamped <=2x2 dims so items in a crowded tray still land on open cells.
            if not item_blobs and len(empty_now) >= 2:
                item_blobs = [
                    b
                    for b in blobs
                    if not b["is_likely_bag"]
                    and not _is_skipped(b["x"], b["y"], skipped_items)
                    and _has_contiguous_pocket(
                        empty_now,
                        min(2, int(b.get("est_width_cells", 1))),
                        min(2, int(b.get("est_height_cells", 1))),
                    )
                ]
                if not item_blobs:
                    item_blobs = [
                        b
                        for b in blobs
                        if not b["is_likely_bag"]
                        and not _is_skipped(b["x"], b["y"], skipped_items)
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
            est_h = int(blob.get("est_height_cells", 1))
            is_square_1x1 = est_w == 1 and est_h == 1

            before_occ = len(raw_occ_now)
            placed_this = False
            # When Storage holds >=3 blobs, cap per-blob attempts to 2 (preferring distinct orientations
            # for non-square items) so one overlapping/rotated blob can never burn the whole rescue budget.
            per_blob_limit = 2 if len(item_blobs) >= 3 else 3
            exact_plans = (
                _exact_pocket_plans(cal, empty_now, est_w, est_h, limit=per_blob_limit)
                if not is_square_1x1
                else []
            )
            # Every multi-cell Storage item (>= 2 cells) gets exact pocket centers + target cells
            # (upright + 90° rotated) first so 1x3 swords / 2x2 shields land cleanly on the right orientation.
            trial_targets: list[tuple[tuple[int, int], int, int, tuple[Coord, ...] | None]] = []
            if exact_plans:
                if per_blob_limit == 2 and est_w != est_h and len(exact_plans) >= 2:
                    all_exact = _exact_pocket_plans(cal, empty_now, est_w, est_h, limit=4)
                    alt_ori = next((t for t in all_exact[1:] if t[1] != all_exact[0][1]), None)
                    chosen_exact = [all_exact[0], alt_ori] if alt_ori is not None else exact_plans[:2]
                else:
                    chosen_exact = exact_plans[:per_blob_limit]
                for xy, rot_steps, row_span, rect_cells in chosen_exact:
                    trial_targets.append(
                        (xy, rot_steps, _drag_offset_y(cal, row_span) if dy_off > 0 else 0, rect_cells)
                    )
            else:
                cands = _board_candidate_targets(
                    cal,
                    current_state.grid.unlocked_mask,
                    empty_now,
                    is_2x2=(not is_square_1x1),
                    is_1x1=is_square_1x1,
                )
                if not cands:
                    break
                if is_square_1x1:
                    for xy in cands[:2]:
                        trial_targets.append((xy, 0, _drag_offset_y(cal, 1) if dy_off > 0 else 0, None))
                else:
                    trial_targets.append(
                        (cands[0], 0, _drag_offset_y(cal, est_h) if dy_off > 0 else 0, None)
                    )
                    if est_w != est_h:
                        trial_targets.append(
                            (cands[0], 1, _drag_offset_y(cal, est_w) if dy_off > 0 else 0, None)
                        )
                    elif len(cands) >= 2:
                        trial_targets.append(
                            (cands[1], 0, _drag_offset_y(cal, est_h) if dy_off > 0 else 0, None)
                        )

            for (dx, dy), rot_steps, eff_dy, target_cells in trial_targets:
                if attempts >= max_attempts or (
                    deadline_ts is not None and time.monotonic() >= deadline_ts
                ):
                    break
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
                    time.sleep(0.30)
                after_frame = self._controller.screencap()
                if hasattr(self._recognizer, "detect_occupied_cells"):
                    after_occ_set = self._recognizer.detect_occupied_cells(
                        after_frame, current_state.grid.unlocked_mask
                    )
                    after_occ = len(after_occ_set)
                    after_st_cnt = (
                        len(_find_storage_item_blobs(after_frame, cal))
                        if self._settle_delay_s > 0 and after_frame is not None
                        else None
                    )
                    knocked_out, new_cells, displaced_board = _assess_drop_knockout(
                        raw_occ_now,
                        after_occ_set,
                        is_live=(self._settle_delay_s > 0),
                        before_storage_count=(before_st_cnt if before_st_cnt >= 1 else None),
                        after_storage_count=after_st_cnt,
                    )
                    if knocked_out:
                        # Guard: misplaced Storage drop knocked existing board item(s) out.
                        # Only pull back from a confirmed newly occupied cell on live runs (never blind bbox).
                        rev_xy = _safe_revert_pickup_xy(
                            cal,
                            new_cells,
                            (dx, dy),
                            allow_blind_fallback=(self._settle_delay_s <= 0),
                        )
                        if rev_xy is not None:
                            self._controller.drag(rev_xy[0], rev_xy[1], int(fw * 0.50), y_bot, duration_ms=260)
                            executed_ops.append({"kind": "revert_storage_bag", "slot_index": attempts - 1})
                            if self._settle_delay_s > 0:
                                time.sleep(0.28)
                            last_frame = self._controller.screencap()
                        else:
                            last_frame = after_frame
                        skipped_items.append((sx, sy))
                        placed_this = True  # Handled; advance to next distinct blob.
                        break
                    last_frame = after_frame
                    target_ok = (
                        target_cells is None
                        or bool(after_occ_set & set(target_cells))
                        or (after_occ > before_occ and len(displaced_board) <= 1)
                    )
                    if after_occ > before_occ and target_ok:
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
            skipped_repack: list[tuple[int, int]] = []
            for _repack_round in range(2):
                if deadline_ts is not None and time.monotonic() >= deadline_ts - 1.5:
                    break
                occ_now = self._recognizer.detect_occupied_cells(
                    last_frame, current_state.grid.unlocked_mask
                )
                occ_pre_repack = len(occ_now)
                empty_now = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_now)
                blobs_now = _find_storage_item_blobs(last_frame, cal)
                # On heavily populated late boards (>=32 occupied cells), only risk CP-SAT slides for
                # high-value >=3-cell carry items (1x3 swords, 1x4 lances, 2x2 shields/Mythics), never
                # 1x2 filler (Iron Bar/Belt) that can displace core weapons/Bananas into Storage!
                min_repack_cells = 3 if occ_pre_repack >= 32 else 2
                repack_cands = [
                    b
                    for b in blobs_now
                    if not b["is_likely_bag"]
                    and not _is_skipped(int(b["x"]), int(b["y"]), skipped_repack)
                    and int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1)) >= min_repack_cells
                    and len(empty_now)
                    >= int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1))
                ]
                if not repack_cands:
                    break
                repack_cands.sort(
                    key=lambda b: int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1)),
                    reverse=True,
                )
                target_blob = repack_cands[0]
                sx_r, sy_r = int(target_blob["x"]), int(target_blob["y"])
                tw = int(target_blob.get("est_width_cells", 1))
                th = int(target_blob.get("est_height_cells", 2))
                ok_repack, last_frame, tgt_xy, tgt_rot, tgt_h = self._repack_board_for_dims(
                    last_frame,
                    current_state,
                    cal,
                    dy_off,
                    tw,
                    th,
                    executed_ops,
                    deadline_ts=deadline_ts,
                    allow_zero_moves=True,
                )
                occ_after_repack = len(
                    self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                )
                if occ_after_repack < occ_pre_repack - 1:
                    # Guard: a CP-SAT slide unseated a board item into Storage — abort Phase 2b immediately
                    # to prevent a cascading multi-item board dump!
                    break
                if not ok_repack or tgt_xy is None:
                    skipped_repack.append((sx_r, sy_r))
                    continue

                # Seat the Storage item directly into the CP-SAT target pocket (with 90° perpendicular retry if non-square).
                tx, ty_raw = tgt_xy
                seat_rots = [tgt_rot]
                if tw != th:
                    seat_rots.append((tgt_rot + 1) % 2)
                seated_ok = False
                seat_displaced = False
                for seat_rot in seat_rots:
                    seat_span_h = tw if (seat_rot != tgt_rot and tgt_h == th) else tgt_h
                    ty = min(fh - 110, ty_raw + (_drag_offset_y(cal, seat_span_h) if dy_off > 0 else 0))
                    occ_pre_seat_set = self._recognizer.detect_occupied_cells(
                        last_frame, current_state.grid.unlocked_mask
                    )
                    occ_pre_seat = len(occ_pre_seat_set)
                    if seat_rot > 0 and hasattr(self._controller, "drag_and_rotate"):
                        self._controller.drag_and_rotate(
                            sx_r,
                            sy_r,
                            tx,
                            ty,
                            rotation_steps=seat_rot,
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
                            "rot": seat_rot,
                        }
                    )
                    time.sleep(0.28)
                    last_frame = self._controller.screencap()
                    occ_post_seat_set = self._recognizer.detect_occupied_cells(
                        last_frame, current_state.grid.unlocked_mask
                    )
                    occ_post_seat = len(occ_post_seat_set)
                    seat_knocked, seat_new_cells, _seat_disp = _assess_drop_knockout(
                        occ_pre_seat_set,
                        occ_post_seat_set,
                        is_live=(self._settle_delay_s > 0),
                    )
                    if seat_knocked:
                        # Guard: seating unseated existing board items — pull back ONLY from a
                        # confirmed newly occupied cell center (never blind bbox/offset)!
                        rev_xy = _safe_revert_pickup_xy(
                            cal,
                            seat_new_cells,
                            (tx, ty_raw),
                            allow_blind_fallback=(self._settle_delay_s <= 0),
                        )
                        if rev_xy is not None:
                            self._controller.drag(rev_xy[0], rev_xy[1], int(fw * 0.50), y_bot, duration_ms=260)
                            executed_ops.append({"kind": "revert_cpsat_seat", "dims": (tw, th)})
                            time.sleep(0.28)
                            last_frame = self._controller.screencap()
                        seat_displaced = True
                        break
                    if occ_post_seat > occ_pre_seat:
                        seated_ok = True
                        break
                if seat_displaced:
                    break
                if not seated_ok:
                    skipped_repack.append((sx_r, sy_r))
                    continue
                moved += 1

        return last_frame, current_state

    def _repack_board_for_dims(
        self,
        last_frame: Any,
        current_state: GameState,
        cal: CalibrationConfig,
        dy_off: int,
        target_w: int,
        target_h: int,
        executed_ops: list[dict[str, Any]],
        *,
        deadline_ts: float | None = None,
        allow_zero_moves: bool = False,
    ) -> tuple[bool, Any, tuple[int, int] | None, int, int]:
        """Slide <= 3 OBB-detected board items via OR-Tools CP-SAT to open a `(target_w, target_h)` pocket.

        Returns `(ok, updated_frame, target_center_xy, target_rotation_steps, target_row_span)`.
        """
        obb_det = get_default_obb_detector()
        if (
            self._settle_delay_s <= 0
            or not obb_det.is_available
            or last_frame is None
            or not hasattr(self._recognizer, "detect_occupied_cells")
        ):
            return False, last_frame, None, 0, target_h
        if deadline_ts is not None and time.monotonic() >= deadline_ts - 1.5:
            return False, last_frame, None, 0, target_h

        fh = int(last_frame.shape[0])
        tap_x, tap_y = _rotate_tap_xy(cal)
        raw_occ_now = self._recognizer.detect_occupied_cells(
            last_frame, current_state.grid.unlocked_mask
        )
        occ_now = _verified_occupied_cells(
            raw_occ_now,
            current_state.grid.placed_items,
            getattr(self, "_catalog", None),
            current_state.grid.unlocked_mask,
        )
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
            target_w=target_w,
            target_h=target_h,
            max_moves=2,
            time_limit_s=0.35,
        )
        if plan is None or (not plan.moves and not allow_zero_moves):
            return False, last_frame, None, 0, target_h

        for mv in plan.moves:
            if deadline_ts is not None and time.monotonic() >= deadline_ts - 1.0:
                return False, last_frame, None, 0, target_h
            dst_x, dst_y_raw = _cells_bbox_center(cal, mv.dst_cells)
            dst_h = max(c.row for c in mv.dst_cells) - min(c.row for c in mv.dst_cells) + 1
            dst_y = min(fh - 110, dst_y_raw + (_drag_offset_y(cal, dst_h) if dy_off > 0 else 0))
            occ_before_set = self._recognizer.detect_occupied_cells(
                last_frame, current_state.grid.unlocked_mask
            )
            occ_before_mv = len(occ_before_set)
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
            time.sleep(0.28)
            last_frame = self._controller.screencap()
            occ_after_set = self._recognizer.detect_occupied_cells(
                last_frame, current_state.grid.unlocked_mask
            )
            occ_after_mv = len(occ_after_set)
            unintended_displaced = (occ_before_set - set(mv.src_cells)) - occ_after_set
            dst_landed = bool(occ_after_set & set(mv.dst_cells))
            if occ_after_mv < occ_before_mv or len(unintended_displaced) >= 1 or not dst_landed:
                return False, last_frame, None, 0, target_h
            # Sync PersistentBoardTracker coordinates for the slid item so next-turn reconciliation
            # never deletes carry weapons/shields/bananas whose origin moved during CP-SAT repacking!
            if self._tracker is not None and mv.src_cells and mv.dst_cells:
                src_set = set(mv.src_cells)
                new_origin = Coord(
                    row=min(c.row for c in mv.dst_cells),
                    col=min(c.col for c in mv.dst_cells),
                )
                for ti in self._tracker.placed_items:
                    ti_cells = (
                        set(ti.occupied_cells(self._catalog))
                        if ti.item_id in self._catalog.items
                        else {ti.origin}
                    )
                    if ti_cells & src_set:
                        ti.origin = new_origin
                        ti.rotation = ((ti.rotation + mv.rotation_steps * 90) % 360)  # type: ignore[assignment]
                        break

        tx, ty_raw = _cells_bbox_center(cal, plan.target_cells)
        tgt_h = max(c.row for c in plan.target_cells) - min(c.row for c in plan.target_cells) + 1
        return True, last_frame, (tx, ty_raw), plan.target_rotation_steps, tgt_h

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
        policy = getattr(self, "_hero_policy", None) or get_hero_policy(getattr(self, "_hero", "ronan"))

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

            # Tooltip guard on live runs: never blindly sell Rare+/Epic+/Unique/Special gear, weapons, shields, or bags!
            if self._settle_delay_s > 0:
                if detect_boxes is None:
                    skipped.append((sx, sy))
                    attempts += 1
                    continue
                fh_s = int(last_frame.shape[0])
                # Never click inside the "Storage ▲" toggle pill zone (would expand Storage drawer).
                if int(fw * 0.35) <= sx <= int(fw * 0.65) and sy <= int(fh_s * 0.885):
                    skipped.append((sx, sy))
                    attempts += 1
                    continue
                self._controller.click(sx, sy)
                time.sleep(0.28)
                tip_frame = self._controller.screencap()
                th, tw = tip_frame.shape[:2]
                overlay = tip_frame[int(th * 0.14) : int(th * 0.84), int(tw * 0.04) : int(tw * 0.96)]
                tip = parse_tooltip_texts([b.text for b in detect_boxes(overlay)])
                self._controller.click(*dismiss_xy)
                time.sleep(0.18)
                low_name = tip.name.lower()
                low_rar = tip.rarity.lower()
                unlocked_cnt_s = sum(sum(r) for r in current_state.grid.unlocked_mask)
                if tip.is_bag:
                    bmw, bmh = _bag_min_dims(tip.name)
                    # Never sell a Storage bag while the board is still growing (<48 cells) OR if
                    # a locked block of its exact minimum footprint exists.
                    if unlocked_cnt_s < 48 or _bag_candidate_targets(
                        cal,
                        current_state.grid.unlocked_mask,
                        min_w=bmw,
                        min_h=bmh,
                    ):
                        skipped.append((sx, sy))
                        attempts += 1
                        continue
                else:
                    is_protected_tier = low_rar in ("rare", "epic", "legendary", "mythic", "unique", "special")
                    is_protected_gear = policy.is_protected_storage(low_name)
                    is_excess_enoch_storage_pumpkin = (
                        getattr(self, "_hero", "ronan") == "enoch"
                        and "harvest pumpkin" in low_name
                        and self._tracker is not None
                        and sum(
                            1 for ti in self._tracker.placed_items if ti.item_id == "harvest_pumpkin"
                        )
                        >= 2
                    )
                    is_excess_generated_overflow = (
                        len(blobs) >= 5
                        and (
                            "water potion" in low_name
                            or ("starbloom" in low_name and len(blobs) >= 7)
                        )
                    )
                    is_known_storage_junk = (
                        policy.is_junk_storage(low_name)
                        or is_excess_enoch_storage_pumpkin
                        or is_excess_generated_overflow
                    )
                    # Strict allowlist: ONLY sell explicitly verified junk/clutter names so a partial
                    # OCR read (e.g. "Unknown" or "Damage" on Knight's Aegis / Jagged Blade / Hooked Blade)
                    # can NEVER sell real carry gear out of Storage!
                    if is_protected_tier or is_protected_gear or not is_known_storage_junk:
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

    def _finalize_prefight_and_fight(
        self,
        last_frame: Any,
        current_state: GameState,
        cal: CalibrationConfig,
        dy_off: int,
        executed_ops: list[dict[str, Any]],
    ) -> tuple[Any, GameState, int]:
        """Run Pre-Fight Storage Gate, capture prefight screencap, and click Fight! cleanly."""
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

        self.last_prefight_frame = (
            self._controller.screencap() if self._settle_delay_s > 0 else last_frame
        )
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
                time.sleep(1.5)
                post_fight = self._controller.screencap()
                p_screen, _ = self._recognizer.classify_screen(post_fight)
                if (
                    p_screen == ScreenState.POPUP
                    or _is_dimmed_modal_open(post_fight)
                    or (
                        p_screen == ScreenState.SHOP
                        and self._recognizer.parse_hud_int(post_fight, "gold") is None
                    )
                ):
                    self._handle_post_fight_popup(post_fight, executed_ops)
                elif p_screen == ScreenState.SHOP:
                    # Slow SwiftShader frame or unconsumed Fight! tap — close any drawer/tooltip and retry once.
                    self._close_storage_drawer_if_open(post_fight, cal, executed_ops)
                    self._controller.click(*fight_btn)
                    executed_ops.append({"kind": "fight_retry"})
                    time.sleep(1.2)
                    post_fight2 = self._controller.screencap()
                    p_screen2, _ = self._recognizer.classify_screen(post_fight2)
                    if p_screen2 == ScreenState.POPUP or _is_dimmed_modal_open(post_fight2):
                        self._handle_post_fight_popup(post_fight2, executed_ops)
        return last_frame, current_state, prefight_storage_blobs

    def _handle_post_fight_popup(
        self,
        post_fight: Any,
        executed_ops: list[dict[str, Any]],
    ) -> None:
        """Suppress and confirm post-Fight! popups such as 'Gold unspent'."""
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

