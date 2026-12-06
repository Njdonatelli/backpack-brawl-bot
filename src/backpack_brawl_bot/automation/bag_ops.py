"""Bag placement, board-configuration optimization, and item-drop gesture helpers."""

from __future__ import annotations

import time
from typing import Any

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
    assess_board_configuration,
    rank_star_optimal_targets,
)
from backpack_brawl_bot.vision import CalibrationConfig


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
        min_w: int = 1,
        min_h: int = 1,
        max_attempts: int = 4,
        deadline_ts: float | None = None,
    ) -> tuple[bool, Any]:
        """Drag a bag onto up to `max_attempts` candidate locked pockets using pocket-matched rotation."""
        before_cnt = sum(sum(r) for r in unlocked_mask)
        plans = _bag_candidate_plans(cal, unlocked_mask, min_w=min_w, min_h=min_h)
        if not plans:
            return False, None
        cur_sx, cur_sy = sx, sy
        can_rotate = min_w != min_h and hasattr(self._controller, "drag_and_rotate")
        tap_x, tap_y = _rotate_tap_xy(cal)
        attempts = 0
        left_shop = False
        last_left_frame: Any = None
        for (dx, dy), pref_rot, target_cells in plans:
            rot_plan = (pref_rot, (pref_rot + 1) % 2) if can_rotate else (0,)
            for rot_steps in rot_plan:
                if attempts >= max_attempts:
                    return False, (last_left_frame if left_shop else None)
                if deadline_ts is not None and self._settle_delay_s > 0 and time.monotonic() >= deadline_ts - 4.0:
                    return False, (last_left_frame if left_shop else None)
                attempts += 1
                eff_span_h = (
                    max(1, len({c.row for c in target_cells}))
                    if rot_steps == pref_rot and target_cells
                    else (min_w if (rot_steps % 2 == 1) else min_h)
                )
                eff_dy_off = _drag_offset_y(cal, eff_span_h) if (rot_steps > 0 or dy_off > 0) else dy_off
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
                    time.sleep(0.25)
                frame = self._controller.screencap()
                new_mask = self._recognizer.detect_unlocked_mask(frame)
                newly = _diff_newly_unlocked(unlocked_mask, new_mask)
                if 1 <= len(newly) <= 6 and sum(sum(r) for r in new_mask) > before_cnt:
                    return True, frame
                # Only switch pickup to Storage if the bag left the shop (gold dropped) or came from Storage.
                if not left_shop and before_gold is not None and hasattr(self._recognizer, "parse_hud_int"):
                    after_gold = self._recognizer.parse_hud_int(frame, "gold")
                    if after_gold is not None and after_gold < before_gold:
                        left_shop = True
                if left_shop:
                    last_left_frame = frame
                    blobs = _find_storage_item_blobs(frame, cal)
                    bag_blob = next((b for b in blobs if b["is_likely_bag"]), None)
                    if bag_blob is not None:
                        cur_sx, cur_sy = int(bag_blob["x"]), int(bag_blob["y"])
                    else:
                        cur_sx = int(cal.resolution.width * 0.50)
                        cur_sy = int(cal.resolution.height * 2220 / 2400)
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
        target_cells_list: list[tuple[Coord, ...]] | None = None,
        placed_items: list[PlacedItem] | None = None,
    ) -> tuple[bool, Any, Coord | None]:
        """Drag an item onto verified empty pockets (with 4-way rotation), checking exact landing & knock-outs."""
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
        norm_cands = safe_cands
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
                            self._controller.drag(rev_xy[0], rev_xy[1], int(fw * 0.50), y_bot, duration_ms=260)
                            if self._settle_delay_s > 0:
                                time.sleep(0.28)
                            reverted = self._controller.screencap()
                            return False, reverted, None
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
                                    return True, retry_frame, origin
                                frame = retry_frame
                    return False, frame, None
                elif idx == 0 and after_gold is not None and after_gold >= before_gold:
                    # Pickup likely missed a small/offset 1x1 sprite (e.g. Speed Essence, Lucky Clover);
                    # nudge attempt #2 deeper onto the sprite body away from the top-left coin badge.
                    cur_sx = min(fw - 10, sx + max(14, int(26 * fw / 1080)))
                    cur_sy = min(int(fh * 0.50), sy + max(14, int(26 * fh / 2400)))
            if idx == 0:
                # Retry once slightly lower on the shop sprite in case it is tall (1x2/1x3).
                cur_sx, cur_sy = sx, sy + max(12, round(25 * fh / 2400))
        return False, None, None

