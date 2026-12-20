"""Storage rescue, CP-SAT live repacking, Storage selling, and overlay dismissal helpers."""

from __future__ import annotations

import logging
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
    detect_android_anr_dismiss_point,
)
from backpack_brawl_bot.models import Coord, GameState, ScreenState
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.solver.live_repacker import plan_minimum_move_repack
from backpack_brawl_bot.vision import CalibrationConfig
from backpack_brawl_bot.vision.obb_detector import get_default_obb_detector
from backpack_brawl_bot.vision.tooltip import (
    ItemTooltip,
    capture_tooltip_frame,
    parse_tooltip_texts,
    sanitize_tooltip,
)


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
        *,
        skip_bags: bool = False,
        max_items: int | None = None,
    ) -> tuple[Any, GameState]:
        """Rescue Storage bags (onto locked stone) and items (onto empty cells with 90° retry).

        ``max_items`` caps how many non-bag items Phase 2 seats (None keeps the default 12).
        """
        if last_frame is None:
            return last_frame, current_state
        fh, fw = int(last_frame.shape[0]), int(last_frame.shape[1])
        y_bot = int(2245 * fh / 2400)
        tap_x, tap_y = _rotate_tap_xy(cal)
        skip_radius = max(24, int(42 * fw / 720))

        def _is_skipped(px: int, py: int, skipped: list[tuple[int, int]]) -> bool:
            return any(abs(px - sx) <= skip_radius and abs(py - sy) <= skip_radius for sx, sy in skipped)

        # Phase 1: Rescue likely Leather Bags / Armor Packs / Green Bags onto LOCKED stone first,
        # capped to 2 drag tries and <=40% of any active sweep budget so combat-item rescue is never starved.
        skipped_bags: list[tuple[int, int]] = []
        bag_phase_deadline = (
            min(deadline_ts, time.monotonic() + min(8.0, max(2.5, (deadline_ts - time.monotonic()) * 0.40)))
            if deadline_ts is not None
            else None
        )
        for b_idx in range(0 if skip_bags else 4):
            if bag_phase_deadline is not None and time.monotonic() >= bag_phase_deadline:
                break
            if not _bag_candidate_targets(cal, current_state.grid.unlocked_mask):
                break
            blobs = _find_storage_item_blobs(last_frame, cal)
            known_bounced = getattr(self, "_turn_bounced_bag_xy", ()) or ()
            bag_blobs = []
            for b in blobs:
                if _is_skipped(b["x"], b["y"], skipped_bags):
                    continue
                bounced_match = next(
                    (
                        entry
                        for entry in known_bounced
                        if abs(int(b["x"]) - entry[0]) <= skip_radius
                        and abs(int(b["y"]) - entry[1]) <= skip_radius
                        and int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1))
                        >= max(2, entry[2] * entry[3] - 1)
                    ),
                    None,
                )
                if not b["is_likely_bag"] and bounced_match is None:
                    continue
                mw = bounced_match[2] if bounced_match is not None else int(b.get("est_width_cells", 2))
                mh = bounced_match[3] if bounced_match is not None else int(b.get("est_height_cells", 2))
                if _bag_candidate_targets(cal, current_state.grid.unlocked_mask, min_w=mw, min_h=mh):
                    bag_blobs.append((b, mw, mh))
            if not bag_blobs:
                break
            b0, bag_w, bag_h = bag_blobs[0]
            bx, by = int(b0["x"]), int(b0["y"])
            _say(
                self,
                "RESCUE",
                f"Rescuing Storage bag ({bag_w}x{bag_h}) @({bx},{by}) onto locked stone",
            )
            before_mask = [list(r) for r in current_state.grid.unlocked_mask]
            ok_bag, after_bag = self._try_place_bag(
                bx,
                by,
                cal,
                current_state.grid.unlocked_mask,
                _drag_offset_y(cal, bag_h),
                min_w=bag_w,
                min_h=bag_h,
                max_attempts=2,
                deadline_ts=bag_phase_deadline,
                deadline_margin_s=0.5,
                before_frame=last_frame,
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
                _say(
                    self,
                    "RESCUE",
                    f"Rescued Storage bag -> unlocked +{len(newly)} cells",
                    level="ok",
                )
            else:
                _say(
                    self,
                    "RESCUE",
                    f"Storage bag @({bx},{by}) could not snap onto locked stone — skipping",
                    level="muted",
                )
                skipped_bags.append((bx, by))
                last_frame = self._controller.screencap()

        # Phase 2: Rescue non-bag Storage items onto empty unlocked board cells (with 90° rotation retry).
        moved = 0
        attempts = 0
        skipped_items: list[tuple[int, int]] = []
        max_moves = 12 if max_items is None else max(0, min(12, int(max_items)))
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
            raw_empty = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, raw_occ_now)
            used_visual_fallback = False
            # PM-024: When stale tracker placements mask visually empty cells (e.g. after crafts
            # or knock-outs), fall back to pure visual occupancy — guarded below by requiring
            # live Storage blob count to strictly decrease so invisible-item knock-outs revert.
            if not empty_now and raw_empty and raw_occ_now:
                empty_now = raw_empty
                used_visual_fallback = True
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
            if not item_blobs and len(raw_empty) > len(empty_now) and raw_occ_now:
                visual_item_blobs = [
                    b
                    for b in blobs
                    if not b["is_likely_bag"]
                    and not _is_skipped(b["x"], b["y"], skipped_items)
                    and _has_contiguous_pocket(
                        raw_empty,
                        int(b.get("est_width_cells", 1)),
                        int(b.get("est_height_cells", 1)),
                    )
                ]
                if visual_item_blobs:
                    empty_now = raw_empty
                    item_blobs = visual_item_blobs
                    used_visual_fallback = True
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

            # PM-061 + Opus R9 W6: Prioritize Relic / Unique / Mythic / Legendary / Epic / Rare
            # items in Storage ahead of common filler. Exclude bag IDs from st_ids_lr before
            # comparing length against non_bag_lr (since PM-056 keeps bags in storage_items).
            _rar_prio_map = {
                "relic": 5,
                "unique": 5,
                "special": 4,
                "mythic": 4,
                "legendary": 3,
                "epic": 2,
                "rare": 1,
            }
            raw_st_ids: list[str] = list(current_state.grid.storage_items or ())
            if not raw_st_ids and self._tracker is not None:
                raw_st_ids = list(getattr(self._tracker, "storage_items", ()) or ())
            st_ids_lr = [
                sid
                for sid in raw_st_ids
                if not (
                    (c_s := self._catalog.items.get(sid)) is not None
                    and (c_s.is_bag or "bag" in c_s.tags)
                )
            ]
            non_bag_lr = sorted(
                (b for b in blobs if not b["is_likely_bag"]),
                key=lambda b: int(b["x"]),
            )
            blob_prio_by_id: dict[int, int] = {}
            if st_ids_lr and len(non_bag_lr) == len(st_ids_lr):
                for b_lr, iid_lr in zip(non_bag_lr, st_ids_lr, strict=False):
                    cat_st = self._catalog.items.get(iid_lr)
                    if cat_st is not None:
                        st_tags = {str(t).lower() for t in getattr(cat_st, "tags", ())}
                        p_val = (
                            5
                            if (st_tags & {"relic", "unique"})
                            else _rar_prio_map.get(str(cat_st.rarity).lower(), 0)
                        )
                        blob_prio_by_id[id(b_lr)] = p_val
            item_blobs.sort(
                key=lambda b: (
                    blob_prio_by_id.get(id(b), 0),
                    int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1)),
                ),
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
            if not is_square_1x1 and not exact_plans and est_w * est_h > 4:
                # Merged touching Storage sprites can inflate bbox to 3x2/4x2; retry exact 2x2 pocket
                # without ever falling back to blind drops onto occupied cells.
                exact_plans = _exact_pocket_plans(
                    cal, empty_now, min(2, est_w), min(2, est_h), limit=per_blob_limit
                )
            if not is_square_1x1 and not exact_plans:
                # PM-040: Never blind-drop a multi-cell Storage item onto a nearly-full board with no
                # verified contiguous pocket (prevents slamming seated Chainmail/weapons into Storage).
                _say(
                    self,
                    "RESCUE",
                    f"Skipping Storage {est_w}x{est_h} item @({sx},{sy}) — no contiguous pocket ({len(empty_now)} empty cells)",
                    level="muted",
                )
                skipped_items.append((sx, sy))
                continue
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
                    is_2x2=False,
                    is_1x1=True,
                )
                if not cands:
                    break
                for xy in cands[:2]:
                    trial_targets.append((xy, 0, _drag_offset_y(cal, 1) if dy_off > 0 else 0, None))

            for (dx, dy), rot_steps, eff_dy, target_cells in trial_targets:
                if attempts >= max_attempts or (
                    deadline_ts is not None and time.monotonic() >= deadline_ts
                ):
                    break
                dst_y = min(fh - 110, dy + eff_dy)
                attempts += 1
                tgt_cell_lbl = (
                    f"({min(c.row for c in target_cells)},{min(c.col for c in target_cells)})"
                    if target_cells
                    else f"@({dx},{dst_y})"
                )
                _say(
                    self,
                    "RESCUE",
                    f"Rescuing Storage {est_w}x{est_h} item @({sx},{sy}) -> {tgt_cell_lbl} rot={rot_steps * 90}°",
                    level="info",
                )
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
                    # PM-046 / Opus R7 C3: In a crowded overlapping Storage pile (>=4 blobs), dragging
                    # a bridging sprite out can split a merged contour so after_st_cnt >= before_st_cnt.
                    # Only bypass the Storage-count delta when NOT under PM-024 visual fallback AND
                    # an exact multi-cell plan cleanly occupied its full target footprint with 0 displaced cells.
                    raw_displaced = raw_occ_now - after_occ_set
                    exact_footprint_clean = (
                        not used_visual_fallback
                        and not raw_displaced
                        and target_cells is not None
                        and len(target_cells) >= 2
                        and (after_occ - before_occ) >= len(target_cells)
                        and set(target_cells).issubset(after_occ_set)
                    )
                    trust_storage_delta = before_st_cnt <= 3 or not exact_footprint_clean
                    knocked_out, new_cells, displaced_board = _assess_drop_knockout(
                        raw_occ_now,
                        after_occ_set,
                        is_live=(self._settle_delay_s > 0),
                        before_storage_count=(
                            before_st_cnt if (before_st_cnt >= 1 and trust_storage_delta) else None
                        ),
                        after_storage_count=(after_st_cnt if trust_storage_delta else None),
                    )
                    # Under PM-024 visual fallback, keep the Storage-reduction check ungated so
                    # invisible board items knocked into Storage are always reverted/skipped.
                    if (
                        not knocked_out
                        and used_visual_fallback
                        and self._settle_delay_s > 0
                        and before_st_cnt >= 1
                        and after_st_cnt is not None
                        and after_st_cnt >= before_st_cnt
                    ):
                        knocked_out = True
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
                            _say(
                                self,
                                "RESCUE",
                                f"Storage drop knocked out board item(s) (occ {before_occ}->{after_occ}) — reverting to Storage",
                                level="warn",
                            )
                            self._controller.drag(rev_xy[0], rev_xy[1], int(fw * 0.50), y_bot, duration_ms=260)
                            executed_ops.append({"kind": "revert_storage_bag", "slot_index": attempts - 1})
                            if self._settle_delay_s > 0:
                                time.sleep(0.28)
                            last_frame = self._controller.screencap()
                        else:
                            _say(
                                self,
                                "RESCUE",
                                f"Storage drop knocked out board item(s) (occ {before_occ}->{after_occ}) — skipping blob",
                                level="warn",
                            )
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
                        _say(
                            self,
                            "RESCUE",
                            f"Seated Storage {est_w}x{est_h} item cleanly (occ {before_occ}->{after_occ})",
                            level="ok",
                        )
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
                _say(
                    self,
                    "REPACK",
                    f"CP-SAT repacking board to seat stranded Storage {tw}x{th} item @({sx_r},{sy_r})",
                )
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
                    _say(
                        self,
                        "RESCUE",
                        f"Seating Storage {tw}x{th} item into CP-SAT pocket @({tx},{ty}) rot={seat_rot * 90}°",
                    )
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
                            _say(
                                self,
                                "RESCUE",
                                f"CP-SAT seat of Storage {tw}x{th} item displaced board item(s) — reverting to Storage",
                                level="warn",
                            )
                            self._controller.drag(rev_xy[0], rev_xy[1], int(fw * 0.50), y_bot, duration_ms=260)
                            executed_ops.append({"kind": "revert_cpsat_seat", "dims": (tw, th)})
                            time.sleep(0.28)
                            last_frame = self._controller.screencap()
                        seat_displaced = True
                        break
                    if occ_post_seat > occ_pre_seat:
                        _say(
                            self,
                            "RESCUE",
                            f"Seated Storage {tw}x{th} item into CP-SAT pocket (occ {occ_pre_seat}->{occ_post_seat})",
                            level="ok",
                        )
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
            _say(
                self,
                "REPACK",
                f"CP-SAT found no safe <=2-move repack for {target_w}x{target_h} pocket",
                level="muted",
            )
            return False, last_frame, None, 0, target_h

        if plan.moves:
            _say(
                self,
                "REPACK",
                f"CP-SAT repack plan: sliding {len(plan.moves)} board item(s) to open {target_w}x{target_h} pocket",
            )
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
            dst_origin_lbl = (
                f"({min(c.row for c in mv.dst_cells)},{min(c.col for c in mv.dst_cells)})"
                if mv.dst_cells
                else f"@({dst_x},{dst_y})"
            )
            _say(
                self,
                "REPACK",
                f"Sliding board item #{mv.obj_id} @({mv.src_cx},{mv.src_cy}) -> {dst_origin_lbl} rot+{mv.rotation_steps * 90}°",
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
            time.sleep(0.28)
            last_frame = self._controller.screencap()
            occ_after_set = self._recognizer.detect_occupied_cells(
                last_frame, current_state.grid.unlocked_mask
            )
            occ_after_mv = len(occ_after_set)
            unintended_displaced = (occ_before_set - set(mv.src_cells)) - occ_after_set
            dst_landed = bool(occ_after_set & set(mv.dst_cells))
            # Tolerate 1-cell visual shimmer when total occupancy did not drop and destination landed.
            if occ_after_mv < occ_before_mv or len(unintended_displaced) >= 2 or not dst_landed:
                _say(
                    self,
                    "REPACK",
                    f"Aborted CP-SAT slide #{mv.obj_id}: occ {occ_before_mv}->{occ_after_mv}, displaced={len(unintended_displaced)}, landed={dst_landed}",
                    level="warn",
                )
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
        skipped = getattr(self, "_turn_skipped_storage_xy", None)
        if not isinstance(skipped, list):
            skipped = []
            self._turn_skipped_storage_xy = skipped
        sold = 0
        attempts = 0

        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        dismiss_xy = (
            int(cal.resolution.width * 0.05),
            int(cal.resolution.height * 0.22),
        )
        policy = getattr(self, "_hero_policy", None) or get_hero_policy(getattr(self, "_hero", "ronan"))

        while sold < max_sells and attempts < max_sells + 8:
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
            inspected_name = f"Storage item @({sx},{sy})"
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
                # Fast visual KEEP skip: if CUDA DINOv2 already identified this Storage blob
                # with high confidence (>=0.72) as definitely KEEP, skip the 8-11s tooltip tap.
                # Fail-closed: sellable or unmatched/low-confidence blobs still get tooltip OCR.
                vis_sync = getattr(self, "_last_visual_sync", None)
                vis_dets = vis_sync.get("storage_detections") if isinstance(vis_sync, dict) else None
                catalog_s = getattr(self, "_catalog", None)
                if isinstance(vis_dets, list) and catalog_s is not None:
                    best_det: dict[str, Any] | None = None
                    best_dist = float(skip_radius + 1)
                    for det in vis_dets:
                        if not isinstance(det, dict):
                            continue
                        dx = abs(int(det.get("x", -9999)) - sx)
                        dy = abs(int(det.get("y", -9999)) - sy)
                        dist = float(max(dx, dy))
                        if dist <= skip_radius and dist < best_dist and float(det.get("score", 0.0)) >= 0.72:
                            best_det = det
                            best_dist = dist
                    if best_det is not None:
                        vis_id = str(best_det.get("item_id", ""))
                        cat_vis = catalog_s.items.get(vis_id)
                        if cat_vis is not None and not cat_vis.is_bag:
                            vis_low = cat_vis.name.lower()
                            vis_rar = str(cat_vis.rarity or "common").lower()
                            vis_non_bag = sum(1 for b in blobs if not b.get("is_likely_bag"))
                            vis_round = int(current_state.round_num or 1)
                            vis_definitely_keep = (
                                vis_rar in ("epic", "legendary", "mythic", "unique", "special")
                                or (vis_rar == "rare" and vis_non_bag < 8)
                                or policy.is_protected_storage(vis_low)
                                or policy.is_tier_s(vis_low)
                                or policy.is_tier_a(vis_low)
                                or (
                                    not policy.is_junk_storage(vis_low)
                                    and vis_non_bag < 4
                                    and vis_low.strip() != "spore"
                                    and "harvest pumpkin" not in vis_low
                                    and not (
                                        policy.hero == "dorf"
                                        and vis_round >= 7
                                        and vis_low.strip()
                                        in ("rock", "pebble", "iron ore", "lumps of coal", "coal")
                                    )
                                )
                                or (
                                    not policy.is_junk_storage(vis_low)
                                    and "starbloom" in vis_low
                                    and vis_non_bag < 6
                                )
                            )
                            if vis_definitely_keep:
                                _say(
                                    self,
                                    "INSPECT",
                                    f"Storage @({sx},{sy}) -> {cat_vis.name} ({vis_rar}, dinov2 {float(best_det.get('score', 0.0)):.2f}) -> KEEP (visual fast-skip)",
                                    level="muted",
                                )
                                skipped.append((sx, sy))
                                attempts += 1
                                continue
                _say(
                    self,
                    "INSPECT",
                    f"Clicking Storage item @({sx},{sy}) to inspect tooltip before selling",
                    meta={"xy": [sx, sy]},
                )
                baseline_s = last_frame
                self._controller.click(sx, sy)
                tip_frame, modal_visible = capture_tooltip_frame(
                    self._controller,
                    baseline_s,
                    sleep_fn=time.sleep,
                )
                if modal_visible:
                    th, tw = tip_frame.shape[:2]
                    overlay = tip_frame[int(th * 0.14) : int(th * 0.84), int(tw * 0.04) : int(tw * 0.96)]
                    raw_s_tip = parse_tooltip_texts([b.text for b in detect_boxes(overlay)])
                    clean_s_tip = sanitize_tooltip(raw_s_tip, getattr(self, "_catalog", None))
                    tip = clean_s_tip if clean_s_tip is not None else raw_s_tip
                else:
                    clean_s_tip = None
                    tip = ItemTooltip.unreadable()
                # Always dismiss after every Storage inspect tap so late tooltips never linger.
                self._controller.click(*dismiss_xy)
                time.sleep(0.30)
                low_name = tip.name.lower()
                low_rar = tip.rarity.lower()
                inspected_name = tip.name
                unlocked_cnt_s = sum(sum(r) for r in current_state.grid.unlocked_mask)
                non_bag_cnt_1 = sum(1 for b in blobs if not b.get("is_likely_bag"))
                non_bag_cnt_2 = (
                    sum(1 for b in _find_storage_item_blobs(baseline_s, cal) if not b.get("is_likely_bag"))
                    if baseline_s is not None and baseline_s is not last_frame
                    else non_bag_cnt_1
                )
                stable_non_bag_cnt = min(non_bag_cnt_1, non_bag_cnt_2)
                is_protected_tier = low_rar in ("rare", "epic", "legendary", "mythic", "unique", "special")
                if tip.is_bag:
                    bmw, bmh = _bag_min_dims(tip.name)
                    has_bag_pocket = bool(
                        _bag_candidate_targets(
                            cal,
                            current_state.grid.unlocked_mask,
                            min_w=bmw,
                            min_h=bmh,
                        )
                    )
                    # Opus R9 W1: Fail CLOSED on bag sales — require catalog-sanitized tooltip AND
                    # explicit sellable rarity allowlist (common/uncommon) so garbled/empty OCR
                    # rarity can never sell a Rare/Epic/hero-signature bag.
                    is_protected_bag = (
                        clean_s_tip is None
                        or low_rar not in ("common", "uncommon")
                        or is_protected_tier
                        or policy.is_tier_s(low_name)
                    )
                    keep_bag = (
                        is_protected_bag
                        or has_bag_pocket
                        or (
                            unlocked_cnt_s < 48
                            and not (stable_non_bag_cnt >= 10 and unlocked_cnt_s >= 42)
                        )
                    )
                    if keep_bag:
                        _say(
                            self,
                            "INSPECT",
                            f"Storage @({sx},{sy}) -> {tip.name} (bag, {low_rar}) -> KEEP",
                            level="muted",
                        )
                        skipped.append((sx, sy))
                        attempts += 1
                        continue
                    _say(
                        self,
                        "SELL",
                        f"Storage @({sx},{sy}) -> {tip.name} (unplaceable {low_rar} bag, {unlocked_cnt_s} cells) -> SELLING",
                        meta={"name": tip.name, "xy": [sx, sy]},
                    )
                else:
                    is_protected_gear = policy.is_protected_storage(low_name)
                    is_excess_enoch_storage_pumpkin = (
                        policy.hero == "enoch"
                        and "harvest pumpkin" in low_name
                        and self._tracker is not None
                        and sum(
                            1 for ti in self._tracker.placed_items if ti.item_id == "harvest_pumpkin"
                        )
                        >= 2
                    )
                    # PM-062: At R7+, allow selling SURPLUS common 1x1 base minerals in Dorf's
                    # Storage (Rock/Pebble/Iron Ore/Lumps of Coal) ONLY when catalog-sanitized,
                    # corroborated across frames (>=3 non-bag blobs), and Dorf already holds >=2
                    # of that mineral (or >=4 total base minerals) on board. Never touches R1-R6
                    # or Crystal Shard/Boulder/gems/bars.
                    _dorf_min_slug_s = low_name.strip().replace(" ", "_")
                    is_excess_dorf_storage_mineral = (
                        policy.hero == "dorf"
                        and (current_state.round_num or 1) >= 7
                        and stable_non_bag_cnt >= 3
                        and clean_s_tip is not None
                        and low_rar == "common"
                        and low_name.strip() in ("rock", "pebble", "iron ore", "lumps of coal", "coal")
                        and self._tracker is not None
                        and (
                            sum(
                                1
                                for ti in self._tracker.placed_items
                                if ti.item_id == _dorf_min_slug_s
                            )
                            >= 2
                            or sum(
                                1
                                for ti in self._tracker.placed_items
                                if ti.item_id in ("rock", "pebble", "iron_ore", "lumps_of_coal", "coal")
                            )
                            >= 4
                        )
                    )
                    severe_storage_overflow = stable_non_bag_cnt >= 10
                    can_purge_storage_item = policy.is_purgeable_storage(
                        low_name, tip.category, severe_overflow=severe_storage_overflow
                    )
                    # Delegate Dorf mineral & saturation-purge allowlist checks exclusively to policy.
                    is_excess_generated_overflow = (
                        not policy.is_tier_s(low_name)
                        and not policy.is_tier_a(low_name)
                        and not is_protected_gear
                        and (
                            is_excess_dorf_storage_mineral
                            # PM-054 + Opus R8b W8: Free-spawned 1x1 common Spores in Storage
                            # (Mycella) choke Storage whenever >=2 non-bag items sit in Storage;
                            # require catalog-sanitized tooltip + cross-frame count like PM-031.
                            or (
                                stable_non_bag_cnt >= 2
                                and clean_s_tip is not None
                                and low_rar == "common"
                                and low_name.strip() == "spore"
                            )
                            or (
                                non_bag_cnt_1 >= 4
                                and (
                                    "water potion" in low_name
                                    or ("starbloom" in low_name and non_bag_cnt_1 >= 6)
                                    or (
                                        stable_non_bag_cnt >= 5
                                        and clean_s_tip is not None
                                        and low_rar in ("common", "uncommon")
                                        and can_purge_storage_item
                                        and low_name.strip()
                                        in (
                                            "potato",
                                            "bag of flour",
                                            "dragonleaf",
                                            "sunflower",
                                            "poppy",
                                            "manuka honey",
                                            "honey bee",
                                            "worker bee",
                                            "succulent",
                                            "carp",
                                            "caterpillar",
                                            "brown rat",
                                            "ginseng root",
                                            "coconut",
                                            "silver sand",
                                            "sheet metal",
                                            "scrap metal",
                                        )
                                    )
                                    or (
                                        non_bag_cnt_1 >= 6
                                        and low_rar in ("common", "uncommon")
                                        and "cactus" in low_name
                                    )
                                    # PM-031 (hardened): Allowlist-only saturation purge corroborated across
                                    # 2 frames (>=8 non-bag blobs) via HeroItemPolicy.is_purgeable_storage.
                                    or (
                                        stable_non_bag_cnt >= 8
                                        and clean_s_tip is not None
                                        and low_rar in ("common", "uncommon")
                                        and can_purge_storage_item
                                    )
                                )
                            )
                        )
                    )
                    is_overflow_rare_junk = (
                        stable_non_bag_cnt >= 8
                        and clean_s_tip is not None
                        and low_rar == "rare"
                        and (policy.is_junk_storage(low_name) or can_purge_storage_item)
                        and not is_protected_gear
                        and not policy.is_tier_s(low_name)
                        and not policy.is_tier_a(low_name)
                    )
                    is_known_storage_junk = (
                        policy.is_junk_storage(low_name)
                        or is_excess_enoch_storage_pumpkin
                        or is_excess_generated_overflow
                        or is_overflow_rare_junk
                    )
                    # Strict allowlist: ONLY sell explicitly verified junk/clutter names so a partial
                    # OCR read (e.g. "Unknown" or "Damage" on Knight's Aegis / Jagged Blade / Hooked Blade)
                    # can NEVER sell real carry gear out of Storage!
                    if (
                        (is_protected_tier and not is_overflow_rare_junk)
                        or is_protected_gear
                        or not is_known_storage_junk
                    ):
                        keep_why = (
                            f"protected rarity {low_rar}"
                            if is_protected_tier
                            else ("protected core gear" if is_protected_gear else "not on Storage junk allowlist")
                        )
                        _say(
                            self,
                            "INSPECT",
                            f"Storage @({sx},{sy}) -> {tip.name} ({low_rar}, {tip.category}) -> KEEP ({keep_why})",
                            level="muted",
                        )
                        skipped.append((sx, sy))
                        attempts += 1
                        continue
                    _say(
                        self,
                        "SELL",
                        f"Storage @({sx},{sy}) -> {tip.name} ({low_rar}) -> SELLING verified Storage clutter",
                        meta={"name": tip.name, "rarity": low_rar, "xy": [sx, sy]},
                    )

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
                    _say(
                        self,
                        "SELL",
                        f"Confirmed sold {inspected_name} from Storage (gold {before_gold}g -> {after_gold}g)",
                        level="ok",
                        meta={"name": inspected_name, "gold_after": after_gold},
                    )
                    sold += 1
                else:
                    _say(
                        self,
                        "SELL",
                        f"Sell drag of {inspected_name} from Storage did not register — skipping",
                        level="warn",
                    )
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
        _say(self, "ACTION", f"Storage drawer open — tapping close @({close_btn[0]},{close_btn[1]})")
        self._controller.click(*close_btn)
        executed_ops.append({"kind": "close_storage_drawer"})
        time.sleep(0.45)
        return self._controller.screencap()

    def _dismiss_dimmed_modal_if_open(
        self,
        last_frame: Any,
        executed_ops: list[dict[str, Any]],
    ) -> Any:
        """Dismiss any Android ANR dialog (PM-057) or dimmed popup/craft-recipe modal cleanly."""
        if self._settle_delay_s <= 0 or last_frame is None:
            return last_frame
        # PM-057: Check <0.2ms Android system ANR white-card overlay first so mid-shop ANR dialogs
        # tap "Wait" immediately instead of dropping every slot tooltip or risking "Close app".
        anr_hit = detect_android_anr_dismiss_point(
            last_frame, getattr(self._recognizer, "ocr_fn", None)
        )
        if anr_hit is not None:
            ax, ay, alabel = anr_hit
            _say(
                self,
                "ALERT",
                f"Android ANR dialog open mid-shop — tapping '{alabel}' @({ax},{ay})",
                level="warn",
            )
            self._controller.click(ax, ay)
            executed_ops.append({"kind": "dismiss_android_anr", "button": alabel})
            time.sleep(0.60)
            refreshed_anr = self._controller.screencap()
            if refreshed_anr is not None:
                last_frame = refreshed_anr
        if not _is_dimmed_modal_open(last_frame):
            return last_frame
        fh, fw = int(last_frame.shape[0]), int(last_frame.shape[1])
        # First tap safe dimmed left margin; if modal remains open, tap its top-right X button.
        _say(self, "ACTION", "Dimmed modal open — tapping safe left margin to dismiss")
        self._controller.click(int(fw * 0.05), int(fh * 0.22))
        executed_ops.append({"kind": "dismiss_dimmed_modal"})
        time.sleep(0.22)
        refreshed = self._controller.screencap()
        # Opus R9 W4: Only tap the craft-recipe modal X button on genuinely dark craft modals
        # (< 65.0); never tap the X coordinate on a 65-82 tooltip scrim!
        if _is_dimmed_modal_open(refreshed, max_mean=65.0):
            _say(self, "ACTION", "Modal still open — tapping top-right X to dismiss")
            s_cal = self._calibration.scale_to(fh, fw)
            modal_x = s_cal.board_grid.x + int(s_cal.board_grid.width * 0.785)
            self._controller.click(modal_x, int(fh * 0.298))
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
            if (len(gate_blobs) >= 1 and len(gate_empty) >= 1) or has_fittable_bag:
                has_combat_blobs = any(not b["is_likely_bag"] for b in gate_blobs)
                gate_budget_s = min(30.0, max(14.0, len(gate_blobs) * 4.5))
                _say(
                    self,
                    "RESCUE",
                    f"Pre-Fight Storage Gate: rescuing {len(gate_blobs)} Storage blob(s) into {len(gate_empty)} empty cell(s) (budget={gate_budget_s:.0f}s)",
                )
                # When >=4 empty cells already exist alongside stranded combat items, seat combat
                # items FIRST so an unsnappable Storage bag blob can never starve the board pre-Fight.
                last_frame, current_state = self._rescue_storage_sweep(
                    last_frame,
                    current_state,
                    cal,
                    dy_off,
                    executed_ops,
                    deadline_ts=time.monotonic() + gate_budget_s,
                    skip_bags=(len(gate_empty) >= 4 and has_combat_blobs),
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
            _say(
                self,
                "ACTION",
                f"Tapping Fight! @({fight_btn[0]},{fight_btn[1]}) · gold={current_state.gold}g · storage={prefight_storage_blobs} blob(s)",
                meta={"gold": current_state.gold, "storage_blobs": prefight_storage_blobs},
            )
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
                    _say(self, "ACTION", "Still on SHOP after Fight! — retrying Fight! tap", level="warn")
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
            # Crop to the center modal band on live full-res frames so confirmation OCR skips
            # the rest of the screen while keeping exact full-frame coordinates via offset_xy.
            if pfh >= 480 and type(self._recognizer.ocr_fn).__name__ == "RapidOcrEngine":
                y0_p = int(pfh * 0.25)
                y1_p = int(pfh * 0.68)
                p_boxes = p_detect(post_fight[y0_p:y1_p, :], offset_xy=(0, y0_p))
            else:
                p_boxes = p_detect(post_fight)
            p_joined = " ".join(b.text.lower() for b in p_boxes)
            if "don't show" in p_joined or "gold unspent" in p_joined:
                chk_x = p_cal.board_grid.x + int(p_cal.board_grid.width * 0.854)
                self._controller.click(chk_x, int(pfh * 0.538))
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
            _say(
                self,
                "ACTION",
                f"Confirming post-Fight popup -> tapping Fight! @({pbtn[0]},{pbtn[1]})",
            )
            self._controller.click(*pbtn)
            executed_ops.append({"kind": "popup_fight"})

