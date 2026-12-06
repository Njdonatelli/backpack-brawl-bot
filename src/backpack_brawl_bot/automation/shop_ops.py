"""Shop utility actions: weak-item purging, Banishing Stone, offer locking, and Crafting Hammer."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

from backpack_brawl_bot.automation.board_geometry import (
    _board_candidate_targets,
    _button_center,
    _cell_center,
    _drag_offset_y,
    _find_empty_unlocked_cells,
    _sell_drop_xy,
)
from backpack_brawl_bot.automation.storage_vision import is_crafting_hammer_ready
from backpack_brawl_bot.models import Coord, GameState, ScreenState
from backpack_brawl_bot.solver.board_ev import best_swap_for_offer
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.solver.hero_strategy import score_hero_boon
from backpack_brawl_bot.state import TrackedItem
from backpack_brawl_bot.vision import CalibrationConfig
from backpack_brawl_bot.vision.tooltip import parse_tooltip_texts

_BANISH_RARITY_RANK: dict[str, int] = {
    "mythic": 4,
    "legendary": 3,
    "epic": 2,
    "rare": 1,
    "uncommon": 0,
    "common": 0,
}

# Max Banishing Stone gold cost worth paying to permanently thin each rarity pool.
# Commons/Uncommons are skipped (0g) when rarity is known so cheap stones stay available
# for tighter Rare/Epic/Legendary/Mythic pools.
_BANISH_MAX_COST_BY_RARITY: dict[str, int] = {
    "mythic": 5,
    "legendary": 5,
    "epic": 3,
    "rare": 2,
    "uncommon": 0,
    "common": 0,
}


def banish_rarity_rank(rarity: str | None) -> int:
    """Return strategic banish priority rank (Mythic=4 .. Rare=1, Common/Uncommon=0)."""
    return _BANISH_RARITY_RANK.get((rarity or "").strip().lower(), 0)


def banish_max_cost_for_rarity(rarity: str | None) -> int:
    """Return the maximum Banishing Stone cost justified for thinning `rarity`'s pool."""
    return _BANISH_MAX_COST_BY_RARITY.get((rarity or "").strip().lower(), 0)


class ShopOpsMixin:
    """Mixin supplying weak-cell selling, Banishing Stone, offer locking, and Crafting Hammer."""

    def _handle_preturn_relic_or_boon(
        self,
        last_frame: Any,
        current_state: GameState,
        cal: CalibrationConfig,
        weapons_bought: int,
        executed_ops: list[dict[str, Any]],
        recognize_fn: Any,
    ) -> tuple[Any, GameState, int]:
        """Handle in-shop Boon / Relic / Unique choice modal before starting normal shopping."""
        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        if last_frame is None or detect_boxes is None:
            return last_frame, current_state, weapons_bought

        fh_top = int(last_frame.shape[0] * 0.5)
        fw_f, fh_f = int(last_frame.shape[1]), int(last_frame.shape[0])
        top_boxes = detect_boxes(last_frame[:fh_top, :])
        top_joined = " ".join(b.text.lower() for b in top_boxes)

        if "relic" in top_joined or "unique" in top_joined:
            is_unique_modal = "unique" in top_joined
            # Verified 8.0.1i slot coordinates: 4 Relics at x=(0.245, 0.415, 0.580, 0.745),
            # 3 Uniques at x=(0.33, 0.50, 0.67), icon center at y=0.345.
            inspect_slots = (0.33, 0.50, 0.67) if is_unique_modal else (0.245, 0.415, 0.580, 0.745)
            icon_y = int(fh_f * 0.345)
            dismiss_xy = (int(fw_f * 0.05), int(fh_f * 0.22))

            def _inspect_modal_choices() -> list[tuple[float, float, str]]:
                """Tap each unlabeled Relic/Unique icon to read its tooltip & rank for our hero."""
                scored_choices: list[tuple[float, float, str]] = []
                if self._settle_delay_s <= 0:
                    return scored_choices
                for xf in inspect_slots:
                    self._controller.click(int(fw_f * xf), icon_y)
                    self._sleep(0.28)
                    tip_frame = self._controller.screencap()
                    th, tw = int(tip_frame.shape[0]), int(tip_frame.shape[1])
                    tip_crop = tip_frame[int(th * 0.36) : int(th * 0.86), int(tw * 0.06) : int(tw * 0.94)]
                    tip_boxes = detect_boxes(tip_crop)
                    tip_texts = [b.text for b in tip_boxes]
                    tip = parse_tooltip_texts(tip_texts)
                    full_txt = " ".join(tip_texts)
                    boon_sc = score_hero_boon(self._hero, full_txt) if full_txt else 0.0
                    # Bonus when the inspected tooltip resolves to a known hero-aligned catalog item.
                    name_clean = tip.name.strip() if tip.name and tip.name.lower() != "unknown" else ""
                    if name_clean and self._hero.lower() in full_txt.lower():
                        boon_sc += 2.0
                    scored_choices.append((round(boon_sc, 2), xf, name_clean))
                    self._controller.click(*dismiss_xy)
                    self._sleep(0.18)
                scored_choices.sort(key=lambda item: item[0], reverse=True)
                return scored_choices

            inspected = _inspect_modal_choices()

            # Evaluate inspected Relic offerings BEFORE deciding whether to reroll once (never blind-reroll
            # on blank "Choose a Relic" header text, and never click gem-priced buttons).
            if self._settle_delay_s > 0 and not is_unique_modal:
                reroll_btn = next(
                    (
                        b
                        for b in top_boxes
                        if "reroll" in b.text.strip().lower()
                        and "$" not in b.text
                        and "gem" not in b.text.lower()
                    ),
                    None,
                )
                best_inspected_score = inspected[0][0] if inspected else score_hero_boon(self._hero, top_joined)
                if reroll_btn is not None and inspected and best_inspected_score < 3.5:
                    self._controller.click(int(reroll_btn.cx), int(reroll_btn.cy))
                    executed_ops.append(
                        {"kind": "reroll_relic", "prev_score": round(best_inspected_score, 2)}
                    )
                    self._sleep(0.75)
                    last_frame = self._controller.screencap()
                    top_boxes = detect_boxes(last_frame[:fh_top, :])
                    top_joined = " ".join(b.text.lower() for b in top_boxes)
                    inspected = _inspect_modal_choices()

            chosen_name_by_x: dict[float, str] = {xf: nm for _sc, xf, nm in inspected if nm}
            ordered_x: list[float] = [xf for _sc, xf, _nm in inspected]
            fallback_x = (
                (0.50, 0.67, 0.33, 0.745, 0.415, 0.245, 0.580)
                if is_unique_modal
                else (0.745, 0.415, 0.245, 0.580, 0.50, 0.67, 0.33)
            )
            for xf in fallback_x:
                if xf not in ordered_x:
                    ordered_x.append(xf)

            for r_try, x_frac in enumerate(ordered_x):
                occ_r = (
                    self._recognizer.detect_occupied_cells(
                        last_frame, current_state.grid.unlocked_mask
                    )
                    if hasattr(self._recognizer, "detect_occupied_cells")
                    else set()
                )
                empty_r = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_r)
                if empty_r and r_try < 2:
                    dx_r, dy_r = _board_candidate_targets(
                        cal,
                        current_state.grid.unlocked_mask,
                        empty_r,
                        is_2x2=False,
                        is_1x1=True,
                    )[0]
                    drop_x, drop_y = dx_r, min(fh_f - 110, dy_r + _drag_offset_y(cal, 1))
                else:
                    drop_x, drop_y = int(fw_f * 0.50), int(fh_f * 0.90)
                self._controller.drag(
                    int(fw_f * x_frac), icon_y, drop_x, drop_y, duration_ms=300
                )
                picked_label = chosen_name_by_x.get(x_frac, "")
                op_entry: dict[str, Any] = {"kind": "choose_relic", "x_frac": x_frac}
                if picked_label:
                    op_entry["relic_name"] = picked_label
                if inspected:
                    op_entry["candidates"] = [
                        {"name": nm or f"slot@{xf:.2f}", "score": sc} for sc, xf, nm in inspected
                    ]
                executed_ops.append(op_entry)
                if self._settle_delay_s > 0:
                    self._sleep(0.55)
                last_frame = self._controller.screencap()
                chk_joined = " ".join(b.text.lower() for b in detect_boxes(last_frame[:fh_top, :]))
                if "relic" not in chk_joined and "unique" not in chk_joined:
                    if self._tracker is not None:
                        rec_id = (
                            picked_label.lower().replace(" ", "_")
                            if picked_label
                            else f"relic_r{current_state.round_num or 1}"
                        )
                        self._tracker.record_relic(rec_id)
                    refreshed = recognize_fn(self._recognizer, last_frame)
                    if refreshed.screen == ScreenState.SHOP:
                        if self._tracker is not None:
                            current_state, weapons_bought = self._reconcile_tracker_state(
                                refreshed, last_frame
                            )
                        else:
                            current_state = refreshed
                    break
            return last_frame, current_state, weapons_bought

        if any("boon" in b.text.lower() or b.text.strip().lower() == "choose" for b in top_boxes):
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
                    col_txt = " ".join(b.text for b in top_boxes if col_x1 <= b.cx <= col_x2)
                    sc = score_hero_boon(self._hero, col_txt)
                    if sc > best_bscore:
                        best_bscore = sc
                        best_btn = btn_c
                self._controller.click(best_btn.cx, best_btn.cy)
                executed_ops.append({"kind": "choose_boon"})
                if self._tracker is not None:
                    self._tracker.record_boon(f"boon_r{current_state.round_num or 1}")
                if self._settle_delay_s > 0:
                    self._sleep(0.8)
                last_frame = self._controller.screencap()
                refreshed = recognize_fn(self._recognizer, last_frame)
                if refreshed.screen == ScreenState.SHOP:
                    if self._tracker is not None:
                        current_state, weapons_bought = self._reconcile_tracker_state(
                            refreshed, last_frame
                        )
                    else:
                        current_state = refreshed
        return last_frame, current_state, weapons_bought

    def _find_weakest_common_filler(
        self,
        *,
        round_num: int = 1,
        allow_uncommon: bool = False,
        offer_item_id: str | None = None,
        offer_cost: int = 1,
        unlocked_cells: int = 20,
    ) -> TrackedItem | None:
        """Find the weakest filler item on the tracked board safe to sell for an upgrade.

        When `offer_item_id` is supplied, ranks eligible unprotected weak fillers by exact
        marginal swap EV (`board_ev.best_swap_for_offer`), falling back to deterministic
        `(is_junk, rarity, base_power, sell_val)` ordering if no net-positive EV swap exists.
        """
        if self._tracker is None or not self._tracker.placed_items:
            return None
        weapon_cnt = self._tracker.weapon_count(self._catalog)
        board_counts = Counter(ti.item_id for ti in self._tracker.placed_items)
        # Protect at most 1 instance per active recipe ingredient (never lock duplicate copies,
        # and require >= 2 copies on board for self-merge recipes like (tusk, tusk)).
        protected_instance_ids: set[str] = set()
        protected_item_ids: set[str] = set()
        for recipe in self._catalog.recipes.values():
            ing_a, ing_b = recipe.ingredients
            if ing_a == ing_b:
                if board_counts[ing_a] >= 2:
                    protected_item_ids.add(ing_a)
            elif board_counts[ing_a] >= 1 and board_counts[ing_b] >= 1:
                protected_item_ids.add(ing_a)
                protected_item_ids.add(ing_b)
        if round_num < 10:
            seen_prot: set[str] = set()
            for ti in self._tracker.placed_items:
                if ti.item_id in protected_item_ids and ti.item_id not in seen_prot:
                    protected_instance_ids.add(ti.instance_id)
                    seen_prot.add(ti.item_id)

        policy = getattr(self, "_hero_policy", None) or get_hero_policy(getattr(self, "_hero", "ronan"))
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
            is_junk = policy.is_junk_board(low_id.replace("_", " ")) or any(
                k in low_id
                for k in ("rock", "pebble", "coal", "rat", "stick", "hook", "sausage", "torch", "skull")
            )
            candidates.append(
                ((0 if is_junk else 1, 0 if rarity == "common" else 1, base_power, sell_val), ti)
            )
        if not candidates:
            return None
        if offer_item_id and offer_item_id in self._catalog.items:
            eligible_ids = {ti.item_id for _, ti in candidates}
            board_ids = [ti.item_id for ti in self._tracker.placed_items]
            protected_non_eligible = frozenset(set(board_ids) - eligible_ids)
            swap = best_swap_for_offer(
                board_ids,
                offer_item_id,
                self._catalog,
                hero=getattr(self, "_hero", "enoch"),
                gold_cost=max(1, int(offer_cost)),
                round_num=round_num,
                unlocked_cells=unlocked_cells,
                protected_ids=protected_non_eligible,
            )
            if swap is not None and swap.drop_item_id is not None:
                matching = [pair for pair in candidates if pair[1].item_id == swap.drop_item_id]
                if matching:
                    matching.sort(key=lambda pair: pair[0])
                    return matching[0][1]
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
        deadline_ts: float | None = None,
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

        policy = getattr(self, "_hero_policy", None) or get_hero_policy(getattr(self, "_hero", "ronan"))
        tracked_occ: set[Coord] = set()
        protected_tracked_occ: set[Coord] = set()
        if self._tracker is not None:
            for ti in self._tracker.placed_items:
                ti_cells = (
                    ti.occupied_cells(self._catalog)
                    if ti.item_id in self._catalog.items
                    else [ti.origin]
                )
                tracked_occ.update(ti_cells)
                ti_low = f"{ti.item_id} {ti.display_name or ''}"
                if policy.is_protected_board(ti_low):
                    protected_tracked_occ.update(ti_cells)

        empty_set = set(empty_cells or [])
        scanned = already_scanned if already_scanned is not None else set()

        def _adj_empty(c: Coord) -> int:
            return sum(
                1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if Coord(row=c.row + dr, col=c.col + dc) in empty_set
            )

        # Scan occupied cells not yet inspected this turn; skip known protected tracked items
        # first so tooltip taps immediately hit Cacti/Snowballs/Rocks/Starters instead of Boots/Shields.
        unprotected_cands = [
            c for c in occupied if c not in scanned and c not in protected_tracked_occ
        ]
        pool_src = unprotected_cands if unprotected_cands else [c for c in occupied if c not in scanned]
        pool = sorted(
            pool_src,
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
        # Safe empty left wood margin (outside all shop/board tooltips & Craft Recipe icons).
        dismiss_xy = (
            int(cal.resolution.width * 0.05),
            int(cal.resolution.height * 0.22),
        )
        sell_x, sell_y = _sell_drop_xy(cal)
        cell_time_s = max(1.0, float(getattr(self, "_screencap_s", 0.6)) + 0.6)
        target_cells = min(max_inspect, 6) if max_inspect >= 6 else min(max_inspect, 4)
        scan_deadline = time.monotonic() + min(30.0, max(4.5, target_cells * cell_time_s))
        if deadline_ts is not None:
            scan_deadline = min(scan_deadline, deadline_ts)

        for cell in sampled:
            if time.monotonic() >= scan_deadline:
                break
            scanned.add(cell)
            cx, cy = _cell_center(cal, cell)
            self._controller.click(cx, cy)
            self._sleep(0.28)
            tip_frame = self._controller.screencap()
            th, tw = tip_frame.shape[:2]
            overlay = tip_frame[int(th * 0.06) : int(th * 0.56), int(tw * 0.04) : int(tw * 0.96)]
            boxes = detect_boxes(overlay)
            tip = parse_tooltip_texts([b.text for b in boxes])
            self._controller.click(*dismiss_xy)
            self._sleep(0.18)

            low_name = tip.name.lower()
            if tip.is_bag or low_name in ("unknown", ""):
                continue
            if tip.rarity.lower() in ("epic", "legendary", "mythic", "unique"):
                continue
            if policy.is_protected_board(low_name):
                continue
            # Never sell any real weapon (nor the last starter weapon!) during visual room carving.
            # Exception: on Round 8+, plain common "dagger" clutter (not upgraded Vampiric/Poison daggers)
            # and starter "broadsword" (when >=2 stamina weapons exist) may be carved to seat a high-tier carry weapon.
            is_disposable_starter_wpn = policy.is_disposable_starter_weapon(low_name)
            is_disposable_plain_dagger = (
                round_num >= 8
                and low_name.strip() == "dagger"
                and tip.rarity.lower() in ("common", "unknown", "")
            )
            is_disposable_broadsword = (
                round_num >= 9
                and low_name.strip() == "broadsword"
                and self._tracker is not None
                and self._tracker.stamina_weapon_count(self._catalog) >= 2
            )
            # Never sell Ronan's last stamina weapon even if partial tooltip OCR missed category=="weapon"!
            if (
                is_disposable_starter_wpn
                and self._tracker is not None
                and self._tracker.stamina_weapon_count(self._catalog) <= 1
            ):
                continue
            if tip.category == "weapon" and not (
                is_disposable_starter_wpn or is_disposable_plain_dagger or is_disposable_broadsword
            ):
                continue

            is_excess_enoch_pumpkin = (
                getattr(self, "_hero", "ronan") == "enoch"
                and "harvest pumpkin" in low_name
                and self._tracker is not None
                and sum(1 for ti in self._tracker.placed_items if ti.item_id == "harvest_pumpkin") >= 3
            )
            is_known_junk = (
                policy.is_junk_board(low_name)
                or is_excess_enoch_pumpkin
                or is_disposable_plain_dagger
                or is_disposable_broadsword
                or (
                    round_num >= 7
                    and offer_rarity in ("rare", "epic", "legendary", "mythic")
                    and any(w in low_name for w in ("wooden sword", "training blade", "torch", "cactus"))
                )
                or (
                    round_num >= 9
                    and any(
                        w in low_name
                        for w in (
                            "wooden sword",
                            "training blade",
                            "wooden club",
                            "throwing hatchet",
                            "torch",
                            "dagger",
                            "cactus",
                            "whetstone",
                            "treasure chest",
                            "tusk",
                            "leather cloak",
                            "creepy doll",
                            "bronze bar",
                            "seeds",
                            "cherry",
                            "wooden spoon",
                            "wild rose",
                            "witd rose",
                            "coal",
                        )
                    )
                )
                or (
                    round_num >= 10
                    and offer_rarity in ("rare", "epic", "legendary", "mythic")
                    and any(
                        w in low_name
                        for w in (
                            "lucky clover",
                            "quiver",
                            "leather boots",
                            "healing herb",
                            "orange",
                            "fly agaric",
                            "mushroom",
                        )
                    )
                )
            )
            # Strict allowlist: ONLY sell explicitly verified junk/starter names so a partial OCR
            # tooltip read (e.g. "Damage" or "Accuracy" on a Jagged Blade) can NEVER sell real gear!
            if not is_known_junk:
                continue

            before_occ_cnt = len(occupied)
            self._controller.drag(cx, cy, sell_x, sell_y, duration_ms=280)
            self._sleep(0.28)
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
                    # Keep tracker synced so sold starter weapons/clutter stop inflating weapons_count!
                    if self._tracker is not None:
                        sold_inst = next(
                            (
                                ti
                                for ti in self._tracker.placed_items
                                if cell in ti.occupied_cells(self._catalog)
                            ),
                            None,
                        )
                        if sold_inst is None and low_name:
                            sold_id = low_name.replace(" ", "_").replace("'", "_")
                            sold_inst = next(
                                (
                                    ti
                                    for ti in self._tracker.placed_items
                                    if ti.item_id == sold_id
                                    or (ti.display_name or "").lower() == low_name
                                ),
                                None,
                            )
                        if sold_inst is not None:
                            self._tracker.record_sell(
                                instance_id=sold_inst.instance_id, catalog=self._catalog
                            )
                    scanned.discard(cell)
                    return True, after_frame
            else:
                scanned.discard(cell)
                return True, after_frame
        return False, last_frame

    def _try_banish_junk(
        self,
        offer: Any,
        cal: CalibrationConfig,
        gold: int,
        executed_ops: list[dict[str, Any]],
        *,
        rarity: str | None = None,
        item_name: str = "",
    ) -> tuple[bool, int]:
        """Spend a Banishing Stone on an unwanted shop item to thin its rarity pool.

        When `rarity` is provided, skips Common/Uncommon items and cost-gates by rarity tier
        (Rare <= 2g, Epic <= 3g, Legendary/Mythic <= 5g) up to 5 banishes per match.
        """
        banish_cost = 1 + self._banish_uses
        if offer.drag_xy is None or self._banish_uses >= 5:
            return False, 0
        norm_rar = rarity.strip().lower() if rarity is not None else ""
        if rarity is not None:
            max_cost = banish_max_cost_for_rarity(norm_rar)
            if max_cost <= 0 or banish_cost > max_cost:
                return False, 0
            min_reserve = 3 if norm_rar in ("legendary", "mythic") else 4
            if gold < banish_cost + min_reserve:
                return False, 0
        else:
            if self._banish_uses >= 2 or gold < banish_cost + 5:
                return False, 0
        btn = _button_center(cal, "banish")
        if btn is None:
            return False, 0
        self._controller.click(*btn)
        if self._settle_delay_s > 0:
            self._sleep(0.22)
        sx, sy = offer.drag_xy
        vx = int(cal.resolution.width * 0.50)
        vy = int(cal.resolution.height * 0.66)
        self._controller.drag(int(sx), int(sy), vx, vy, duration_ms=300)
        if self._settle_delay_s > 0:
            self._sleep(0.32)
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
                self._sleep(0.25)
                return False, 0
        self._banish_uses += 1
        op_rec: dict[str, Any] = {
            "kind": "banish",
            "slot_index": offer.slot_index,
            "cost": banish_cost,
        }
        if norm_rar:
            op_rec["rarity"] = norm_rar
        if item_name:
            op_rec["name"] = item_name
        executed_ops.append(op_rec)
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
            self._sleep(0.18)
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
                self._sleep(0.15)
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
            self._sleep(0.10)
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
            self._sleep(0.45)
        self._hammer_uses += 1
        executed_ops.append({"kind": "crafting_hammer", "cost": hammer_cost})
        return True, hammer_cost

