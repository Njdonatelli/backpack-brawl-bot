"""Explicit, value-returning turn-phase seams for shop observation, planning, and gestures.

Separates `BackpackShopTurnAction` concerns into three testable phases:
1. `BoardObserver`: builds an immutable `ObservedBoard` snapshot from frame, `GameState`,
   and optional `PersistentBoardTracker`.
2. `ShopPlanner`: 100% pure, deterministic shop-step planner (`plan_step`) with zero ADB/IO
   side effects returning an immutable `PlannedShopStep`.
3. `GestureExecutor`: thin retry-capable adapter around `DeviceController` gestures.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from backpack_brawl_bot.automation.board_geometry import _find_empty_unlocked_cells
from backpack_brawl_bot.automation.controller import DeviceController
from backpack_brawl_bot.automation.shop_ops import (
    banish_max_cost_for_rarity,
    banish_rarity_rank,
)
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.guide_rules import reroll_cost
from backpack_brawl_bot.models.schemas import Coord, GameState, HeroDef, Rotation
from backpack_brawl_bot.state.board_tracker import (
    DEFAULT_COOLDOWN_FALLBACK,
    PersistentBoardTracker,
    TrackedItem,
)

ShopStepAction = Literal["buy", "reroll", "lock", "banish", "fight"]
GestureOpName = Literal["click", "drag", "drag_and_rotate"]

DEFAULT_ENOCH_MAX_REROLLS: int = 1
MAX_BANISHES_PER_MATCH: int = 5
LOCK_MIN_SCORE: float = 18.0
LOCK_MAX_GOLD_GAP: int = 5
BANISH_MAX_SCORE: float = -18.0
TIGHT_BOARD_EMPTY_CELLS: int = 6

_URGENT_BUY_REASON_TAGS: tuple[str, ...] = (
    "bag",
    "need_weapons",
    "need_stamina_weapon",
)


@dataclass(frozen=True)
class ObservedBoard:
    """Immutable snapshot of board occupancy, economy, and stamina state."""

    board_item_ids: tuple[str, ...]
    unlocked_cells: int
    occupied_cells: frozenset[Coord]
    empty_cells: tuple[Coord, ...]
    storage_items: tuple[str, ...]
    gold: int
    round_num: int
    weapons_count: int
    stamina_demand_per_sec: float
    stamina_regen: float

    @property
    def empty_count(self) -> int:
        """Number of currently empty unlocked cells."""
        return len(self.empty_cells)

    @property
    def stamina_ratio(self) -> float:
        """Ratio of stamina demand per second to hero stamina regen."""
        if self.stamina_regen <= 0.0:
            return 0.0
        return round(self.stamina_demand_per_sec / self.stamina_regen, 4)


@dataclass(frozen=True)
class ScoredOffer:
    """Immutable, value-typed scored shop offer consumed by `ShopPlanner`."""

    slot_index: int
    item_id: str
    score: float
    cost: int
    reason: str = ""
    rarity: str = "common"
    is_bag: bool = False
    target_cell: Coord | None = None
    rotation: Rotation = 0
    can_fit: bool = True
    label: str = ""

    @property
    def display_label(self) -> str:
        """Human-readable label falling back to `item_id`."""
        return self.label or self.item_id


@dataclass(frozen=True)
class PlannedShopStep:
    """Immutable shop-turn decision returned by `ShopPlanner.plan_step`."""

    action: ShopStepAction
    slot_index: int | None = None
    item_id: str | None = None
    score: float = 0.0
    reason: str = ""
    target_cell: Coord | None = None
    rotation: Rotation = 0


@dataclass(frozen=True)
class GestureResult:
    """Immutable outcome of a single gesture invocation with retry metadata."""

    ok: bool
    op: GestureOpName
    attempts: int
    detail: str = ""


class BoardObserver:
    """Assembles an immutable `ObservedBoard` from frame, `GameState`, and `tracker`."""

    def __init__(
        self,
        catalog: Catalog,
        recognizer: Any | None = None,
        *,
        hero_def: HeroDef | None = None,
        default_stamina_regen: float = 1.05,
    ) -> None:
        self._catalog = catalog
        self._recognizer = recognizer
        self._hero_def = hero_def
        self._default_stamina_regen = float(default_stamina_regen)

    def observe(
        self,
        frame: Any,
        state: GameState,
        tracker: PersistentBoardTracker | None = None,
        *,
        hero_def: HeroDef | None = None,
        weapons_count_override: int | None = None,
        use_live_unlocked_mask: bool = False,
    ) -> ObservedBoard:
        """Observe board geometry, items, economy, and stamina into an `ObservedBoard`."""
        unlocked_mask = state.grid.unlocked_mask
        if (
            use_live_unlocked_mask
            and frame is not None
            and self._recognizer is not None
            and hasattr(self._recognizer, "detect_unlocked_mask")
        ):
            live_mask = self._recognizer.detect_unlocked_mask(frame)
            live_cnt = sum(1 for row in live_mask for cell in row if cell)
            if live_cnt >= 6:
                unlocked_mask = live_mask

        unlocked_cells = sum(1 for row in unlocked_mask for cell in row if cell)

        occupied: set[Coord]
        if (
            frame is not None
            and self._recognizer is not None
            and hasattr(self._recognizer, "detect_occupied_cells")
        ):
            occupied = set(self._recognizer.detect_occupied_cells(frame, unlocked_mask))
            if tracker is not None:
                for ti in tracker.placed_items:
                    fp = ti.occupied_cells(self._catalog)
                    if any(cell in occupied for cell in fp):
                        occupied.update(fp)
        else:
            occupied = set()
            source_items: Sequence[Any] = (
                tracker.placed_items if tracker is not None else state.grid.placed_items
            )
            for placed in source_items:
                if isinstance(placed, TrackedItem):
                    occupied.update(placed.occupied_cells(self._catalog))
                elif placed.item_id in self._catalog.items:
                    occupied.update(placed.occupied_cells(self._catalog.get_item(placed.item_id)))
                else:
                    occupied.add(placed.origin)

        empty_cells = tuple(_find_empty_unlocked_cells(unlocked_mask, occupied))

        if tracker is not None:
            board_item_ids = tuple(ti.item_id for ti in tracker.placed_items)
            storage_items = tuple(tracker.storage_items)
            weapons_count = (
                int(weapons_count_override)
                if weapons_count_override is not None
                else tracker.stamina_weapon_count(self._catalog)
            )
            stamina_demand = float(tracker.stamina_demand_per_sec(self._catalog))
        else:
            board_item_ids = tuple(p.item_id for p in state.grid.placed_items)
            storage_items = tuple(state.grid.storage_items)
            weapons_count = (
                int(weapons_count_override)
                if weapons_count_override is not None
                else self._count_stamina_weapons(state)
            )
            stamina_demand = self._compute_stamina_demand(state)

        gold = (
            int(state.gold)
            if state.gold is not None
            else (int(tracker.gold) if tracker is not None else 0)
        )
        round_num = (
            int(state.round_num)
            if state.round_num is not None
            else (int(tracker.round_num) if tracker is not None else 1)
        )
        active_hero = hero_def or self._hero_def
        stamina_regen = (
            float(active_hero.stamina_regen)
            if active_hero is not None
            else self._default_stamina_regen
        )

        return ObservedBoard(
            board_item_ids=board_item_ids,
            unlocked_cells=unlocked_cells,
            occupied_cells=frozenset(occupied),
            empty_cells=empty_cells,
            storage_items=storage_items,
            gold=gold,
            round_num=round_num,
            weapons_count=weapons_count,
            stamina_demand_per_sec=stamina_demand,
            stamina_regen=stamina_regen,
        )

    def _count_stamina_weapons(self, state: GameState) -> int:
        count = 0
        for placed in state.grid.placed_items:
            item_def = self._catalog.items.get(placed.item_id)
            if item_def is None:
                continue
            tags = {t.lower() for t in item_def.tags}
            stam = float(getattr(item_def, "stamina_cost", 0.0) or 0.0)
            if "weapon" in tags and stam > 0.0:
                count += 1
        return count

    def _compute_stamina_demand(self, state: GameState) -> float:
        total = 0.0
        for placed in state.grid.placed_items:
            item_def = self._catalog.items.get(placed.item_id)
            if item_def is None:
                continue
            stam = float(getattr(item_def, "stamina_cost", 0.0) or 0.0)
            if stam <= 0.0:
                continue
            cd = float(getattr(item_def, "cooldown", 0.0) or 0.0)
            eff_cd = cd if cd > 0.0 else DEFAULT_COOLDOWN_FALLBACK
            total += stam / eff_cd
        return round(total, 4)


class ShopPlanner:
    """Pure, deterministic shop-turn step planner with zero ADB or I/O side effects."""

    def __init__(
        self,
        *,
        hero: str = "ronan",
        opt_max_rerolls: int = 1,
        lock_min_score: float = LOCK_MIN_SCORE,
        lock_max_gold_gap: int = LOCK_MAX_GOLD_GAP,
        banish_max_score: float = BANISH_MAX_SCORE,
    ) -> None:
        self._hero = hero.strip().lower() or "ronan"
        self._opt_max_rerolls = max(0, int(opt_max_rerolls))
        self._lock_min_score = float(lock_min_score)
        self._lock_max_gold_gap = max(0, int(lock_max_gold_gap))
        self._banish_max_score = float(banish_max_score)

    @property
    def hero(self) -> str:
        """Normalized hero identifier used for threshold defaults."""
        return self._hero

    def is_cramped_late_board(self, observed: ObservedBoard) -> bool:
        """Return True when the board is in late rounds with <= 4 empty unlocked cells."""
        if self._hero == "enoch":
            return observed.round_num >= 8 and observed.empty_count <= 4
        return observed.round_num >= 10 and observed.empty_count <= 4

    def effective_min_buy_score(
        self,
        observed: ObservedBoard,
        *,
        base_min_buy_score: float | None = None,
    ) -> float:
        """Return the minimum buy score threshold, raising it on cramped late boards."""
        cramped = self.is_cramped_late_board(observed)
        if self._hero == "enoch":
            default_floor = 10.0 if cramped else 5.0
            cramped_floor = 10.0
        else:
            default_floor = 12.0 if cramped else 2.5
            cramped_floor = 12.0

        if base_min_buy_score is None:
            return default_floor
        if cramped:
            return max(float(base_min_buy_score), cramped_floor)
        return float(base_min_buy_score)

    def default_max_rerolls(self, observed: ObservedBoard) -> int:
        """Compute hero-aware per-round reroll cap based on current gold."""
        gold = observed.gold
        if self._hero == "enoch":
            if gold >= 5:
                return 4
            if gold >= 4:
                return 3
            return DEFAULT_ENOCH_MAX_REROLLS

        opt_rr = self._opt_max_rerolls
        if gold >= 25:
            return max(opt_rr, 7)
        if gold >= 18:
            return max(opt_rr, 5)
        if gold >= 12:
            return max(opt_rr, 3)
        if gold >= 8:
            return max(opt_rr, 2)
        return max(1, opt_rr)

    def min_reroll_gold(self, observed: ObservedBoard) -> int:
        """Minimum gold required before spending a reroll for this hero and round."""
        if self._hero == "enoch":
            return 3
        return 4 if observed.round_num <= 2 else 6

    @staticmethod
    def buy_sort_key(offer: ScoredOffer, *, empty_count: int) -> tuple[int, float, int, int]:
        """Deterministic buy priority key (tight boards buy bags first, then highest score)."""
        bag_prio = 1 if (offer.is_bag and empty_count < TIGHT_BOARD_EMPTY_CELLS) else 0
        return (bag_prio, offer.score, -offer.cost, -offer.slot_index)

    def qualifies_for_buy(
        self,
        observed: ObservedBoard,
        offer: ScoredOffer,
        *,
        min_buy_score: float | None = None,
    ) -> bool:
        """Return True when `offer` is affordable, fits, and clears buy score thresholds."""
        if offer.cost > observed.gold or not offer.can_fit:
            return False
        threshold = self.effective_min_buy_score(
            observed, base_min_buy_score=min_buy_score
        )
        if offer.score > threshold:
            return True
        if offer.score > 0.0:
            if offer.is_bag:
                return True
            reason_low = offer.reason.lower()
            if any(tag in reason_low for tag in _URGENT_BUY_REASON_TAGS):
                return True
        return False

    def rank_buy_candidates(
        self,
        observed: ObservedBoard,
        scored_offers: Sequence[ScoredOffer],
        *,
        min_buy_score: float | None = None,
    ) -> list[ScoredOffer]:
        """Filter and deterministically rank qualifying buy offers from best to worst."""
        qualifying = [
            offer
            for offer in scored_offers
            if self.qualifies_for_buy(observed, offer, min_buy_score=min_buy_score)
        ]
        qualifying.sort(
            key=lambda offer: self.buy_sort_key(offer, empty_count=observed.empty_count),
            reverse=True,
        )
        return qualifying

    def plan_step(
        self,
        observed: ObservedBoard,
        scored_offers: Sequence[ScoredOffer],
        *,
        min_buy_score: float | None = None,
        rerolls_used: int = 0,
        max_rerolls: int | None = None,
        can_lock: bool = True,
        can_banish: bool = True,
        banish_uses: int = 0,
        turn_banishes: int = 0,
        already_locked_labels: Collection[str] = (),
    ) -> PlannedShopStep:
        """Choose the single highest-priority shop step: buy > lock > banish > reroll > fight."""
        # 1. Buy the highest-priority qualifying affordable offer.
        buy_candidates = self.rank_buy_candidates(
            observed, scored_offers, min_buy_score=min_buy_score
        )
        if buy_candidates:
            best = buy_candidates[0]
            return PlannedShopStep(
                action="buy",
                slot_index=best.slot_index,
                item_id=best.item_id,
                score=best.score,
                reason=best.reason or "buy_best_offer",
                target_cell=best.target_cell,
                rotation=best.rotation,
            )

        # 2. Reserve/Lock a high-value unaffordable offer before rerolling or fighting.
        # High-ELO play locks bags even at 0g when expanding, and locks Mythic/Legendary/
        # craft-finisher/econ spikes (e.g. Cauldron, Wing Clipper) across multi-turn gaps.
        if can_lock:
            locked_norm = {lbl.strip().lower() for lbl in already_locked_labels if lbl.strip()}
            lock_candidates = []
            for offer in scored_offers:
                if offer.cost <= observed.gold:
                    continue
                if (
                    offer.display_label.strip().lower() in locked_norm
                    or offer.item_id.strip().lower() in locked_norm
                ):
                    continue
                norm_rar = offer.rarity.strip().lower()
                r_low = offer.reason.lower()
                is_bag_lock = offer.is_bag and observed.unlocked_cells < 44
                is_major_spike = (
                    norm_rar in ("legendary", "mythic")
                    or "craft" in r_low
                    or "cauldron" in offer.item_id.lower()
                    or "wing_clipper" in offer.item_id.lower()
                )
                max_gap = (
                    99
                    if is_bag_lock
                    else (14 if is_major_spike else self._lock_max_gold_gap)
                )
                min_sc = 1.0 if is_bag_lock else self._lock_min_score
                if offer.cost <= observed.gold + max_gap and offer.score >= min_sc:
                    lock_candidates.append(offer)
            if lock_candidates:
                lock_candidates.sort(
                    key=lambda offer: (1 if offer.is_bag else 0, offer.score, -offer.slot_index),
                    reverse=True,
                )
                best_lock = lock_candidates[0]
                lock_reason = (
                    f"lock_reserve:{best_lock.reason}"
                    if best_lock.reason
                    else "lock_reserve"
                )
                return PlannedShopStep(
                    action="lock",
                    slot_index=best_lock.slot_index,
                    item_id=best_lock.item_id,
                    score=best_lock.score,
                    reason=lock_reason,
                )

        # 3. Banish unwanted Rare+ junk to thin the high-rarity pool before rerolling.
        max_turn_banishes = 2 if observed.gold >= 20 else 1
        if (
            can_banish
            and banish_uses < MAX_BANISHES_PER_MATCH
            and turn_banishes < max_turn_banishes
        ):
            stone_cost = 1 + max(0, int(banish_uses))
            banish_candidates: list[tuple[int, float, int, ScoredOffer, str]] = []
            for offer in scored_offers:
                is_obsolete_bag = (
                    offer.is_bag
                    and observed.round_num >= 8
                    and observed.unlocked_cells >= 36
                    and "leather" in offer.item_id.lower()
                    and offer.score <= -8.0
                )
                if not is_obsolete_bag and offer.score > self._banish_max_score:
                    continue
                if offer.is_bag and not is_obsolete_bag:
                    continue
                norm_rar = offer.rarity.strip().lower()
                rank = 1 if is_obsolete_bag else banish_rarity_rank(norm_rar)
                if rank <= 0:
                    continue
                if turn_banishes >= 1 and rank < 2:
                    continue
                max_cost = 2 if is_obsolete_bag else banish_max_cost_for_rarity(norm_rar)
                if max_cost <= 0 or stone_cost > max_cost:
                    continue
                min_reserve = 3 if norm_rar in ("legendary", "mythic") else 4
                if observed.gold < stone_cost + min_reserve:
                    continue
                banish_candidates.append(
                    (rank, -offer.score, -offer.slot_index, offer, norm_rar)
                )
            if banish_candidates:
                banish_candidates.sort(key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True)
                _, _, _, best_banish, norm_rar = banish_candidates[0]
                banish_reason = (
                    f"banish_{norm_rar}:{best_banish.reason}"
                    if best_banish.reason
                    else f"banish_{norm_rar}"
                )
                return PlannedShopStep(
                    action="banish",
                    slot_index=best_banish.slot_index,
                    item_id=best_banish.item_id,
                    score=best_banish.score,
                    reason=banish_reason,
                )

        # 4. Reroll if budget, gold floor, and reroll cost allow (discount EV when slots are locked).
        eff_max_rerolls = (
            self.default_max_rerolls(observed)
            if max_rerolls is None
            else max(0, int(max_rerolls))
        )
        locked_cnt = len(already_locked_labels)
        rr_cost = reroll_cost(rerolls_used + 1)
        min_gold = self.min_reroll_gold(observed) + (2 * locked_cnt if locked_cnt > 0 else 0)
        if (
            rerolls_used < eff_max_rerolls
            and locked_cnt < 3
            and observed.gold >= min_gold
            and observed.gold >= rr_cost
        ):
            return PlannedShopStep(
                action="reroll",
                score=0.0,
                reason=f"reroll_{rerolls_used + 1}_of_{eff_max_rerolls}(cost={rr_cost}g)",
            )

        # 5. End shop phase and enter Fight!.
        end_reason = (
            "rerolls_exhausted"
            if rerolls_used >= eff_max_rerolls
            else "low_gold_for_reroll"
        )
        return PlannedShopStep(action="fight", score=0.0, reason=end_reason)


class GestureExecutor:
    """Clean retry-capable adapter over `DeviceController` click/drag/drag_and_rotate."""

    def __init__(
        self,
        controller: DeviceController,
        *,
        max_retries: int = 1,
        retry_delay_s: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        self._controller = controller
        self._max_retries = int(max_retries)
        self._retry_delay_s = max(0.0, float(retry_delay_s))
        self._sleep_fn = sleep_fn
        self._history: list[GestureResult] = []

    @property
    def controller(self) -> DeviceController:
        """Return the underlying `DeviceController`."""
        return self._controller

    @property
    def history(self) -> tuple[GestureResult, ...]:
        """Immutable tuple of recorded gesture outcomes."""
        return tuple(self._history)

    def _run_with_retries(
        self,
        op: GestureOpName,
        fn: Callable[[], bool],
        *,
        max_retries: int | None = None,
    ) -> GestureResult:
        retries = self._max_retries if max_retries is None else max(0, int(max_retries))
        total_attempts = 1 + retries
        last_error = ""
        for attempt in range(1, total_attempts + 1):
            try:
                succeeded = bool(fn())
            except (OSError, RuntimeError, TimeoutError) as exc:
                succeeded = False
                last_error = str(exc)
            if succeeded:
                result = GestureResult(ok=True, op=op, attempts=attempt, detail="ok")
                self._history.append(result)
                return result
            if attempt < total_attempts and self._retry_delay_s > 0.0:
                self._sleep_fn(self._retry_delay_s)

        result = GestureResult(
            ok=False,
            op=op,
            attempts=total_attempts,
            detail=last_error or "controller_returned_false",
        )
        self._history.append(result)
        return result

    def click(
        self,
        x: int,
        y: int,
        *,
        max_retries: int | None = None,
    ) -> GestureResult:
        """Tap at `(x, y)` with bounded retry semantics."""
        ix, iy = int(x), int(y)
        return self._run_with_retries(
            "click",
            lambda: self._controller.click(ix, iy),
            max_retries=max_retries,
        )

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 450,
        max_retries: int | None = None,
    ) -> GestureResult:
        """Drag from `(x1, y1)` to `(x2, y2)` with bounded retry semantics."""
        ix1, iy1, ix2, iy2, dur = int(x1), int(y1), int(x2), int(y2), int(duration_ms)
        return self._run_with_retries(
            "drag",
            lambda: self._controller.drag(ix1, iy1, ix2, iy2, duration_ms=dur),
            max_retries=max_retries,
        )

    def drag_and_rotate(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        rotation_steps: int,
        *,
        tap_x: int = 800,
        tap_y: int = 1200,
        duration_ms: int = 450,
        max_retries: int | None = None,
    ) -> GestureResult:
        """Drag and rotate by `rotation_steps` quarter-turns with bounded retry semantics."""
        steps = int(rotation_steps) % 4
        if steps == 0:
            return self.drag(
                x1,
                y1,
                x2,
                y2,
                duration_ms=duration_ms,
                max_retries=max_retries,
            )
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
        itx, ity, dur = int(tap_x), int(tap_y), int(duration_ms)
        return self._run_with_retries(
            "drag_and_rotate",
            lambda: self._controller.drag_and_rotate(
                ix1,
                iy1,
                ix2,
                iy2,
                steps,
                tap_x=itx,
                tap_y=ity,
                duration_ms=dur,
            ),
            max_retries=max_retries,
        )

    def screencap(self) -> Any:
        """Capture a screenshot via the wrapped `DeviceController`."""
        return self._controller.screencap()


__all__ = [
    "BANISH_MAX_SCORE",
    "DEFAULT_ENOCH_MAX_REROLLS",
    "LOCK_MAX_GOLD_GAP",
    "LOCK_MIN_SCORE",
    "MAX_BANISHES_PER_MATCH",
    "TIGHT_BOARD_EMPTY_CELLS",
    "BoardObserver",
    "GestureExecutor",
    "GestureOpName",
    "GestureResult",
    "ObservedBoard",
    "PlannedShopStep",
    "ScoredOffer",
    "ShopPlanner",
    "ShopStepAction",
]
