"""MaaFramework CustomRecognition and CustomAction implementations."""

from __future__ import annotations

import inspect
import json
import os
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from maa.context import Context
from maa.custom_action import CustomAction
from maa.custom_recognition import CustomRecognition

from backpack_brawl_bot.automation.bag_ops import BagOpsMixin
from backpack_brawl_bot.automation.board_geometry import (
    _RONAN_CRAFT_PARTNERS,
    _bag_candidate_targets,
    _bag_min_dims,
    _best_generic_target_xy,
    _board_candidate_targets,
    _button_center,
    _cell_center,
    _diff_newly_unlocked,
    _drag_offset_y,
    _find_bag_target_xy,
    _find_empty_unlocked_cells,
    _find_item_origin,
    _footprint_center,
    _has_contiguous_pocket,
    _has_placement_room,
    _item_row_span,
    _live_footprint_item_def,
    _rotate_tap_xy,
    _sell_drop_xy,
    _shop_center,
    _storage_center,
    _verified_occupied_cells,
)
from backpack_brawl_bot.automation.controller import DeviceController
from backpack_brawl_bot.automation.shop_ops import ShopOpsMixin
from backpack_brawl_bot.automation.storage_ops import (
    FAILSAFE_PERSISTENT_JAM_BLOBS,
    StorageOpsMixin,
    assess_critical_storage_failsafe,
)
from backpack_brawl_bot.automation.storage_vision import (
    _find_storage_item_blobs,
    _is_dimmed_modal_open,
    _is_storage_drawer_open,
    _safe_live_cpsat_slice,
    is_crafting_hammer_ready,
)
from backpack_brawl_bot.automation.thought_feed import ThoughtFeed
from backpack_brawl_bot.automation.turn_phases import (
    BoardObserver,
    GestureExecutor,
    ObservedBoard,
    PlannedShopStep,
    ScoredOffer,
    ShopPlanner,
)
from backpack_brawl_bot.automation.upgrade_swap import UpgradeSwapMixin
from backpack_brawl_bot.models import (
    Catalog,
    Coord,
    GameState,
    GridState,
    HeroDef,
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
    PlacementSolver,
    ShopAction,
    ShopPolicy,
    build_move_plan,
    compute_board_stats,
    plan_bag_reconfiguration,
)
from backpack_brawl_bot.solver.enoch_strategy import (
    ENOCH_ENABLE_SELL_WEAK,
    ENOCH_STAMINA_OVERDRAFT_PENALTY,
)
from backpack_brawl_bot.solver.hero_policy import HeroItemPolicy, get_hero_policy
from backpack_brawl_bot.solver.hero_strategy import get_hero_profile, score_hero_offer
from backpack_brawl_bot.solver.macro_director import (
    MacroDirective,
    MacroDirector,
    priority_score_bonus,
)
from backpack_brawl_bot.solver.synergy import get_dynamic_craft_partners, score_craft_path
from backpack_brawl_bot.state import PersistentBoardTracker
from backpack_brawl_bot.state.board_tracker import live_mask_has_center
from backpack_brawl_bot.vision import BoardRecognizer, CalibrationConfig
from backpack_brawl_bot.vision.board_matcher import BoardItemRecognizer
from backpack_brawl_bot.vision.dinov2_item_matcher import (
    DEFAULT_DINOV2_FP16,
    DEFAULT_DINOV2_INT8,
    DEFAULT_INDEX_NPZ,
    Dinov2ItemMatcher,
)
from backpack_brawl_bot.vision.obb_detector import ObbDetector
from backpack_brawl_bot.vision.shop_matcher import ShopMatcher
from backpack_brawl_bot.vision.tooltip import (
    ItemTooltip,
    inspect_shop_offer_tooltip,
    load_tooltip_cache,
)

__all__ = [
    "_RONAN_CRAFT_PARTNERS",
    "BackpackShopTurnAction",
    "BackpackStateRecognition",
    "BoardObserver",
    "GestureExecutor",
    "ObservedBoard",
    "PlannedShopStep",
    "ScoredOffer",
    "ShopPlanner",
    "_bag_candidate_targets",
    "_bag_min_dims",
    "_board_candidate_targets",
    "_cell_center",
    "_find_storage_item_blobs",
    "_footprint_center",
    "_has_contiguous_pocket",
    "_is_dimmed_modal_open",
    "_is_storage_drawer_open",
    "_safe_live_cpsat_slice",
    "is_crafting_hammer_ready",
]


def _recognize_game_state(
    recognizer: BoardRecognizer,
    image: Any,
    *,
    skip_grid_templates: bool = False,
    gold_only_hud: bool = False,
    previous_state: GameState | None = None,
) -> GameState:
    """Assemble a full GameState from BoardRecognizer sub-parsers."""
    screen, _ = recognizer.classify_screen(image)
    is_real_rec = type(recognizer) is BoardRecognizer
    if is_real_rec and gold_only_hud and previous_state is not None:
        hud = recognizer.parse_hud(
            image,
            gold_only=True,
            previous_hud={
                "round": previous_state.round_num,
                "lives": previous_state.lives,
                "trophies": previous_state.trophies,
            },
        )
    else:
        hud = recognizer.parse_hud(image)
    grid = (
        recognizer.parse_grid(image, skip_item_templates=skip_grid_templates)
        if is_real_rec and skip_grid_templates
        else recognizer.parse_grid(image)
    )
    return GameState(
        screen=screen,
        round_num=hud.get("round"),
        gold=hud.get("gold"),
        lives=hud.get("lives"),
        trophies=hud.get("trophies"),
        grid=grid,
        shop_offers=recognizer.parse_shop(image),
    )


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


# Live shop turn ceiling and step cap (Nick, 2026-12-10). The runner's round watchdog
# is sized from SHOP_TURN_MAX_S, so change them together.
SHOP_TURN_MAX_S = 600.0
SHOP_TURN_MAX_STEPS = 40
# Live turns reroll up to this many times so the 600 s budget gets used. Cost is
# 1g each for rerolls 1-5 and 2g for 6-10 (15g for all 10); the planner's gold floor
# (4g in rounds 1-2, 6g later) still stops rerolls first when gold runs low.
SHOP_LIVE_MAX_REROLLS = 10


def _load_live_optimized_strategy(hero: str, rank: str) -> dict[str, Any]:
    """Load `data/optimized_strategies.json` ONLY when explicitly opted in via env var.

    Quarantined by default because stale sim-generated overrides slash `target_bag_cells`
    downward across the roster (44->28, 50->34, 52->40, 38->34). Set
    `BBB_USE_OPTIMIZED_STRATEGIES=1` to enable live overrides explicitly.
    """
    if os.environ.get("BBB_USE_OPTIMIZED_STRATEGIES", "").strip().lower() not in (
        "1",
        "true",
        "yes",
    ):
        return {}
    return load_optimized_strategy(hero, rank) or {}


def _cpsat_moves_safe_with_unknown_occ(
    live_moves: list[MoveOp],
    *,
    src_rot_by_cell: dict[tuple[str, Coord], Rotation],
    visual_placed: list[PlacedItem],
    unknown_occ: set[Coord],
    catalog: Catalog,
    unlocked_mask: list[list[bool]],
) -> bool:
    """Fail-closed guard for applying CP-SAT repacks when `2 < len(unknown_occ) <= 4`.

    Every moved item must be positively DINOv2-confirmed on the current frame (`visual_placed`)
    and every source & destination footprint cell must be unlocked and disjoint from `unknown_occ`.
    """
    if not live_moves or not visual_placed:
        return False
    rows = len(unlocked_mask)
    cols = len(unlocked_mask[0]) if rows else 0

    confirmed_footprints: dict[tuple[str, Coord], list[set[Coord]]] = {}
    for vp in visual_placed:
        vdef = catalog.items.get(vp.item_id)
        if vdef is None:
            continue
        vp_cells = set(vp.occupied_cells(vdef))
        confirmed_footprints.setdefault((vp.item_id, vp.origin), []).append(vp_cells)

    for op in live_moves:
        if (
            op.kind != "move_on_board"
            or op.item_id is None
            or op.src_cell is None
            or op.dst_cell is None
        ):
            return False
        mv_def = catalog.items.get(op.item_id)
        if mv_def is None:
            return False
        src_rot: Rotation = src_rot_by_cell.get((op.item_id, op.src_cell), 0)
        dst_rot: Rotation = ((src_rot + op.rotation_steps * 90) % 360)  # type: ignore[assignment]
        src_fp = set(
            PlacedItem(
                instance_id="_s", item_id=mv_def.id, origin=op.src_cell, rotation=src_rot
            ).occupied_cells(mv_def)
        )
        dst_fp = set(
            PlacedItem(
                instance_id="_d", item_id=mv_def.id, origin=op.dst_cell, rotation=dst_rot
            ).occupied_cells(mv_def)
        )
        # Must match a positively DINOv2-confirmed placement at exact origin and footprint.
        if src_fp not in confirmed_footprints.get((op.item_id, op.src_cell), ()):
            return False
        # Both source and destination cells must be disjoint from unknown_occ.
        if (src_fp & unknown_occ) or (dst_fp & unknown_occ):
            return False
        # Destination cells must all be inside unlocked bag cells.
        if not all(
            0 <= c.row < rows and 0 <= c.col < cols and unlocked_mask[c.row][c.col]
            for c in dst_fp
        ):
            return False
    return True


class BackpackShopTurnAction(
    BagOpsMixin, StorageOpsMixin, ShopOpsMixin, UpgradeSwapMixin, CustomAction
):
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
        rank: str = "emerald",
        shop_matcher: ShopMatcher | None = None,
        board_matcher: BoardItemRecognizer | None = None,
        thought_feed: ThoughtFeed | None = None,
        macro_director: MacroDirector | None = None,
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
        self._hero_catalog = catalog.for_hero(self._hero)
        self._hero_policy: HeroItemPolicy = get_hero_policy(self._hero)
        self._rank = rank.lower()
        self._tracker: PersistentBoardTracker | None = tracker
        if hero_def is not None:
            self._hero_def: HeroDef | None = hero_def
        else:
            try:
                self._hero_def = load_heroes().get(self._hero)
            except (FileNotFoundError, OSError, ValueError):
                self._hero_def = None
        self._opt_strategy: dict[str, Any] = _load_live_optimized_strategy(
            self._hero, self._rank
        )
        self._shop_matcher: ShopMatcher | None = (
            shop_matcher
            if shop_matcher is not None
            else (
                ShopMatcher(
                    allowed_ids=set(self._hero_catalog.items),
                    confidence_threshold=0.70,
                )
                if settle_delay_s > 0
                else None
            )
        )
        # Legacy template BoardItemRecognizer is gated off on live runs (settle_delay_s > 0)
        # where DINOv2 + Stage-2 handles visual sync, so only keep an explicitly injected matcher.
        self._board_matcher: BoardItemRecognizer | None = board_matcher
        self._dinov2_matcher: Dinov2ItemMatcher | None = None
        self._obb_detector: ObbDetector | None = None
        self._last_visual_sync: dict[str, Any] = {}
        self._last_visual_placed: list[PlacedItem] = []
        if settle_delay_s > 0 and DEFAULT_INDEX_NPZ.exists() and (
            DEFAULT_DINOV2_FP16.exists() or DEFAULT_DINOV2_INT8.exists()
        ):
            try:
                self._obb_detector = ObbDetector()
                if self._obb_detector.is_available:
                    self._dinov2_matcher = Dinov2ItemMatcher(
                        catalog=self._catalog,
                        rebuild_index=False,
                    )
            except (OSError, RuntimeError, ValueError, ImportError):
                self._dinov2_matcher = None
                self._obb_detector = None
        self._tooltip_cache_path: Path | None = (
            Path("data/tooltip_cache.json") if settle_delay_s > 0 else None
        )
        self._tooltip_cache: dict[str, ItemTooltip] = (
            load_tooltip_cache(self._tooltip_cache_path, catalog=self._catalog)
            if self._tooltip_cache_path is not None
            else {}
        )
        self.last_turn_summary: dict[str, Any] | None = None
        self.last_prefight_frame: Any = None
        self._match_buy_counts: dict[str, int] = {}
        self._turn_sold_ids: set[str] = set()
        self._last_sold_buyback: dict[str, Any] | None = None
        self._hammer_uses: int = 0
        self._banish_uses: int = 0
        self._last_banish_after_gold: int | None = None
        self._locked_item_names: set[str] = set()
        self._relic_rerolled_keys: set[tuple[int, int]] = set()
        self._relic_modal_rerolled_open: int | None = None
        self._last_landed_rotation: Rotation = 0
        self._last_landed_cells: set[Coord] = set()
        self._thought_feed: ThoughtFeed | None = thought_feed
        self._gestures = GestureExecutor(
            self._controller,
            max_retries=1 if settle_delay_s > 0 else 0,
            retry_delay_s=0.15 if settle_delay_s > 0 else 0.0,
            sleep_fn=self._sleep,
        )
        self._board_observer = BoardObserver(
            catalog=self._catalog,
            recognizer=self._recognizer,
            hero_def=self._hero_def,
            default_stamina_regen=1.15 if self._hero == "enoch" else 1.05,
        )
        self._shop_planner = ShopPlanner(
            hero=self._hero,
            opt_max_rerolls=int(self._opt_strategy.get("max_rerolls_per_round", 1)),
        )
        self._macro_director: MacroDirector | None = (
            macro_director
            if macro_director is not None
            else (MacroDirector.from_env(self._catalog) if settle_delay_s > 0 else None)
        )
        self._active_macro_directive: MacroDirective | None = None
        self._last_battle_assessment: dict[str, Any] | None = None
        self._is_random_hero_mode: bool = False
        self._hero_locked_by_exclusive: bool = False
        self._hero_exclusive_votes: dict[str, set[str]] = {}
        self._pending_hero_corrections: list[dict[str, Any]] = []
        self._consecutive_jammed_storage_turns: int = 0
        self._critical_spill_detected: bool = False
        self._critical_spill_occ_drop: int = 0

    def _think(
        self,
        tag: str,
        message: str,
        *,
        level: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Emit a live thought event when a ThoughtFeed is attached."""
        if self._thought_feed is not None:
            self._thought_feed.emit(tag, message, level=level, meta=meta)

    @staticmethod
    def _sleep(seconds: float) -> None:
        time.sleep(seconds)

    @property
    def tracker(self) -> PersistentBoardTracker | None:
        """Return the active persistent board tracker, if any."""
        return self._tracker

    @property
    def board_observer(self) -> BoardObserver:
        """Return the board observation seam used during shop turns."""
        return self._board_observer

    @property
    def shop_planner(self) -> ShopPlanner:
        """Return the pure shop step planner seam."""
        return self._shop_planner

    @property
    def gestures(self) -> GestureExecutor:
        """Return the gesture executor wrapping the underlying controller."""
        return self._gestures

    def set_tracker(self, tracker: PersistentBoardTracker | None) -> None:
        """Attach or reset the persistent board tracker (called at new match start)."""
        self._tracker = tracker
        self._match_buy_counts.clear()
        self._turn_sold_ids.clear()
        self._last_sold_buyback = None
        self._hammer_uses = 0
        self._banish_uses = 0
        self._last_banish_after_gold = None
        self._locked_item_names.clear()
        self._relic_rerolled_keys.clear()
        self._relic_modal_rerolled_open = None
        self._active_macro_directive = None
        self._last_battle_assessment = None
        self._last_visual_sync = {}
        self._last_visual_placed = []
        self._hero_locked_by_exclusive = False
        self._hero_exclusive_votes.clear()
        self._pending_hero_corrections.clear()
        self._consecutive_jammed_storage_turns = 0
        self._critical_spill_detected = False
        self._critical_spill_occ_drop = 0
        if self._macro_director is not None:
            self._macro_director.reset_match()

    @property
    def hero(self) -> str:
        """Return the currently active hero key."""
        return self._hero

    @property
    def hero_locked_by_exclusive(self) -> bool:
        """Return True once a hero-exclusive item has positively confirmed `self._hero`."""
        return self._hero_locked_by_exclusive

    def set_random_hero_mode(
        self,
        enabled: bool,
        *,
        locked_by_exclusive: bool = False,
    ) -> None:
        """Configure whether the current match is in Random Hero mode and exclusive-item lock state."""
        self._is_random_hero_mode = bool(enabled)
        self._hero_locked_by_exclusive = bool(locked_by_exclusive)

    def consume_hero_corrections(self) -> list[dict[str, Any]]:
        """Return and clear any in-place hero self-correction events triggered during the turn."""
        out = list(self._pending_hero_corrections)
        self._pending_hero_corrections.clear()
        return out

    def _strict_exclusive_hero(self, item_id: str | None) -> str | None:
        """Return normalized playable hero key if `item_id` is strictly hero-exclusive in catalog."""
        if not item_id:
            return None
        idef = self._catalog.items.get(item_id)
        if idef is None:
            return None
        if str(idef.rarity).strip().lower() == "relic":
            return None
        raw_h = (idef.hero or "").strip().lower()
        if not raw_h or raw_h in ("shared", "neutral", "all", "none", "random"):
            return None
        return raw_h.replace(" ", "_").replace("-", "_")

    def _hot_switch_hero_in_place(
        self,
        new_hero: str,
        *,
        evidence_items: list[str],
        source: str,
        trigger_item_id: str,
        trigger_label: str | None = None,
    ) -> None:
        """Switch active hero strategy/policy/tracker/feed in-place without wiping match progress."""
        old_hero = self._hero
        norm_new = new_hero.strip().lower().replace(" ", "_").replace("-", "_")
        if not norm_new or norm_new == old_hero:
            self._hero_locked_by_exclusive = True
            return
        self.set_hero(norm_new)
        if self._tracker is not None:
            self._tracker.hero = self._hero
        if self._thought_feed is not None and hasattr(self._thought_feed, "hero"):
            self._thought_feed.hero = self._hero
        self._hero_locked_by_exclusive = True
        cat_trig = self._catalog.items.get(trigger_item_id)
        ev_display = (
            (trigger_label or "").strip()
            or (cat_trig.name if cat_trig is not None else "")
            or trigger_item_id.replace("_", " ").title()
        )
        self._think(
            "SESSION",
            f"Hero self-corrected: {old_hero.title()} -> {self._hero.title()} "
            f"(observed hero-exclusive: {ev_display})",
            level="ok",
            meta={
                "from_hero": old_hero,
                "to_hero": self._hero,
                "evidence": list(evidence_items),
                "source": source,
            },
        )
        self._pending_hero_corrections.append(
            {
                "from_hero": old_hero,
                "to_hero": self._hero,
                "evidence": list(evidence_items),
                "evidence_display": ev_display,
                "source": source,
            }
        )

    def _observe_hero_exclusive_item(
        self,
        item_id: str | None,
        *,
        source: str,
        label: str | None = None,
    ) -> bool:
        """Record hero-exclusive item evidence and hot-switch hero in-place when disproved.

        Returns True when an in-place hero self-correction was performed.
        """
        resolved_id = self._resolve_catalog_item_id(item_id, label or item_id or "")
        obs_hero = self._strict_exclusive_hero(resolved_id)
        if obs_hero is None:
            return False
        votes = self._hero_exclusive_votes.setdefault(obs_hero, set())
        votes.add(resolved_id)
        high_trust = source in ("ocr_tooltip", "unique_modal")
        if obs_hero == self._hero:
            if high_trust or len(votes) >= 2:
                self._hero_locked_by_exclusive = True
            return False
        should_switch = (high_trust and not self._hero_locked_by_exclusive) or (len(votes) >= 2)
        if not should_switch:
            return False
        self._hot_switch_hero_in_place(
            obs_hero,
            evidence_items=sorted(votes),
            source=source,
            trigger_item_id=resolved_id,
            trigger_label=label,
        )
        return True

    def _scan_reward_ops_for_hero_evidence(self, ops: Sequence[dict[str, Any]]) -> bool:
        """Inspect newly recorded Relic/Unique modal ops for hero-exclusive Unique items."""
        switched = False
        for op in ops:
            if not isinstance(op, dict) or op.get("kind") != "choose_relic":
                continue
            r_name = str(op.get("relic_name") or "").strip()
            if r_name and self._observe_hero_exclusive_item(
                None, source="unique_modal", label=r_name
            ):
                switched = True
            cands = op.get("candidates")
            if isinstance(cands, list):
                for cand in cands:
                    if not isinstance(cand, dict):
                        continue
                    c_name = str(cand.get("name") or "").strip()
                    if c_name and self._observe_hero_exclusive_item(
                        None, source="unique_modal", label=c_name
                    ):
                        switched = True
        return switched

    def _handle_preturn_relic_or_boon(
        self, *args: Any, **kwargs: Any
    ) -> tuple[Any, GameState, int]:
        """Wrap Relic/Unique modal handling so observed hero Uniques trigger hero self-correction."""
        executed_ops = kwargs.get("executed_ops")
        if executed_ops is None and len(args) >= 5:
            executed_ops = args[4]
        pre_len = len(executed_ops) if isinstance(executed_ops, list) else 0
        res = super()._handle_preturn_relic_or_boon(*args, **kwargs)
        if isinstance(executed_ops, list):
            self._scan_reward_ops_for_hero_evidence(executed_ops[pre_len:])
        return res

    def set_hero(self, hero: str) -> None:
        """Switch active hero strategy, policy, catalog view, and planner (for Random Hero runs)."""
        norm_hero = hero.strip().lower()
        if not norm_hero or norm_hero == self._hero:
            return
        self._hero = norm_hero
        self._hero_catalog = self._catalog.for_hero(self._hero)
        self._hero_policy = get_hero_policy(self._hero)
        try:
            self._hero_def = load_heroes().get(self._hero)
        except (FileNotFoundError, OSError, ValueError):
            self._hero_def = None
        self._opt_strategy = _load_live_optimized_strategy(self._hero, self._rank)
        if self._shop_matcher is not None and self._settle_delay_s > 0:
            self._shop_matcher = ShopMatcher(
                allowed_ids=set(self._hero_catalog.items),
                confidence_threshold=0.70,
            )
        self._board_observer = BoardObserver(
            catalog=self._catalog,
            recognizer=self._recognizer,
            hero_def=self._hero_def,
            default_stamina_regen=1.15 if self._hero == "enoch" else 1.05,
        )
        self._shop_planner = ShopPlanner(
            hero=self._hero,
            opt_max_rerolls=int(self._opt_strategy.get("max_rerolls_per_round", 1)),
        )

    def record_battle_assessment(self, assessment: dict[str, Any] | None) -> None:
        """Store the latest post-battle diagnostic payload for optional mid-game macro audit."""
        self._last_battle_assessment = dict(assessment) if isinstance(assessment, dict) else None

    def _maybe_run_midgame_macro_audit(self, current_state: GameState) -> MacroDirective | None:
        """Invoke at most 1 post-loss mid-game macro audit per match (round >= 7)."""
        if self._macro_director is None or self._last_battle_assessment is None:
            return None
        round_now = int(current_state.round_num or 1)
        if self._active_macro_directive is not None and self._active_macro_directive.round_num == round_now:
            return None
        board_ids = (
            tuple(ti.item_id for ti in self._tracker.placed_items)
            if self._tracker is not None
            else tuple(p.item_id for p in current_state.grid.placed_items)
        )
        storage_ids = (
            tuple(self._tracker.storage_items)
            if self._tracker is not None
            else tuple(current_state.grid.storage_items)
        )
        directive = self._macro_director.advise_midgame_audit(
            hero=self._hero,
            round_num=int(current_state.round_num or 1),
            gold=int(current_state.gold or 0),
            lives=int(current_state.lives or 5),
            board_item_ids=board_ids,
            storage_item_ids=storage_ids,
            recent_battle=self._last_battle_assessment,
        )
        if directive is not None:
            self._active_macro_directive = directive
            self._think(
                "MACRO",
                f"Mid-game macro audit ({directive.latency_s:.2f}s): sell={list(directive.force_sell_board_ids)}, tags={list(directive.priority_tags[:4])}",
                level="ok",
                meta={
                    "force_sell": list(directive.force_sell_board_ids),
                    "priority_tags": list(directive.priority_tags[:4]),
                },
            )
        return directive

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


    def _record_turn_sell(
        self,
        item_id: str,
        name: str | None = None,
        *,
        cost: int | None = None,
        refund_gold: int | None = None,
        round_num: int | None = None,
    ) -> dict[str, Any] | None:
        """Record an in-turn sale for anti-rebuy and Backpack Brawl's single-slot Buyback memory."""
        raw_id = (item_id or "").strip()
        raw_name = (name or "").strip()
        if not raw_id and not raw_name:
            return None
        resolved_id = self._resolve_catalog_item_id(raw_id or None, raw_name or raw_id)
        if not resolved_id or resolved_id == "item":
            return None
        cat_item = self._catalog.items.get(resolved_id)
        resolved_name = raw_name or (
            cat_item.name if cat_item is not None else resolved_id.replace("_", " ").title()
        )
        if refund_gold is not None and int(refund_gold) > 0:
            eff_refund = int(refund_gold)
        elif cost is not None and int(cost) > 0:
            eff_refund = (int(cost) + 1) // 2
        elif cat_item is not None and int(cat_item.cost) > 0:
            eff_refund = (int(cat_item.cost) + 1) // 2
        elif cat_item is not None and int(cat_item.sell_value) > 0:
            eff_refund = int(cat_item.sell_value)
        else:
            eff_refund = 1
        eff_round = int(
            round_num
            if round_num is not None
            else (getattr(self._tracker, "round_num", None) or 1)
        )
        self._turn_sold_ids.add(resolved_id)
        entry: dict[str, Any] = {
            "item_id": resolved_id,
            "name": resolved_name,
            "refund_gold": eff_refund,
            "round_num": eff_round,
        }
        # Exact Backpack Brawl store-sell-memory rule: only the single most-recently-sold
        # item remains repurchaseable for its exact sale refund until another sell or turn end.
        self._last_sold_buyback = entry
        return entry

    def _is_self_craft_item(self, item_id: str) -> bool:
        """Return True if `item_id` participates in a self-merge recipe (X+X or >=2x X)."""
        key = item_id.strip().lower()
        if not key:
            return False
        for rec in self._catalog.recipes.values():
            if len(rec.ingredients) >= 2 and rec.ingredients[0] == key and rec.ingredients[1] == key:
                return True
        for m_ings, _m_res in getattr(self._catalog, "multi_recipes", ()):
            if sum(1 for ing in m_ings if ing == key) >= 2:
                return True
        return False

    def evaluate_buyback_after_reroll(
        self,
        current_state: GameState,
        *,
        shop_offer_ids: Iterable[tuple[str, int]] | None = None,
        gold: int | None = None,
        execute_drag: bool = False,
    ) -> dict[str, Any] | None:
        """Evaluate whether the single-slot `_last_sold_buyback` item now completes a 1-step craft.

        Logs a structured `[BUYBACK]` thought when a zero-loss profitable buyback opportunity
        appears after a reroll. Live sell-box drag stays fail-closed (`execute_drag` opt-in with
        verified sell-box buyback coordinates required) so the bot never mis-drags.
        """
        del execute_drag  # Fail closed until live 1752x2800 sell-box buyback coords are verified.
        bb = self._last_sold_buyback
        if not isinstance(bb, dict):
            return None
        bb_id = str(bb.get("item_id") or "").strip().lower()
        bb_name = str(bb.get("name") or bb_id)
        refund_gold = int(bb.get("refund_gold") or 0)
        bb_round = bb.get("round_num")
        if not bb_id or refund_gold <= 0:
            return None
        if (
            current_state.round_num is not None
            and bb_round is not None
            and int(current_state.round_num) != int(bb_round)
        ):
            return None

        avail_gold = (
            int(gold)
            if gold is not None
            else (
                int(self._tracker.gold)
                if self._tracker is not None
                else int(current_state.gold if current_state.gold is not None else 0)
            )
        )
        if avail_gold < refund_gold:
            return None

        board_ids = (
            [ti.item_id for ti in self._tracker.placed_items]
            if self._tracker is not None
            else [p.item_id for p in current_state.grid.placed_items]
        )

        # Map each rolled shop offer item_id -> minimum rolled cost.
        rolled_offers: dict[str, int] = {}
        if shop_offer_ids is not None:
            for raw_oid, raw_cost in shop_offer_ids:
                oid = self._resolve_catalog_item_id(str(raw_oid), str(raw_oid)).strip().lower()
                if not oid:
                    continue
                c_val = max(0, int(raw_cost))
                if oid not in rolled_offers or c_val < rolled_offers[oid]:
                    rolled_offers[oid] = c_val
        else:
            for offer in current_state.shop_offers:
                if not offer.item_id:
                    continue
                oid = self._resolve_catalog_item_id(offer.item_id, offer.item_id).strip().lower()
                cat_o = self._catalog.items.get(oid)
                if cat_o is not None and cat_o.is_bag:
                    continue
                c_val = (
                    int(offer.cost)
                    if offer.cost is not None
                    else (int(cat_o.cost) if cat_o is not None else 0)
                )
                if oid not in rolled_offers or c_val < rolled_offers[oid]:
                    rolled_offers[oid] = max(0, c_val)

        best_opp: tuple[float, dict[str, Any]] | None = None

        def _consider(res_id: str, partner_id: str, source: str, partner_cost: int) -> None:
            nonlocal best_opp
            total_needed = refund_gold + partner_cost
            if total_needed > avail_gold:
                return
            res_def = self._catalog.items.get(res_id)
            res_name = res_def.name if res_def is not None else res_id.replace("_", " ").title()
            rank_val = (
                float(res_def.base_power) + float(res_def.cost)
                if res_def is not None
                else 1.0
            )
            opp = {
                "item_id": bb_id,
                "name": bb_name,
                "refund_gold": refund_gold,
                "partner_id": partner_id,
                "partner_source": source,
                "partner_cost": partner_cost,
                "result_id": res_id,
                "result_name": res_name,
                "total_gold_needed": total_needed,
                "executed": False,
            }
            if best_opp is None or rank_val > best_opp[0]:
                best_opp = (rank_val, opp)

        # Delegate craft eligibility to `score_craft_path` so hero restrictions, dead forge-bar
        # merges on non-forge heroes (e.g. Chana iron_bar -> steel_bar), and unused shared results
        # stay consistent with live shop scoring.
        norm_board = [str(bid).strip().lower() for bid in board_ids if bid]
        cpath_board = score_craft_path(bb_id, norm_board, self._catalog, hero=self._hero)
        board_direct_set = set(cpath_board.direct_results)
        for res_id in cpath_board.direct_results:
            partner = next(iter(cpath_board.partner_ids), bb_id)
            _consider(res_id, partner, "board", 0)

        for oid, offer_cost in rolled_offers.items():
            if refund_gold + offer_cost > avail_gold:
                continue
            cpath_offer = score_craft_path(
                bb_id,
                [*norm_board, oid],
                self._catalog,
                hero=self._hero,
            )
            for res_id in cpath_offer.direct_results:
                if res_id not in board_direct_set or oid in cpath_offer.partner_ids:
                    _consider(res_id, oid, "shop_offer", offer_cost)

        if best_opp is None:
            return None
        opp_out = best_opp[1]
        self._think(
            "BUYBACK",
            f"Zero-loss buyback opportunity: {bb_name} ({refund_gold}g) + "
            f"{opp_out['partner_id']} ({opp_out['partner_source']}, {opp_out['partner_cost']}g) "
            f"-> {opp_out['result_name']} (total {opp_out['total_gold_needed']}g <= {avail_gold}g; fail-closed log only)",
            level="info",
            meta=opp_out,
        )
        return opp_out

    def _sell_untracked_weak_board_cell(self, *args: Any, **kwargs: Any) -> tuple[bool, Any]:
        """Wrap board sell-carve so confirmed sells update `_turn_sold_ids` & `_last_sold_buyback`."""
        executed_ops = kwargs.get("executed_ops")
        if executed_ops is None and len(args) >= 7:
            executed_ops = args[6]
        pre_len = len(executed_ops) if isinstance(executed_ops, list) else 0
        sold, frame = super()._sell_untracked_weak_board_cell(*args, **kwargs)
        if sold and isinstance(executed_ops, list):
            round_num = kwargs.get("round_num")
            if round_num is None and len(args) >= 4:
                round_num = args[3]
            for op in executed_ops[pre_len:]:
                if isinstance(op, dict) and op.get("kind") == "sell_visual_weak":
                    self._record_turn_sell(
                        str(op.get("item_id") or op.get("name") or ""),
                        name=str(op.get("name") or "") or None,
                        round_num=int(round_num) if round_num is not None else None,
                    )
        return sold, frame

    def _try_upgrade_swap(self, *args: Any, **kwargs: Any) -> tuple[bool, Any, int]:
        """Wrap upgrade swaps so sold victims update `_turn_sold_ids` & `_last_sold_buyback`."""
        executed_ops = kwargs.get("executed_ops")
        pre_len = len(executed_ops) if isinstance(executed_ops, list) else 0
        swapped, frame, new_gold = super()._try_upgrade_swap(*args, **kwargs)
        if swapped and isinstance(executed_ops, list):
            round_num = kwargs.get("round_num")
            for op in executed_ops[pre_len:]:
                if (
                    isinstance(op, dict)
                    and op.get("kind") == "upgrade_swap_out"
                    and op.get("to") == "sell"
                    and op.get("item_id")
                ):
                    self._record_turn_sell(
                        str(op["item_id"]),
                        round_num=int(round_num) if round_num is not None else None,
                    )
        return swapped, frame, new_gold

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
        anchor_ok = live_mask_has_center(observed.grid.unlocked_mask)
        use_live_mask = self._settle_delay_s > 0 and 10 <= obs_cnt <= 54 and anchor_ok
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
        # Only run legacy template BoardItemRecognizer in offline/dry-run tests: on live runs it
        # falsely matches Leather Armor/Banana/Shields as phantom wooden_sword/fanged_axe, inflating
        # weapons_tracked to 4-5 and locking Ronan out of real carry weapons.
        if (
            self._settle_delay_s <= 0
            and frame is not None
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
        # On live runs, replace disabled legacy template matches with CUDA DINOv2 + Stage-2
        # visual board & storage recognition (<200ms/frame on RTX 3080) reconciled into the tracker.
        visual_authoritative = False
        storage_scanned = False
        if self._settle_delay_s > 0:
            if (
                frame is not None
                and self._dinov2_matcher is not None
                and self._obb_detector is not None
            ):
                cur_round_sync = int(
                    observed.round_num
                    or (self._tracker.round_num if self._tracker is not None else 1)
                    or 1
                )
                unfiltered_board_probe = (
                    self._is_random_hero_mode
                    and not self._hero_locked_by_exclusive
                    and cur_round_sync <= 2
                )
                board_hero_arg: str | None = None if unfiltered_board_probe else self._hero
                vis_placed, vis_storage, vis_meta = self._dinov2_matcher.recognize_board_and_storage(
                    frame,
                    self._calibration,
                    union_mask,
                    self._obb_detector,
                    occupied_cells=occ,
                    hero=board_hero_arg,
                )
                if (
                    not vis_placed
                    and not vis_storage
                    and board_hero_arg is not None
                    and not self._hero_locked_by_exclusive
                    and cur_round_sync <= 2
                ):
                    vis_placed, vis_storage, vis_meta = self._dinov2_matcher.recognize_board_and_storage(
                        frame,
                        self._calibration,
                        union_mask,
                        self._obb_detector,
                        occupied_cells=occ,
                        hero=None,
                    )
                for vp in vis_placed:
                    self._observe_hero_exclusive_item(vp.item_id, source="dinov2_board")
                for vs_id in vis_storage:
                    self._observe_hero_exclusive_item(vs_id, source="dinov2_storage")
                vis_sync_meta = dict(vis_meta)
                vis_sync_meta["board_placements"] = [
                    {
                        "item_id": p.item_id,
                        "origin": [p.origin.row, p.origin.col],
                        "rotation": int(p.rotation),
                    }
                    for p in vis_placed
                ]
                self._last_visual_sync = vis_sync_meta
                self._last_visual_placed = list(vis_placed)
                visual_authoritative = True
                storage_scanned = bool(vis_meta.get("scanned_storage", False))
                observed_grid = GridState(
                    rows=observed_grid.rows,
                    cols=observed_grid.cols,
                    unlocked_mask=observed_grid.unlocked_mask,
                    bag_bonuses=observed_grid.bag_bonuses,
                    placed_items=vis_placed,
                    storage_items=vis_storage,
                )
                self._think(
                    "VISION",
                    f"Visual sync ({vis_meta.get('provider', 'ORT')}): "
                    f"{len(vis_placed)} board + {len(vis_storage)} storage IDs in {vis_meta.get('elapsed_ms', 0.0)}ms",
                    meta=vis_meta,
                )
            else:
                self._last_visual_sync = {}
                self._last_visual_placed = []
                if observed_grid.placed_items:
                    observed_grid = GridState(
                        rows=observed_grid.rows,
                        cols=observed_grid.cols,
                        unlocked_mask=observed_grid.unlocked_mask,
                        bag_bonuses=observed_grid.bag_bonuses,
                        placed_items=[],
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
            visual_authoritative=visual_authoritative,
            storage_scanned=storage_scanned,
            open_floor_cells=(
                self._recognizer.detect_open_floor_cells(frame)
                if self._settle_delay_s > 0
                and frame is not None
                and hasattr(self._recognizer, "detect_open_floor_cells")
                else None
            ),
        )
        merged = self._tracker.to_game_state(
            screen=observed.screen,
            shop_offers=observed.shop_offers,
        )
        return merged, self._tracker.stamina_weapon_count(self._catalog)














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
        bought_slots: set[int] = set()
        slot_tooltips: dict[int, ItemTooltip | None] = {}
        scanned_board_cells: set[Coord] = set()
        self._turn_skipped_storage_xy: list[tuple[int, int]] = []
        self._turn_bounced_bag_xy: list[tuple[int, int, int, int]] = []
        self._turn_sold_ids = set()
        self._last_sold_buyback = None
        board_carve_exhausted = False
        self._upgrade_swaps_this_turn = 0
        self._critical_spill_detected = False
        self._critical_spill_occ_drop = 0
        failsafe_events: list[dict[str, Any]] = []
        pending_post_reroll_buyback_check = False

        # Fast mid-turn refresh helper: round/lives/trophies never change mid-shop, and
        # CUDA DINOv2 supersedes legacy parse_grid templates when loaded.
        def _fast_refresh(frame_in: Any) -> GameState:
            return _recognize_game_state(
                self._recognizer,
                frame_in,
                skip_grid_templates=(self._dinov2_matcher is not None),
                gold_only_hud=(current_state.round_num is not None),
                previous_state=current_state,
            )

        # Dismiss Android ANR dialogs (PM-057), dimmed modals (e.g. Craft Recipe) & expanded Storage drawer at start of turn.
        if last_frame is not None:
            pre_modal_ops = len(executed_ops)
            last_frame = self._dismiss_dimmed_modal_if_open(last_frame, executed_ops)
            if len(executed_ops) > pre_modal_ops:
                refreshed_m = _fast_refresh(last_frame)
                if refreshed_m.screen == ScreenState.SHOP:
                    current_state = refreshed_m
        if last_frame is not None and _is_storage_drawer_open(last_frame):
            last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)
            refreshed_st = _fast_refresh(last_frame)
            if refreshed_st.screen == ScreenState.SHOP:
                current_state = refreshed_st

        # Tooltip-open safety guard: if <6 unlocked cells detected, dismiss stray overlay.
        if last_frame is not None and sum(sum(r) for r in current_state.grid.unlocked_mask) < 6:
            fw_g, fh_g = int(last_frame.shape[1]), int(last_frame.shape[0])
            self._think("ACTION", "Board occluded (<6 unlocked cells visible) — tapping safe margin to dismiss stray tooltip")
            self._controller.click(int(fw_g * 0.05), int(fh_g * 0.22))
            if self._settle_delay_s > 0:
                time.sleep(0.4)
            last_frame = self._controller.screencap()
            refreshed_g = _fast_refresh(last_frame)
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
        last_frame, current_state, weapons_bought = self._handle_preturn_relic_or_boon(
            last_frame, current_state, cal, weapons_bought, executed_ops, _recognize_game_state
        )
        self._maybe_run_midgame_macro_audit(current_state)

        init_gold = current_state.gold if current_state.gold is not None else 0
        # Measure live screencap latency once (cached EMA) so headless SwiftShader (~3.5-4.1s/screencap)
        # scales turn/rescue/purge budgets cleanly instead of timing out after 1 reroll with 36g unspent!
        if self._settle_delay_s > 0:
            _t_sc = time.monotonic()
            _probe = self._controller.screencap()
            _sc_dur = time.monotonic() - _t_sc
            if _probe is not None:
                last_frame = _probe
            prev_ema = float(getattr(self, "_screencap_s", 0.0))
            self._screencap_s = _sc_dur if prev_ema <= 0.0 else (0.5 * prev_ema + 0.5 * _sc_dur)
            # PM-072: Raise latency scale cap 1.6 -> 2.2 so SwiftShader (~11-15s/action) has
            # enough budget to buy & spend 30g+ after snapping bags (still strictly < 360s watchdog).
            self._latency_scale = min(2.2, max(1.0, self._screencap_s / 1.2))
        else:
            self._latency_scale = 1.0
        lat_scale = float(getattr(self, "_latency_scale", 1.0))
        base_budget_s = (
            90.0
            if init_gold >= 30
            else (72.0 if init_gold >= 20 else (62.0 if init_gold >= 12 else 48.0))
        )
        turn_budget_s = base_budget_s * lat_scale
        if self._settle_delay_s > 0:
            # Nick, 2026-12-10: live shop turns may run up to SHOP_TURN_MAX_S so the bot finishes
            # buys, sells, rerolls and repacks instead of cutting off at 48-90 s. The loop still
            # ends early when ShopPlanner says "end shop phase", so short turns stay short.
            turn_budget_s = max(turn_budget_s, SHOP_TURN_MAX_S)
        turn_start_ts = time.monotonic()
        turn_deadline = turn_start_ts + turn_budget_s if self._settle_delay_s > 0 else float("inf")
        rich_grace_used = False
        if self._thought_feed is not None:
            self._thought_feed.set_context(round_num=current_state.round_num or 1)
            unlk_now = sum(sum(r) for r in current_state.grid.unlocked_mask)
            self._think(
                "THINK",
                f"Entered Shop · {init_gold}g · {unlk_now} cells unlocked · {weapons_bought} wpn · budget {turn_budget_s:.0f}s",
                meta={"gold": init_gold, "unlocked_cells": unlk_now, "weapons": weapons_bought, "lat_scale": round(lat_scale, 2)},
            )

        # Hard pre-shop wall-clock budget cap (<=20% of turn budget, floored at 4s*lat_scale
        # and capped at 16s*lat_scale) so pre-shop storage sweeps work on every turn without
        # starving Pass 1 shop scanning or collapsing negative on <20g turns.
        pre_shop_budget = max(4.0 * lat_scale, min(turn_budget_s * 0.20, 16.0 * lat_scale))
        pre_shop_deadline = (
            min(
                turn_deadline - max(25.0, turn_budget_s * 0.72),
                time.monotonic() + pre_shop_budget,
            )
            if self._settle_delay_s > 0
            else float("inf")
        )

        # Critical Storage / Board Spill Failsafe (pre-shop): engage automatically before normal
        # sweeps when Storage is severely jammed or deadlocked across turns so unplaceable bags &
        # overflow clear before Pass 1 shopping.
        storage_sells = 0
        ran_pre_sell = False
        pre_sell_blob_cnt = 0
        if (
            self._settle_delay_s > 0
            and last_frame is not None
            and time.monotonic() < turn_deadline - 35.0
        ):
            fs_pre_blobs = _find_storage_item_blobs(last_frame, cal)
            fs_pre_occ = (
                self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                if hasattr(self._recognizer, "detect_occupied_cells")
                else set()
            )
            fs_pre_empty = len(
                _find_empty_unlocked_cells(current_state.grid.unlocked_mask, fs_pre_occ)
            )
            fs_should, fs_reason = assess_critical_storage_failsafe(
                storage_blob_count=len(fs_pre_blobs),
                empty_cells=fs_pre_empty,
                critical_spill_detected=bool(getattr(self, "_critical_spill_detected", False)),
                consecutive_jammed_turns=int(getattr(self, "_consecutive_jammed_storage_turns", 0)),
                board_occ_drop=int(getattr(self, "_critical_spill_occ_drop", 0)),
                round_num=int(current_state.round_num or 1),
            )
            if fs_should:
                fs_budget_s = min(
                    45.0 * lat_scale,
                    max(20.0, turn_deadline - time.monotonic() - 35.0),
                )
                last_frame, current_state, fs_rep = self._run_critical_storage_failsafe(
                    last_frame,
                    current_state,
                    cal,
                    dy_off,
                    executed_ops,
                    reason=f"pre_shop:{fs_reason}",
                    deadline_ts=time.monotonic() + fs_budget_s,
                )
                failsafe_events.append(fs_rep)
                fs_sold = int(fs_rep.get("sold", 0))
                storage_sells += fs_sold
                sells += fs_sold
                ran_pre_sell = True
                pre_sell_blob_cnt = int(fs_rep.get("blobs_after", len(fs_pre_blobs)))
                if current_state.gold is not None:
                    init_gold = int(current_state.gold)

        # Pre-rescue Storage junk purge (R4+ when >=3 blobs sit in Storage): sell relic-spawned
        # Rocks/Coal/Ore/Feathers/Cacti (and Enoch overflow Harvest Pumpkins) BEFORE rescuing!
        if (
            not ran_pre_sell
            and self._settle_delay_s > 0
            and (current_state.round_num or 1) >= 4
            and last_frame is not None
            and time.monotonic() < pre_shop_deadline
        ):
            pre_st_blobs = _find_storage_item_blobs(last_frame, cal)
            pre_sell_blob_cnt = len(pre_st_blobs)
            # PM-042: Only run pre-shop Storage sell when Storage is actually filling (>=6 blobs)
            # or when gold is tight (<10g); defer small 3-5 blob sells on rich turns to post-shop
            # so Pass 1 + Reroll #1 never time out with unspent gold.
            if pre_sell_blob_cnt >= 6 or (pre_sell_blob_cnt >= 3 and init_gold < 10):
                # PM-031: Scale pre-shop Storage sell budget when Storage is saturated (>=8 blobs)
                # or severely overloaded (>=12 blobs) so high-spawn heroes (e.g. Buzz) drain faster
                # than they spawn without starving Pass 1.
                if pre_sell_blob_cnt >= 12:
                    pre_max_sells = 8
                    pre_sell_dl = min(
                        pre_shop_deadline,
                        max(time.monotonic() + 10.0, turn_deadline - 25.0 * lat_scale),
                        time.monotonic() + 60.0,
                    )
                elif pre_sell_blob_cnt >= 8:
                    pre_max_sells = 5
                    pre_sell_dl = min(
                        pre_shop_deadline,
                        max(time.monotonic() + 8.0, turn_deadline - 25.0 * lat_scale),
                        time.monotonic() + 45.0,
                    )
                elif pre_sell_blob_cnt >= 5:
                    pre_max_sells = 3
                    pre_sell_dl = min(pre_shop_deadline, time.monotonic() + max(18.0, 6.0 * lat_scale))
                else:
                    pre_max_sells = 2
                    pre_sell_dl = min(pre_shop_deadline, time.monotonic() + 4.5 * lat_scale)
                self._think(
                    "THINK",
                    f"Pre-shop Storage sweep: {pre_sell_blob_cnt} blobs in Storage — selling up to {pre_max_sells} clutter item(s) before rescue",
                )
                last_frame, current_state, pre_sells = self._sell_storage_sweep(
                    last_frame,
                    current_state,
                    cal,
                    executed_ops,
                    max_sells=pre_max_sells,
                    deadline_ts=pre_sell_dl,
                )
                ran_pre_sell = True
                storage_sells += pre_sells
                sells += pre_sells
                last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        # Rescue items and bags sitting in Storage before shopping (capped inside pre_shop_deadline).
        pre_rescue_dl = (
            min(pre_shop_deadline, time.monotonic() + 7.0 * lat_scale)
            if self._settle_delay_s > 0
            else None
        )
        if pre_rescue_dl is None or time.monotonic() < pre_rescue_dl:
            last_frame, current_state = self._rescue_storage_sweep(
                last_frame, current_state, cal, dy_off, executed_ops, deadline_ts=pre_rescue_dl
            )
            last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        # Sell leftover Storage clutter when Storage is crowded (>= 5 blobs) OR when a late board
        # is nearly full (<= 2 empty cells) with >= 3 stranded Storage blobs — skipping a redundant
        # second sweep when the pre-rescue sweep already inspected the exact same Storage blobs.
        if (
            self._settle_delay_s > 0
            and (current_state.round_num or 1) >= 2
            and last_frame is not None
            and time.monotonic() < pre_shop_deadline
        ):
            rem_storage_blobs = _find_storage_item_blobs(last_frame, cal)
            init_occ = (
                self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                if hasattr(self._recognizer, "detect_occupied_cells")
                else set()
            )
            init_empty = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, init_occ)
            redundant_second_sell = (
                ran_pre_sell and storage_sells == 0 and len(rem_storage_blobs) == pre_sell_blob_cnt
            )
            if not redundant_second_sell and (
                len(rem_storage_blobs) >= 5
                or (len(rem_storage_blobs) >= 3 and len(init_empty) <= 2)
            ):
                sell_st_dl = min(pre_shop_deadline, time.monotonic() + 4.5 * lat_scale)
                last_frame, current_state, post_sells = self._sell_storage_sweep(
                    last_frame, current_state, cal, executed_ops, deadline_ts=sell_st_dl
                )
                storage_sells += post_sells
                sells += post_sells
                last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

            # Proactive board declutter (bounded strictly by pre_shop_deadline and max_inspect=4
            # so Pass 1 shop offers always get scanned first on high-gold turns).
            cur_round_pre = current_state.round_num or 1
            unlk_pre = sum(sum(r) for r in current_state.grid.unlocked_mask)
            non_bag_storage_pre = [b for b in rem_storage_blobs if not b["is_likely_bag"]]
            if (
                (
                    cur_round_pre >= 5
                    or unlk_pre >= 32
                    or (self._hero == "enoch" and cur_round_pre >= 3 and len(init_empty) <= 3)
                )
                and (
                    init_gold >= 8
                    or weapons_bought == 0
                    or (len(non_bag_storage_pre) >= 1 and len(init_empty) <= 4)
                )
                and (len(init_empty) <= 5 or not _has_contiguous_pocket(init_empty, 2, 2))
                and time.monotonic() < pre_shop_deadline - 2.0
            ):
                cramped_late = (
                    ((cur_round_pre >= 7 or unlk_pre >= 36) and (init_gold >= 12 or len(non_bag_storage_pre) >= 1) and len(init_empty) <= 4)
                    or (weapons_bought == 0 and (cur_round_pre >= 6 or unlk_pre >= 32) and len(init_empty) <= 5)
                )
                purge_dl = min(
                    pre_shop_deadline,
                    time.monotonic() + (8.0 if cramped_late else 6.0) * lat_scale,
                )
                self._think(
                    "THINK",
                    f"Board cramped ({len(init_empty)} empty cells, {init_gold}g, {len(non_bag_storage_pre)} Storage items) — checking weak cells to carve space",
                )
                purged_any = False
                for _purge_i in range(2 if cur_round_pre >= 8 or cramped_late else 1):
                    if time.monotonic() >= purge_dl or (
                        _has_contiguous_pocket(init_empty, 2, 2) and not non_bag_storage_pre
                    ):
                        break
                    sold_p, last_frame = self._sell_untracked_weak_board_cell(
                        last_frame,
                        cal,
                        init_occ,
                        round_num=cur_round_pre,
                        offer_rarity="epic",
                        executed_ops=executed_ops,
                        reason_label="late_rich_board_purge",
                        empty_cells=init_empty,
                        already_scanned=scanned_board_cells,
                        max_inspect=4,
                        deadline_ts=purge_dl,
                    )
                    if not sold_p:
                        break
                    purged_any = True
                    sells += 1
                    if self._tracker is not None:
                        current_state = self._tracker.to_game_state(
                            screen=current_state.screen,
                            shop_offers=current_state.shop_offers,
                        )
                        weapons_bought = self._tracker.stamina_weapon_count(self._catalog)
                    if last_frame is not None and hasattr(self._recognizer, "detect_occupied_cells"):
                        init_occ = self._recognizer.detect_occupied_cells(
                            last_frame, current_state.grid.unlocked_mask
                        )
                        init_empty = _find_empty_unlocked_cells(
                            current_state.grid.unlocked_mask, init_occ
                        )
                if purged_any and non_bag_storage_pre and time.monotonic() < pre_shop_deadline:
                    post_purge_dl = min(pre_shop_deadline, time.monotonic() + 5.0 * lat_scale)
                    last_frame, current_state = self._rescue_storage_sweep(
                        last_frame, current_state, cal, dy_off, executed_ops, deadline_ts=post_purge_dl
                    )
                    last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        # PM-065 + PM-070: Ensure all 5 actionable priced shop_offers (cost & drag_xy present)
        # are populated before Pass 1 so staggered post-Relic/Boon slide-ins (e.g. 4/5 missing
        # the 5th top-right L-Bag) are caught with zero cost when all 5 are already visible.
        cur_priced_pre = sum(
            1 for o in current_state.shop_offers if o.cost is not None and o.drag_xy is not None
        )
        if last_frame is not None and cur_priced_pre < 5:
            if self._settle_delay_s > 0 and type(self._controller).__name__ != "DryRunController":
                fresh_pre = self._controller.screencap()
                if fresh_pre is not None:
                    last_frame = fresh_pre
            refreshed_pre = _fast_refresh(last_frame)
            ref_priced_pre = sum(
                1 for o in refreshed_pre.shop_offers if o.cost is not None and o.drag_xy is not None
            )
            if refreshed_pre.screen == ScreenState.SHOP and ref_priced_pre > cur_priced_pre:
                current_state = current_state.model_copy(update={"shop_offers": refreshed_pre.shop_offers})

        banishes = 0
        repacks_this_turn = 0
        stuck_rerolls = 0
        left_shop_mid_turn = False
        left_shop_screen: str | None = None
        pre_rr_frame: Any = None
        pre_rr_sig: tuple[tuple[int, int | None, str | None], ...] = ()
        announced_skips: set[tuple[int, str]] = set()
        eff_shop_steps = (
            max(self._max_shop_steps, 14)
            if init_gold >= 20
            else (max(self._max_shop_steps, 11) if init_gold >= 12 else self._max_shop_steps)
        )
        if self._settle_delay_s > 0:
            # With a 10-minute budget, time (not a step count) is the limit on live turns.
            eff_shop_steps = max(eff_shop_steps, SHOP_TURN_MAX_STEPS)
        for _ in range(eff_shop_steps):
            if time.monotonic() >= turn_deadline:
                # PM-072: Grant a single +45s rich-gold grace extension (capped at 245s total shop
                # time, safely below runner's 360s watchdog) if >=18g remains with <3 buys so
                # snapping a bag never immediately cuts off the turn before spending newly opened space.
                cur_g_chk = (
                    self._tracker.gold
                    if self._tracker is not None
                    else (current_state.gold if current_state.gold is not None else 0)
                )
                elapsed_shop_s = time.monotonic() - turn_start_ts
                if (
                    self._settle_delay_s > 0
                    and not rich_grace_used
                    and cur_g_chk >= 18
                    and buys < 3
                    and elapsed_shop_s < 200.0
                ):
                    rich_grace_used = True
                    ext_s = min(45.0, max(15.0, 245.0 - elapsed_shop_s))
                    turn_deadline = time.monotonic() + ext_s
                    self._think(
                        "THINK",
                        f"Rich-gold grace extension (+{ext_s:.0f}s): {cur_g_chk}g left with only {buys} buy(s)",
                        level="info",
                        meta={"gold": cur_g_chk, "buys": buys, "ext_s": round(ext_s, 1)},
                    )
                else:
                    self._think("THINK", "Turn time budget reached — moving to CP-SAT & Fight!", level="warn")
                    break
            obs_board = self._board_observer.observe(
                last_frame,
                current_state,
                self._tracker,
                weapons_count_override=weapons_bought,
            )
            occupied = set(obs_board.occupied_cells)
            empty_cells = list(obs_board.empty_cells)
            gold = obs_board.gold

            # Priority 1: Buy affordable known bag onto locked stone cell adjacent to unlocked area.
            use_unified_hero_scorer = allow_unknown_buys and initial_frame is not None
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
            planned_scored_offers: list[ScoredOffer] = []
            offer_meta_by_slot: dict[int, tuple[Any, ItemTooltip | None, str, str]] = {}

            if bag_offer is not None and bag_target_xy is not None:
                sx, sy = bag_offer.drag_xy or _shop_center(cal, bag_offer.slot_index)
                dx, dy = bag_target_xy
                self._controller.drag(
                    sx,
                    sy,
                    dx,
                    min(
                        cal.resolution.height - max(60, round(110 * cal.resolution.height / 2400)),
                        dy + bag_dy_off,
                    ),
                    duration_ms=450,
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
                    and a.op.item_id not in self._turn_sold_ids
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
                        sx,
                        sy,
                        dx,
                        min(
                            cal.resolution.height - max(60, round(110 * cal.resolution.height / 2400)),
                            dy + buy_dy,
                        ),
                        duration_ms=450,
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
                        self._record_turn_sell(
                            sell_op.item_id,
                            refund_gold=refund if refund > 0 else None,
                            round_num=current_state.round_num,
                        )
                        current_state = self._tracker.to_game_state(
                            screen=current_state.screen,
                            shop_offers=current_state.shop_offers,
                        )
                        weapons_bought = self._tracker.stamina_weapon_count(self._catalog)
                        if refund == 0 and current_state.gold is not None:
                            current_state.gold += 1
                    elif sell_op.item_id is not None:
                        self._record_turn_sell(
                            sell_op.item_id,
                            round_num=current_state.round_num,
                        )
                    did_shop_op = True

            if not did_shop_op and allow_unknown_buys:
                if last_frame is not None and hasattr(self._recognizer, "detect_unlocked_mask"):
                    live_mask_now = self._recognizer.detect_unlocked_mask(last_frame)
                    unlocked_cnt = sum(sum(r) for r in live_mask_now)
                else:
                    unlocked_cnt = sum(sum(r) for r in current_state.grid.unlocked_mask)
                round_num = current_state.round_num if current_state.round_num is not None else 1
                planned_scored_offers = []
                offer_meta_by_slot = {}
                drop_unknown_cnt = 0
                drop_unlisted_cnt = 0
                drop_capped_cnt = 0
                unknown_samples: list[list[str]] = []
                board_only_ids_ctx: list[str] = (
                    [ti.item_id for ti in self._tracker.placed_items]
                    if self._tracker is not None
                    else [p.item_id for p in current_state.grid.placed_items]
                )
                storage_ids_ctx: list[str] = (
                    [
                        s if isinstance(s, str) else s.item_id
                        for s in (self._tracker.storage_items or current_state.grid.storage_items)
                    ]
                    if self._tracker is not None
                    else list(current_state.grid.storage_items)
                )
                # Batch-match all uncached shop slots via wood-shelf rot=0 CUDA DINOv2 (~70ms total,
                # zero ADB taps!) with coin-anchored segmentation, aspect-ratio, and soft cost priors.
                dinov2_shop_hits: dict[int, tuple[str, float]] = {}
                if self._dinov2_matcher is not None and last_frame is not None:
                    dino_offers = [
                        o
                        for o in current_state.shop_offers
                        if o.slot_index not in tried_slots
                        and o.slot_index not in slot_tooltips
                        and o.item_id is None
                        and o.drag_xy is not None
                        and o.cost is not None
                    ]
                    if dino_offers:
                        unfiltered_shop_probe = (
                            self._is_random_hero_mode
                            and not self._hero_locked_by_exclusive
                            and round_num <= 2
                        )
                        shop_dino_hero: str | None = None if unfiltered_shop_probe else self._hero
                        try:
                            if hasattr(self._dinov2_matcher, "identify_shop_offers"):
                                dinov2_shop_hits = self._dinov2_matcher.identify_shop_offers(
                                    last_frame,
                                    dino_offers,
                                    hero=shop_dino_hero,
                                )
                                if (
                                    not dinov2_shop_hits
                                    and shop_dino_hero is not None
                                    and not self._hero_locked_by_exclusive
                                    and round_num <= 2
                                ):
                                    dinov2_shop_hits = self._dinov2_matcher.identify_shop_offers(
                                        last_frame,
                                        dino_offers,
                                        hero=None,
                                    )
                            else:
                                fh_d, fw_d = int(last_frame.shape[0]), int(last_frame.shape[1])
                                win_d = max(64, int(170 * fw_d / 1080))
                                dino_crops = []
                                valid_dino_offers = []
                                for o in dino_offers:
                                    sx_d, sy_d = int(o.drag_xy[0]), int(o.drag_xy[1])  # type: ignore[index]
                                    crop_d = last_frame[
                                        max(0, sy_d - win_d // 2) : min(fh_d, sy_d + win_d // 2),
                                        max(0, sx_d - win_d // 2) : min(fw_d, sx_d + win_d // 2),
                                    ]
                                    if crop_d.size > 0:
                                        dino_crops.append(crop_d)
                                        valid_dino_offers.append(o)
                                if dino_crops:
                                    batch_cands = self._dinov2_matcher.identify_crops(
                                        dino_crops, hero=shop_dino_hero, top_k=2
                                    )
                                    for o_d, cands in zip(valid_dino_offers, batch_cands, strict=True):
                                        if len(cands) < 2:
                                            continue
                                        top1 = cands[0]
                                        margin = top1.score - cands[1].score
                                        if (
                                            top1.score < 0.70
                                            or margin < 0.09
                                            or top1.item_id not in self._catalog.items
                                        ):
                                            continue
                                        cat_d = self._catalog.get_item(top1.item_id)
                                        if cat_d.is_bag and top1.score < 0.82:
                                            continue
                                        if o_d.cost is not None and (
                                            cat_d.cost <= 0
                                            or (not o_d.on_sale and abs(cat_d.cost - o_d.cost) > 1)
                                            or (o_d.on_sale and o_d.cost > cat_d.cost)
                                        ):
                                            continue
                                        dinov2_shop_hits[o_d.slot_index] = (
                                            top1.item_id,
                                            float(top1.score),
                                        )
                        except (OSError, RuntimeError, ValueError, IndexError, TypeError, AttributeError):
                            dinov2_shop_hits.clear()
                    for hit_id_h, _hit_sc_h in dinov2_shop_hits.values():
                        self._observe_hero_exclusive_item(hit_id_h, source="dinov2_shop")

                slot_tip_sources: dict[int, str] = {}
                for _rescore_pass in range(2):
                    if _rescore_pass > 0:
                        planned_scored_offers = []
                        offer_meta_by_slot = {}
                        drop_unknown_cnt = 0
                        drop_unlisted_cnt = 0
                        drop_capped_cnt = 0
                        unknown_samples = []
                        announced_skips = {
                            k for k in announced_skips if k[1] not in ("drop_capped", "unaffordable_scored")
                        }
                    hero_switched_in_pass = False
                    for o in current_state.shop_offers:
                        if (
                            o.slot_index in tried_slots
                            or o.drag_xy is None
                            or o.cost is None
                        ):
                            continue
                        is_affordable = o.cost <= gold
                        # Inspect unaffordable offers if within 5g (Lock/Reserve) OR if high-cost (>=8g,
                        # likely Epic/Legendary/Mythic) and we can still afford a cheap Banishing Stone.
                        can_banish_probe = (
                            o.cost >= 8
                            and self._banish_uses < 5
                            and gold >= (1 + self._banish_uses) + 3
                        )
                        if not is_affordable and o.cost > gold + 5 and not can_banish_probe:
                            if (o.slot_index, "too_expensive") not in announced_skips:
                                announced_skips.add((o.slot_index, "too_expensive"))
                                self._think(
                                    "SKIP",
                                    f"Ignoring shop slot #{o.slot_index} ({o.cost}g > {gold}g; outside 5g Lock & Banish window)",
                                    level="muted",
                                    meta={"slot": o.slot_index, "cost": o.cost, "gold": gold},
                                )
                            continue
                        tip: ItemTooltip | None = None
                        tip_src: str = slot_tip_sources.get(o.slot_index, "ocr_tooltip")
                        if o.item_id is None and last_frame is not None:
                            if o.slot_index in slot_tooltips:
                                tip = slot_tooltips[o.slot_index]
                            else:
                                # Fast path: CUDA DINOv2 batch hit or ShopMatcher (zero ADB taps!) before tooltip OCR.
                                matched_id: str | None = None
                                matched_conf: float = 0.0
                                matched_src: str = "sprite_match"
                                if o.slot_index in dinov2_shop_hits:
                                    matched_id, matched_conf = dinov2_shop_hits[o.slot_index]
                                    matched_src = "dinov2_shop"
                                elif self._shop_matcher is not None and self._shop_matcher.template_count > 0:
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
                                        matched_conf = float(getattr(m_res, "score", 0.0) or 0.0)
                                if matched_id is not None:
                                    cat_m = self._catalog.get_item(matched_id)
                                    tags_m = {t.lower() for t in cat_m.tags}
                                    cat_str_m = (
                                        "bag"
                                        if cat_m.is_bag
                                        else (
                                            "weapon"
                                            if "weapon" in tags_m
                                            else (
                                                "armor"
                                                if "armor" in tags_m
                                                else ("food" if "food" in tags_m else "accessory")
                                            )
                                        )
                                    )
                                    has_craft_m = any(
                                        matched_id in r.ingredients for r in self._catalog.recipes.values()
                                    ) or any(
                                        matched_id in m_ings
                                        for m_ings, _ in getattr(self._catalog, "multi_recipes", ())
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
                                    tip_src = matched_src
                                    slot_tip_sources[o.slot_index] = tip_src
                                    self._think(
                                        "INSPECT",
                                        f"Observed slot #{o.slot_index} ({o.cost}g, {matched_src} {matched_conf:.2f}) -> "
                                        f"{tip.name} ({tip.rarity}, {tip.category}, stam={tip.stamina_cost:g}"
                                        f"{', craft' if tip.has_craft else ''})",
                                        meta={
                                            "slot": o.slot_index,
                                            "cost": o.cost,
                                            "name": tip.name,
                                            "rarity": tip.rarity,
                                            "source": matched_src,
                                        },
                                    )
                                elif is_affordable:
                                    tip = inspect_shop_offer_tooltip(
                                        self._controller,
                                        self._recognizer,
                                        last_frame,
                                        o.drag_xy,
                                        self._tooltip_cache,
                                        cache_path=self._tooltip_cache_path,
                                        catalog=self._catalog,
                                        slot_index=o.slot_index,
                                        cost=o.cost,
                                        on_event=self._think,
                                    )
                                    slot_tooltips[o.slot_index] = tip
                                    tip_src = "ocr_tooltip"
                                    slot_tip_sources[o.slot_index] = tip_src
                                    if (
                                        self._settle_delay_s > 0
                                        and type(self._controller).__name__ != "DryRunController"
                                        and tip.name
                                        and tip.name.lower() != "unknown"
                                    ):
                                        try:
                                            from backpack_brawl_bot.models.collection_registry import (
                                                extract_level_from_texts,
                                                get_collection_registry,
                                            )

                                            reg_res = get_collection_registry().register_observed_item(
                                                tip.name,
                                                catalog=self._catalog,
                                                level=extract_level_from_texts(tip.raw_texts),
                                                hero_hint=self._hero,
                                                source="shop_tooltip",
                                            )
                                            if reg_res.was_new:
                                                self._think(
                                                    "DB",
                                                    f"Registered newly unlocked {reg_res.kind}: {reg_res.item_name} ({reg_res.item_id})",
                                                    meta={"item_id": reg_res.item_id, "kind": reg_res.kind},
                                                )
                                        except Exception as exc:  # noqa: BLE001
                                            self._think("DB", f"Unlock registration skipped: {exc}", level="muted")
                                else:
                                    # Skip OCR tap on unaffordable uncached slots to preserve round speed.
                                    if (o.slot_index, "unaffordable_uncached") not in announced_skips:
                                        announced_skips.add((o.slot_index, "unaffordable_uncached"))
                                        self._think(
                                            "SKIP",
                                            f"Skipping OCR tap on unaffordable slot #{o.slot_index} ({o.cost}g vs {gold}g; no sprite match)",
                                            level="muted",
                                            meta={"slot": o.slot_index, "cost": o.cost, "gold": gold},
                                        )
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
                            tip_src = "ocr_tooltip"
                        if o.item_id is None and tip is not None and not tip.is_bag:
                            chk_id = self._resolve_catalog_item_id(None, tip.name)
                            t_name = tip.name.strip()
                            t_low = t_name.lower()
                            # PM-069: If tooltip OCR captures a battle-end banner ("Defeat!",
                            # "Victory!", "Fight statistics"), we are no longer in SHOP — abort
                            # immediately before executing any drags or post-shop Fight! taps.
                            raw_tip_joined = " ".join(tip.raw_texts[:4]).lower()
                            if t_low in ("defeat!", "defeat", "victory!", "victory", "match over") or any(
                                kw in raw_tip_joined
                                for kw in ("defeat!", "victory!", "match over", "fight statistics")
                            ):
                                left_shop_mid_turn = True
                                left_shop_screen = "battle_end"
                                self._think(
                                    "SCREEN",
                                    f"Detected non-SHOP screen ('{t_name}') during tooltip scan — aborting shop turn immediately",
                                    level="warn",
                                )
                                break
                            if t_low in ("", "unknown"):
                                # PM-057: If a shop tooltip reads empty/unknown mid-pass, check whether
                                # an Android ANR dialog popped over the Shop and tap "Wait" immediately.
                                if last_frame is not None and self._settle_delay_s > 0:
                                    pre_anr_n = len(executed_ops)
                                    anr_chk_f = self._controller.screencap()
                                    if anr_chk_f is not None:
                                        last_frame = self._dismiss_dimmed_modal_if_open(
                                            anr_chk_f, executed_ops
                                        )
                                        if (
                                            len(executed_ops) > pre_anr_n
                                            and executed_ops[-1].get("kind") == "dismiss_android_anr"
                                        ):
                                            continue
                                drop_unknown_cnt += 1
                                if len(unknown_samples) < 2:
                                    unknown_samples.append(list(tip.raw_texts[:4]))
                                if (o.slot_index, "drop_unknown") not in announced_skips:
                                    announced_skips.add((o.slot_index, "drop_unknown"))
                                    self._think(
                                        "SKIP",
                                        f"Dropped slot #{o.slot_index} ({o.cost}g): tooltip name unknown (raw={list(tip.raw_texts[:3])})",
                                        level="warn",
                                        meta={"slot": o.slot_index, "cost": o.cost},
                                    )
                                continue
                            _ui_noise = (
                                "inventory",
                                "ventor",
                                "banish",
                                "storage",
                                "shop",
                                "gains +",
                                "reduce",
                                "taken by",
                                "by 20%",
                                "by 30%",
                                "chance",
                                "duration",
                                "cooldown",
                                "accuracy",
                                "damage",
                                "stamina",
                            )
                            alpha_cnt = sum(1 for ch in t_name if ch.isalpha())
                            is_clean_title = (
                                len(t_name) >= 4
                                and alpha_cnt >= max(3, int(len(t_name) * 0.65))
                                and not any(nw in t_low for nw in _ui_noise)
                                and not t_name.isupper()
                            )
                            is_high_rar_title = is_clean_title and tip.rarity.lower() in (
                                "rare",
                                "epic",
                                "legendary",
                                "mythic",
                            )
                            if (
                                chk_id not in self._catalog.items
                                and tip.category not in ("weapon", "armor")
                                and not is_high_rar_title
                                and not any(
                                    k in t_low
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
                                        "crown",
                                        "rune",
                                        "essence",
                                        "cloak",
                                        "collar",
                                        "clipper",
                                    )
                                )
                                and not any(
                                    re.search(rf"\b{re.escape(k)}\b", t_name)
                                    for k in (
                                        "wand",
                                        "staff",
                                        "tome",
                                        "scroll",
                                        "crystal",
                                        "hive",
                                        "honey",
                                        "wasp",
                                        "vine",
                                        "flower",
                                        "arrow",
                                        "quiver",
                                        "bracer",
                                        "pickaxe",
                                        "tongs",
                                        "anvil",
                                        "candle",
                                        "spoon",
                                        "flour",
                                        "butter",
                                        "cheese",
                                        "soup",
                                        "steak",
                                        "spice",
                                        "gear",
                                        "spring",
                                        "bolts",
                                        "wrench",
                                        "drill",
                                        "mushroom",
                                        "spore",
                                        "toadstool",
                                        "slug",
                                        "familiar",
                                        "croaker",
                                        "dragon",
                                        "talisman",
                                        "laurel",
                                        "purse",
                                        "scarab",
                                        "beetle",
                                        "turban",
                                        "shamshir",
                                        "scimitar",
                                        "sphere",
                                        "lamp",
                                        "focus",
                                        "shard",
                                    )
                                )
                            ):
                                drop_unlisted_cnt += 1
                                if (o.slot_index, "drop_unlisted") not in announced_skips:
                                    announced_skips.add((o.slot_index, "drop_unlisted"))
                                    self._think(
                                        "SKIP",
                                        f"Dropped slot #{o.slot_index} ({o.cost}g): '{t_name}' not in catalog/allowlist",
                                        level="muted",
                                        meta={"slot": o.slot_index, "name": t_name, "cost": o.cost},
                                    )
                                continue
                        chk_lbl = (tip.name if tip is not None else None) or o.item_id or ""
                        chk_res = self._resolve_catalog_item_id(o.item_id, chk_lbl)
                        if self._observe_hero_exclusive_item(
                            chk_res, source=tip_src, label=chk_lbl
                        ):
                            hero_switched_in_pass = True
                            if _rescore_pass == 0 and planned_scored_offers:
                                break
                        cat_chk = self._catalog.items.get(chk_res)
                        is_bag_chk = (tip is not None and tip.is_bag) or (
                            cat_chk is not None and cat_chk.is_bag
                        )
                        if not is_bag_chk and chk_res in self._turn_sold_ids:
                            drop_capped_cnt += 1
                            if (o.slot_index, "anti_rebuy") not in announced_skips:
                                announced_skips.add((o.slot_index, "anti_rebuy"))
                                self._think(
                                    "SKIP",
                                    f"Anti-rebuy skip slot #{o.slot_index}: {chk_lbl or chk_res} ({o.cost}g) — sold earlier this turn",
                                    level="muted",
                                    meta={"slot": o.slot_index, "name": chk_lbl or chk_res, "cost": o.cost},
                                )
                            continue
                        if self._tracker is not None and not is_bag_chk:
                            max_cap, is_perm_cap = self._hero_policy.cap_for_item(chk_res)
                            if max_cap is not None:
                                _storage_cap_src = (
                                    self._tracker.storage_items or current_state.grid.storage_items
                                )
                                _live_cnt = sum(
                                    1 for ti in self._tracker.placed_items if ti.item_id == chk_res
                                ) + sum(
                                    1
                                    for s in _storage_cap_src
                                    if (s if isinstance(s, str) else getattr(s, "item_id", None))
                                    == chk_res
                                )
                                _cnt_chk = (
                                    max(_live_cnt, self._match_buy_counts.get(chk_res, 0))
                                    if is_perm_cap
                                    else _live_cnt
                                )
                                if _cnt_chk >= max_cap:
                                    drop_capped_cnt += 1
                                    if (o.slot_index, "drop_capped") not in announced_skips:
                                        announced_skips.add((o.slot_index, "drop_capped"))
                                        self._think(
                                            "SKIP",
                                            f"Capped slot #{o.slot_index}: {chk_lbl or chk_res} ({o.cost}g) — already at {_cnt_chk}/{max_cap}",
                                            level="muted",
                                            meta={"slot": o.slot_index, "name": chk_lbl or chk_res, "cost": o.cost},
                                        )
                                    continue

                        hero_prof = get_hero_profile(self._hero)
                        opt_bag_cells = int(
                            self._opt_strategy.get("target_bag_cells", hero_prof.target_bag_cells)
                        )
                        opt_bag_round = int(
                            self._opt_strategy.get(
                                "bag_priority_until_round", hero_prof.bag_priority_until_round
                            )
                        )
                        opt_stam_ratio = float(
                            self._opt_strategy.get("max_stamina_ratio", hero_prof.max_stamina_ratio)
                        )
                        opt_stam_pen = float(
                            self._opt_strategy.get(
                                "stamina_overdraft_penalty", hero_prof.stamina_overdraft_penalty
                            )
                        )
                        hero_regen = (
                            self._hero_def.stamina_regen
                            if self._hero_def is not None
                            else hero_prof.stamina_regen
                        )
                        stam_demand = (
                            self._tracker.stamina_demand_per_sec(self._catalog)
                            if self._tracker is not None
                            else 0.0
                        )
                        if is_bag_chk:
                            bag_min_w, bag_min_h = _bag_min_dims(chk_lbl, cat_chk)
                            min_empty_stop = 8 if self._hero == "enoch" else 4
                            if (
                                unlocked_cnt >= 52
                                or (unlocked_cnt >= opt_bag_cells and len(empty_cells) >= min_empty_stop)
                                or not _bag_candidate_targets(
                                    cal,
                                    current_state.grid.unlocked_mask,
                                    min_w=bag_min_w,
                                    min_h=bag_min_h,
                                )
                            ):
                                if (o.slot_index, "bag_full") not in announced_skips:
                                    announced_skips.add((o.slot_index, "bag_full"))
                                    self._think(
                                        "SKIP",
                                        f"Skipping bag slot #{o.slot_index}: {chk_lbl} ({o.cost}g) — {unlocked_cnt} cells unlocked / {len(empty_cells)} empty / no {bag_min_w}x{bag_min_h} locked pocket",
                                        level="muted",
                                        meta={"slot": o.slot_index, "name": chk_lbl, "cost": o.cost},
                                    )
                                continue

                        eff_weapons = weapons_bought
                        # Keep active board items and Storage items separate when calling
                        # `score_hero_offer` so stranded Storage copies never trigger X+X self-craft
                        # buys (`iron_bar + iron_bar -> steel_bar`) while `dup_saturation` and
                        # cross-item craft paths stay accurate across board + Storage.
                        eff_board_ids: list[str] | None = (
                            list(board_only_ids_ctx) if self._tracker is not None else None
                        )
                        eff_storage_ids: list[str] | None = (
                            list(storage_ids_ctx) if self._tracker is not None else None
                        )
                        eff_bag_cap: int | None = None
                        eff_bag_until: int | None = None
                        if self._hero != "enoch":
                            eff_bag_cap = 52 if len(empty_cells) < 4 else opt_bag_cells
                            eff_bag_until = min(10, opt_bag_round)
                        if self._hero == "ronan":
                            # Only fall back to match_buy_counts floor when visual sync is blind
                            # (board_count < 2). When DINOv2 visual sync is live, weapons_bought
                            # reflects real board weapons; monotonic _match_buy_counts never
                            # decrements on craft/sell and previously caused permanent R12-R20
                            # stamina_cap(5/4) lockouts even at 0 live weapons.
                            if int(self._last_visual_sync.get("board_count", 0)) < 2:
                                _carry_buy_cnt = sum(
                                    cnt
                                    for cid, cnt in self._match_buy_counts.items()
                                    if (
                                        (ci := self._catalog.items.get(cid)) is not None
                                        and "weapon" in ci.tags
                                        and ci.stamina_cost > 0
                                        and cid not in ("wooden_sword", "training_blade", "wooden_club")
                                    )
                                )
                                eff_weapons = max(weapons_bought, min(2, _carry_buy_cnt))
                            # Sync rescued stamina-sustain buys (e.g. Banana/Stamina Sack via Storage)
                            # into board_ids_ctx only when visual sync is not locked.
                            if eff_board_ids is not None and int(self._last_visual_sync.get("board_count", 0)) < 2:
                                for _sid in ("banana", "stamina_sack", "tenacity_potion", "wrath_potion"):
                                    _bought_s = int(self._match_buy_counts.get(_sid, 0))
                                    _have_s = sum(1 for _b in eff_board_ids if _b == _sid)
                                    if _bought_s > _have_s:
                                        eff_board_ids.extend([_sid] * (_bought_s - _have_s))

                        sc, reason = score_hero_offer(
                            self._hero,
                            tooltip=tip,
                            item_id=chk_res,
                            cost=o.cost,
                            on_sale=o.on_sale,
                            round_num=round_num,
                            unlocked_cells=unlocked_cnt,
                            weapons_count=eff_weapons,
                            empty_cells=len(empty_cells),
                            board_item_ids=eff_board_ids,
                            storage_item_ids=eff_storage_ids,
                            catalog=self._catalog,
                            stamina_demand_per_sec=stam_demand,
                            stamina_regen=hero_regen,
                            target_bag_cells=eff_bag_cap,
                            bag_priority_until_round=eff_bag_until,
                            max_stamina_ratio=None if self._hero == "enoch" else opt_stam_ratio,
                            stamina_overdraft_penalty=None if self._hero == "enoch" else opt_stam_pen,
                            gold=gold,
                        )
                        if self._active_macro_directive is not None:
                            m_lbl = (tip.name if tip is not None else None) or o.item_id or ""
                            m_bonus, m_reason = priority_score_bonus(
                                item_id=chk_res,
                                item_text=m_lbl,
                                directive=self._active_macro_directive,
                                catalog=self._catalog,
                                base_score=sc,
                                base_reason=reason,
                            )
                            if m_bonus > 0.0 and m_reason is not None:
                                sc += m_bonus
                                reason = f"{reason}, {m_reason}"
                        if (
                            self._tracker is not None
                            and sc > -15.0
                            and "craft_1step" not in reason
                            and "stamina_cap" not in reason
                        ):
                            chk_lbl_any = (tip.name if tip is not None else None) or o.item_id or ""
                            chk_res_any = self._resolve_catalog_item_id(o.item_id, chk_lbl_any)
                            hero_l_rec = str(getattr(self, "_hero", "ronan") or "ronan").strip().lower()
                            late_starters = (
                                ("wooden_sword", "wooden_club", "training_blade", "wooden_stick", "broom")
                                if hero_l_rec == "dorf"
                                else (
                                    "wooden_sword",
                                    "wooden_club",
                                    "training_blade",
                                    "wooden_stick",
                                    "rock",
                                    "broom",
                                )
                            )
                            is_late_starter = chk_res_any in late_starters
                            # Delegate to `score_craft_path` so hero restrictions, non-forge intermediate
                            # bar guards (`iron_bar -> steel_bar`), unused shared results, and Storage
                            # self-craft rules are never bypassed by raw recipe scanning.
                            cpath_any = score_craft_path(
                                chk_res_any,
                                board_only_ids_ctx,
                                self._catalog,
                                hero=self._hero,
                                storage_item_ids=storage_ids_ctx,
                            )
                            if not is_late_starter and bool(cpath_any.direct_results):
                                sc += 24.0
                                reason = f"{reason} +completes_recipe(+24)"
                        offer_lbl = (tip.name if tip is not None else None) or o.item_id or ""
                        offer_rar = (
                            (tip.rarity if tip is not None else None)
                            or (cat_chk.rarity if cat_chk is not None else "common")
                        ).lower()
                        scored_entry = ScoredOffer(
                            slot_index=int(o.slot_index),
                            item_id=chk_res,
                            score=sc,
                            cost=int(o.cost or 0),
                            is_bag=is_bag_chk,
                            rarity=offer_rar,
                            label=offer_lbl,
                            reason=reason,
                        )
                        planned_scored_offers.append(scored_entry)
                        offer_meta_by_slot[int(o.slot_index)] = (o, tip, offer_lbl, offer_rar)
                        _offer_lbl = offer_lbl or f"slot#{o.slot_index}"
                        if is_affordable:
                            if self._shop_planner.qualifies_for_buy(obs_board, scored_entry):
                                self._think(
                                    "OFFER",
                                    f"Candidate {sc:+.1f} · {reason}",
                                    meta={"slot": o.slot_index, "name": _offer_lbl, "cost": o.cost, "score": round(sc, 2)},
                                )
                            else:
                                self._think(
                                    "SKIP",
                                    f"Pass {sc:+.1f} · {reason}",
                                    level="muted",
                                    meta={"slot": o.slot_index, "name": _offer_lbl, "cost": o.cost, "score": round(sc, 2)},
                                )
                        elif (o.slot_index, "unaffordable_scored") not in announced_skips:
                            announced_skips.add((o.slot_index, "unaffordable_scored"))
                            self._think(
                                "OFFER" if sc >= 18.0 else "SKIP",
                                f"Unaffordable ({o.cost}g > {gold}g) {sc:+.1f} · {reason} (evaluating Lock/Banish)",
                                level="info" if sc >= 18.0 else "muted",
                                meta={"slot": o.slot_index, "name": _offer_lbl, "cost": o.cost, "score": round(sc, 2)},
                            )
                    if left_shop_mid_turn or not hero_switched_in_pass:
                        break

                if left_shop_mid_turn:
                    break
                if pending_post_reroll_buyback_check and planned_scored_offers:
                    pending_post_reroll_buyback_check = False
                    self.evaluate_buyback_after_reroll(
                        current_state,
                        shop_offer_ids=[
                            (se.item_id, se.cost) for se in planned_scored_offers if not se.is_bag
                        ],
                        gold=gold,
                    )
                total_silent_drops = drop_unknown_cnt + drop_unlisted_cnt + drop_capped_cnt
                if self._settle_delay_s > 0 and total_silent_drops >= 2 and not planned_scored_offers:
                    sample_note = f" sample={unknown_samples}" if unknown_samples else ""
                    self._think(
                        "THINK",
                        f"Shop scan dropped {total_silent_drops}/{len(current_state.shop_offers)} slots "
                        f"(unknown={drop_unknown_cnt}, unlisted={drop_unlisted_cnt}, capped={drop_capped_cnt}){sample_note}",
                        level="warn",
                    )
                ranked_buy_offers = self._shop_planner.rank_buy_candidates(
                    obs_board, planned_scored_offers
                )
                for buy_entry in ranked_buy_offers:
                    _sc = buy_entry.score
                    reason = buy_entry.reason
                    go, tip, _buy_lbl, _buy_rar = offer_meta_by_slot[buy_entry.slot_index]
                    sx, sy = go.drag_xy  # type: ignore[misc]
                    tried_slots.add(go.slot_index)
                    label = (tip.name if tip is not None else None) or go.item_id or "item"
                    resolved_id = self._resolve_catalog_item_id(go.item_id, label)
                    cat_item = self._catalog.items.get(resolved_id)
                    place_item = (
                        _live_footprint_item_def(resolved_id, cat_item)
                        if self._settle_delay_s > 0
                        else cat_item
                    )
                    is_bag_offer = (tip is not None and tip.is_bag) or (
                        cat_item is not None and cat_item.is_bag
                    )
                    is_2x2_offer = (
                        place_item is not None
                        and len({c.row for c in place_item.cells}) >= 2
                        and len({c.col for c in place_item.cells}) >= 2
                    )

                    fit_targets: list[tuple[tuple[int, int], Rotation]] | None = None
                    fit_target_cells: list[tuple[Coord, ...]] = []
                    p_cells: set[Coord] = set()
                    if not is_bag_offer:
                        partner_ids: set[str] = set(_RONAN_CRAFT_PARTNERS.get(resolved_id, ()))
                        partner_ids.update(get_dynamic_craft_partners(resolved_id, self._catalog))
                        if partner_ids and self._tracker is not None:
                            for ti in self._tracker.placed_items:
                                if ti.item_id in partner_ids:
                                    p_cells.update(ti.occupied_cells(self._catalog))
                        if place_item is not None:
                            verified_occ = _verified_occupied_cells(
                                occupied,
                                current_state.grid.placed_items,
                                self._catalog,
                                current_state.grid.unlocked_mask,
                            )
                            empty_cells = _find_empty_unlocked_cells(
                                current_state.grid.unlocked_mask, verified_occ
                            )
                            fit_plans = self._find_fitting_target_plans_for_item(
                                cal,
                                current_state.grid.unlocked_mask,
                                empty_cells,
                                place_item,
                                partner_cells=p_cells or None,
                                placed_items=current_state.grid.placed_items,
                                occupied_cells=verified_occ,
                                bag_bonuses=current_state.grid.bag_bonuses,
                            )
                            fit_targets = [(xy, rot) for xy, rot, _ in fit_plans]
                            fit_target_cells = [cells for _, _, cells in fit_plans]
                            # If a high-value item cannot fit in current pockets, check if moving an
                            # empty bag via Storage -> Backpack Layer toggle opens space for it!
                            if (
                                not fit_targets
                                and initial_frame is None
                                and last_frame is not None
                                and len(empty_cells) >= len(place_item.cells)
                                and _sc >= 8.0
                                and time.monotonic() < turn_deadline - 10.0
                            ):
                                reconfig_mv = plan_bag_reconfiguration(
                                    current_state.grid.unlocked_mask,
                                    verified_occ,
                                    target_shape=place_item.cells,
                                )
                                if reconfig_mv is not None:
                                    ok_rc, last_frame, current_state = self._execute_bag_reconfig(
                                        reconfig_mv, last_frame, current_state, cal, executed_ops
                                    )
                                    if ok_rc:
                                        if hasattr(self._recognizer, "detect_occupied_cells"):
                                            occupied = _verified_occupied_cells(
                                                self._recognizer.detect_occupied_cells(
                                                    last_frame, current_state.grid.unlocked_mask
                                                ),
                                                current_state.grid.placed_items,
                                                self._catalog,
                                                current_state.grid.unlocked_mask,
                                            )
                                        empty_cells = _find_empty_unlocked_cells(
                                            current_state.grid.unlocked_mask, occupied
                                        )
                                        fit_plans = self._find_fitting_target_plans_for_item(
                                            cal,
                                            current_state.grid.unlocked_mask,
                                            empty_cells,
                                            place_item,
                                            partner_cells=p_cells or None,
                                            placed_items=current_state.grid.placed_items,
                                            occupied_cells=occupied,
                                            bag_bonuses=current_state.grid.bag_bonuses,
                                        )
                                        fit_targets = [(xy, rot) for xy, rot, _ in fit_plans]
                                        fit_target_cells = [cells for _, _, cells in fit_plans]
                            # On live runs, when scattered empty cells exist (e.g. 12 empty cells, 0 2x2
                            # pockets), run OR-Tools CP-SAT minimum-move repacker to carve the exact pocket!
                            if (
                                not fit_targets
                                and self._settle_delay_s > 0
                                and last_frame is not None
                                and len(place_item.cells) >= 2
                                and len(empty_cells) >= len(place_item.cells)
                                and _sc >= 8.0
                                and repacks_this_turn < 2
                                and time.monotonic() < turn_deadline - 8.0
                            ):
                                item_w = max(1, len({c.col for c in place_item.cells}))
                                item_h = max(1, len({c.row for c in place_item.cells}))
                                self._think(
                                    "REPACK",
                                    f"Running CP-SAT repacker to carve {item_w}x{item_h} pocket for {label} ({_sc:+.1f})",
                                )
                                ok_rp, last_frame, rp_xy, rp_rot, _rp_h = self._repack_board_for_dims(
                                    last_frame,
                                    current_state,
                                    cal,
                                    dy_off,
                                    item_w,
                                    item_h,
                                    executed_ops,
                                    deadline_ts=turn_deadline,
                                    allow_zero_moves=False,
                                )
                                if ok_rp:
                                    self._think("REPACK", f"Opened {item_w}x{item_h} pocket for {label}", level="ok")
                                    repacks_this_turn += 1
                                    if hasattr(self._recognizer, "detect_occupied_cells"):
                                        occupied = _verified_occupied_cells(
                                            self._recognizer.detect_occupied_cells(
                                                last_frame, current_state.grid.unlocked_mask
                                            ),
                                            current_state.grid.placed_items,
                                            self._catalog,
                                            current_state.grid.unlocked_mask,
                                        )
                                    empty_cells = _find_empty_unlocked_cells(
                                        current_state.grid.unlocked_mask, occupied
                                    )
                                    fit_plans = self._find_fitting_target_plans_for_item(
                                        cal,
                                        current_state.grid.unlocked_mask,
                                        empty_cells,
                                        place_item,
                                        partner_cells=p_cells or None,
                                        placed_items=current_state.grid.placed_items,
                                        occupied_cells=occupied,
                                        bag_bonuses=current_state.grid.bag_bonuses,
                                    )
                                    fit_targets = [(xy, rot) for xy, rot, _ in fit_plans]
                                    fit_target_cells = [cells for _, _, cells in fit_plans]
                                    if not fit_targets and rp_xy is not None:
                                        rp_deg: Rotation = ((rp_rot * 90) % 360)  # type: ignore[assignment]
                                        fit_targets = [(rp_xy, rp_deg)]
                                        fit_target_cells = []

                    # Live sell-weak-item when item cannot fit (or board is full) and a high-value upgrade is offered.
                    sell_weak_cap = 6 if gold >= 30 else (4 if gold >= 20 else (3 if gold >= 10 else 2))
                    if (
                        ENOCH_ENABLE_SELL_WEAK
                        and round_num >= 3
                        and not is_bag_offer
                        and (not empty_cells or (fit_targets is not None and not fit_targets))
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
                                offer_item_id=resolved_id,
                                offer_cost=int(go.cost or 1),
                                unlocked_cells=unlocked_cnt,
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
                                refund_v = self._tracker.record_sell(
                                    instance_id=victim.instance_id, catalog=self._catalog
                                )
                                self._record_turn_sell(
                                    victim.item_id,
                                    name=victim.display_name,
                                    refund_gold=refund_v if refund_v > 0 else None,
                                    round_num=round_num,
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
                                and not board_carve_exhausted
                                and not (
                                    gold >= 15
                                    and rerolls == 0
                                    and (turn_deadline - time.monotonic()) < 45.0
                                )
                                and (
                                    len(empty_cells) <= 2
                                    or (
                                        fit_targets is not None
                                        and not fit_targets
                                        and len(empty_cells) <= 12
                                    )
                                )
                                and time.monotonic() < (turn_deadline + (12.0 if _sc >= 60.0 else 0.0)) - 10.0
                            ):
                                item_dl = turn_deadline + (12.0 if _sc >= 60.0 else 0.0)
                                max_carves = 3 if gold >= 30 else (2 if gold >= 18 else 1)
                                for carve_i in range(max_carves):
                                    if (sells - storage_sells) >= sell_weak_cap or time.monotonic() >= item_dl - 10.0:
                                        break
                                    scanned_before_carve = len(scanned_board_cells)
                                    sold_vis, last_frame = self._sell_untracked_weak_board_cell(
                                        last_frame,
                                        cal,
                                        occupied,
                                        round_num=round_num,
                                        offer_rarity=offer_rarity,
                                        offer_category=(
                                            tip.category if tip is not None else ""
                                        ),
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
                                        max_inspect=(4 if (turn_deadline - time.monotonic()) < 18.0 else 5),
                                        deadline_ts=item_dl - 10.0,
                                    )
                                    if not sold_vis:
                                        if len(scanned_board_cells) > scanned_before_carve:
                                            board_carve_exhausted = True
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
                                        if place_item is not None:
                                            fit_targets = self._find_fitting_targets_for_item(
                                                cal, current_state.grid.unlocked_mask, empty_cells, place_item
                                            )
                                            if fit_targets:
                                                break
                                        elif len(empty_cells) >= 2:
                                            break

                            if sold_room:
                                if self._tracker is not None:
                                    current_state = self._tracker.to_game_state(
                                        screen=current_state.screen,
                                        shop_offers=current_state.shop_offers,
                                    )
                                    weapons_bought = self._tracker.stamina_weapon_count(
                                        self._catalog
                                    )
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
                                if place_item is not None:
                                    fit_plans = self._find_fitting_target_plans_for_item(
                                        cal,
                                        current_state.grid.unlocked_mask,
                                        empty_cells,
                                        place_item,
                                        partner_cells=p_cells or None,
                                        placed_items=current_state.grid.placed_items,
                                        occupied_cells=occupied,
                                        bag_bonuses=current_state.grid.bag_bonuses,
                                    )
                                    fit_targets = [(xy, rot) for xy, rot, _ in fit_plans]
                                    fit_target_cells = [cells for _, _, cells in fit_plans]
                                    if (
                                        not fit_targets
                                        and self._settle_delay_s > 0
                                        and last_frame is not None
                                        and len(place_item.cells) >= 2
                                        and len(empty_cells) >= len(place_item.cells)
                                        and _sc >= 12.0
                                        and repacks_this_turn < (3 if _sc >= 40.0 else 2)
                                        and time.monotonic() < (turn_deadline + (12.0 if _sc >= 60.0 else 0.0)) - 7.0
                                    ):
                                        item_w = max(1, len({c.col for c in place_item.cells}))
                                        item_h = max(1, len({c.row for c in place_item.cells}))
                                        self._think(
                                            "REPACK",
                                            f"Post-carve CP-SAT repack for {item_w}x{item_h} {label} ({_sc:+.1f})",
                                        )
                                        ok_rp, last_frame, rp_xy, rp_rot, _rp_h = self._repack_board_for_dims(
                                            last_frame,
                                            current_state,
                                            cal,
                                            dy_off,
                                            item_w,
                                            item_h,
                                            executed_ops,
                                            deadline_ts=turn_deadline + (12.0 if _sc >= 60.0 else 0.0),
                                            allow_zero_moves=False,
                                        )
                                        if ok_rp:
                                            self._think(
                                                "REPACK",
                                                f"Opened post-carve {item_w}x{item_h} pocket for {label}",
                                                level="ok",
                                            )
                                            repacks_this_turn += 1
                                            if hasattr(self._recognizer, "detect_occupied_cells"):
                                                occupied = _verified_occupied_cells(
                                                    self._recognizer.detect_occupied_cells(
                                                        last_frame, current_state.grid.unlocked_mask
                                                    ),
                                                    current_state.grid.placed_items,
                                                    self._catalog,
                                                    current_state.grid.unlocked_mask,
                                                )
                                            empty_cells = _find_empty_unlocked_cells(
                                                current_state.grid.unlocked_mask, occupied
                                            )
                                            fit_plans = self._find_fitting_target_plans_for_item(
                                                cal,
                                                current_state.grid.unlocked_mask,
                                                empty_cells,
                                                place_item,
                                                partner_cells=p_cells or None,
                                                placed_items=current_state.grid.placed_items,
                                                occupied_cells=occupied,
                                                bag_bonuses=current_state.grid.bag_bonuses,
                                            )
                                            fit_targets = [(xy, rot) for xy, rot, _ in fit_plans]
                                            fit_target_cells = [cells for _, _, cells in fit_plans]
                                            if not fit_targets and rp_xy is not None:
                                                rp_deg: Rotation = ((rp_rot * 90) % 360)  # type: ignore[assignment]
                                                fit_targets = [(rp_xy, rp_deg)]
                                                fit_target_cells = []

                    # Upgrade swap: still no pocket, so audit the board. If removing one weak item
                    # for this offer raises board EV enough and the offer fits the freed cells,
                    # move that item to Storage (craft partner / worth placing back) or sell it.
                    if (
                        self._settle_delay_s > 0
                        and not is_bag_offer
                        and place_item is not None
                        and resolved_id in self._catalog.items
                        and fit_targets is not None
                        and not fit_targets
                        and self._tracker is not None
                        and last_frame is not None
                    ):
                        # Called right away inside this iteration; defaults pin this offer's values.
                        def _fits_after_removal(
                            hyp_empty: list[Coord],
                            hyp_occ: set[Coord],
                            hyp_placed: list[Any],
                            _mask: list[list[bool]] = current_state.grid.unlocked_mask,
                            _item: Any = place_item,
                            _partners: set[Coord] | None = p_cells or None,
                            _bonuses: Any = current_state.grid.bag_bonuses,
                        ) -> bool:
                            return bool(
                                self._find_fitting_target_plans_for_item(
                                    cal,
                                    _mask,
                                    hyp_empty,
                                    _item,
                                    partner_cells=_partners,
                                    placed_items=hyp_placed,
                                    occupied_cells=hyp_occ,
                                    bag_bonuses=_bonuses,
                                )
                            )

                        swapped, last_frame, gold = self._try_upgrade_swap(
                            last_frame=last_frame,
                            cal=cal,
                            current_state=current_state,
                            offer_id=resolved_id,
                            offer_label=label,
                            offer_cost=int(go.cost or 1),
                            offer_score=_sc,
                            gold=gold,
                            round_num=round_num,
                            occupied=set(occupied),
                            empty_cells=list(empty_cells),
                            fits_after_removal=_fits_after_removal,
                            executed_ops=executed_ops,
                            deadline_ts=turn_deadline,
                        )
                        if swapped:
                            current_state = self._tracker.to_game_state(
                                screen=current_state.screen,
                                shop_offers=current_state.shop_offers,
                            )
                            current_state.gold = gold
                            weapons_bought = self._tracker.stamina_weapon_count(self._catalog)
                            occupied = _verified_occupied_cells(
                                self._recognizer.detect_occupied_cells(
                                    last_frame, current_state.grid.unlocked_mask
                                ),
                                current_state.grid.placed_items,
                                self._catalog,
                                current_state.grid.unlocked_mask,
                            )
                            empty_cells = _find_empty_unlocked_cells(
                                current_state.grid.unlocked_mask, occupied
                            )
                            fit_plans = self._find_fitting_target_plans_for_item(
                                cal,
                                current_state.grid.unlocked_mask,
                                empty_cells,
                                place_item,
                                partner_cells=p_cells or None,
                                placed_items=current_state.grid.placed_items,
                                occupied_cells=occupied,
                                bag_bonuses=current_state.grid.bag_bonuses,
                            )
                            fit_targets = [(xy, rot) for xy, rot, _ in fit_plans]
                            fit_target_cells = [cells for _, _, cells in fit_plans]

                    landed_origin: Coord | None = None
                    if is_bag_offer:
                        bm_w, bm_h = _bag_min_dims(label, cat_item)
                        self._think(
                            "THINK",
                            f"Buying bag {label} ({go.cost}g, score {_sc:+.1f}) -> searching for {bm_w}x{bm_h} locked pocket",
                            meta={"slot": go.slot_index, "name": label, "cost": go.cost, "score": round(_sc, 2)},
                        )
                        ok, after_frame = self._try_place_bag(
                            sx,
                            sy,
                            cal,
                            current_state.grid.unlocked_mask,
                            bag_dy_off,
                            before_gold=gold,
                            bag_cost=go.cost,
                            min_w=bm_w,
                            min_h=bm_h,
                            max_attempts=4,
                            deadline_ts=min(
                                turn_deadline + 6.0 * lat_scale,
                                max(turn_deadline, time.monotonic() + 12.0),
                            ),
                            before_frame=last_frame,
                        )
                    elif fit_targets is not None and not fit_targets:
                        self._think(
                            "THINK",
                            f"No direct board pocket for {label} ({go.cost}g, score {_sc:+.1f}) — checking Storage rescue threshold",
                            meta={"slot": go.slot_index, "name": label, "cost": go.cost, "score": round(_sc, 2)},
                        )
                        # High-priority carry weapon (e.g. Bloodletter, Fanged Axe, Jagged Blade, Tournament Lance):
                        # buy into Storage when Storage isn't crowded (<3 blobs) so end-of-turn CP-SAT repacking
                        # or next-turn bag expansion seats it instead of losing it on reroll!
                        cur_st_blobs = (
                            len(_find_storage_item_blobs(last_frame, cal))
                            if last_frame is not None and self._settle_delay_s > 0
                            else 99
                        )
                        is_core_shield = any(
                            k in label.lower()
                            for k in (
                                "wooden buckler",
                                "buckler",
                                "spiked shield",
                                "heater shield",
                                "knight's shield",
                                "defender's shield",
                                "knight's aegis",
                                "aegis",
                                "thornwall",
                                "bulwark",
                                "unbreakable",
                            )
                        ) and "shield spikes" not in label.lower()
                        is_high_priority_gear = tip is not None and (
                            (_sc >= 40.0 and tip.category == "weapon")
                            or (_sc >= 24.0 and is_core_shield)
                            or (
                                _sc >= 30.0
                                and tip.rarity.lower() in ("epic", "legendary", "mythic")
                                and (
                                    tip.category == "armor"
                                    or any(
                                        k in label.lower()
                                        for k in (
                                            "platemail",
                                            "plate armor",
                                            "scalemail",
                                            "thornwall",
                                            "aegis",
                                            "shield",
                                            "unbreakable",
                                        )
                                    )
                                )
                            )
                        )
                        is_craft_buffer_item = (
                            "craft_1step" in reason
                            or "craft_partial" in reason
                            or "+completes_recipe" in reason
                        ) and _sc >= 16.0
                        hero_l_buf = str(getattr(self, "_hero", "ronan") or "ronan").strip().lower()
                        max_buf_blobs = 5 if hero_l_buf == "dorf" else 3
                        if (
                            self._settle_delay_s > 0
                            and (is_high_priority_gear or is_craft_buffer_item)
                            and cur_st_blobs < max_buf_blobs
                            and (len(empty_cells) >= 2 or gold >= 12 or is_core_shield or is_craft_buffer_item)
                        ):
                            st_x, st_y = _storage_center(cal, 0)
                            self._think(
                                "PLACE",
                                f"Dragging high-priority {label} ({go.cost}g) directly into Storage @({st_x},{st_y}) for later repack",
                                meta={"name": label, "cost": go.cost},
                            )
                            self._controller.drag(sx, sy, st_x, st_y, duration_ms=260)
                            time.sleep(0.30)
                            st_frame = self._controller.screencap()
                            g_st = (
                                self._recognizer.parse_hud_int(st_frame, "gold")
                                if hasattr(self._recognizer, "parse_hud_int")
                                else None
                            )
                            if g_st is not None and g_st < gold:
                                ok, after_frame = False, st_frame
                                bought_slots.add(go.slot_index)
                                buys += 1
                                bought_names.append(label)
                                self._match_buy_counts[resolved_id] = (
                                    self._match_buy_counts.get(resolved_id, 0) + 1
                                )
                                gold = g_st
                                current_state.gold = g_st
                                if self._tracker is not None:
                                    self._tracker.gold = g_st
                                self._think(
                                    "RESCUE",
                                    f"Secured {label} ({go.cost}g, score {_sc:+.1f}) into Storage for CP-SAT repack",
                                    level="info",
                                )
                            else:
                                self._think(
                                    "PLACE",
                                    f"Storage drag of {label} did not deduct gold — skipping slot #{go.slot_index}",
                                    level="warn",
                                )
                                ok, after_frame = False, None
                        else:
                            self._think(
                                "SKIP",
                                f"Cannot seat {label} ({go.cost}g, score {_sc:+.1f}): no board pocket & Storage bypass not eligible (storage={cur_st_blobs}, empty={len(empty_cells)})",
                                level="muted",
                                meta={"slot": go.slot_index, "name": label, "cost": go.cost},
                            )
                            ok, after_frame = False, None
                    elif empty_cells:
                        self._think(
                            "THINK",
                            f"Buying {label} ({go.cost}g, score {_sc:+.1f}) -> {len(fit_targets) if fit_targets is not None else len(empty_cells)} target pocket(s) ready",
                            meta={"slot": go.slot_index, "name": label, "cost": go.cost, "score": round(_sc, 2)},
                        )
                        pre_place_st_cnt = (
                            len(_find_storage_item_blobs(last_frame, cal))
                            if self._settle_delay_s > 0 and last_frame is not None
                            else 0
                        )
                        ok, after_frame, landed_origin = self._try_place_item(
                            sx,
                            sy,
                            cal,
                            current_state.grid.unlocked_mask,
                            empty_cells,
                            dy_off,
                            before_frame=last_frame,
                            is_2x2=is_2x2_offer or (place_item is None),
                            preferred_targets=fit_targets,
                            partner_cells=p_cells or None,
                            item_def=place_item,
                            before_gold=gold,
                            target_cells_list=fit_target_cells or None,
                            placed_items=current_state.grid.placed_items,
                            item_label=label,
                        )
                        # Immediate displacement recovery (Nick rule #15/#16): whether ok is True or False,
                        # if placing the bought item knocked existing board items out into Storage (or displaced
                        # any occupied cell), re-insert immediately!
                        if (
                            self._settle_delay_s > 0
                            and after_frame is not None
                            and (
                                len(_find_storage_item_blobs(after_frame, cal)) > pre_place_st_cnt
                                or getattr(self, "_last_placement_knocked_out", False)
                            )
                            and time.monotonic() < turn_deadline - 6.0 * lat_scale
                        ):
                            self._think(
                                "RESCUE",
                                f"Placing {label} displaced board item(s) into Storage — re-inserting immediately",
                                level="warn",
                            )
                            disp_dl = min(turn_deadline - 4.0 * lat_scale, time.monotonic() + 10.0 * lat_scale)
                            after_frame, current_state = self._rescue_storage_sweep(
                                after_frame, current_state, cal, dy_off, executed_ops, deadline_ts=disp_dl
                            )
                            after_frame = self._close_storage_drawer_if_open(after_frame, cal, executed_ops)
                    else:
                        ok, after_frame = False, None
                    if not ok and after_frame is not None:
                        # Refresh frame & gold so loop stays synced; only report a Storage bounce
                        # when the gold drop matches the attempted offer cost (not a 1g reroll lag).
                        last_frame = after_frame
                        if hasattr(self._recognizer, "parse_hud_int"):
                            g_after = self._recognizer.parse_hud_int(after_frame, "gold")
                            if g_after is not None and g_after < gold:
                                prev_gold = gold
                                gold = g_after
                                current_state.gold = g_after
                                if self._tracker is not None:
                                    self._tracker.gold = g_after
                                min_bounce_drop = max(1, int(go.cost or 1) - 1)
                                if (prev_gold - g_after) >= min_bounce_drop:
                                    bought_slots.add(go.slot_index)
                                    buys += 1
                                    bought_names.append(label)
                                    self._match_buy_counts[resolved_id] = (
                                        self._match_buy_counts.get(resolved_id, 0) + 1
                                    )
                                    executed_ops.append(
                                        {
                                            "kind": f"buy_{self._hero}_bounced",
                                            "slot_index": go.slot_index,
                                            "item_id": resolved_id,
                                            "name": label,
                                            "reason": reason,
                                        }
                                    )
                                    self._think(
                                        "RESCUE",
                                        f"{label} bounced into Storage ({prev_gold}g -> {g_after}g); rescuing now",
                                    )
                                    if (
                                        self._settle_delay_s > 0
                                        and time.monotonic() < turn_deadline - 6.0 * lat_scale
                                    ):
                                        bounce_dl = min(
                                            turn_deadline - 4.0 * lat_scale,
                                            time.monotonic() + 6.0 * lat_scale,
                                        )
                                        last_frame, current_state = self._rescue_storage_sweep(
                                            last_frame,
                                            current_state,
                                            cal,
                                            dy_off,
                                            executed_ops,
                                            deadline_ts=bounce_dl,
                                        )
                                        last_frame = self._close_storage_drawer_if_open(
                                            last_frame, cal, executed_ops
                                        )
                    if ok:
                        bought_slots.add(go.slot_index)
                        if is_bag_offer:
                            # New bag unlocked fresh cells: allow retrying any big item in this same shop
                            # that previously failed fit_targets before the bag was placed!
                            tried_slots.intersection_update(bought_slots)
                        self._think(
                            "BUY",
                            f"Bought {label} ({go.cost}g, score {_sc:+.1f}) -> {reason}",
                            meta={"name": label, "cost": go.cost, "score": round(_sc, 2), "is_bag": is_bag_offer},
                        )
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
                                bag_key = f"{resolved_id} {label}".lower()
                                b_tags: tuple[str, ...] = ()
                                b_val = 0.0
                                if "armor" in bag_key:
                                    b_tags, b_val = ("armor", "shield", "helmet", "boots"), 3.0
                                elif "fanny" in bag_key or "haste" in bag_key or "speed" in bag_key:
                                    b_tags, b_val = ("weapon", "armor", "accessory", "pet", "food"), 3.5
                                elif "stamina" in bag_key:
                                    b_tags, b_val = ("weapon", "melee", "ranged"), 3.0
                                elif "thorn" in bag_key:
                                    b_tags, b_val = ("weapon", "armor", "shield", "plant"), 3.0
                                elif "crit" in bag_key or "luck" in bag_key:
                                    b_tags, b_val = ("weapon", "accessory"), 2.5
                                elif "mana" in bag_key or "star" in bag_key:
                                    b_tags, b_val = ("magic", "accessory", "weapon", "gem"), 2.5
                                elif "mining" in bag_key:
                                    b_tags, b_val = ("mineral", "gem", "ore", "coal", "weapon"), 3.0
                                self._tracker.record_bag_expansion(
                                    newly,
                                    bonus_tags=b_tags,
                                    bonus_value=b_val,
                                    cost=go.cost or 0,
                                )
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
                        # PM-061: When a bag unlocks fresh cells while a Relic/Unique/Epic+ item
                        # sits in Storage, immediately rescue it before cheap common shop items
                        # steal the new pocket.
                        if (
                            is_bag_offer
                            and self._settle_delay_s > 0
                            and last_frame is not None
                            and time.monotonic() < turn_deadline - 6.0 * lat_scale
                        ):
                            st_check_ids = list(current_state.grid.storage_items or ())
                            if not st_check_ids and self._tracker is not None:
                                st_check_ids = list(
                                    getattr(self._tracker, "storage_items", ()) or ()
                                )
                            has_high_st = any(
                                (
                                    (c_st := self._catalog.items.get(sid)) is not None
                                    and (
                                        str(c_st.rarity).lower()
                                        in ("relic", "unique", "special", "mythic", "legendary", "epic")
                                        or bool(
                                            {str(t).lower() for t in getattr(c_st, "tags", ())}
                                            & {"relic", "unique"}
                                        )
                                    )
                                )
                                for sid in st_check_ids
                            )
                            if has_high_st:
                                self._think(
                                    "RESCUE",
                                    "Fresh bag unlocked with Relic/Unique/Epic+ in Storage — rescuing priority item now",
                                )
                                bag_st_dl = min(
                                    turn_deadline - 4.0 * lat_scale,
                                    time.monotonic() + 8.0 * lat_scale,
                                )
                                last_frame, current_state = self._rescue_storage_sweep(
                                    last_frame,
                                    current_state,
                                    cal,
                                    dy_off,
                                    executed_ops,
                                    max_items=2,
                                    skip_bags=True,
                                    deadline_ts=bag_st_dl,
                                )
                                last_frame = self._close_storage_drawer_if_open(
                                    last_frame, cal, executed_ops
                                )
                        did_shop_op = True
                        break

            if not did_shop_op:
                step_obs = replace(
                    obs_board,
                    gold=gold,
                    empty_cells=tuple(empty_cells),
                    round_num=current_state.round_num or 1,
                )
                # Offers that did not execute a buy (either unaffordable or failed placement)
                # feed directly into ShopPlanner.plan_step for lock -> banish -> reroll -> fight.
                post_buy_offers = [
                    replace(off, can_fit=False) for off in planned_scored_offers
                ]

                # 1. Reserve/Lock any high-value unaffordable offer (within 5g) via ShopPlanner.
                if initial_frame is not None and post_buy_offers:
                    lock_step = self._shop_planner.plan_step(
                        step_obs,
                        post_buy_offers,
                        can_lock=True,
                        can_banish=False,
                        max_rerolls=0,
                        already_locked_labels=self._locked_item_names,
                    )
                    if lock_step.action == "lock" and lock_step.slot_index is not None:
                        lock_offer, _ltip, lock_lbl, _lrar = offer_meta_by_slot[lock_step.slot_index]
                        if lock_lbl and self._try_lock_offer(lock_offer, lock_lbl, cal, executed_ops):
                            tried_slots.add(lock_offer.slot_index)
                            self._think(
                                "LOCK",
                                f"Locked {lock_lbl} ({lock_offer.cost}g, score {lock_step.score:+.1f}) for next turn",
                            )
                        post_buy_offers = [
                            off for off in post_buy_offers if off.slot_index != lock_step.slot_index
                        ]

                # 2. Strategic rarity-pool thinning via ShopPlanner (banish Mythic > Legendary > Epic > Rare
                # BEFORE rerolling so subsequent rerolls hit a tighter high-rarity pool).
                # PM-027: Don't let slow Banish (~25-31s) starve Reroll #1 when gold >= 4.
                banish_margin_s = 40.0 if (rerolls == 0 and gold >= 4) else 15.0
                can_banish_now = (
                    initial_frame is not None
                    and bool(post_buy_offers)
                    and (self._settle_delay_s <= 0 or time.monotonic() < turn_deadline - banish_margin_s)
                )
                if can_banish_now:
                    did_banish = False
                    attempted_banish = False
                    b_cost = 0
                    b_offer = None
                    failed_offer = None
                    cand_rar = ""
                    cand_lbl = ""
                    banish_pool = list(post_buy_offers)
                    while banish_pool:
                        banish_step = self._shop_planner.plan_step(
                            step_obs,
                            banish_pool,
                            can_lock=False,
                            can_banish=True,
                            banish_uses=self._banish_uses,
                            turn_banishes=banishes,
                            max_rerolls=0,
                        )
                        if banish_step.action != "banish" or banish_step.slot_index is None:
                            break
                        cand_offer, _btip, cand_lbl, cand_rar = offer_meta_by_slot[banish_step.slot_index]
                        attempted_banish = True
                        did_banish, b_cost = self._try_banish_junk(
                            cand_offer,
                            cal,
                            gold,
                            executed_ops,
                            rarity=cand_rar,
                            item_name=cand_lbl,
                        )
                        if did_banish:
                            b_offer = cand_offer
                        else:
                            failed_offer = cand_offer
                        # Fail-closed: never chain a second Banish attempt in the same pass
                        # after a failed or mismatched attempt.
                        break
                    if did_banish and b_offer is not None:
                        banishes += 1
                        self._think(
                            "BANISH",
                            f"Banished {cand_rar.upper()} {cand_lbl} (-{b_cost}g) to thin rarity pool",
                            meta={"name": cand_lbl, "rarity": cand_rar, "cost": b_cost},
                        )
                        if self._tracker is not None:
                            self._tracker.gold = max(0, self._tracker.gold - b_cost)
                        if current_state.gold is not None:
                            current_state.gold = max(0, current_state.gold - b_cost)
                        frame_b = self._controller.screencap()
                        last_frame = frame_b
                        refreshed_b = _fast_refresh(frame_b)
                        if refreshed_b.screen == ScreenState.SHOP and refreshed_b.shop_offers:
                            if self._tracker is not None:
                                current_state, weapons_bought = self._reconcile_tracker_state(
                                    refreshed_b, frame_b
                                )
                            else:
                                current_state = refreshed_b
                            tried_slots.discard(b_offer.slot_index)
                            slot_tooltips.pop(b_offer.slot_index, None)
                            announced_skips = {k for k in announced_skips if k[0] != b_offer.slot_index}
                        continue
                    if attempted_banish:
                        # Immediately resync live state & gold after any failed/mismatched Banish
                        # so downstream rerolls never act on stale gold or leave an overlay stuck.
                        frame_b = self._controller.screencap()
                        if frame_b is not None:
                            frame_b = self._dismiss_dimmed_modal_if_open(frame_b, executed_ops)
                            last_frame = frame_b
                        observed_gold: int | None = None
                        refreshed_b: GameState | None = None
                        if frame_b is not None:
                            refreshed_b = _fast_refresh(frame_b)
                            observed_gold = refreshed_b.gold
                            if observed_gold is None and hasattr(self._recognizer, "parse_hud_int"):
                                observed_gold = self._recognizer.parse_hud_int(frame_b, "gold")
                        if observed_gold is None:
                            observed_gold = getattr(self, "_last_banish_after_gold", None)
                        if refreshed_b is not None and refreshed_b.screen == ScreenState.SHOP:
                            if observed_gold is not None and refreshed_b.gold is None:
                                refreshed_b = refreshed_b.model_copy(update={"gold": observed_gold})
                            if self._tracker is not None:
                                if observed_gold is not None:
                                    self._tracker.gold = observed_gold
                                current_state, weapons_bought = self._reconcile_tracker_state(
                                    refreshed_b, frame_b
                                )
                            else:
                                current_state = refreshed_b
                            resync_obs = self._board_observer.observe(
                                last_frame,
                                current_state,
                                self._tracker,
                                weapons_count_override=weapons_bought,
                            )
                            empty_cells = list(resync_obs.empty_cells)
                        if observed_gold is not None:
                            if observed_gold < gold:
                                self._think(
                                    "BANISH",
                                    f"Unexpected gold change after failed Banish of {cand_lbl or 'item'} ({gold}g -> {observed_gold}g) — resyncing live gold",
                                    level="warn",
                                    meta={
                                        "gold_before": gold,
                                        "gold_after": observed_gold,
                                        "name": cand_lbl,
                                    },
                                )
                                if failed_offer is not None:
                                    tried_slots.discard(failed_offer.slot_index)
                                    slot_tooltips.pop(failed_offer.slot_index, None)
                            gold = observed_gold
                            current_state.gold = observed_gold
                            if self._tracker is not None:
                                self._tracker.gold = observed_gold
                        step_obs = replace(
                            step_obs,
                            gold=gold,
                            empty_cells=tuple(empty_cells),
                        )

                if self._settle_delay_s > 0 and not current_state.shop_offers:
                    # Never spam reroll behind a Relic/Boon modal when 0 shop offers are visible;
                    # attempt modal dismissal once and re-recognize, otherwise exit cleanly.
                    last_frame, current_state, weapons_bought = self._handle_preturn_relic_or_boon(
                        last_frame, current_state, cal, weapons_bought, executed_ops, _recognize_game_state
                    )
                    last_frame = self._dismiss_dimmed_modal_if_open(last_frame, executed_ops)
                    if last_frame is not None:
                        refreshed_m = _fast_refresh(last_frame)
                        if refreshed_m.screen == ScreenState.SHOP and refreshed_m.shop_offers:
                            if self._tracker is not None:
                                current_state, weapons_bought = self._reconcile_tracker_state(
                                    refreshed_m, last_frame
                                )
                            else:
                                current_state = refreshed_m
                            tried_slots.clear()
                            bought_slots.clear()
                            slot_tooltips.clear()
                            continue
                    break

                max_rr = self._shop_planner.default_max_rerolls(step_obs)
                if self._settle_delay_s > 0:
                    if _has_placement_room(cal, current_state.grid.unlocked_mask, empty_cells):
                        max_rr = max(max_rr, SHOP_LIVE_MAX_REROLLS)
                    elif rerolls >= max_rr:
                        self._think(
                            "REROLL",
                            "No extra rerolls: no empty bag cell and no floor pocket for a new bag",
                            level="muted",
                        )
                reroll_plan = self._shop_planner.plan_step(
                    step_obs,
                    (),
                    rerolls_used=rerolls,
                    max_rerolls=max_rr,
                    can_lock=False,
                    can_banish=False,
                )
                if reroll_plan.action == "reroll" and (
                    self._settle_delay_s <= 0 or time.monotonic() < turn_deadline - 4.0
                ):
                    btn = _button_center(cal, "reroll")
                    if btn is None:
                        break
                    rr_cost = reroll_cost(rerolls + 1)
                    if gold < rr_cost:
                        break
                    gold_before_reroll = gold
                    pre_rr_frame = last_frame
                    pre_rr_sig = tuple(
                        (o.slot_index, o.cost, o.item_id) for o in current_state.shop_offers
                    )
                    self._gestures.click(*btn)
                    executed_ops.append({"kind": "reroll", "cost": rr_cost, "gold_before": gold_before_reroll})
                    rerolls += 1
                    self._think(
                        "REROLL",
                        f"Reroll #{rerolls}/{max_rr} (-{rr_cost}g, {max(0, gold - rr_cost)}g left)",
                        meta={"rerolls": rerolls, "cost": rr_cost, "gold_after": max(0, gold - rr_cost)},
                    )
                    tried_slots.clear()
                    bought_slots.clear()
                    slot_tooltips.clear()
                    announced_skips.clear()
                    if self._tracker is not None:
                        self._tracker.gold = max(0, self._tracker.gold - rr_cost)
                    if current_state.gold is not None:
                        current_state.gold = max(0, current_state.gold - rr_cost)
                else:
                    self._think(
                        "THINK",
                        f"Ending shop phase: {reroll_plan.reason} (gold={gold}g, rerolls={rerolls}/{max_rr})",
                        meta={"gold": gold, "rerolls": rerolls, "max_rerolls": max_rr},
                    )
                    break

            if executed_ops and executed_ops[-1]["kind"] == "reroll":
                rr_gold_before = executed_ops[-1].get("gold_before")
                if self._settle_delay_s > 0:
                    # PM-067: Scale post-reroll settle with SwiftShader latency (1.2*lat_scale,
                    # capped at 2.2s) so slow renders never capture the stale pre-reroll shop.
                    rr_wait_s = min(2.2, max(self._settle_delay_s, 1.2 * lat_scale))
                    time.sleep(rr_wait_s)
                frame = self._controller.screencap()
                last_frame = frame
                refreshed = _fast_refresh(frame)

                def _calc_shop_roi_diff(cur_f: Any, prev_f: Any) -> float:
                    if (
                        prev_f is None
                        or cur_f is None
                        or not hasattr(prev_f, "shape")
                        or not hasattr(cur_f, "shape")
                        or prev_f.shape != cur_f.shape
                        or len(cur_f.shape) < 2
                    ):
                        return 0.0
                    import numpy as np

                    fh_rr = cur_f.shape[0]
                    y0_rr, y1_rr = int(fh_rr * 0.14), int(fh_rr * 0.46)
                    return float(
                        np.abs(
                            cur_f[y0_rr:y1_rr, :].astype(np.float32)
                            - prev_f[y0_rr:y1_rr, :].astype(np.float32)
                        ).mean()
                    )

                ref_actionable = sum(
                    1
                    for o in refreshed.shop_offers
                    if o.cost is not None and o.drag_xy is not None
                )
                init_roi_diff = _calc_shop_roi_diff(frame, pre_rr_frame)
                gold_unchanged = (
                    isinstance(rr_gold_before, int)
                    and rr_gold_before >= 1
                    and refreshed.gold is not None
                    and refreshed.gold >= rr_gold_before
                )
                needs_rr_settle_retry = self._settle_delay_s > 0 and (
                    ref_actionable < 2
                    or (
                        type(self._controller).__name__ != "DryRunController"
                        and pre_rr_frame is not None
                        and (gold_unchanged or init_roi_diff < 5.0)
                    )
                )
                if needs_rr_settle_retry:
                    time.sleep(1.0)
                    retry_rr = self._controller.screencap()
                    if retry_rr is not None:
                        retry_ref = _fast_refresh(retry_rr)
                        retry_actionable = sum(
                            1
                            for o in retry_ref.shop_offers
                            if o.cost is not None and o.drag_xy is not None
                        )
                        retry_roi_diff = _calc_shop_roi_diff(retry_rr, pre_rr_frame)
                        retry_gold_dropped = (
                            isinstance(rr_gold_before, int)
                            and retry_ref.gold is not None
                            and retry_ref.gold < rr_gold_before
                        )
                        if retry_ref.screen == ScreenState.SHOP and (
                            retry_actionable > ref_actionable
                            or (
                                retry_actionable >= ref_actionable
                                and (retry_gold_dropped or retry_roi_diff > init_roi_diff)
                            )
                        ):
                            frame = retry_rr
                            last_frame = retry_rr
                            refreshed = retry_ref
                if (
                    self._settle_delay_s > 0
                    and isinstance(rr_gold_before, int)
                    and rr_gold_before >= 1
                    and refreshed.gold is not None
                    and refreshed.gold >= rr_gold_before
                ):
                    # PM-017: Distinguish 0g free rerolls (shop visibly refreshed) from blocked overlays.
                    post_rr_sig = tuple(
                        (o.slot_index, o.cost, o.item_id) for o in refreshed.shop_offers
                    )
                    shop_roi_diff = _calc_shop_roi_diff(frame, pre_rr_frame)
                    # Opus R5 C2, PM-052a & Opus R8 W3: Require offer-signature change as a
                    # necessary condition (never let standalone shop_roi_diff>=6.0 mistake a
                    # non-dimmed modal/tooltip for a free reroll!), plus roi_diff >= 3.0 on live runs.
                    free_reroll_refreshed = (
                        frame is not None
                        and not _is_dimmed_modal_open(frame)
                        and refreshed.screen == ScreenState.SHOP
                        and len(refreshed.shop_offers) >= 2
                        and bool(post_rr_sig)
                        and post_rr_sig != pre_rr_sig
                        and (
                            shop_roi_diff >= 3.0
                            or pre_rr_frame is None
                            or type(self._controller).__name__ == "DryRunController"
                        )
                    )
                    if free_reroll_refreshed:
                        if (
                            self._settle_delay_s > 0
                            and type(self._controller).__name__ != "DryRunController"
                            and hasattr(self._recognizer, "parse_hud_int")
                        ):
                            time.sleep(0.6)
                            settled_rr = self._controller.screencap()
                            if settled_rr is not None:
                                settled_g = self._recognizer.parse_hud_int(settled_rr, "gold")
                                if settled_g is not None and settled_g < rr_gold_before:
                                    frame = settled_rr
                                    last_frame = settled_rr
                                    refreshed = _fast_refresh(settled_rr)
                        # Opus R8 W3: If settled gold stayed equal to rr_gold_before, refund the
                        # optimistically debited rr_cost so tracker/state gold doesn't under-read.
                        if (
                            refreshed.gold is not None
                            and refreshed.gold == rr_gold_before
                            and rr_cost > 0
                        ):
                            if self._tracker is not None:
                                self._tracker.gold = rr_gold_before
                            current_state.gold = rr_gold_before
                        stuck_rerolls = 0
                        self._think(
                            "REROLL",
                            f"Free reroll confirmed ({max(0, rr_gold_before - (refreshed.gold or rr_gold_before))}g spent, {refreshed.gold}g left, roi_diff={shop_roi_diff:.1f})",
                            level="ok",
                            meta={"gold": refreshed.gold, "roi_diff": round(shop_roi_diff, 1)},
                        )
                    else:
                        # Reroll tap did not deduct gold — a Relic/Boon modal or dimmed overlay is open.
                        stuck_rerolls += 1
                        self._think(
                            "ALERT",
                            f"Reroll didn't deduct gold ({rr_gold_before}g -> {refreshed.gold}g, streak={stuck_rerolls}) — checking for Relic/Boon or dimmed modal",
                            level="warn",
                        )
                        last_frame, current_state, weapons_bought = self._handle_preturn_relic_or_boon(
                            last_frame, current_state, cal, weapons_bought, executed_ops, _recognize_game_state
                        )
                        last_frame = self._dismiss_dimmed_modal_if_open(last_frame, executed_ops)
                        if last_frame is not None:
                            refreshed = _fast_refresh(last_frame)
                        if stuck_rerolls >= 2 and (
                            refreshed.gold is None or refreshed.gold >= rr_gold_before
                        ):
                            break
                else:
                    stuck_rerolls = 0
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
                    bought_slots.clear()
                    slot_tooltips.clear()
                    announced_skips.clear()
                    pending_post_reroll_buyback_check = True
                    if self.evaluate_buyback_after_reroll(current_state) is not None:
                        pending_post_reroll_buyback_check = False
                elif self._settle_delay_s > 0 and refreshed.screen != ScreenState.SHOP:
                    # PM-060: Before exiting the shop loop on UNKNOWN (e.g. failed Banish dimmed
                    # modal or mid-shop Android ANR dialog), try dismissing once & re-parsing so
                    # rich 40g+ turns don't exit prematurely straight into Fight!.
                    if last_frame is not None:
                        pre_d_ops = len(executed_ops)
                        last_frame = self._dismiss_dimmed_modal_if_open(last_frame, executed_ops)
                        if len(executed_ops) > pre_d_ops and last_frame is not None:
                            recovered = _fast_refresh(last_frame)
                            if recovered.screen == ScreenState.SHOP and recovered.shop_offers:
                                refreshed = recovered
                                frame = last_frame
                                if self._tracker is not None:
                                    current_state, weapons_bought = self._reconcile_tracker_state(
                                        refreshed, frame
                                    )
                                else:
                                    if (
                                        not refreshed.grid.storage_items
                                        and current_state.grid.storage_items
                                    ):
                                        refreshed.grid.storage_items.extend(
                                            current_state.grid.storage_items
                                        )
                                    current_state = refreshed
                                tried_slots.clear()
                                bought_slots.clear()
                                slot_tooltips.clear()
                                announced_skips.clear()
                                continue
                    self._think(
                        "SCREEN",
                        f"Left SHOP mid-turn -> {refreshed.screen.value}; exiting shop loop",
                        level="warn",
                    )
                    # PM-069: Screen left SHOP (e.g. Defeat!/Victory!, Android ANR, or crash);
                    # set left_shop_mid_turn so CP-SAT, Storage rescue, and Fight! are bypassed.
                    left_shop_mid_turn = True
                    left_shop_screen = refreshed.screen.value
                    break

        if left_shop_mid_turn:
            self._last_sold_buyback = None
            summary = {
                "screen": left_shop_screen or current_state.screen.value,
                "round_num": current_state.round_num,
                "gold": current_state.gold,
                "buys": buys,
                "sells": sells,
                "rerolls": rerolls,
                "weapons_tracked": weapons_bought,
                "left_shop_mid_turn": True,
                "ops_count": len(executed_ops),
            }
            self.last_turn_summary = summary
            return summary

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

        before_stats = compute_board_stats(solve_grid, self._catalog, hero=self._hero_def)
        before_star_hits = before_stats.active_star_hits
        # Run live OR-Tools CP-SAT once CUDA visual sync locks board coordinates (board_count >= 2
        # and unknown_occ <= 8); moves above unknown_occ=2 are strictly gated on DINOv2-confirmed
        # disjoint src/dst cells by `_cpsat_moves_safe_with_unknown_occ` (fail closed otherwise).
        visual_cpsat_ready = (
            self._dinov2_matcher is not None
            and int(self._last_visual_sync.get("board_count", 0)) >= 2
            and len(unknown_occ) <= 8
        )
        if self._settle_delay_s > 0 and not visual_cpsat_ready:
            placed_ids = [p.item_id for p in solve_grid.placed_items]
            live_crafts: list[tuple[str, str]] = []
            for rec in self._catalog.recipes.values():
                ing_a, ing_b = rec.ingredients
                if (ing_a == ing_b and placed_ids.count(ing_a) >= 2) or (
                    ing_a != ing_b and ing_a in placed_ids and ing_b in placed_ids
                ):
                    live_crafts.append((ing_a, ing_b))
            solution = PlacementSolution(
                status="LIVE_BYPASSED",
                placements=list(solve_grid.placed_items),
                unplaced_instance_ids=list(solve_grid.storage_items),
                objective_value=0.0,
                active_star_hits=before_star_hits,
                craft_pairs=live_crafts,
                solve_ms=0.0,
            )
            moves: list[MoveOp] = []
            self._think(
                "CPSAT",
                f"Bypassed live CP-SAT (visual sync not locked: board={int(self._last_visual_sync.get('board_count', 0))}, unknown_occ={len(unknown_occ)}, stars={before_star_hits}, crafts={len(live_crafts)})",
                level="muted",
            )
        else:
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

        before_craft_count = before_stats.craft_pair_count
        src_rot_by_cell: dict[tuple[str, Coord], Rotation] = {
            (p.item_id, p.origin): p.rotation for p in solve_grid.placed_items
        }
        cpsat_gain_ok = len(solution.craft_pairs) > before_craft_count or (
            len(solution.craft_pairs) >= before_craft_count
            and solution.active_star_hits >= before_star_hits + 2
        )
        live_moves = (
            _safe_live_cpsat_slice(
                moves,
                max_ops=3 if self._settle_delay_s > 0 else 4,
                allow_storage_swaps=(self._settle_delay_s <= 0 and len(unknown_occ) <= 2),
            )
            if initial_frame is not None
            else moves
        )
        # Allow visually-guarded live CP-SAT repacking (max 3 non-cyclic moves) when CUDA visual
        # sync is locked and CP-SAT finds strictly more ready craft pairs or +2 star gain
        # without losing crafts (PM-015). For 2 < unknown_occ <= 4, apply ONLY if every moved
        # item is positively DINOv2-confirmed on the current frame and all src/dst cells are
        # strictly disjoint from unknown_occ (fail closed otherwise).
        cpsat_visual_placed: list[PlacedItem] = list(self._last_visual_placed)
        if not cpsat_visual_placed and isinstance(self._last_visual_sync.get("board_placements"), list):
            for idx_bp, entry in enumerate(self._last_visual_sync["board_placements"]):
                if (
                    isinstance(entry, dict)
                    and isinstance(entry.get("item_id"), str)
                    and isinstance(entry.get("origin"), (list, tuple))
                    and len(entry["origin"]) == 2
                ):
                    cpsat_visual_placed.append(
                        PlacedItem(
                            instance_id=f"dino_sync_{idx_bp}",
                            item_id=entry["item_id"],
                            origin=Coord(row=int(entry["origin"][0]), col=int(entry["origin"][1])),
                            rotation=int(entry.get("rotation", 0) or 0),  # type: ignore[arg-type]
                        )
                    )
        unknown_occ_safe = len(unknown_occ) <= 2 or (
            len(unknown_occ) <= 8
            and _cpsat_moves_safe_with_unknown_occ(
                live_moves,
                src_rot_by_cell=src_rot_by_cell,
                visual_placed=cpsat_visual_placed,
                unknown_occ=unknown_occ,
                catalog=self._catalog,
                unlocked_mask=current_state.grid.unlocked_mask,
            )
        )
        should_repack = (
            (self._settle_delay_s <= 0 or visual_cpsat_ready)
            and (
                (initial_frame is None and (solution.craft_pairs or solution.active_star_hits > 0))
                or (
                    initial_frame is not None
                    and unknown_occ_safe
                    and cpsat_gain_ok
                )
            )
        )
        if should_repack:
            if self._settle_delay_s > 0 and live_moves:
                self._think(
                    "CPSAT",
                    f"Live CP-SAT ({solution.status}): stars {before_star_hits}->{solution.active_star_hits}, "
                    f"crafts={before_craft_count}->{len(solution.craft_pairs)}, executing {len(live_moves)} guarded moves"
                    + (f" (unknown_occ={len(unknown_occ)} disjoint)" if len(unknown_occ) > 2 else ""),
                )
            applied_any = False
            aborted_repack = False
            applied_moves: list[tuple[MoveOp, Rotation]] = []
            for op in live_moves:
                raw_live_occ_before: set[Coord] | None = (
                    self._recognizer.detect_occupied_cells(
                        last_frame, current_state.grid.unlocked_mask
                    )
                    if last_frame is not None
                    and initial_frame is not None
                    and hasattr(self._recognizer, "detect_occupied_cells")
                    else None
                )
                live_occ_before: set[Coord] | None = (
                    _verified_occupied_cells(
                        raw_live_occ_before,
                        current_state.grid.placed_items,
                        self._catalog,
                        current_state.grid.unlocked_mask,
                    )
                    if raw_live_occ_before is not None
                    else None
                )
                pre_occ = len(raw_live_occ_before) if raw_live_occ_before is not None else None
                src_rot: Rotation = (
                    src_rot_by_cell.get((op.item_id, op.src_cell), 0)
                    if op.src_cell is not None
                    else 0
                )
                src_fp: set[Coord] = set()
                dst_fp: set[Coord] = set()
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
                        skip_why = (
                            "dst_locked"
                            if not dst_all_unlocked
                            else ("src_empty" if not src_has_item else "dst_occupied")
                        )
                        self._think(
                            "CPSAT",
                            f"Skipped CP-SAT move {op.item_id} ({op.src_cell.row},{op.src_cell.col})->({op.dst_cell.row},{op.dst_cell.col}): {skip_why}",
                            level="muted",
                        )
                        continue
                self._think(
                    "CPSAT",
                    f"Executing CP-SAT {op.kind}: {op.item_id}"
                    + (f" ({op.src_cell.row},{op.src_cell.col})" if op.src_cell is not None else "")
                    + (f"->({op.dst_cell.row},{op.dst_cell.col})" if op.dst_cell is not None else "")
                    + (f" rot+{op.rotation_steps * 90}°" if op.rotation_steps % 4 else ""),
                )
                self._execute_move_op(op, cal, src_rotation=src_rot)
                executed_ops.append({"kind": op.kind, "item_id": op.item_id})
                applied_any = True
                if initial_frame is not None and op.kind in ("move_on_board", "move_from_storage"):
                    if self._settle_delay_s > 0:
                        time.sleep(0.32)
                    post_mv = self._controller.screencap()
                    last_frame = post_mv
                    if (
                        pre_occ is not None
                        and raw_live_occ_before is not None
                        and hasattr(self._recognizer, "detect_occupied_cells")
                    ):
                        post_occ_set = self._recognizer.detect_occupied_cells(
                            post_mv, current_state.grid.unlocked_mask
                        )
                        post_occ = len(post_occ_set)
                        unintended_displaced = (raw_live_occ_before - src_fp) - post_occ_set
                        dst_landed = (not dst_fp) or bool(post_occ_set & dst_fp)
                        # Guard: tolerate 1-cell shimmer when total occupancy did not drop and destination landed.
                        if post_occ < pre_occ or len(unintended_displaced) >= 2 or not dst_landed:
                            self._think(
                                "CPSAT",
                                f"Aborted CP-SAT repack after {op.item_id}: occ {pre_occ}->{post_occ}, displaced={len(unintended_displaced)}, landed={dst_landed}",
                                level="warn",
                            )
                            aborted_repack = True
                            break
                applied_moves.append((op, src_rot))
            if self._tracker is not None and applied_any and not aborted_repack:
                self._tracker.apply_solution(solution, catalog=self._catalog)
                # Keep cached visual placements synchronized with successfully executed moves.
                if self._last_visual_placed:
                    updated_vis = list(self._last_visual_placed)
                    for mv_op, mv_src_rot in applied_moves:
                        if mv_op.kind != "move_on_board" or mv_op.src_cell is None or mv_op.dst_cell is None:
                            continue
                        mv_dst_rot: Rotation = ((mv_src_rot + mv_op.rotation_steps * 90) % 360)  # type: ignore[assignment]
                        for idx_v, vp in enumerate(updated_vis):
                            if vp.item_id == mv_op.item_id and vp.origin == mv_op.src_cell:
                                updated_vis[idx_v] = vp.model_copy(
                                    update={"origin": mv_op.dst_cell, "rotation": mv_dst_rot}
                                )
                                break
                    self._last_visual_placed = updated_vis
                    if isinstance(self._last_visual_sync, dict) and "board_placements" in self._last_visual_sync:
                        self._last_visual_sync["board_placements"] = [
                            {
                                "item_id": p.item_id,
                                "origin": [p.origin.row, p.origin.col],
                                "rotation": int(p.rotation),
                            }
                            for p in updated_vis
                        ]
            elif aborted_repack:
                # Board visual state may have diverged mid-repack; fail closed downstream.
                self._last_visual_placed = []
                if isinstance(self._last_visual_sync, dict):
                    self._last_visual_sync.pop("board_placements", None)
        elif self._settle_delay_s > 0 and visual_cpsat_ready:
            self._think(
                "CPSAT",
                f"CP-SAT kept current board ({solution.status}: stars {before_star_hits}->{solution.active_star_hits}, crafts={len(solution.craft_pairs)}, unknown_occ={len(unknown_occ)})",
                level="muted",
            )

        # Final storage sweep before Fight! — on live runs, ONLY run when Storage actually contains blobs!
        pre_final_blobs = (
            _find_storage_item_blobs(last_frame, cal)
            if last_frame is not None and self._settle_delay_s > 0
            else []
        )
        if bool(pre_final_blobs) or self._settle_delay_s <= 0:
            rescue_budget_s = (
                20.0 if len(pre_final_blobs) >= 5 else (14.0 if len(pre_final_blobs) >= 2 else 10.0)
            ) * lat_scale
            post_rescue_dl = time.monotonic() + rescue_budget_s if self._settle_delay_s > 0 else None
            last_frame, current_state = self._rescue_storage_sweep(
                last_frame, current_state, cal, dy_off, executed_ops, deadline_ts=post_rescue_dl
            )

        # Post-shop Storage overflow cleanup (PM-031): scale max_sells & time budget dynamically
        # when 4+ non-bag items remain stranded after final rescue so Storage drains faster than
        # generator heroes spawn clutter (converting excess spawns into free gold!).
        post_nonbag_cnt = (
            sum(
                1
                for b in _find_storage_item_blobs(last_frame, cal)
                if not b["is_likely_bag"]
            )
            if self._settle_delay_s > 0 and last_frame is not None
            else 0
        )
        if post_nonbag_cnt >= 4:
            if post_nonbag_cnt >= 8:
                post_max_sells = 6
                post_sell_budget_s = min(55.0, max(35.0, 18.0 * lat_scale))
            elif post_nonbag_cnt >= 5:
                post_max_sells = 4
                post_sell_budget_s = min(32.0, max(20.0, 12.0 * lat_scale))
            else:
                post_max_sells = 2
                post_sell_budget_s = 8.0 * lat_scale
            last_frame, current_state, post_storage_sells = self._sell_storage_sweep(
                last_frame,
                current_state,
                cal,
                executed_ops,
                max_sells=post_max_sells,
                deadline_ts=time.monotonic() + post_sell_budget_s,
            )
            sells += post_storage_sells

        if last_frame is not None:
            last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        # Critical Storage / Board Spill Failsafe (post-shop / pre-Fight): engage if a mid-turn
        # rescue circuit-breaker tripped or Storage remains critically jammed before Fight!.
        if self._settle_delay_s > 0 and last_frame is not None:
            fs_post_blobs = _find_storage_item_blobs(last_frame, cal)
            fs_post_occ = (
                self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                if hasattr(self._recognizer, "detect_occupied_cells")
                else set()
            )
            fs_post_empty = len(
                _find_empty_unlocked_cells(current_state.grid.unlocked_mask, fs_post_occ)
            )
            fs_post_should, fs_post_reason = assess_critical_storage_failsafe(
                storage_blob_count=len(fs_post_blobs),
                empty_cells=fs_post_empty,
                critical_spill_detected=bool(getattr(self, "_critical_spill_detected", False)),
                consecutive_jammed_turns=int(getattr(self, "_consecutive_jammed_storage_turns", 0)),
                board_occ_drop=int(getattr(self, "_critical_spill_occ_drop", 0)),
                round_num=int(current_state.round_num or 1),
            )
            if fs_post_should:
                fs_post_budget_s = min(40.0 * lat_scale, 48.0)
                last_frame, current_state, fs_post_rep = self._run_critical_storage_failsafe(
                    last_frame,
                    current_state,
                    cal,
                    dy_off,
                    executed_ops,
                    reason=f"pre_fight:{fs_post_reason}",
                    deadline_ts=time.monotonic() + fs_post_budget_s,
                )
                failsafe_events.append(fs_post_rep)
                sells += int(fs_post_rep.get("sold", 0))

        # Board configuration confirmation check: optimize star-bearing items & rearrange empty bags if needed.
        board_config_report: dict[str, Any] = {}
        if initial_frame is not None and last_frame is not None:
            confirm_dl = time.monotonic() + 8.0 * lat_scale if self._settle_delay_s > 0 else None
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
                    self._tracker.apply_pending_crafts(self._catalog)
                if current_state.gold is not None:
                    current_state.gold = max(0, current_state.gold - h_cost)
                last_frame = self._controller.screencap()

        # Capture exact pre-fight Shop + Inventory + Storage frame before tapping Fight!.
        last_frame, current_state, prefight_storage_blobs = self._finalize_prefight_and_fight(
            last_frame, current_state, cal, dy_off, executed_ops
        )
        if prefight_storage_blobs >= FAILSAFE_PERSISTENT_JAM_BLOBS:
            self._consecutive_jammed_storage_turns += 1
        else:
            self._consecutive_jammed_storage_turns = 0
        # In-game store-sell-memory expires when the shop turn ends.
        self._last_sold_buyback = None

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
            "hero": self._hero,
            "round_num": current_state.round_num,
            "gold": current_state.gold,
            "buys": buys,
            "sells": sells,
            "rerolls": rerolls,
            "weapons_tracked": weapons_bought,
            "visual_sync": dict(self._last_visual_sync),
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
            "failsafe_events": failsafe_events,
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
            self._gestures.drag(x1, y1, x2, y2, duration_ms=450)
        elif op.src_cell is not None and op.dst_cell is not None:
            x1, y1 = _footprint_center(active_cal, op.src_cell, item_def, src_rotation)
            x2, y2 = _footprint_center(active_cal, op.dst_cell, item_def, dst_rotation)
            y2 = min(
                active_cal.resolution.height
                - max(60, round(110 * active_cal.resolution.height / 2400)),
                y2 + dy_off,
            )
            if op.rotation_steps % 4 != 0:
                self._gestures.drag_and_rotate(
                    x1, y1, x2, y2, op.rotation_steps, tap_x=tap_x, tap_y=tap_y, duration_ms=450
                )
            else:
                self._gestures.drag(x1, y1, x2, y2, duration_ms=450)
        elif op.kind == "move_to_storage" and op.src_cell is not None:
            x1, y1 = _footprint_center(active_cal, op.src_cell, item_def, src_rotation)
            x2, y2 = _storage_center(active_cal, slot_idx)
            self._gestures.drag(x1, y1, x2, y2, duration_ms=450)
        elif op.kind == "move_from_storage" and op.dst_cell is not None:
            x1, y1 = _storage_center(active_cal, slot_idx)
            x2, y2 = _footprint_center(active_cal, op.dst_cell, item_def, dst_rotation)
            y2 = min(
                active_cal.resolution.height
                - max(60, round(110 * active_cal.resolution.height / 2400)),
                y2 + dy_off,
            )
            if op.rotation_steps % 4 != 0:
                self._gestures.drag_and_rotate(
                    x1, y1, x2, y2, op.rotation_steps, tap_x=tap_x, tap_y=tap_y, duration_ms=450
                )
            else:
                self._gestures.drag(x1, y1, x2, y2, duration_ms=450)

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
