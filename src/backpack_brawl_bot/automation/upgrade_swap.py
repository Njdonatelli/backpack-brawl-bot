"""Upgrade swaps: replace a weak board item with a better shop offer when the board is full.

The decision (`plan_upgrade_swap`) is pure so it can be tested without a device. It ranks every
eligible board item by the board-value gain of `board - item + offer` (`board_ev.delta_ev`),
keeps only swaps whose freed cells actually seat the offer, then decides the removed item's
fate: Storage when it still has a use (a craft partner exists, or it is valuable enough to place
back once a bag adds room), otherwise sell it for gold.

`UpgradeSwapMixin._try_upgrade_swap` executes the removal on the device and verifies it. The
existing buy-and-place flow in `BackpackShopTurnAction` then seats the offer in the freed cells.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from backpack_brawl_bot.automation.board_geometry import (
    _footprint_center,
    _sell_drop_xy,
    _storage_center,
)
from backpack_brawl_bot.automation.storage_vision import _find_storage_item_blobs
from backpack_brawl_bot.models import Coord, GameState, PlacedItem, Rotation
from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.solver.board_ev import delta_ev
from backpack_brawl_bot.solver.hero_policy import HeroItemPolicy, get_hero_policy
from backpack_brawl_bot.state import TrackedItem
from backpack_brawl_bot.vision import CalibrationConfig

# A swap costs two drags and real gold, so it must beat the current board by a clear margin.
# For scale: on the 2026-12-10 Skara board (EV 202) swapping Wooden Sword for Carp scored +26.
MIN_SWAP_DELTA_EV = 5.0
MAX_SWAPS_PER_TURN = 3
# Storage holds a handful of items before it starts to bury them; past this, sell instead of keep.
STORAGE_KEEP_MAX_BLOBS = 4
KEEP_RARITIES = frozenset({"epic", "legendary", "mythic"})
HIGH_TIER_RARITIES = frozenset({"epic", "legendary", "mythic", "unique", "relic"})
NEVER_SWAP_RARITIES = frozenset({"relic", "unique"})
ZERO_WEAPON_ENDGAME_MIN_ROUND = 14
ZERO_WEAPON_ENDGAME_MIN_ENGINE_ITEMS = 4
# Tempo Relics / econ Uniques verified as optimal R13+ liquidations in S6-S8 high-ELO playbooks.
LIQUIDATABLE_TEMPO_RELICS_UNIQUES = frozenset(
    {
        "jovial_jewel",
        "fire_lord_s_brand",
        "venomous_pincer",
        "exhaustion_stone",
        "rickety_mining_cart",
        "sponsor_s_banner",
        "grandpaw_s_pepper_mill",
        "rat_king_s_crown",
        "frostwing",
    }
)


@dataclass(frozen=True)
class SwapPlan:
    """One board item to remove so `offer_id` can be seated in the cells it frees."""

    victim: TrackedItem
    victim_cells: tuple[Coord, ...]
    offer_id: str
    delta_ev: float
    keep_in_storage: bool
    fate_reason: str
    refund: int


def _recipe_partners(catalog: Catalog, item_id: str) -> list[tuple[str, str]]:
    """Return `(partner_id, result_id)` for every recipe that uses `item_id`."""
    out: list[tuple[str, str]] = []
    for rec in catalog.recipes.values():
        a, b = rec.ingredients
        if a == item_id:
            out.append((b, rec.result_id))
        elif b == item_id:
            out.append((a, rec.result_id))
    return out


def _has_verified_zero_weapon_engine(
    placed: list[TrackedItem], catalog: Catalog, round_num: int
) -> bool:
    """True only when R14+ board holds >= 4 high-tier non-weapon scaling items/essences/foods."""
    if round_num < ZERO_WEAPON_ENDGAME_MIN_ROUND:
        return False
    engine_items = 0
    for ti in placed:
        if ti.is_weapon(catalog):
            continue
        idef = catalog.items.get(ti.item_id)
        if idef is None or idef.is_bag:
            continue
        if idef.rarity.lower() in HIGH_TIER_RARITIES:
            engine_items += 1
    return engine_items >= ZERO_WEAPON_ENDGAME_MIN_ENGINE_ITEMS


def _offer_allows_last_weapon_liquidation(offer_id: str | None, catalog: Catalog) -> bool:
    """Never liquidate the last weapon for a low-value common/uncommon/rare offer."""
    if offer_id is None:
        return True
    odef = catalog.items.get(offer_id)
    if odef is None:
        return False
    return odef.rarity.lower() in HIGH_TIER_RARITIES


def _is_policy_protected(
    ti: TrackedItem, idef: Any, policy: HeroItemPolicy | None
) -> bool:
    """True when the hero policy protects this item on board or marks it Tier-S."""
    if policy is None:
        return False
    if policy.is_protected_board(ti.item_id) or policy.is_tier_s(ti.item_id):
        return True
    name_bits = [ti.item_id.replace("_", " ")]
    if ti.display_name:
        name_bits.append(ti.display_name)
    if idef is not None and getattr(idef, "name", None):
        name_bits.append(str(idef.name))
    probe = " ".join(name_bits)
    return policy.is_protected_board(probe) or policy.is_tier_s(probe)


def _protected_instances(
    placed: list[TrackedItem],
    catalog: Catalog,
    round_num: int,
    *,
    hero: str | None = None,
    offer_id: str | None = None,
) -> set[str]:
    """Instances never offered as swap victims.

    Bags, relic/unique items, hero policy protected/Tier-S cores, the last weapon (unless a
    verified R14+ 0-weapon endgame engine is active for an epic+ offer), items bought this round
    (no buy-then-dump churn), and one instance of each craft pair already on the board.
    """
    protected: set[str] = set()
    policy = get_hero_policy(hero) if hero else None
    counts = Counter(ti.item_id for ti in placed)
    weapons = [ti for ti in placed if ti.is_weapon(catalog)]
    for ti in placed:
        idef = catalog.items.get(ti.item_id)
        is_never_swap_rar = (
            idef is not None
            and idef.rarity.lower() in NEVER_SWAP_RARITIES
            and not (round_num >= 13 and ti.item_id.lower() in LIQUIDATABLE_TEMPO_RELICS_UNIQUES)
        )
        if (
            idef is None
            or idef.is_bag
            or is_never_swap_rar
            or _is_policy_protected(ti, idef, policy)
            or (ti.acquired_round == round_num and ti.source == "shop")
        ):
            protected.add(ti.instance_id)
    # Protect the last weapon unconditionally unless the board holds a verified 0-weapon
    # endgame engine (>= 4 high-tier non-weapon scaling items at R14+) for an epic+ offer.
    if len(weapons) <= 1 and not (
        _has_verified_zero_weapon_engine(placed, catalog, round_num)
        and _offer_allows_last_weapon_liquidation(offer_id, catalog)
    ):
        protected.update(ti.instance_id for ti in weapons)
    paired: set[str] = set()
    for rec in catalog.recipes.values():
        a, b = rec.ingredients
        if (a == b and counts[a] >= 2) or (a != b and counts[a] >= 1 and counts[b] >= 1):
            paired.update((a, b))
    seen: set[str] = set()
    for ti in placed:
        if ti.item_id in paired and ti.item_id not in seen:
            protected.add(ti.instance_id)
            seen.add(ti.item_id)
    return protected


def decide_victim_fate(
    victim_id: str,
    *,
    catalog: Catalog,
    board_ids: Iterable[str],
    storage_ids: Iterable[str],
    offer_id: str,
    storage_blobs: int,
) -> tuple[bool, str]:
    """Return `(keep_in_storage, reason)` for a removed board item.

    Keep it only when it has a later use: a craft partner is on the board, in Storage, or is
    the offer being bought; or it is epic or better, worth placing back when a bag adds room.
    A full Storage forces a sell either way.
    """
    if storage_blobs >= STORAGE_KEEP_MAX_BLOBS:
        return False, f"storage_full({storage_blobs})"
    have = Counter(board_ids)
    have.update(storage_ids)
    have[offer_id] += 1
    for partner, result in _recipe_partners(catalog, victim_id):
        # `have` excludes the victim, so one more copy is enough for a self-merge too.
        if have[partner] >= 1:
            return True, f"craft:{result}(+{partner})"
    idef = catalog.items.get(victim_id)
    rarity = idef.rarity.lower() if idef is not None else "common"
    if rarity in KEEP_RARITIES:
        return True, f"place_back_later({rarity})"
    return False, "no_later_use"


def plan_upgrade_swap(
    *,
    placed: list[TrackedItem],
    storage_ids: list[str],
    catalog: Catalog,
    hero: str,
    offer_id: str,
    offer_cost: int,
    gold: int,
    round_num: int,
    unlocked_cells: int,
    storage_blobs: int,
    can_fit: Callable[[TrackedItem, tuple[Coord, ...]], bool],
    min_delta_ev: float = MIN_SWAP_DELTA_EV,
) -> SwapPlan | None:
    """Return the best board item to swap out for `offer_id`, or None if no swap pays off.

    `can_fit(victim, victim_cells)` must say whether the offer fits once those cells are free.
    Candidates are tried in falling EV-gain order, so the first that fits is the best usable one.
    """
    if offer_id not in catalog.items or not placed:
        return None
    board_ids = [ti.item_id for ti in placed]
    protected = _protected_instances(
        placed, catalog, round_num, hero=hero, offer_id=offer_id
    )
    ranked: list[tuple[float, TrackedItem]] = []
    scored_ids: dict[str, float] = {}
    for ti in placed:
        if ti.instance_id in protected or ti.item_id not in catalog.items:
            continue
        if ti.item_id not in scored_ids:
            move = delta_ev(
                board_ids,
                offer_id,
                catalog,
                drop_item_id=ti.item_id,
                hero=hero,
                gold_cost=max(1, int(offer_cost)),
                round_num=round_num,
                unlocked_cells=unlocked_cells,
            )
            scored_ids[ti.item_id] = move.delta_ev
        gain = scored_ids[ti.item_id]
        if gain >= min_delta_ev:
            ranked.append((gain, ti))
    ranked.sort(key=lambda pair: (-pair[0], pair[1].instance_id))

    for gain, ti in ranked:
        keep, reason = decide_victim_fate(
            ti.item_id,
            catalog=catalog,
            board_ids=[b.item_id for b in placed if b.instance_id != ti.instance_id],
            storage_ids=storage_ids,
            offer_id=offer_id,
            storage_blobs=storage_blobs,
        )
        refund = 0 if keep else max(0, int(catalog.items[ti.item_id].sell_value))
        if gold + refund < offer_cost:
            continue
        cells = ti.occupied_cells(catalog)
        if not can_fit(ti, cells):
            continue
        return SwapPlan(
            victim=ti,
            victim_cells=cells,
            offer_id=offer_id,
            delta_ev=round(gain, 2),
            keep_in_storage=keep,
            fate_reason=reason,
            refund=refund,
        )
    return None


def _extract_visual_board_placements(owner: Any) -> list[tuple[str, Coord, Rotation]] | None:
    """Return DINOv2-confirmed `(item_id, origin, rotation)` triples from `owner`, or None."""
    vis_placed = getattr(owner, "_last_visual_placed", None)
    if isinstance(vis_placed, list) and vis_placed:
        out: list[tuple[str, Coord, Rotation]] = []
        for vp in vis_placed:
            if hasattr(vp, "item_id") and hasattr(vp, "origin"):
                out.append((str(vp.item_id), vp.origin, getattr(vp, "rotation", 0)))
        return out
    vis_sync = getattr(owner, "_last_visual_sync", None)
    if isinstance(vis_sync, dict) and "board_placements" in vis_sync:
        raw_list = vis_sync.get("board_placements")
        if isinstance(raw_list, list):
            out_sync: list[tuple[str, Coord, Rotation]] = []
            for entry in raw_list:
                if not isinstance(entry, dict):
                    continue
                iid = entry.get("item_id")
                orig = entry.get("origin")
                rot = int(entry.get("rotation", 0) or 0)
                if isinstance(iid, str) and isinstance(orig, (list, tuple)) and len(orig) == 2:
                    out_sync.append((iid, Coord(row=int(orig[0]), col=int(orig[1])), rot))  # type: ignore[arg-type]
            return out_sync
    return None


def _is_victim_visually_confirmed(
    owner: Any,
    *,
    victim: TrackedItem,
    victim_cells: tuple[Coord, ...],
    current_state: GameState,
    catalog: Catalog,
    round_num: int,
) -> bool:
    """Fail-closed check: positively verify `victim.item_id` occupies `victim.origin` on this frame.

    Prevents stale tracker coordinates (e.g. a previously sold/shifted Succulent cell now holding
    Enoch's Soulharvester) from being dragged to Sell or Storage.
    """
    victim_cell_set = set(victim_cells)
    vdef = catalog.items.get(victim.item_id)
    placed_items = list(current_state.grid.placed_items)

    # Reject if current_state places any OTHER item at victim.origin.
    for p in placed_items:
        if p.origin == victim.origin and p.item_id != victim.item_id:
            return False

    vis_placements = _extract_visual_board_placements(owner)
    if vis_placements is not None:
        for iid, orig, rot in vis_placements:
            if iid != victim.item_id or orig != victim.origin:
                continue
            if vdef is not None:
                vp_cells = set(
                    PlacedItem(
                        instance_id="_v", item_id=iid, origin=orig, rotation=rot
                    ).occupied_cells(vdef)
                )
                if vp_cells != victim_cell_set:
                    continue
            return not placed_items or any(
                p.item_id == victim.item_id and p.origin == victim.origin for p in placed_items
            )
        return False

    # If live DINOv2 sync is wired (or visual_sync reported 0 board items), fail closed when
    # no visual board placements were captured on this frame.
    if getattr(owner, "_dinov2_matcher", None) is not None:
        return False
    vis_sync = getattr(owner, "_last_visual_sync", None)
    if isinstance(vis_sync, dict) and vis_sync:
        return False

    # Fallback without visual_sync container: still require positive visual verification on this turn.
    for p in placed_items:
        if p.item_id != victim.item_id or p.origin != victim.origin:
            continue
        if p.instance_id.startswith("dino_") or (
            victim.source == "vision" and victim.acquired_round == round_num
        ):
            return True
    return False


class UpgradeSwapMixin:
    """Executes `plan_upgrade_swap` on the device for `BackpackShopTurnAction`."""

    def _try_upgrade_swap(
        self,
        *,
        last_frame: Any,
        cal: CalibrationConfig,
        current_state: GameState,
        offer_id: str,
        offer_label: str,
        offer_cost: int,
        offer_score: float,
        gold: int,
        round_num: int,
        occupied: set[Coord],
        empty_cells: list[Coord],
        fits_after_removal: Callable[[list[Coord], set[Coord], list[Any]], bool],
        executed_ops: list[dict[str, Any]],
        deadline_ts: float,
    ) -> tuple[bool, Any, int]:
        """Remove the weakest board item for `offer_id` when the swap pays off.

        Returns `(removed, frame, gold)`. On `removed=True` the victim's cells are verified empty
        and the tracker is updated, so the caller can recompute pockets and seat the offer.
        """
        tracker = getattr(self, "_tracker", None)
        if (
            tracker is None
            or last_frame is None
            or self._settle_delay_s <= 0
            or getattr(self, "_upgrade_swaps_this_turn", 0) >= MAX_SWAPS_PER_TURN
            or time.monotonic() > deadline_ts - 15.0
        ):
            return False, last_frame, gold

        storage_blobs = len(_find_storage_item_blobs(last_frame, cal))
        placed_items = list(current_state.grid.placed_items)

        def _can_fit(victim: TrackedItem, cells: tuple[Coord, ...]) -> bool:
            freed = set(cells)
            # Fail closed: require positive visual verification on the current frame so stale
            # tracker coordinates can never drag/sell a real item occupying those cells.
            if not _is_victim_visually_confirmed(
                self,
                victim=victim,
                victim_cells=cells,
                current_state=current_state,
                catalog=self._catalog,
                round_num=round_num,
            ):
                return False
            # Tracker and vision must agree the victim is there, or the drag grabs something else.
            if not freed <= occupied:
                return False
            hyp_empty = sorted(set(empty_cells) | freed, key=lambda c: (c.row, c.col))
            hyp_occ = set(occupied) - freed
            hyp_placed = [
                p
                for p in placed_items
                if not (p.item_id == victim.item_id and p.origin == victim.origin)
            ]
            return fits_after_removal(hyp_empty, hyp_occ, hyp_placed)

        plan = plan_upgrade_swap(
            placed=list(tracker.placed_items),
            storage_ids=list(tracker.storage_items),
            catalog=self._catalog,
            hero=getattr(self, "_hero", "ronan"),
            offer_id=offer_id,
            offer_cost=offer_cost,
            gold=gold,
            round_num=round_num,
            unlocked_cells=tracker.unlocked_cell_count(),
            storage_blobs=storage_blobs,
            can_fit=_can_fit,
        )
        if plan is None:
            self._think(
                "SWAP",
                f"Audit: no board item worth swapping for {offer_label} "
                f"(needs EV gain >= {MIN_SWAP_DELTA_EV:g} and a fit in the freed cells)",
                level="muted",
            )
            return False, last_frame, gold

        victim = plan.victim
        vdef = self._catalog.items.get(victim.item_id)
        vname = vdef.name if vdef is not None else victim.item_id
        fate = "Storage" if plan.keep_in_storage else f"sell (+{plan.refund}g)"
        self._think(
            "SWAP",
            f"Audit: {vname} @({victim.origin.row},{victim.origin.col}) is subpar vs "
            f"{offer_label} ({offer_cost}g, score {offer_score:+.1f}): board EV {plan.delta_ev:+.2f} "
            f"-> removing to {fate} [{plan.fate_reason}]",
            level="info",
            meta={
                "victim": victim.item_id,
                "offer": offer_id,
                "delta_ev": plan.delta_ev,
                "keep_in_storage": plan.keep_in_storage,
                "fate_reason": plan.fate_reason,
            },
        )

        x1, y1 = _footprint_center(cal, victim.origin, vdef, victim.rotation)
        if plan.keep_in_storage:
            x2, y2 = _storage_center(cal, 0)
        else:
            x2, y2 = _sell_drop_xy(cal)
        self._controller.drag(x1, y1, x2, y2, duration_ms=450)
        time.sleep(0.35)
        frame = self._controller.screencap()

        still = self._recognizer.detect_occupied_cells(frame, current_state.grid.unlocked_mask)
        cleared = [c for c in plan.victim_cells if c not in still]
        if len(cleared) < len(plan.victim_cells):
            self._think(
                "SWAP",
                f"Removal of {vname} not confirmed ({len(cleared)}/{len(plan.victim_cells)} cells cleared) "
                "- keeping board as is",
                level="warn",
            )
            return False, frame, gold

        new_gold = gold
        if plan.keep_in_storage:
            tracker.record_storage_add(victim.item_id, instance_id=victim.instance_id)
        else:
            tracker.record_sell(instance_id=victim.instance_id, catalog=self._catalog)
            hud = (
                self._recognizer.parse_hud_int(frame, "gold")
                if hasattr(self._recognizer, "parse_hud_int")
                else None
            )
            new_gold = int(hud) if hud is not None and hud >= gold else gold + plan.refund
            tracker.gold = new_gold
        # Remove swapped-out victim from cached visual placements so subsequent swaps stay accurate.
        vis_placed = getattr(self, "_last_visual_placed", None)
        if isinstance(vis_placed, list):
            self._last_visual_placed = [
                vp
                for vp in vis_placed
                if not (vp.item_id == victim.item_id and vp.origin == victim.origin)
            ]
        vis_sync = getattr(self, "_last_visual_sync", None)
        if isinstance(vis_sync, dict) and isinstance(vis_sync.get("board_placements"), list):
            vis_sync["board_placements"] = [
                entry
                for entry in vis_sync["board_placements"]
                if not (
                    isinstance(entry, dict)
                    and entry.get("item_id") == victim.item_id
                    and entry.get("origin") == [victim.origin.row, victim.origin.col]
                )
            ]
        self._upgrade_swaps_this_turn = getattr(self, "_upgrade_swaps_this_turn", 0) + 1
        executed_ops.append(
            {
                "kind": "upgrade_swap_out",
                "item_id": victim.item_id,
                "to": "storage" if plan.keep_in_storage else "sell",
                "for": offer_id,
                "delta_ev": plan.delta_ev,
                "reason": plan.fate_reason,
            }
        )
        self._think(
            "SWAP",
            f"Removed {vname} to {fate}; {len(cleared)} cell(s) free for {offer_label}",
            level="ok",
        )
        return True, frame, new_gold
