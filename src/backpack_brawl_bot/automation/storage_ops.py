"""Storage rescue, CP-SAT live repacking, Storage selling, and overlay dismissal helpers."""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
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
from backpack_brawl_bot.models import Coord, GameState, ItemDef, ScreenState
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.solver.hero_strategy import get_hero_profile, score_hero_offer
from backpack_brawl_bot.solver.live_repacker import plan_minimum_move_repack
from backpack_brawl_bot.solver.synergy import (
    _FORGE_BAR_CONSUMER_IDS,
    _FORGE_HERO_IDS,
    _FORGE_INTERMEDIATE_BAR_IDS,
    get_hero_capability_profile,
    lookup_item_synergy_profile,
)
from backpack_brawl_bot.vision import CalibrationConfig
from backpack_brawl_bot.vision.obb_detector import get_default_obb_detector, storage_pill_bounds
from backpack_brawl_bot.vision.tooltip import (
    ItemTooltip,
    _canonical_category_for_item,
    capture_tooltip_frame,
    parse_tooltip_texts,
    sanitize_tooltip,
)

_STORAGE_HARD_PROTECTED_RARITIES: frozenset[str] = frozenset(
    {"legendary", "mythic", "unique", "relic", "special"}
)
_PROTECTED_SPECIAL_CARRY_IDS: frozenset[str] = frozenset(
    {
        "indomitable_snowman",
        "golden_eggnog",
        "egg_bunny",
    }
)
_SEASONAL_STORAGE_CLUTTER_EXACT_IDS: frozenset[str] = frozenset(
    {
        "magic_wrapping_paper",
        "love_letter",
        "snowball",
        "snow_boulder",
        "box_of_chocolates",
        "experimental_ice_cream",
        "hot_choconut",
        "bouquet_of_roses",
    }
)
_STORAGE_SEASONAL_DINOV2_DIRECT_SELL_SCORE: float = 0.80
_STORAGE_COMBAT_GEAR_TAGS: frozenset[str] = frozenset(
    {"weapon", "melee", "ranged", "melee_weapon", "ranged_weapon", "armor", "shield", "helmet", "boots"}
)
_STORAGE_CAPACITY_ONLY_REASONS: tuple[str, ...] = (
    "stamina_cap(",
    "hard_stamina_cap(",
    "stamina_overdraft(",
    "hard_stamina_overdraft(",
    "enough_shields(",
)
_STORAGE_LOW_EV_THRESHOLD: float = -5.0
_STORAGE_DINOV2_MIN_SCORE: float = 0.72
_STORAGE_SPAWNER_DEFAULT_CAP: int = 3
# Critical Board/Storage Spill Failsafe thresholds (Buzz R10-R15 recovery).
FAILSAFE_STORAGE_JAM_BLOBS: int = 7
FAILSAFE_STORAGE_EXTREME_BLOBS: int = 9
FAILSAFE_PERSISTENT_JAM_BLOBS: int = 6
FAILSAFE_TARGET_STORAGE_BLOBS: int = 3
RESCUE_CIRCUIT_BREAKER_CONSEC_KO: int = 3
RESCUE_CIRCUIT_BREAKER_TOTAL_KO: int = 5
RESCUE_CIRCUIT_BREAKER_OCC_DROP: int = 4
_STORAGE_SPAWNER_ITEM_IDS: frozenset[str] = frozenset(
    {
        "starbloom",
        "dragonleaf",
        "cactus",
        "harvest_pumpkin",
        "caterpillar",
        "potato",
        "butter",
        "carrot",
        "bag_of_flour",
        "water_potion",
        "fly_agaric",
        "spore",
        "fleshcap",
        "rotcap",
        "mindcap",
        "iron_ore",
        "rock",
        "lumps_of_coal",
        "pebble",
        "coal",
        "sunflower",
        "poppy",
        "manuka_honey",
        "honey_bee",
        "worker_bee",
        "succulent",
        "carp",
        "brown_rat",
        "ginseng_root",
        "coconut",
        "silver_sand",
        "scrap_metal",
    }
)
_TOOLTIP_MANA_GAIN_RX = re.compile(
    r"\bgain\s+[^.\n]{0,24}\bmana\b|\bsteal\s+\d+\s+mana\b|\+\d+\s+mana\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class StorageOfferEval:
    """Hero-aware EV and safety verdict for a positively identified Storage item."""

    item_def: ItemDef
    score: float
    reason: str
    should_sell: bool
    sell_reason: str
    is_protected: bool
    protection_reason: str
    is_dead_mana_producer: bool


def _slugify_item_name(name_or_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name_or_id.strip().lower()).strip("_")


def _resolve_catalog_item(name_or_id: str, catalog: Any | None) -> ItemDef | None:
    """Resolve a name or item_id strictly to a real catalog `ItemDef` (fail closed -> None)."""
    if catalog is None or not hasattr(catalog, "items") or not name_or_id:
        return None
    slug = _slugify_item_name(name_or_id)
    if not slug:
        return None
    found = catalog.items.get(slug)
    if found is not None:
        return found
    if slug.endswith("s"):
        found = catalog.items.get(slug[:-1])
        if found is not None:
            return found
    low = name_or_id.strip().lower()
    for idef in catalog.items.values():
        if str(getattr(idef, "name", "")).strip().lower() == low:
            return idef
    return None


def _is_seasonal_storage_clutter(
    item_id: str,
    name: str = "",
    idef: ItemDef | None = None,
) -> bool:
    """Return True for shared seasonal/event `special` clutter stuck in Storage.

    Presents (`On shop entered: Open this`) never open once stranded in Storage, and
    shared event trinkets/consumables (Wrapping Paper, Love Letter, Snowballs,
    Mystery Eggs, Chocolates, Experimental Ice Cream, Hot Choconut, Bouquet of Roses)
    clog Storage and block Storage-bypass buys.

    Explicitly excludes bags, Relics/Uniques, hero-specific `special` items (e.g.
    Skara Dragon Whelplings, Sage Shinobi/Genin Nutmeg, Zahir Bargains), and strong
    shared carries (`indomitable_snowman`, `golden_eggnog`, `egg_bunny`).
    """
    if idef is not None:
        tags = {str(t).lower() for t in getattr(idef, "tags", ())}
        if idef.is_bag or bool(tags & {"bag", "relic", "unique"}):
            return False
        hero_val = str(getattr(idef, "hero", "") or "").strip().lower()
        if hero_val not in ("", "shared", "neutral"):
            return False

    slug_id = _slugify_item_name(item_id or (idef.id if idef is not None else ""))
    slug_name = _slugify_item_name(name or (idef.name if idef is not None else ""))
    candidates = {s for s in (slug_id, slug_name) if s}
    if not candidates or bool(candidates & _PROTECTED_SPECIAL_CARRY_IDS):
        return False

    for slug in candidates:
        if slug in _SEASONAL_STORAGE_CLUTTER_EXACT_IDS:
            return True
        if "present" in slug.split("_"):
            return True
        if (
            "mystery_egg" in slug
            or "filled_chocolate" in slug
            or "chocolate_gift_box" in slug
        ):
            return True
    return False


def _match_dinov2_storage_detection(
    vis_sync: Any,
    sx: int,
    sy: int,
    skip_radius: int,
    *,
    min_score: float = _STORAGE_DINOV2_MIN_SCORE,
    blob: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the closest high-confidence DINOv2 storage detection matching `(sx, sy)` or `blob` bbox.

    Elongated items (e.g. 1x3 / 3x1 `Long Present`) can have a `distanceTransform` anchor `(sx, sy)`
    near one end while DINOv2 OBB places `(det_x, det_y)` at the geometric center; checking `blob`'s
    bounding box alongside `skip_radius` prevents missed matches on wide/tall Storage items.
    """
    vis_dets = vis_sync.get("storage_detections") if isinstance(vis_sync, dict) else None
    if not isinstance(vis_dets, list):
        return None
    bx0 = bx1 = by0 = by1 = b_cx = b_cy = None
    if isinstance(blob, dict) and all(k in blob for k in ("bx", "by", "w", "h")):
        bx0 = int(blob["bx"])
        by0 = int(blob["by"])
        bw = max(1, int(blob["w"]))
        bh = max(1, int(blob["h"]))
        bx1 = bx0 + bw
        by1 = by0 + bh
        b_cx = bx0 + bw // 2
        b_cy = by0 + bh // 2

    best_det: dict[str, Any] | None = None
    best_dist = float("inf")
    for det in vis_dets:
        if not isinstance(det, dict):
            continue
        if float(det.get("score", 0.0)) < min_score:
            continue
        det_x = int(det.get("x", -9999))
        det_y = int(det.get("y", -9999))
        anchor_dist = float(max(abs(det_x - sx), abs(det_y - sy)))
        matched = anchor_dist <= skip_radius
        eff_dist = anchor_dist
        if not matched and bx0 is not None and bx1 is not None and by0 is not None and by1 is not None:
            pad = max(12, skip_radius // 2)
            if (bx0 - pad) <= det_x <= (bx1 + pad) and (by0 - pad) <= det_y <= (by1 + pad):
                matched = True
                eff_dist = float(max(abs(det_x - (b_cx or sx)), abs(det_y - (b_cy or sy))))
        if matched and eff_dist < best_dist:
            best_det = det
            best_dist = eff_dist
    return best_det


def _storage_surplus_cap_for_item(item_def: ItemDef, policy: Any) -> int | None:
    """Return the owned copy cap (board + storage) above which Storage copies must be sold.

    Applies to round-produced spawner items (default cap 3, or `policy.item_caps[iid]`) and
    explicitly capped common/uncommon non-combat-gear items. Never caps bags or Legendary+/Unique/Relic.
    """
    iid = str(item_def.id or "").strip().lower()
    if not iid:
        return None
    rarity = str(item_def.rarity or "common").strip().lower()
    tags = {str(t).lower() for t in getattr(item_def, "tags", ())}
    if item_def.is_bag or "bag" in tags:
        return None
    if rarity in _STORAGE_HARD_PROTECTED_RARITIES or bool(tags & {"relic", "unique"}):
        return None
    item_caps = getattr(policy, "item_caps", None)
    pol_cap = item_caps.get(iid) if isinstance(item_caps, dict) else None
    if iid in _STORAGE_SPAWNER_ITEM_IDS:
        return int(pol_cap) if pol_cap is not None else _STORAGE_SPAWNER_DEFAULT_CAP
    if pol_cap is not None and rarity in ("common", "uncommon"):
        category = _canonical_category_for_item(item_def)
        if category not in ("weapon", "armor", "shield", "helmet", "boots") and not (
            tags & _STORAGE_COMBAT_GEAR_TAGS
        ):
            return int(pol_cap)
    return None


def _collect_owned_item_ids(
    current_state: GameState,
    tracker: Any | None,
    vis_sync: Any = None,
    *,
    exclude_one_storage_id: str | None = None,
) -> tuple[list[str], list[str], int]:
    """Return `(board_ids, all_other_owned_ids, total_storage_count)` excluding one copy of the candidate."""
    if tracker is not None and getattr(tracker, "placed_items", None):
        board_ids = [str(p.item_id) for p in tracker.placed_items if getattr(p, "item_id", None)]
    elif current_state.grid.placed_items:
        board_ids = [str(p.item_id) for p in current_state.grid.placed_items if getattr(p, "item_id", None)]
    elif isinstance(vis_sync, dict) and isinstance(vis_sync.get("board_ids"), list):
        board_ids = [str(i) for i in vis_sync["board_ids"] if i]
    else:
        board_ids = []

    raw_storage: list[str] = []
    if tracker is not None and getattr(tracker, "storage_items", None):
        raw_storage = [
            str(i if isinstance(i, str) else getattr(i, "item_id", ""))
            for i in tracker.storage_items
            if i
        ]
    elif current_state.grid.storage_items:
        raw_storage = [str(i) for i in current_state.grid.storage_items if i]
    elif isinstance(vis_sync, dict) and isinstance(vis_sync.get("storage_ids"), list):
        raw_storage = [str(i) for i in vis_sync["storage_ids"] if i]

    # Live DINOv2 detections can see overflowing spawned items (e.g. 8 Starblooms) before tracker syncs.
    if isinstance(vis_sync, dict):
        vis_st_ids: list[str] = []
        if isinstance(vis_sync.get("storage_detections"), list):
            vis_st_ids = [
                str(d.get("item_id", "")).strip()
                for d in vis_sync["storage_detections"]
                if isinstance(d, dict)
                and d.get("item_id")
                and float(d.get("score", 0.0)) >= _STORAGE_DINOV2_MIN_SCORE
            ]
        elif isinstance(vis_sync.get("storage_ids"), list):
            vis_st_ids = [str(i) for i in vis_sync["storage_ids"] if i]
        if vis_st_ids:
            raw_counts = Counter(s.strip().lower() for s in raw_storage if s)
            vis_counts = Counter(s.strip().lower() for s in vis_st_ids if s)
            for k, v_cnt in vis_counts.items():
                if v_cnt > raw_counts[k]:
                    raw_storage.extend([k] * (v_cnt - raw_counts[k]))

    total_storage_cnt = len(raw_storage)
    other_storage = list(raw_storage)
    if exclude_one_storage_id:
        excl = exclude_one_storage_id.strip().lower()
        for idx, sid in enumerate(other_storage):
            if sid.strip().lower() == excl:
                del other_storage[idx]
                break

    return board_ids, board_ids + other_storage, max(total_storage_cnt, 1 if exclude_one_storage_id else 0)


def _item_has_any_recipe(item_id: str, catalog: Any | None) -> bool:
    if catalog is None or not item_id:
        return False
    recipes = getattr(catalog, "recipes", None)
    if isinstance(recipes, dict) and any(item_id in r.ingredients for r in recipes.values()):
        return True
    return any(item_id in m_ings for m_ings, _ in getattr(catalog, "multi_recipes", ()))


def _has_active_one_step_craft_partner(
    item_id: str,
    owned_other_ids: Iterable[str],
    catalog: Any | None,
    *,
    hero: str,
    board_ids: Iterable[str] | None = None,
    require_board_partner: bool = False,
) -> bool:
    """Return True if `item_id` completes a 1-step craft with owned items.

    When `require_board_partner=True` (crowded Storage with >=4 items), at least one craft
    partner must sit on the active board so two identical Storage items (e.g. 2x Iron Bar)
    never mutually lock each other forever.
    """
    if catalog is None or not item_id:
        return False
    owned_counts = Counter(str(i).strip().lower() for i in owned_other_ids if i)
    if not owned_counts:
        return False
    board_counts = Counter(str(i).strip().lower() for i in (board_ids or ()) if i)
    key = item_id.strip().lower()
    hero_norm = hero.strip().lower().replace("_", " ")

    def _result_hero_ok(res_id: str) -> bool:
        res_key = str(res_id or "").strip().lower()
        # Non-forge heroes without a forge consumer must not lock Storage on dead bar merges
        # (e.g. Chana iron_bar + iron_bar -> steel_bar with <4 items in Storage).
        if (
            res_key in _FORGE_INTERMEDIATE_BAR_IDS
            and hero_norm not in _FORGE_HERO_IDS
            and not (set(owned_counts) & _FORGE_BAR_CONSUMER_IDS)
        ):
            return False
        res_def = catalog.items.get(res_id) if hasattr(catalog, "items") else None
        if res_def is None:
            return True
        rh = str(getattr(res_def, "hero", "") or "").strip().lower().replace("_", " ")
        return rh in ("", "shared", hero_norm)

    recipes = getattr(catalog, "recipes", None)
    if isinstance(recipes, dict):
        for rec in recipes.values():
            ings = tuple(str(i).strip().lower() for i in rec.ingredients)
            if key not in ings or len(ings) < 2:
                continue
            other = ings[1] if ings[0] == key else ings[0]
            partner_ok = (
                board_counts[other] >= 1 if require_board_partner else owned_counts[other] >= 1
            )
            if partner_ok and _result_hero_ok(rec.result_id):
                return True

    for m_ings, m_res in getattr(catalog, "multi_recipes", ()):
        norm_ings = [str(i).strip().lower() for i in m_ings]
        if key not in norm_ings:
            continue
        req = Counter(norm_ings)
        req[key] -= 1
        needed_keys = [k for k, cnt in req.items() if cnt > 0]
        if (
            all(owned_counts[k] >= req[k] for k in needed_keys)
            and (not require_board_partner or any(board_counts[k] >= 1 for k in needed_keys))
            and _result_hero_ok(m_res)
        ):
            return True
    return False


def _any_owned_mana_spender(owned_other_ids: Iterable[str], catalog: Any | None = None) -> bool:
    """Return True if any owned board/Storage item consumes or spends Mana."""
    for raw_id in owned_other_ids:
        oid = str(raw_id).strip().lower()
        if not oid:
            continue
        prof = lookup_item_synergy_profile(oid)
        if prof is not None:
            if "mana" in prof.mechanics_consumed:
                return True
            continue
        if catalog is not None and hasattr(catalog, "items"):
            idef = catalog.items.get(oid)
            if idef is not None:
                tags = {str(t).lower() for t in getattr(idef, "tags", ())}
                if tags & {"mana_consumer", "mana_spender"}:
                    return True
    return False


def _is_pure_dead_mana_producer(
    item_def: ItemDef,
    *,
    hero: str,
    owned_other_ids: Iterable[str],
    catalog: Any | None,
    category: str,
    tags: set[str],
    tooltip: ItemTooltip | None = None,
) -> bool:
    """Return True for a non-gear Mana producer on a non-Mana hero with zero Mana spenders owned."""
    if category in ("weapon", "armor", "shield", "helmet", "boots") or bool(tags & _STORAGE_COMBAT_GEAR_TAGS):
        return False
    profile = get_hero_profile(hero)
    hero_cap = get_hero_capability_profile(profile.item_hero_key)
    if hero_cap.uses_mana:
        return False
    if _any_owned_mana_spender(owned_other_ids, catalog):
        return False

    prof = lookup_item_synergy_profile(item_def.id, item_def.name)
    if prof is not None:
        return "mana" in prof.mechanics_produced and not prof.has_non_mana_combat_value

    # Fallback only for synthetic/uncataloged-in-wiki items (never overrides wiki synergy profiles).
    if "mana" in tags:
        return True
    if tooltip is not None and tooltip.raw_texts:
        joined = " ".join(str(t) for t in tooltip.raw_texts)
        if _TOOLTIP_MANA_GAIN_RX.search(joined):
            return True
    return False


def evaluate_storage_item_for_hero(
    item_def: ItemDef,
    *,
    hero: str,
    policy: Any,
    current_state: GameState,
    tracker: Any | None,
    catalog: Any | None,
    vis_sync: Any = None,
    tooltip: ItemTooltip | None = None,
    storage_item_count: int | None = None,
) -> StorageOfferEval:
    """Score a verified catalog Storage item via `score_hero_offer` with fail-closed safety guards."""
    item_id = item_def.id
    name = item_def.name
    low_name = name.lower().strip()
    rarity = str(item_def.rarity or "common").strip().lower()
    tags = {str(t).lower() for t in getattr(item_def, "tags", ())}
    is_bag = bool(item_def.is_bag or "bag" in tags)
    category = _canonical_category_for_item(item_def)

    board_ids, all_other_owned_ids, tracked_storage_cnt = _collect_owned_item_ids(
        current_state,
        tracker,
        vis_sync,
        exclude_one_storage_id=item_id,
    )
    eff_storage_cnt = max(tracked_storage_cnt, int(storage_item_count or 0))
    round_num = int(current_state.round_num or getattr(tracker, "round_num", None) or 1)
    gold_val = current_state.gold if current_state.gold is not None else getattr(tracker, "gold", 10)
    gold = int(gold_val if gold_val is not None else 10)
    unlocked_cells = sum(sum(r) for r in current_state.grid.unlocked_mask)

    weapons_count = 0
    if tracker is not None and catalog is not None and hasattr(tracker, "stamina_weapon_count") and getattr(tracker, "placed_items", None):
        weapons_count = int(tracker.stamina_weapon_count(catalog))
    elif catalog is not None and hasattr(catalog, "items"):
        for bid in board_ids:
            bdef = catalog.items.get(bid)
            if bdef is not None and "weapon" in {str(t).lower() for t in bdef.tags} and bdef.stamina_cost > 0:
                weapons_count += 1

    occupied_est = 0
    if catalog is not None and hasattr(catalog, "items"):
        for bid in board_ids:
            bdef = catalog.items.get(bid)
            occupied_est += len(bdef.cells) if bdef is not None and bdef.cells else 1
    else:
        occupied_est = len(board_ids)
    empty_cells = max(0, unlocked_cells - occupied_est)

    eval_tip = ItemTooltip(
        name=name,
        category=category,
        rarity=rarity,
        is_bag=is_bag,
        stamina_cost=float(getattr(item_def, "stamina_cost", 0.0) or 0.0),
        has_craft=bool(
            tooltip.has_craft if tooltip is not None else _item_has_any_recipe(item_id, catalog)
        ),
        raw_texts=tooltip.raw_texts if tooltip is not None else (),
    )
    score, full_reason = score_hero_offer(
        hero,
        tooltip=eval_tip,
        item_id=item_id,
        cost=0,
        on_sale=False,
        round_num=round_num,
        unlocked_cells=unlocked_cells,
        weapons_count=weapons_count,
        empty_cells=empty_cells,
        board_item_ids=all_other_owned_ids,
        catalog=catalog,
        gold=gold,
    )
    reason_tail = full_reason.split(": ", 1)[1] if ": " in full_reason else full_reason

    # Hard NEVER-sell protections (always keep, regardless of score).
    if is_bag:
        return StorageOfferEval(item_def, score, reason_tail, False, "", True, "bag", False)
    # Shared seasonal/event clutter carries rarity="special" in catalog_compiled.json; evaluate
    # it BEFORE the `special` rarity shield so Presents/Wrapping Paper/Snowballs/Chocolates/Eggs
    # drain cleanly out of Storage while hero-specific `special` items & strong carries stay safe.
    if _is_seasonal_storage_clutter(item_id, name, item_def):
        return StorageOfferEval(
            item_def=item_def,
            score=round(score, 1),
            reason="seasonal_storage_clutter",
            should_sell=True,
            sell_reason="seasonal_storage_clutter",
            is_protected=False,
            protection_reason="",
            is_dead_mana_producer=False,
        )
    if rarity in _STORAGE_HARD_PROTECTED_RARITIES or bool(tags & {"relic", "unique"}):
        return StorageOfferEval(
            item_def, score, reason_tail, False, "", True, f"protected rarity {rarity}", False
        )
    # Surplus spawner / capped-item overflow check MUST run BEFORE `is_protected_storage` /
    # `is_tier_s` / visual fast-skip so round-producing heroes (Chana Starbloom, Enoch Pumpkin,
    # Buzz Caterpillar, Pepper Potato/Butter, Nymphedora Dragonleaf, Mycella Spores/Caps, Dorf
    # Ores/Rock/Coal, Ronan Cactus/Water Potion) drain excess copies above cap cleanly.
    surplus_cap = _storage_surplus_cap_for_item(item_def, policy)
    if surplus_cap is not None:
        other_same_copies = sum(
            1 for oid in all_other_owned_ids if str(oid).strip().lower() == item_id.strip().lower()
        )
        if other_same_copies >= surplus_cap:
            total_owned = other_same_copies + 1
            return StorageOfferEval(
                item_def=item_def,
                score=round(score, 1),
                reason=reason_tail,
                should_sell=True,
                sell_reason=f"surplus_cap({total_owned}>{surplus_cap})",
                is_protected=False,
                protection_reason="",
                is_dead_mana_producer=False,
            )
    if policy.is_protected_storage(low_name):
        return StorageOfferEval(
            item_def, score, reason_tail, False, "", True, "protected core gear", False
        )
    if policy.is_tier_s(low_name) or policy.is_tier_a(low_name):
        return StorageOfferEval(
            item_def, score, reason_tail, False, "", True, "tier_s/tier_a item", False
        )
    if _has_active_one_step_craft_partner(
        item_id,
        all_other_owned_ids,
        catalog,
        hero=hero,
        board_ids=board_ids,
        require_board_partner=(eff_storage_cnt >= 4),
    ):
        return StorageOfferEval(
            item_def, score, reason_tail, False, "", True, "active 1-step craft partner", False
        )

    is_dead_mana = _is_pure_dead_mana_producer(
        item_def,
        hero=hero,
        owned_other_ids=all_other_owned_ids,
        catalog=catalog,
        category=category,
        tags=tags,
        tooltip=tooltip,
    )
    is_avoid = bool(policy.is_avoid_always(low_name))
    is_hard_reject = "hard_reject" in reason_tail
    is_capacity_only = any(tok in reason_tail for tok in _STORAGE_CAPACITY_ONLY_REASONS)
    # Strip the shop buy-order penalty `need_weapons_first(-14)` so already-owned Storage
    # accessories are never falsely sold just because weapons_count < 2 on the board.
    effective_score = score + (14.0 if "need_weapons_first(-14)" in reason_tail else 0.0)
    is_strongly_negative = (effective_score <= _STORAGE_LOW_EV_THRESHOLD) and not is_capacity_only

    should_sell = is_dead_mana or is_avoid or is_hard_reject or is_strongly_negative
    sell_parts: list[str] = []
    if is_dead_mana:
        sell_parts.append("dead_mana_producer")
    if is_avoid:
        sell_parts.append("hero_avoid_always")
    if reason_tail and reason_tail != "base":
        sell_parts.append(reason_tail)
    sell_reason = ", ".join(sell_parts) if sell_parts else f"low_ev({score:.1f})"

    return StorageOfferEval(
        item_def=item_def,
        score=round(score, 1),
        reason=reason_tail,
        should_sell=should_sell,
        sell_reason=sell_reason,
        is_protected=False,
        protection_reason="",
        is_dead_mana_producer=is_dead_mana,
    )


def assess_critical_storage_failsafe(
    *,
    storage_blob_count: int,
    empty_cells: int,
    critical_spill_detected: bool = False,
    consecutive_jammed_turns: int = 0,
    board_occ_drop: int = 0,
    round_num: int = 1,
) -> tuple[bool, str]:
    """Return `(should_engage, reason)` when a critical board spill or Storage jam requires failsafe recovery."""
    if storage_blob_count <= 0:
        return False, ""
    if critical_spill_detected and storage_blob_count >= 3:
        return True, f"board_spill(blobs={storage_blob_count},drop={board_occ_drop})"
    if board_occ_drop >= RESCUE_CIRCUIT_BREAKER_OCC_DROP and storage_blob_count >= 3:
        return True, f"board_occ_collapse(drop={board_occ_drop},blobs={storage_blob_count})"
    if storage_blob_count >= FAILSAFE_STORAGE_EXTREME_BLOBS:
        return True, f"extreme_storage_overflow(blobs={storage_blob_count})"
    if (
        round_num >= 4
        and storage_blob_count >= FAILSAFE_STORAGE_JAM_BLOBS
        and empty_cells <= 2
    ):
        return True, f"jammed_storage_full_board(blobs={storage_blob_count},empty={empty_cells})"
    if (
        round_num >= 4
        and consecutive_jammed_turns >= 2
        and storage_blob_count >= FAILSAFE_PERSISTENT_JAM_BLOBS
    ):
        return (
            True,
            f"persistent_storage_jam(blobs={storage_blob_count},turns={consecutive_jammed_turns})",
        )
    return False, ""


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
        scaled_cal_r = cal.scale_to(fh, fw)
        play_w_r = max(64, int(scaled_cal_r.board_grid.width))
        skip_radius = max(24, int(42 * play_w_r / 720))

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
        sweep_start_occ: int | None = None
        consecutive_knockouts = 0
        total_knockouts = 0
        circuit_breaker_tripped = False

        while moved < max_moves and attempts < max_attempts and not circuit_breaker_tripped:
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
            if sweep_start_occ is None:
                sweep_start_occ = len(raw_occ_now)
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
            # items in Storage ahead of common filler, and when DINOv2 identifies blobs, rank by
            # `score_hero_offer` descending while skipping dead-archetype / low-EV items so Ronan
            # never equips dead mana from Storage onto empty cells.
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
                        if _is_seasonal_storage_clutter(cat_st.id, cat_st.name, cat_st):
                            p_val = -1
                        elif st_tags & {"relic", "unique"}:
                            p_val = 5
                        else:
                            p_val = _rar_prio_map.get(str(cat_st.rarity).lower(), 0)
                        blob_prio_by_id[id(b_lr)] = p_val

            vis_sync_r = getattr(self, "_last_visual_sync", None)
            catalog_r = getattr(self, "_catalog", None)
            hero_r = getattr(self, "_hero", "ronan")
            policy_r = getattr(self, "_hero_policy", None) or get_hero_policy(hero_r)
            blob_eval_score: dict[int, float] = {}
            filtered_item_blobs: list[dict[str, Any]] = []
            for cand_b in item_blobs:
                cx_b, cy_b = int(cand_b["x"]), int(cand_b["y"])
                det_b = _match_dinov2_storage_detection(vis_sync_r, cx_b, cy_b, skip_radius, blob=cand_b)
                if det_b is not None and catalog_r is not None:
                    cat_b = catalog_r.items.get(str(det_b.get("item_id", "")))
                    if cat_b is not None and not cat_b.is_bag:
                        ev_b = evaluate_storage_item_for_hero(
                            cat_b,
                            hero=hero_r,
                            policy=policy_r,
                            current_state=current_state,
                            tracker=self._tracker,
                            catalog=catalog_r,
                            vis_sync=vis_sync_r,
                            storage_item_count=len(blobs),
                        )
                        skip_for_sell = ev_b.should_sell
                        if skip_for_sell and ev_b.sell_reason.startswith("surplus_cap("):
                            # Still rescue up to `surplus_cap` copies onto the board if board < cap;
                            # only skip rescuing once board already holds `cap` copies.
                            cap_b = _storage_surplus_cap_for_item(cat_b, policy_r)
                            board_ids_b, _, _ = _collect_owned_item_ids(
                                current_state, self._tracker, vis_sync_r
                            )
                            board_same_b = sum(
                                1 for bid in board_ids_b if bid.strip().lower() == cat_b.id.strip().lower()
                            )
                            if cap_b is not None and board_same_b < cap_b:
                                skip_for_sell = False
                        if skip_for_sell:
                            _say(
                                self,
                                "RESCUE",
                                f"Skipping dead/low-EV Storage item {cat_b.name} @({cx_b},{cy_b}) "
                                f"(score={ev_b.score:.1f}: {ev_b.sell_reason})",
                                level="muted",
                            )
                            skipped_items.append((cx_b, cy_b))
                            continue
                        blob_eval_score[id(cand_b)] = ev_b.score
                        b_tags = {str(t).lower() for t in getattr(cat_b, "tags", ())}
                        b_rar_prio = (
                            5
                            if (b_tags & {"relic", "unique"})
                            else _rar_prio_map.get(str(cat_b.rarity).lower(), 0)
                        )
                        blob_prio_by_id[id(cand_b)] = max(blob_prio_by_id.get(id(cand_b), 0), b_rar_prio)
                filtered_item_blobs.append(cand_b)
            item_blobs = filtered_item_blobs
            if not item_blobs:
                break
            if blob_eval_score:
                item_blobs.sort(
                    key=lambda b: (
                        blob_eval_score.get(id(b), float(blob_prio_by_id.get(id(b), 0) * 5.0)),
                        blob_prio_by_id.get(id(b), 0),
                        int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1)),
                    ),
                    reverse=True,
                )
            else:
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
                dst_y = min(fh - max(60, round(110 * fh / 2400)), dy + eff_dy)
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
                    # PM-046 / P0 #3: In a crowded overlapping Storage pile (>=4 blobs) or when
                    # rescuing a 1x1 item (`target_cells is None`), removing one sprite frequently
                    # uncovers an occluded blob underneath so `after_st_cnt >= before_st_cnt`.
                    # When board occupancy cleanly increased (`after_occ > before_occ`) with 0
                    # displaced cells (and not under PM-024 visual fallback), never falsely treat
                    # Storage count staying flat/growing as a board knockout and revert a clean seat.
                    raw_displaced = raw_occ_now - after_occ_set
                    clean_board_seat = (
                        not used_visual_fallback
                        and not raw_displaced
                        and after_occ > before_occ
                        and (
                            target_cells is None
                            or (
                                (after_occ - before_occ) >= len(target_cells)
                                and set(target_cells).issubset(after_occ_set)
                            )
                            or before_st_cnt >= 4
                        )
                    )
                    trust_storage_delta = not clean_board_seat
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
                        consecutive_knockouts += 1
                        total_knockouts += 1
                        # Guard: misplaced Storage drop knocked existing board item(s) out.
                        # Anti-shred rule (live): when occupancy ALREADY dropped (`after_occ < before_occ`),
                        # dragging a cell back to Storage ejects ANOTHER item instead of restoring the
                        # displaced one — skip reverting so failed rescues never strip the backpack.
                        allow_live_revert = self._settle_delay_s <= 0 or after_occ >= before_occ
                        rev_xy = (
                            _safe_revert_pickup_xy(
                                cal,
                                new_cells,
                                (dx, dy),
                                allow_blind_fallback=(self._settle_delay_s <= 0),
                            )
                            if allow_live_revert
                            else None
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
                            skip_why = (
                                "skipping revert (net board loss)"
                                if not allow_live_revert
                                else "skipping blob"
                            )
                            _say(
                                self,
                                "RESCUE",
                                f"Storage drop knocked out board item(s) (occ {before_occ}->{after_occ}) — {skip_why}",
                                level="warn",
                            )
                            last_frame = after_frame
                        skipped_items.append((sx, sy))
                        placed_this = True  # Handled; advance to next distinct blob.
                        # Rescue circuit-breaker: halt Phase 2 immediately on repeated knockouts
                        # or net board occupancy collapse so a crowded Storage pile can never empty the bag.
                        if self._settle_delay_s > 0:
                            post_ko_occ = (
                                len(
                                    self._recognizer.detect_occupied_cells(
                                        last_frame, current_state.grid.unlocked_mask
                                    )
                                )
                                if rev_xy is not None and last_frame is not None
                                else after_occ
                            )
                            base_occ = sweep_start_occ if sweep_start_occ is not None else before_occ
                            occ_drop = max(0, base_occ - post_ko_occ)
                            if (
                                consecutive_knockouts >= RESCUE_CIRCUIT_BREAKER_CONSEC_KO
                                or total_knockouts >= RESCUE_CIRCUIT_BREAKER_TOTAL_KO
                                or occ_drop >= RESCUE_CIRCUIT_BREAKER_OCC_DROP
                            ):
                                circuit_breaker_tripped = True
                                self._critical_spill_detected = True
                                self._critical_spill_occ_drop = max(
                                    int(getattr(self, "_critical_spill_occ_drop", 0)),
                                    occ_drop,
                                )
                                _say(
                                    self,
                                    "ALERT",
                                    f"CRITICAL FAILSAFE: Rescue circuit-breaker tripped "
                                    f"(consec_ko={consecutive_knockouts}, total_ko={total_knockouts}, "
                                    f"occ {base_occ}->{post_ko_occ}, drop={occ_drop}) — halting rescue",
                                    level="bad",
                                    meta={
                                        "notify": True,
                                        "title": "BBB Rescue Circuit-Breaker",
                                        "failsafe": "rescue_circuit_breaker",
                                        "occ_drop": occ_drop,
                                        "consecutive_knockouts": consecutive_knockouts,
                                    },
                                )
                                executed_ops.append(
                                    {
                                        "kind": "rescue_circuit_breaker",
                                        "consec_ko": consecutive_knockouts,
                                        "total_ko": total_knockouts,
                                        "occ_drop": occ_drop,
                                    }
                                )
                        break
                    last_frame = after_frame
                    target_ok = (
                        target_cells is None
                        or bool(after_occ_set & set(target_cells))
                        or (after_occ > before_occ and len(displaced_board) <= 1)
                    )
                    if after_occ > before_occ and target_ok:
                        consecutive_knockouts = 0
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
            not circuit_breaker_tripped
            and self._settle_delay_s > 0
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
                    and not _is_skipped(int(b["x"]), int(b["y"]), skipped_items)
                    and int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1)) >= min_repack_cells
                    and len(empty_now)
                    >= int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1))
                ]
                vis_sync_rp = getattr(self, "_last_visual_sync", None)
                catalog_rp = getattr(self, "_catalog", None)
                hero_rp = getattr(self, "_hero", "ronan")
                policy_rp = getattr(self, "_hero_policy", None) or get_hero_policy(hero_rp)
                repack_scores: dict[int, float] = {}
                filtered_repack: list[dict[str, Any]] = []
                for rp_b in repack_cands:
                    rx_b, ry_b = int(rp_b["x"]), int(rp_b["y"])
                    det_rp = _match_dinov2_storage_detection(vis_sync_rp, rx_b, ry_b, skip_radius, blob=rp_b)
                    if det_rp is not None and catalog_rp is not None:
                        cat_rp = catalog_rp.items.get(str(det_rp.get("item_id", "")))
                        if cat_rp is not None and not cat_rp.is_bag:
                            ev_rp = evaluate_storage_item_for_hero(
                                cat_rp,
                                hero=hero_rp,
                                policy=policy_rp,
                                current_state=current_state,
                                tracker=self._tracker,
                                catalog=catalog_rp,
                                vis_sync=vis_sync_rp,
                            )
                            if ev_rp.should_sell:
                                skipped_repack.append((rx_b, ry_b))
                                continue
                            repack_scores[id(rp_b)] = ev_rp.score
                    filtered_repack.append(rp_b)
                repack_cands = filtered_repack
                if not repack_cands:
                    break
                if repack_scores:
                    repack_cands.sort(
                        key=lambda b: (
                            repack_scores.get(id(b), 0.0),
                            int(b.get("est_width_cells", 1)) * int(b.get("est_height_cells", 1)),
                        ),
                        reverse=True,
                    )
                else:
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
                    ty = min(
                        fh - max(60, round(110 * fh / 2400)),
                        ty_raw + (_drag_offset_y(cal, seat_span_h) if dy_off > 0 else 0),
                    )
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
            dst_y = min(
                fh - max(60, round(110 * fh / 2400)),
                dst_y_raw + (_drag_offset_y(cal, dst_h) if dy_off > 0 else 0),
            )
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
        *,
        failsafe_mode: bool = False,
        stop_at_blobs: int | None = None,
    ) -> tuple[Any, GameState, int]:
        """Sell leftover Storage items into the calibrated Sell Box to earn gold.

        When ``failsafe_mode=True`` (engaged on critical board spill / Storage jam), uses a fresh
        per-sweep skip list and widens fail-closed selling to unplaceable bags (including Rare)
        and stranded common/uncommon/low-EV rare overflow down to ``stop_at_blobs``.
        """
        if last_frame is None:
            return last_frame, current_state, 0
        fh_s = int(last_frame.shape[0])
        fw = int(last_frame.shape[1])
        sell_x, sell_y = _sell_drop_xy(cal)
        scaled_cal_s = cal.scale_to(fh_s, fw)
        play_w_s = max(64, int(scaled_cal_s.board_grid.width))
        skip_radius = max(24, int(42 * play_w_s / 720))
        if failsafe_mode:
            # Fresh skip list so items skipped by normal conservative sweeps are re-evaluated.
            skipped: list[tuple[int, int]] = []
        else:
            skipped_attr = getattr(self, "_turn_skipped_storage_xy", None)
            if not isinstance(skipped_attr, list):
                skipped_attr = []
                self._turn_skipped_storage_xy = skipped_attr
            skipped = skipped_attr
        sold = 0
        attempts = 0

        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        dismiss_xy = (
            int(cal.resolution.width * 0.05),
            int(cal.resolution.height * 0.22),
        )
        policy = getattr(self, "_hero_policy", None) or get_hero_policy(getattr(self, "_hero", "ronan"))
        max_attempts_cap = max_sells + (14 if failsafe_mode else 8)

        while sold < max_sells and attempts < max_attempts_cap:
            if deadline_ts is not None and time.monotonic() >= deadline_ts:
                break
            blobs = _find_storage_item_blobs(last_frame, cal)
            if stop_at_blobs is not None and len(blobs) <= stop_at_blobs:
                break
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
            vis_sync = getattr(self, "_last_visual_sync", None)
            catalog_s = getattr(self, "_catalog", None)

            def _sell_blob_sort_key(
                blob: dict[str, Any],
                *,
                _vis: Any = vis_sync,
                _cat: Any = catalog_s,
            ) -> tuple[int, int]:
                area = int(blob.get("est_width_cells", 1)) * int(blob.get("est_height_cells", 1))
                # Prioritize DINOv2-identified seasonal clutter FIRST (largest first so giant 1x3
                # Long Presents drain before hitting max_sells); in failsafe mode clear unplaceable
                # Storage bags next so giant 2x2 bags uncover occluded items underneath.
                if _cat is not None and _vis is not None:
                    det = _match_dinov2_storage_detection(
                        _vis, int(blob["x"]), int(blob["y"]), skip_radius, blob=blob
                    )
                    if det is not None:
                        det_id = str(det.get("item_id", ""))
                        cat_item = _cat.items.get(det_id)
                        if _is_seasonal_storage_clutter(
                            det_id,
                            cat_item.name if cat_item is not None else "",
                            cat_item,
                        ):
                            return (0, -area)
                if failsafe_mode and blob.get("is_likely_bag"):
                    return (1, -area)
                return (2, area)

            sell_blobs.sort(key=_sell_blob_sort_key)
            b0 = sell_blobs[0]
            sx, sy = int(b0["x"]), int(b0["y"])

            # Tooltip guard on live runs: never blindly sell Rare+/Epic+/Unique/Special gear, weapons, shields, or bags!
            inspected_name = f"Storage item @({sx},{sy})"
            sold_item_id: str | None = None
            sold_item_name: str | None = None
            sold_item_cost: int | None = None
            matched_dinov2_det: dict[str, Any] | None = None
            hero_name = getattr(self, "_hero", "ronan")
            if self._settle_delay_s > 0:
                fh_s = int(last_frame.shape[0])
                # Never click inside the calibrated "Storage ▲" toggle pill zone (would expand Storage drawer).
                pill_x0, _pill_y0, pill_x1, pill_y1 = storage_pill_bounds(scaled_cal_s, fh_s, fw)
                pill_y_pad = max(4, round(12 * fh_s / 2400))
                if pill_x0 <= sx <= pill_x1 and sy <= pill_y1 + pill_y_pad:
                    skipped.append((sx, sy))
                    attempts += 1
                    continue
                # Fast visual KEEP / hero-EV check: if CUDA DINOv2 already identified this Storage
                # blob with high confidence (>=0.72), evaluate `score_hero_offer` BEFORE fast-skipping
                # so seasonal clutter / off-archetype / dead-mana / surplus-cap items are NEVER prematurely skipped.
                sold_via_dinov2 = False
                best_det = (
                    _match_dinov2_storage_detection(vis_sync, sx, sy, skip_radius, blob=b0)
                    if catalog_s is not None
                    else None
                )
                matched_dinov2_det = best_det
                if best_det is not None and catalog_s is not None:
                    vis_id = str(best_det.get("item_id", ""))
                    cat_vis = catalog_s.items.get(vis_id)
                    if cat_vis is not None and not cat_vis.is_bag:
                        vis_low = cat_vis.name.lower()
                        vis_rar = str(cat_vis.rarity or "common").lower()
                        vis_non_bag = sum(1 for b in blobs if not b.get("is_likely_bag"))
                        vis_round = int(current_state.round_num or 1)
                        vis_eval = evaluate_storage_item_for_hero(
                            cat_vis,
                            hero=hero_name,
                            policy=policy,
                            current_state=current_state,
                            tracker=self._tracker,
                            catalog=catalog_s,
                            vis_sync=vis_sync,
                            storage_item_count=vis_non_bag,
                        )
                        if vis_eval.should_sell:
                            vis_score = float(best_det.get("score", 0.0))
                            is_dinov2_seasonal_sell = (
                                vis_eval.sell_reason == "seasonal_storage_clutter"
                                and vis_score >= _STORAGE_SEASONAL_DINOV2_DIRECT_SELL_SCORE
                            )
                            if detect_boxes is None or is_dinov2_seasonal_sell:
                                inspected_name = cat_vis.name
                                sold_item_id = cat_vis.id
                                sold_item_name = cat_vis.name
                                sold_item_cost = cat_vis.cost
                                if vis_eval.sell_reason == "seasonal_storage_clutter":
                                    sell_kind_lbl = "seasonal clutter"
                                elif vis_eval.sell_reason.startswith("surplus_cap("):
                                    sell_kind_lbl = "surplus"
                                else:
                                    sell_kind_lbl = "low-EV"
                                _say(
                                    self,
                                    "SELL",
                                    f"Storage @({sx},{sy}) -> {cat_vis.name} ({vis_rar}, dinov2 {vis_score:.2f}) "
                                    f"-> SELLING {sell_kind_lbl} Storage item (score={vis_eval.score:.1f}: {vis_eval.sell_reason})",
                                    meta={
                                        "name": cat_vis.name,
                                        "rarity": vis_rar,
                                        "xy": [sx, sy],
                                        "score": vis_eval.score,
                                        "reason": vis_eval.sell_reason,
                                    },
                                )
                                sold_via_dinov2 = True
                        else:
                            if failsafe_mode:
                                # In failsafe mode only fast-skip hard-protected top rarities/Tier-S;
                                # inspect common/uncommon/rare blobs via tooltip so overflow drains.
                                vis_definitely_keep = (
                                    vis_rar in ("legendary", "mythic", "unique", "relic")
                                    or policy.is_tier_s(vis_low)
                                )
                            else:
                                vis_definitely_keep = (
                                    vis_eval.is_protected
                                    or vis_rar in ("epic", "legendary", "mythic", "unique", "special")
                                    or (vis_rar == "rare" and vis_non_bag < 8)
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
                if not sold_via_dinov2:
                    if detect_boxes is None:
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
                        clean_s_tip = sanitize_tooltip(raw_s_tip, catalog_s)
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
                        # explicit sellable rarity allowlist. In normal mode only common/uncommon bags
                        # may sell; in critical failsafe mode unplaceable Rare bags (e.g. Armor Pack
                        # jammed in Storage with no locked pocket) also drain so Storage can recover.
                        allowed_bag_rarities = (
                            ("common", "uncommon", "rare") if failsafe_mode else ("common", "uncommon")
                        )
                        is_protected_bag = (
                            clean_s_tip is None
                            or low_rar not in allowed_bag_rarities
                            or (not failsafe_mode and is_protected_tier)
                            or low_rar in ("epic", "legendary", "mythic", "unique", "special")
                            or policy.is_tier_s(low_name)
                        )
                        keep_bag = (
                            is_protected_bag
                            or has_bag_pocket
                            or (
                                not failsafe_mode
                                and unlocked_cnt_s < 48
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
                        sell_bag_tag = "failsafe unplaceable" if failsafe_mode else "unplaceable"
                        _say(
                            self,
                            "SELL",
                            f"Storage @({sx},{sy}) -> {tip.name} ({sell_bag_tag} {low_rar} bag, {unlocked_cnt_s} cells) -> SELLING",
                            meta={"name": tip.name, "xy": [sx, sy], "failsafe": failsafe_mode},
                        )
                    else:
                        verified_idef = (
                            _resolve_catalog_item(clean_s_tip.name, catalog_s)
                            if clean_s_tip is not None
                            else None
                        )
                        hero_eval = (
                            evaluate_storage_item_for_hero(
                                verified_idef,
                                hero=hero_name,
                                policy=policy,
                                current_state=current_state,
                                tracker=self._tracker,
                                catalog=catalog_s,
                                vis_sync=vis_sync,
                                tooltip=clean_s_tip,
                                storage_item_count=stable_non_bag_cnt,
                            )
                            if verified_idef is not None
                            else None
                        )
                        is_hero_scored_sell = bool(hero_eval is not None and hero_eval.should_sell)
                        is_seasonal_clutter_tip = bool(
                            clean_s_tip is not None
                            and not tip.is_bag
                            and _is_seasonal_storage_clutter(
                                verified_idef.id if verified_idef is not None else "",
                                clean_s_tip.name,
                                verified_idef,
                            )
                        )
                        has_craft_partner_guard = bool(
                            hero_eval is not None
                            and hero_eval.is_protected
                            and hero_eval.protection_reason == "active 1-step craft partner"
                        )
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
                        is_excess_maximus_storage_lumen = (
                            policy.hero == "maximus"
                            and (current_state.round_num or 1) >= 6
                            and stable_non_bag_cnt >= 4
                            and clean_s_tip is not None
                            and low_rar == "common"
                            and low_name.strip() == "lumen"
                        )
                        is_known_storage_junk = (
                            policy.is_junk_storage(low_name)
                            or is_excess_enoch_storage_pumpkin
                            or is_excess_maximus_storage_lumen
                            or is_excess_generated_overflow
                            or is_overflow_rare_junk
                        )
                        is_failsafe_drain_sell = False
                        if failsafe_mode and clean_s_tip is not None:
                            occ_fs = (
                                self._recognizer.detect_occupied_cells(
                                    last_frame, current_state.grid.unlocked_mask
                                )
                                if hasattr(self._recognizer, "detect_occupied_cells")
                                else set()
                            )
                            empty_fs = len(
                                _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_fs)
                            )
                            board_ids_fs, _, _ = _collect_owned_item_ids(
                                current_state, self._tracker, vis_sync
                            )
                            slug_fs = (
                                verified_idef.id.strip().lower()
                                if verified_idef is not None
                                else _slugify_item_name(clean_s_tip.name)
                            )
                            already_on_board = slug_fs in {b.strip().lower() for b in board_ids_fs}
                            hard_protected_fs = (
                                low_rar in ("legendary", "mythic", "unique", "relic")
                                or (low_rar == "special" and not is_seasonal_clutter_tip)
                                or policy.is_tier_s(low_name)
                            )
                            craft_guard_fs = has_craft_partner_guard and not (
                                len(blobs) >= 10
                                and low_rar in ("common", "uncommon")
                                and already_on_board
                            )
                            if not hard_protected_fs and not craft_guard_fs:
                                is_failsafe_drain_sell = (
                                    (
                                        low_rar in ("common", "uncommon")
                                        and (
                                            not is_protected_gear
                                            or (already_on_board and empty_fs <= 2)
                                        )
                                    )
                                    or (
                                        low_rar == "rare"
                                        and not is_protected_gear
                                        and (len(blobs) >= 6 or empty_fs <= 2)
                                    )
                                    or (
                                        low_rar == "epic"
                                        and len(blobs) >= 10
                                        and empty_fs <= 1
                                        and not is_protected_gear
                                        and not policy.is_tier_a(low_name)
                                        and hero_eval is not None
                                        and hero_eval.score < 0.0
                                    )
                                )
                        # Strict fail-closed gate: ONLY sell explicitly verified clutter, a
                        # catalog-verified item rejected by `score_hero_offer` / dead-mana check,
                        # or a catalog-verified failsafe drain item during critical overflow recovery.
                        allow_sell = (
                            is_hero_scored_sell
                            or is_seasonal_clutter_tip
                            or is_failsafe_drain_sell
                            or (
                                not is_protected_gear
                                and (not is_protected_tier or is_overflow_rare_junk)
                                and is_known_storage_junk
                                and (
                                    not has_craft_partner_guard
                                    or is_excess_enoch_storage_pumpkin
                                    or is_excess_dorf_storage_mineral
                                    or is_excess_maximus_storage_lumen
                                )
                            )
                        )
                        if not allow_sell:
                            if has_craft_partner_guard:
                                keep_why = "active 1-step craft partner"
                            elif is_protected_tier:
                                keep_why = f"protected rarity {low_rar}"
                            elif is_protected_gear:
                                keep_why = "protected core gear"
                            else:
                                keep_why = "not on Storage junk allowlist"
                            _say(
                                self,
                                "INSPECT",
                                f"Storage @({sx},{sy}) -> {tip.name} ({low_rar}, {tip.category}) -> KEEP ({keep_why})",
                                level="muted",
                            )
                            skipped.append((sx, sy))
                            attempts += 1
                            continue
                        if is_hero_scored_sell and hero_eval is not None and verified_idef is not None:
                            sold_item_id = verified_idef.id
                            sold_item_name = verified_idef.name
                            sold_item_cost = verified_idef.cost
                            if hero_eval.sell_reason == "seasonal_storage_clutter":
                                sell_kind_lbl = "seasonal clutter"
                            elif hero_eval.sell_reason.startswith("surplus_cap("):
                                sell_kind_lbl = "surplus"
                            else:
                                sell_kind_lbl = "low-EV"
                            _say(
                                self,
                                "SELL",
                                f"Storage @({sx},{sy}) -> {verified_idef.name} ({low_rar}) -> "
                                f"SELLING {sell_kind_lbl} Storage item (score={hero_eval.score:.1f}: {hero_eval.sell_reason})",
                                meta={
                                    "name": verified_idef.name,
                                    "rarity": low_rar,
                                    "xy": [sx, sy],
                                    "score": hero_eval.score,
                                    "reason": hero_eval.sell_reason,
                                },
                            )
                        else:
                            if verified_idef is not None:
                                sold_item_id = verified_idef.id
                                sold_item_name = verified_idef.name
                                sold_item_cost = verified_idef.cost
                            elif tip.name and tip.name.lower() != "unknown":
                                sold_item_id = _slugify_item_name(tip.name)
                                sold_item_name = tip.name
                            _say(
                                self,
                                "SELL",
                                f"Storage @({sx},{sy}) -> {tip.name} ({low_rar}) -> "
                                f"SELLING {'failsafe overflow' if is_failsafe_drain_sell else 'verified Storage clutter'}",
                                meta={
                                    "name": tip.name,
                                    "rarity": low_rar,
                                    "xy": [sx, sy],
                                    "failsafe": is_failsafe_drain_sell,
                                },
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
            confirmed_sell = False
            actual_gold_gain: int | None = None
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
                if gold_up and before_gold is not None and after_gold is not None:
                    actual_gold_gain = after_gold - before_gold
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
                    confirmed_sell = True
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
                confirmed_sell = True
            if confirmed_sell and sold_item_id:
                record_fn = getattr(self, "_record_turn_sell", None)
                if callable(record_fn):
                    record_fn(
                        sold_item_id,
                        name=sold_item_name or inspected_name,
                        cost=sold_item_cost,
                        refund_gold=(
                            (sold_item_cost + 1) // 2
                            if sold_item_cost is not None and sold_item_cost > 0
                            else actual_gold_gain
                        ),
                        round_num=current_state.round_num,
                    )
                else:
                    sold_set = getattr(self, "_turn_sold_ids", None)
                    if not isinstance(sold_set, set):
                        sold_set = set()
                        self._turn_sold_ids = sold_set
                    sold_set.add(sold_item_id)
                # Decrement one copy from tracker / state / live visual sync so multi-sell sweeps
                # stop right at surplus_cap (e.g. Chana drains 8 Starblooms down to 3 and stops).
                if self._tracker is not None and sold_item_id in self._tracker.storage_items:
                    self._tracker.storage_items.remove(sold_item_id)
                if sold_item_id in current_state.grid.storage_items:
                    current_state.grid.storage_items.remove(sold_item_id)
                vis_sync_post = getattr(self, "_last_visual_sync", None)
                if isinstance(vis_sync_post, dict):
                    st_ids_v = vis_sync_post.get("storage_ids")
                    if isinstance(st_ids_v, list) and sold_item_id in st_ids_v:
                        st_ids_v.remove(sold_item_id)
                    st_dets_v = vis_sync_post.get("storage_detections")
                    if isinstance(st_dets_v, list):
                        for d_idx, det in enumerate(st_dets_v):
                            if not isinstance(det, dict):
                                continue
                            if str(det.get("item_id", "")).strip().lower() != sold_item_id:
                                continue
                            if det is matched_dinov2_det or (
                                abs(int(det.get("x", -9999)) - sx) <= skip_radius
                                and abs(int(det.get("y", -9999)) - sy) <= skip_radius
                            ):
                                del st_dets_v[d_idx]
                                break
            last_frame = after_frame

        if sold > 0 and hasattr(self._recognizer, "parse_hud_int"):
            new_gold = self._recognizer.parse_hud_int(last_frame, "gold")
            cur_gold = current_state.gold if current_state.gold is not None else 0
            if new_gold is not None and new_gold >= cur_gold:
                current_state.gold = new_gold
                if self._tracker is not None:
                    self._tracker.gold = new_gold
        return last_frame, current_state, sold

    def _run_critical_storage_failsafe(
        self,
        last_frame: Any,
        current_state: GameState,
        cal: CalibrationConfig,
        dy_off: int,
        executed_ops: list[dict[str, Any]],
        *,
        reason: str,
        deadline_ts: float | None = None,
    ) -> tuple[Any, GameState, dict[str, Any]]:
        """Engage critical recovery when Storage jams or a backpack spill occurs.

        1. Dismiss overlays/drawer so Storage vision is clean.
        2. Place any fittable Storage bag onto locked stone first (no Phase-2 combat drags yet).
        3. Drain unplaceable bags (incl. Rare) & catalog-verified low-EV overflow down to
           ``FAILSAFE_TARGET_STORAGE_BLOBS`` via fail-closed tooltip verification.
        4. Rescue remaining high-value items back onto any open board cells with circuit-breaker protection.
        """
        report: dict[str, Any] = {
            "engaged": False,
            "reason": reason,
            "blobs_before": 0,
            "blobs_after": 0,
            "sold": 0,
            "occ_before": 0,
            "occ_after": 0,
        }
        if last_frame is None:
            return last_frame, current_state, report

        last_frame = self._dismiss_dimmed_modal_if_open(last_frame, executed_ops)
        last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        blobs_before = len(_find_storage_item_blobs(last_frame, cal))
        occ_before = (
            len(self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask))
            if hasattr(self._recognizer, "detect_occupied_cells")
            else len(current_state.grid.placed_items)
        )
        empty_before = len(
            _find_empty_unlocked_cells(
                current_state.grid.unlocked_mask,
                self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                if hasattr(self._recognizer, "detect_occupied_cells")
                else set(),
            )
        )
        report["engaged"] = True
        report["blobs_before"] = blobs_before
        report["occ_before"] = occ_before

        _say(
            self,
            "ALERT",
            f"CRITICAL FAILSAFE engaged ({reason}): {blobs_before} Storage blob(s), "
            f"{empty_before} empty cell(s) — draining unplaceable bags & overflow to recover",
            level="bad",
            meta={
                "notify": True,
                "title": "BBB Critical Storage Failsafe",
                "failsafe": "critical_storage_recovery",
                "reason": reason,
                "blobs_before": blobs_before,
            },
        )

        # Phase A: Try snapping any fittable Storage bag onto locked stone (0 combat drags).
        if deadline_ts is None or time.monotonic() < deadline_ts:
            bag_dl = (
                min(deadline_ts, time.monotonic() + 8.0) if deadline_ts is not None else None
            )
            last_frame, current_state = self._rescue_storage_sweep(
                last_frame,
                current_state,
                cal,
                dy_off,
                executed_ops,
                deadline_ts=bag_dl,
                skip_bags=False,
                max_items=0,
            )

        # Phase B: Fail-closed failsafe drain down to FAILSAFE_TARGET_STORAGE_BLOBS.
        sold = 0
        if deadline_ts is None or time.monotonic() < deadline_ts:
            blobs_now = len(_find_storage_item_blobs(last_frame, cal))
            max_drain = min(8, max(3, blobs_now - FAILSAFE_TARGET_STORAGE_BLOBS + 1))
            drain_dl = (
                min(deadline_ts, time.monotonic() + max(12.0, (deadline_ts - time.monotonic()) * 0.72))
                if deadline_ts is not None
                else None
            )
            last_frame, current_state, sold = self._sell_storage_sweep(
                last_frame,
                current_state,
                cal,
                executed_ops,
                max_sells=max_drain,
                deadline_ts=drain_dl,
                failsafe_mode=True,
                stop_at_blobs=FAILSAFE_TARGET_STORAGE_BLOBS,
            )
            last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        # Phase C: Once Storage is cleared/un-occluded, rescue remaining high-value items into open cells.
        self._critical_spill_detected = False
        self._critical_spill_occ_drop = 0
        if deadline_ts is None or time.monotonic() < deadline_ts - 1.5:
            blobs_mid = _find_storage_item_blobs(last_frame, cal)
            occ_mid = (
                self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask)
                if hasattr(self._recognizer, "detect_occupied_cells")
                else set()
            )
            empty_mid = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_mid)
            if blobs_mid and empty_mid:
                rescue_dl = (
                    min(deadline_ts, time.monotonic() + 14.0) if deadline_ts is not None else None
                )
                last_frame, current_state = self._rescue_storage_sweep(
                    last_frame,
                    current_state,
                    cal,
                    dy_off,
                    executed_ops,
                    deadline_ts=rescue_dl,
                    skip_bags=True,
                    max_items=min(6, len(blobs_mid)),
                )
                last_frame = self._close_storage_drawer_if_open(last_frame, cal, executed_ops)

        blobs_after = len(_find_storage_item_blobs(last_frame, cal))
        occ_after = (
            len(self._recognizer.detect_occupied_cells(last_frame, current_state.grid.unlocked_mask))
            if hasattr(self._recognizer, "detect_occupied_cells")
            else len(current_state.grid.placed_items)
        )
        report["blobs_after"] = blobs_after
        report["sold"] = sold
        report["occ_after"] = occ_after
        executed_ops.append({"kind": "critical_storage_failsafe", **report})
        lvl = "ok" if (blobs_after <= 4 or sold > 0 or occ_after > occ_before) else "warn"
        _say(
            self,
            "ALERT",
            f"CRITICAL FAILSAFE complete: storage {blobs_before}->{blobs_after} blob(s), "
            f"sold={sold}, board_occ={occ_before}->{occ_after}, gold={current_state.gold}g",
            level=lvl,
            meta=report,
        )
        return last_frame, current_state, report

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
                    or (p_screen != ScreenState.BATTLE and _is_dimmed_modal_open(post_fight))
                    or (
                        p_screen == ScreenState.SHOP
                        and self._recognizer.parse_hud_int(post_fight, "gold") is None
                    )
                ):
                    self._handle_post_fight_popup(post_fight, executed_ops, p_screen=p_screen)
                elif p_screen == ScreenState.SHOP:
                    # Slow SwiftShader frame or unconsumed Fight! tap — close any drawer/tooltip and retry once.
                    _say(self, "ACTION", "Still on SHOP after Fight! — retrying Fight! tap", level="warn")
                    self._close_storage_drawer_if_open(post_fight, cal, executed_ops)
                    self._controller.click(*fight_btn)
                    executed_ops.append({"kind": "fight_retry"})
                    time.sleep(1.2)
                    post_fight2 = self._controller.screencap()
                    p_screen2, _ = self._recognizer.classify_screen(post_fight2)
                    if p_screen2 == ScreenState.POPUP or (
                        p_screen2 != ScreenState.BATTLE and _is_dimmed_modal_open(post_fight2)
                    ):
                        self._handle_post_fight_popup(post_fight2, executed_ops, p_screen=p_screen2)
        return last_frame, current_state, prefight_storage_blobs

    def _handle_post_fight_popup(
        self,
        post_fight: Any,
        executed_ops: list[dict[str, Any]],
        *,
        p_screen: ScreenState | None = None,
    ) -> None:
        """Suppress and confirm post-Fight! popups such as 'Gold unspent' (fail closed on battle frames)."""
        if p_screen == ScreenState.BATTLE:
            return
        pfh, pfw = int(post_fight.shape[0]), int(post_fight.shape[1])
        p_cal = self._calibration.scale_to(pfh, pfw)
        pbtn: tuple[int, int] | None = None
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
            fight_b = next(
                (
                    b
                    for b in p_boxes
                    if b.text.strip().lower() in ("fight!", "fight")
                    and int(pfh * 0.35) <= b.cy <= int(pfh * 0.65)
                ),
                None,
            )
            has_popup_prompt = any(
                kw in p_joined
                for kw in (
                    "gold unspent",
                    "don't show",
                    "items in storage",
                    "unplaced",
                    "still have",
                )
            )
            if not has_popup_prompt and fight_b is None:
                # Fail closed: dark Tab S8+ 16:10 borders/battle frames trigger _is_dimmed_modal_open;
                # clicking the static popup_fight fallback on a battle frame hits the opponent portrait.
                return
            if "don't show" in p_joined or "gold unspent" in p_joined:
                chk_x = p_cal.board_grid.x + int(p_cal.board_grid.width * 0.854)
                self._controller.click(chk_x, int(pfh * 0.538))
                time.sleep(0.22)
            if fight_b is not None:
                pbtn = (int(fight_b.cx), int(fight_b.cy))
            elif has_popup_prompt:
                pbtn = _button_center(p_cal, "popup_fight") or (int(pfw * 0.67), int(pfh * 0.465))
        elif p_screen == ScreenState.POPUP:
            pbtn = _button_center(p_cal, "popup_fight")
        if pbtn is not None:
            _say(
                self,
                "ACTION",
                f"Confirming post-Fight popup -> tapping Fight! @({pbtn[0]},{pbtn[1]})",
            )
            self._controller.click(*pbtn)
            executed_ops.append({"kind": "popup_fight"})

