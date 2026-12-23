"""Tooltip OCR inspection and sprite-hash caching for shop items."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_RARITIES = ("mythic", "legendary", "epic", "rare", "uncommon", "common")
_BAG_WORDS = ("bag", "pouch", "pack", "satchel", "sack", "quiver")
_STAMINA_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:stamina|stam)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ItemTooltip:
    """Parsed metadata from an in-game item tooltip overlay."""

    name: str
    category: str
    rarity: str
    is_bag: bool
    stamina_cost: float
    has_craft: bool
    raw_texts: tuple[str, ...] = ()

    @classmethod
    def unreadable(cls) -> ItemTooltip:
        """Return canonical placeholder when no readable tooltip was captured."""
        return cls(
            name="unknown",
            category="accessory",
            rarity="common",
            is_bag=False,
            stamina_cost=0.0,
            has_craft=False,
        )


def sprite_hash(crop: np.ndarray) -> str:
    """Return a stable MD5 hash of a downsampled 16x16 grayscale sprite crop."""
    if crop.size == 0:
        return "empty"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    small = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    quantized = (small // 16).astype(np.uint8).tobytes()
    return hashlib.md5(quantized).hexdigest()


_WEAPON_NAME_WORDS = (
    "sword",
    "axe",
    "dagger",
    "blade",
    "spear",
    "lance",
    "halberd",
    "hammer",
    "mace",
    "flail",
    "bow",
    "crossbow",
    "scythe",
    "sickle",
    "cleaver",
    "club",
    "wand",
    "staff",
    "katana",
    "claymore",
    "broom",
    "excalibur",
    "twinblade",
    "bloodletter",
    "abraxas",
    "gladius",
    "rapier",
    "cutlass",
    "scimitar",
    "machete",
    "glaive",
    "pike",
    "trident",
)

# Opus R9c W4: Single canonical list of non-bag culinary/ingredient items containing "bag".
_NON_BAG_INGREDIENTS = frozenset({"bag of flour", "bag of maggots", "bag of salt"})

_BAD_NAME_PREFIXES = (
    "when ",
    "start of",
    "per ",
    "every ",
    "on hit",
    "on shop",
    "gain ",
    "inflict ",
    "chance to",
    "common,",
    "uncommon,",
    "rare,",
    "epic,",
    "legendary,",
    "mythic,",
    "level ",
)

_BAD_NAME_EXACT = {
    "unknown",
    "inventory",
    "inventor",
    "invento",
    "iventory",
    "storage",
    "shop",
    "gold",
    "god",
    "gld",
    "sold",
    "sale",
    "salle",
    "ale",
    "gol",
    "kss",
    "ass",
    "locked",
    "locked!",
    "fight",
    "fight!",
    "reroll",
    "banish",
    "lock",
    "unlock",
}

_BAD_NAME_SUBSTRINGS = (
    "reduce duration",
    "8.0.",
    "gold:",
    "uses:",
    "level bonus",
    "chance to",
    "inflict ",
    "gain ",
    "every ",
    "on hit",
    "on shop",
)


def _canonical_category_for_item(item_def: Any) -> str:
    """Derive canonical tooltip category from a Catalog `ItemDef`."""
    if getattr(item_def, "is_bag", False):
        return "bag"
    tags = {str(t).lower() for t in getattr(item_def, "tags", ())}
    if "bag" in tags:
        return "bag"
    if tags & {"weapon", "melee", "ranged"}:
        return "weapon"
    if tags & {"armor", "shield", "helmet"}:
        return "armor"
    if "potion" in tags:
        return "potion"
    if tags & {"food", "plant", "fruit"}:
        return "food"
    if "relic" in tags:
        return "relic"
    from backpack_brawl_bot.models.guide_rules import lookup_wiki_item_category

    wiki_cat = lookup_wiki_item_category(str(getattr(item_def, "name", "")))
    return wiki_cat or "accessory"


def sanitize_tooltip(
    tooltip: ItemTooltip,
    catalog: Any | None = None,
) -> ItemTooltip | None:
    """Validate and normalize a tooltip against canonical `Catalog` stats; return None if OCR junk."""
    name = tooltip.name.strip()
    if len(name) < 3 or any(ord(ch) > 127 for ch in name):
        return None
    low = name.lower()
    if (
        low in _BAD_NAME_EXACT
        or low.startswith(_BAD_NAME_PREFIXES)
        or any(sub in low for sub in _BAD_NAME_SUBSTRINGS)
        or sum(ch.isalpha() for ch in name) < 3
    ):
        return None

    is_bag = tooltip.is_bag
    category = tooltip.category
    rarity = tooltip.rarity
    stamina_cost = float(tooltip.stamina_cost)
    has_craft = tooltip.has_craft

    # Clamp obvious OCR digit-concatenation stamina spikes even without catalog.
    if stamina_cost > 4.0:
        stamina_cost = 0.0 if category != "weapon" else 1.5

    if catalog is not None and hasattr(catalog, "items"):
        slug = re.sub(r"[^a-z0-9]+", "_", low).strip("_")
        item_def = catalog.items.get(slug)
        if item_def is None and slug.endswith("s"):
            item_def = catalog.items.get(slug[:-1])
        if item_def is None:
            # Strict gate: drop uncataloged garbage phrases when a full catalog is loaded.
            if not getattr(catalog, "starter_seed", True):
                return None
        else:
            name = item_def.name
            is_bag = bool(item_def.is_bag)
            category = _canonical_category_for_item(item_def)
            rarity = str(item_def.rarity or rarity).lower()
            stamina_cost = float(item_def.stamina_cost)
            has_craft = has_craft or any(
                item_def.id in r.ingredients for r in catalog.recipes.values()
            ) or any(
                item_def.id in m_ings for m_ings, _ in getattr(catalog, "multi_recipes", ())
            )

    # Opus R9c W4: Single shared set of non-bag culinary/ingredient items so "Bag of Bargains" /
    # "Bag of Lost Souls" remain bags even under OCR typos while Flour/Maggots/Salt/Tea Bag stay non-bags.
    final_low = name.lower()
    _non_bag_culinary = final_low in _NON_BAG_INGREDIENTS or "tea bag" in final_low
    if is_bag and ("belt" in final_low or "quiver" in final_low or _non_bag_culinary):
        is_bag = False
        if category == "bag":
            category = "food" if _non_bag_culinary else "accessory"

    return ItemTooltip(
        name=name,
        category=category,
        rarity=rarity,
        is_bag=is_bag,
        stamina_cost=round(max(0.0, stamina_cost), 3),
        has_craft=has_craft,
        raw_texts=tooltip.raw_texts,
    )


def parse_tooltip_texts(texts: list[str]) -> ItemTooltip:
    """Parse raw OCR lines from a Backpack Brawl tooltip into structured metadata."""
    cleaned = [t.strip() for t in texts if t.strip()]
    joined = " ".join(cleaned).lower()
    header_joined = " ".join(cleaned[:4]).lower()

    # Extract item name from first non-version, non-tag, non-effect title line.
    name = "unknown"
    for line in cleaned:
        low = line.lower()
        if (
            line[0] in ("·", "•", "-", "+", "*", "★")
            or low in _BAD_NAME_EXACT
            or low.startswith(_BAD_NAME_PREFIXES)
            or any(
                skip in low
                for skip in (
                    "8.0.",
                    "gold:",
                    "sale",
                    "fight!",
                    "shop",
                    "uses:",
                    "level bonus",
                    "chance to",
                    "inflict ",
                    "gain ",
                    "every ",
                    "on hit",
                    "on shop",
                )
            )
        ):
            continue
        if len(line) >= 3 and not line.isdigit():
            name = line
            break

    rarity = "common"
    for r in _RARITIES:
        if r in header_joined or r in joined:
            rarity = r
            break

    name_low = name.lower()
    from backpack_brawl_bot.models.guide_rules import lookup_wiki_item_category

    wiki_cat = lookup_wiki_item_category(name) if name != "unknown" else None
    is_non_bag_ingredient = name_low in _NON_BAG_INGREDIENTS or "tea bag" in name_low
    is_bag = wiki_cat == "bag" or (
        wiki_cat is None
        and not is_non_bag_ingredient
        and any(bw in name_low or bw in header_joined for bw in _BAG_WORDS)
    )

    if is_bag:
        category = "bag"
    elif wiki_cat is not None:
        category = wiki_cat
    elif any(k in header_joined for k in ("weapon", "dps")) or any(
        w in name_low for w in _WEAPON_NAME_WORDS
    ):
        category = "weapon"
    elif any(k in header_joined for k in ("armor", "shield", "helmet")) or any(
        k in name_low for k in ("armor", "shield", "buckler", "helm", "boots", "gloves")
    ):
        category = "armor"
    elif "potion" in header_joined or "potion" in name_low:
        category = "potion"
    elif any(k in header_joined for k in ("food", "fruit", "herb", "plant")):
        category = "food"
    elif "relic" in header_joined:
        category = "relic"
    else:
        category = "accessory"

    stamina_cost = 0.0
    m = _STAMINA_RE.search(joined)
    if m:
        stamina_cost = float(m.group(1))
    elif category == "weapon" and "dagger" not in name_low:
        stamina_cost = 1.0

    # Never match lone "+" because effect lines ("+2 Armor", "+3 Block") contain "+".
    has_craft = any(k in joined for k in ("craft", "recipe", "combines"))

    return ItemTooltip(
        name=name,
        category=category,
        rarity=rarity,
        is_bag=is_bag,
        stamina_cost=stamina_cost,
        has_craft=has_craft,
        raw_texts=tuple(cleaned),
    )


def load_tooltip_cache(path: Path, catalog: Any | None = None) -> dict[str, ItemTooltip]:
    """Load persisted sprite-hash -> ItemTooltip cache from disk, sanitizing against `catalog`."""
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, ItemTooltip] = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        if not isinstance(v, dict) or not v.get("name"):
            continue
        tip = ItemTooltip(
            name=str(v["name"]),
            category=str(v.get("category", "accessory")),
            rarity=str(v.get("rarity", "common")),
            is_bag=bool(v.get("is_bag", False)),
            stamina_cost=float(v.get("stamina_cost", 0.0)),
            has_craft=bool(v.get("has_craft", False)),
        )
        clean = sanitize_tooltip(tip, catalog=catalog)
        if clean is not None:
            out[str(k)] = clean
    return out


def save_tooltip_cache(
    path: Path,
    cache: dict[str, ItemTooltip],
    catalog: Any | None = None,
) -> None:
    """Persist sanitized sprite-hash -> ItemTooltip cache to disk."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, dict[str, Any]] = {}
        for k, v in cache.items():
            clean = sanitize_tooltip(v, catalog=catalog) if catalog is not None else v
            if clean is None:
                continue
            payload[k] = {
                "name": clean.name,
                "category": clean.category,
                "rarity": clean.rarity,
                "is_bag": clean.is_bag,
                "stamina_cost": clean.stamina_cost,
                "has_craft": clean.has_craft,
            }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass


def capture_tooltip_frame(
    ctrl: Any,
    baseline_frame: np.ndarray | None,
    *,
    initial_wait: float = 0.65,
    poll_wait: float = 0.45,
    max_polls: int = 2,
    sleep_fn: Callable[[float], None] = time.sleep,
    poll_enabled: bool | None = None,
) -> tuple[np.ndarray, bool]:
    """Capture a tooltip frame after a tap, polling briefly for SwiftShader modal render.

    Returns ``(frame, modal_visible)``. When ``poll_enabled`` is ``None``, skips extra
    screencaps on ``DryRunController`` or low-variance synthetic test frames so unit
    tests stay deterministic while allowing explicit testing via ``poll_enabled=True``.
    """
    if initial_wait > 0:
        sleep_fn(initial_wait)
    tip_frame = ctrl.screencap()
    if poll_enabled is None:
        is_dry = type(ctrl).__name__ == "DryRunController"
        shape_ok = (
            baseline_frame is not None
            and getattr(baseline_frame, "shape", None) == getattr(tip_frame, "shape", None)
            and getattr(baseline_frame, "ndim", 0) >= 2
        )
        # Opus R9c C1(3): On a live controller, fail closed (False) on missing/shape-mismatched
        # frames rather than blindly returning True. Still bypass polling for DryRunController or
        # uniform synthetic test frames (std < 8.0) so unit tests remain deterministic.
        if not is_dry and baseline_frame is not None and not shape_ok:
            return tip_frame, False
        is_live_baseline = (
            not is_dry
            and shape_ok
            and float(baseline_frame.std()) >= 8.0
        )
    else:
        is_live_baseline = (
            bool(poll_enabled)
            and baseline_frame is not None
            and getattr(baseline_frame, "shape", None) == getattr(tip_frame, "shape", None)
            and getattr(baseline_frame, "ndim", 0) >= 2
        )
    if not is_live_baseline:
        return tip_frame, True

    def _roi_diff(cur: np.ndarray) -> float:
        assert baseline_frame is not None
        th, tw = cur.shape[:2]
        y0, y1 = int(th * 0.10), int(th * 0.80)
        x0, x1 = int(tw * 0.06), int(tw * 0.94)
        return float(
            np.abs(
                cur[y0:y1, x0:x1].astype(np.int16) - baseline_frame[y0:y1, x0:x1].astype(np.int16)
            ).mean()
        )

    def _looks_like_modal_closed(cur: np.ndarray) -> bool:
        """Opus R9c C1(1): Reject frames where background scrim brightened (tooltip closed, not opened)."""
        assert baseline_frame is not None
        if cur.ndim < 2 or cur.shape[0] < 200 or cur.shape[1] < 200:
            return False
        th, tw = int(cur.shape[0]), int(cur.shape[1])
        b_tr = float(baseline_frame[int(th * 0.13) : int(th * 0.20), int(tw * 0.88) : int(tw * 0.97)].mean())
        c_tr = float(cur[int(th * 0.13) : int(th * 0.20), int(tw * 0.88) : int(tw * 0.97)].mean())
        b_ls = float(baseline_frame[int(th * 0.18) : int(th * 0.35), int(tw * 0.02) : int(tw * 0.10)].mean())
        c_ls = float(cur[int(th * 0.18) : int(th * 0.35), int(tw * 0.02) : int(tw * 0.10)].mean())
        # Both background patches brightening by >= +10 while baseline was dimmed (<82) means a modal closed.
        return b_tr < 82.0 and b_ls < 82.0 and (c_tr - b_tr) >= 10.0 and (c_ls - b_ls) >= 10.0

    diff = _roi_diff(tip_frame)
    for _ in range(max_polls):
        if diff >= 6.0 and not _looks_like_modal_closed(tip_frame):
            return tip_frame, True
        if poll_wait > 0:
            sleep_fn(poll_wait)
        tip_frame = ctrl.screencap()
        diff = _roi_diff(tip_frame)
    return tip_frame, (diff >= 3.5 and not _looks_like_modal_closed(tip_frame))


def inspect_shop_offer_tooltip(
    ctrl: Any,
    recognizer: Any,
    frame: np.ndarray,
    drag_xy: tuple[int, int],
    cache: dict[str, ItemTooltip],
    cache_path: Path | None = None,
    catalog: Any | None = None,
    *,
    slot_index: int | None = None,
    cost: int | None = None,
    on_event: Callable[..., None] | None = None,
) -> ItemTooltip | None:
    """Tap a shop offer to read its tooltip OCR (cached by sprite hash), then dismiss."""
    fh, fw = frame.shape[:2]
    cx, cy = int(drag_xy[0]), int(drag_xy[1])
    if cy < int(fh * 0.14) or cy > int(fh * 0.50):
        return None
    slot_lbl = (
        f"slot #{slot_index}" + (f" ({cost}g)" if cost is not None else "")
        if slot_index is not None
        else (f"offer ({cost}g)" if cost is not None else "offer")
    )
    win = max(36, int(76 * fw / 1080))
    x1 = max(0, cx - win // 2)
    y1 = max(0, cy - win // 2)
    x2 = min(fw, cx + win // 2)
    y2 = min(fh, cy + win // 2)
    crop = frame[y1:y2, x1:x2]
    key = sprite_hash(crop)
    if key in cache:
        cached = sanitize_tooltip(cache[key], catalog=catalog) if catalog is not None else cache[key]
        if cached is not None:
            cache[key] = cached
            if on_event is not None:
                craft_s = ", craft" if cached.has_craft else ""
                on_event(
                    "INSPECT",
                    f"Observed {slot_lbl} (cached) -> {cached.name} "
                    f"({cached.rarity}, {cached.category}, stam={cached.stamina_cost:g}{craft_s})",
                    meta={
                        "slot": slot_index,
                        "cost": cost,
                        "name": cached.name,
                        "rarity": cached.rarity,
                        "category": cached.category,
                        "source": "cache",
                    },
                )
            return cached
        cache.pop(key, None)

    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        return None

    def _tap_and_read(tx: int, ty: int, *, retry: bool = False) -> tuple[ItemTooltip, bool]:
        # Re-capture a fresh baseline immediately before tapping on live devices so stale
        # frames from earlier buys/rerolls never trigger a false diff on the first poll.
        baseline = (
            ctrl.screencap()
            if type(ctrl).__name__ != "DryRunController"
            else frame
        )
        # PM-064 + Opus R9c C1(2): On retry, detect a late-rendered tooltip ALREADY open on
        # `baseline` ONLY relative to the pre-inspection `frame` (both background patches darkened
        # by >=12 luminance relative to `frame` AND sit inside the scrim band <82), never from an
        # unreferenced absolute brightness window!
        already_dimmed = False
        if (
            retry
            and baseline is not None
            and getattr(baseline, "ndim", 0) >= 3
            and getattr(frame, "shape", None) == getattr(baseline, "shape", None)
        ):
            bh, bw = int(baseline.shape[0]), int(baseline.shape[1])
            if bh >= 200 and bw >= 200:
                b_tr = float(baseline[int(bh * 0.13) : int(bh * 0.20), int(bw * 0.88) : int(bw * 0.97)].mean())
                b_ls = float(baseline[int(bh * 0.18) : int(bh * 0.35), int(bw * 0.02) : int(bw * 0.10)].mean())
                f_tr = float(frame[int(bh * 0.13) : int(bh * 0.20), int(bw * 0.88) : int(bw * 0.97)].mean())
                f_ls = float(frame[int(bh * 0.18) : int(bh * 0.35), int(bw * 0.02) : int(bw * 0.10)].mean())
                already_dimmed = (
                    10.0 < b_tr < 82.0
                    and 10.0 < b_ls < 82.0
                    and (f_tr - b_tr) >= 12.0
                    and (f_ls - b_ls) >= 12.0
                )
        if on_event is not None:
            if retry and already_dimmed:
                on_event(
                    "INSPECT",
                    f"Tooltip already open on {slot_lbl} — reading dimmed baseline directly",
                    meta={"slot": slot_index, "cost": cost, "retry": True, "already_dimmed": True},
                )
            elif retry:
                on_event(
                    "INSPECT",
                    f"Tooltip unreadable on {slot_lbl} — retrying tap deeper @({tx},{ty})",
                    meta={"slot": slot_index, "cost": cost, "xy": [tx, ty], "retry": True},
                )
            else:
                on_event(
                    "INSPECT",
                    f"Clicking {slot_lbl} @({tx},{ty}) to inspect tooltip",
                    meta={"slot": slot_index, "cost": cost, "xy": [tx, ty]},
                )
        if already_dimmed:
            tip_frame, modal_visible = baseline, True
        else:
            ctrl.click(tx, ty)
            tip_frame, modal_visible = capture_tooltip_frame(
                ctrl,
                baseline,
                max_polls=3,
                sleep_fn=time.sleep,
            )
        if modal_visible:
            th, tw = tip_frame.shape[:2]
            # Keep y>=7% so top-row/tall item titles and rarity lines are never clipped.
            overlay = tip_frame[int(th * 0.07) : int(th * 0.82), int(tw * 0.04) : int(tw * 0.96)]
            boxes = detect_boxes(overlay)
            parsed = parse_tooltip_texts([b.text for b in boxes])
        else:
            parsed = ItemTooltip.unreadable()
        # PM-064 + Opus R9c C2: Dismiss open modals via the dimmed left margin (0.05w, 0.22h),
        # which reliably closes Android/SwiftShader tooltips; when modal_visible is False, tap the
        # blank top bar (0.50w, 0.04h) so we never accidentally click live shop UI at y=0.22h!
        if modal_visible:
            ctrl.click(int(fw * 0.05), int(fh * 0.22))
        else:
            ctrl.click(int(fw * 0.50), int(fh * 0.04))
        time.sleep(0.30)
        return parsed, modal_visible

    tooltip, saw_modal = _tap_and_read(cx, cy, retry=False)
    if tooltip.name.strip().lower() in ("", "unknown"):
        # Retry once shifted deeper onto the sprite body (coin badge sits top-left of small/SALE items).
        rx = min(fw - 10, cx + max(16, int(32 * fw / 1080)))
        ry = min(int(fh * 0.50), cy + max(16, int(32 * fh / 2400)))
        if (rx, ry) != (cx, cy):
            retry_tip, retry_modal = _tap_and_read(rx, ry, retry=True)
            if retry_tip.name.strip().lower() not in ("", "unknown"):
                tooltip = retry_tip
                saw_modal = retry_modal

    sanitized = sanitize_tooltip(tooltip, catalog=catalog)
    result = sanitized if sanitized is not None else tooltip
    if on_event is not None:
        if result.name.strip().lower() in ("", "unknown"):
            raw_preview = " | ".join(result.raw_texts[:4]) if result.raw_texts else "no OCR text"
            on_event(
                "INSPECT",
                f"Observed {slot_lbl} (OCR) -> unreadable ({raw_preview})",
                level="warn",
                meta={"slot": slot_index, "cost": cost, "raw": list(result.raw_texts[:4]), "source": "ocr"},
            )
        else:
            craft_s = ", craft" if result.has_craft else ""
            on_event(
                "INSPECT",
                f"Observed {slot_lbl} (OCR) -> {result.name} "
                f"({result.rarity}, {result.category}, stam={result.stamina_cost:g}{craft_s})",
                meta={
                    "slot": slot_index,
                    "cost": cost,
                    "name": result.name,
                    "rarity": result.rarity,
                    "category": result.category,
                    "source": "ocr",
                },
            )
    if (
        sanitized is not None
        and saw_modal
        and sanitized.name.strip().lower() not in ("", "unknown")
    ):
        cache[key] = sanitized
        if cache_path is not None:
            save_tooltip_cache(cache_path, cache, catalog=catalog)
        return sanitized
    return sanitized if sanitized is not None else tooltip
