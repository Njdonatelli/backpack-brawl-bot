"""Tooltip OCR inspection and sprite-hash caching for shop items."""

from __future__ import annotations

import hashlib
import json
import re
import time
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
    "iventory",
    "storage",
    "shop",
    "gold",
    "sale",
    "salle",
    "ale",
    "gol",
    "kss",
    "ass",
    "locked",
    "locked!",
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

    # Belts are board accessories, never bags.
    if is_bag and "belt" in low:
        is_bag = False
        if category == "bag":
            category = "accessory"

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
    is_bag = wiki_cat == "bag" or any(bw in name_low or bw in header_joined for bw in _BAG_WORDS)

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


def inspect_shop_offer_tooltip(
    ctrl: Any,
    recognizer: Any,
    frame: np.ndarray,
    drag_xy: tuple[int, int],
    cache: dict[str, ItemTooltip],
    cache_path: Path | None = None,
    catalog: Any | None = None,
) -> ItemTooltip | None:
    """Tap a shop offer to read its tooltip OCR (cached by sprite hash), then dismiss."""
    fh, fw = frame.shape[:2]
    cx, cy = int(drag_xy[0]), int(drag_xy[1])
    if cy < int(fh * 0.14) or cy > int(fh * 0.50):
        return None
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
            return cached
        cache.pop(key, None)

    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        return None

    def _tap_and_read(tx: int, ty: int) -> ItemTooltip:
        ctrl.click(tx, ty)
        time.sleep(0.28)
        tip_frame = ctrl.screencap()
        th, tw = tip_frame.shape[:2]
        # Keep y>=7% so top-row/tall item titles and rarity lines are never clipped.
        overlay = tip_frame[int(th * 0.07) : int(th * 0.82), int(tw * 0.04) : int(tw * 0.96)]
        boxes = detect_boxes(overlay)
        parsed = parse_tooltip_texts([b.text for b in boxes])
        # Dismiss tooltip by tapping the blank dark top area (never hit "Shop ▲" at y=12%).
        ctrl.click(int(fw * 0.50), int(fh * 0.04))
        time.sleep(0.18)
        return parsed

    tooltip = _tap_and_read(cx, cy)
    if tooltip.name.strip().lower() in ("", "unknown"):
        # Retry once shifted deeper onto the sprite body (coin badge sits top-left of small/SALE items).
        rx = min(fw - 10, cx + max(16, int(32 * fw / 1080)))
        ry = min(int(fh * 0.50), cy + max(16, int(32 * fh / 2400)))
        if (rx, ry) != (cx, cy):
            retry_tip = _tap_and_read(rx, ry)
            if retry_tip.name.strip().lower() not in ("", "unknown"):
                tooltip = retry_tip

    sanitized = sanitize_tooltip(tooltip, catalog=catalog)
    if sanitized is not None:
        cache[key] = sanitized
        if cache_path is not None:
            save_tooltip_cache(cache_path, cache, catalog=catalog)
        return sanitized
    return tooltip
