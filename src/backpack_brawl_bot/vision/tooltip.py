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

_BAD_NAME_EXACT = {"unknown", "inventory", "storage", "shop", "gold", "sale", "ale", "gol"}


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


def load_tooltip_cache(path: Path) -> dict[str, ItemTooltip]:
    """Load persisted sprite-hash -> ItemTooltip cache from disk."""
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
        name_str = str(v["name"])
        raw_is_bag = bool(v.get("is_bag", False))
        raw_cat = str(v.get("category", "accessory"))
        # Belts (Leather Belt, Vanguard Belt, Potion Belt) are board accessories, never bags.
        if raw_is_bag and "belt" in name_str.lower():
            raw_is_bag = False
            if raw_cat == "bag":
                raw_cat = "accessory"
        out[str(k)] = ItemTooltip(
            name=name_str,
            category=raw_cat,
            rarity=str(v.get("rarity", "common")),
            is_bag=raw_is_bag,
            stamina_cost=float(v.get("stamina_cost", 0.0)),
            has_craft=bool(v.get("has_craft", False)),
        )
    return out


def save_tooltip_cache(path: Path, cache: dict[str, ItemTooltip]) -> None:
    """Persist sprite-hash -> ItemTooltip cache to disk."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            k: {
                "name": v.name,
                "category": v.category,
                "rarity": v.rarity,
                "is_bag": v.is_bag,
                "stamina_cost": v.stamina_cost,
                "has_craft": v.has_craft,
            }
            for k, v in cache.items()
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
) -> ItemTooltip | None:
    """Tap a shop offer to read its tooltip OCR (cached by sprite hash), then dismiss."""
    fh, fw = frame.shape[:2]
    cx, cy = int(drag_xy[0]), int(drag_xy[1])
    if cy < int(fh * 0.14) or cy > int(fh * 0.48):
        return None
    win = max(36, int(76 * fw / 1080))
    x1 = max(0, cx - win // 2)
    y1 = max(0, cy - win // 2)
    x2 = min(fw, cx + win // 2)
    y2 = min(fh, cy + win // 2)
    crop = frame[y1:y2, x1:x2]
    key = sprite_hash(crop)
    if key in cache:
        return cache[key]

    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        return None

    ctrl.click(cx, cy)
    time.sleep(0.14)
    tip_frame = ctrl.screencap()
    th, tw = tip_frame.shape[:2]
    # Keep y>=7% so top-row/tall item titles and rarity lines are never clipped.
    overlay = tip_frame[int(th * 0.07) : int(th * 0.82), int(tw * 0.04) : int(tw * 0.96)]
    boxes = detect_boxes(overlay)
    tooltip = parse_tooltip_texts([b.text for b in boxes])

    # Dismiss tooltip by tapping the blank dark top area (never hit "Shop ▲" at y=12%).
    ctrl.click(int(fw * 0.50), int(fh * 0.04))
    time.sleep(0.08)

    n_low = tooltip.name.lower()
    if (
        n_low not in _BAD_NAME_EXACT
        and not n_low.startswith(_BAD_NAME_PREFIXES)
        and len(tooltip.name) >= 3
    ):
        cache[key] = tooltip
        if cache_path is not None:
            save_tooltip_cache(cache_path, cache)
    return tooltip
