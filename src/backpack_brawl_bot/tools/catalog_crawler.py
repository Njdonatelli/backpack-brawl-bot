"""Live UI crawler for Backpack Brawl unlocked heroes and item catalog."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.controller import MaaAdbController
from backpack_brawl_bot.automation.device_target import resolve_device_serial
from backpack_brawl_bot.models import load_catalog
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    build_default_ocr,
    load_calibration,
    load_templates,
)
from backpack_brawl_bot.vision.tooltip import sprite_hash

# 10 owned heroes in Collection -> Heroes (3x4 grid coordinates as fractions of W, H)
OWNED_HERO_GRID: list[tuple[str, float, float]] = [
    ("Enoch", 0.21, 0.21),
    ("Skara", 0.50, 0.21),
    ("Dorf", 0.79, 0.21),
    ("Mycella", 0.21, 0.37),
    ("Buzz", 0.50, 0.37),
    ("Nymphedora", 0.79, 0.37),
    ("Chana", 0.21, 0.53),
    ("Pepper", 0.50, 0.53),
    ("Ronan", 0.79, 0.53),
    ("Zahir", 0.21, 0.69),
]

# Item Filters -> Heroes icon grid (7 cols x 3 rows, alphabetical after Shared)
FILTER_HERO_ICONS: list[tuple[str, float, float]] = [
    ("Shared", 0.085, 0.232),
    ("Buzz", 0.205, 0.232),
    ("Chana", 0.445, 0.232),
    ("Dorf", 0.565, 0.232),
    ("Enoch", 0.685, 0.232),
    ("Mycella", 0.685, 0.288),
    ("Nymphedora", 0.805, 0.288),
    ("Pepper", 0.085, 0.344),
    ("Ronan", 0.205, 0.344),
    ("Skara", 0.445, 0.344),
    ("Zahir", 0.685, 0.344),
]

_RARITIES = ("mythic", "legendary", "epic", "rare", "uncommon", "common")


def parse_hero_detail(name: str, texts: list[str]) -> dict[str, Any]:
    """Parse structured combat stats from a Collection -> Hero detail screen."""
    cleaned = [t.strip() for t in texts if t.strip()]
    joined = " | ".join(cleaned)

    def _after(label: str) -> str | None:
        low_lbl = label.lower()
        for idx, line in enumerate(cleaned):
            if line.lower() == low_lbl:
                # Stats are laid out in 3-column rows: label row followed by value row.
                for off in (1, 2, 3):
                    if idx + off < len(cleaned):
                        cand = cleaned[idx + off]
                        if any(ch.isdigit() for ch in cand) and "/" not in cand[:1]:
                            return cand
        return None

    # Parse exact 3-column stat grid by matching value lines below labels.
    stats: dict[str, str | None] = {
        "health": None,
        "armor": None,
        "stamina": None,
        "stamina_regen": None,
        "critical_damage": None,
        "start_of_combat": None,
        "sale_chance": None,
        "lives": None,
        "xp_bonus": None,
    }
    label_rows = [
        (["health", "armor", "stamina"], ["health", "armor", "stamina"]),
        (
            ["stamina regen", "critical damage", "start of combat"],
            ["stamina_regen", "critical_damage", "start_of_combat"],
        ),
        (["sale chance", "lives", "xp bonus"], ["sale_chance", "lives", "xp_bonus"]),
    ]
    lower_lines = [c.lower() for c in cleaned]
    for labels, keys in label_rows:
        try:
            start_idx = lower_lines.index(labels[0])
        except ValueError:
            for lbl, key in zip(labels, keys, strict=True):
                stats[key] = _after(lbl)
            continue
        # Values immediately follow the 3 label cells (skipping any stray icon OCR tokens)
        vals: list[str] = []
        for cand in cleaned[start_idx + len(labels) : start_idx + len(labels) + 6]:
            if cand.lower() in ("stamina regen", "sale chance", "hero", "ranks"):
                break
            if any(ch.isdigit() for ch in cand):
                vals.append(cand)
            if len(vals) == 3:
                break
        for key, val in zip(keys, vals, strict=False):
            stats[key] = val

    xp_match = re.search(r"(\d+\s*/\s*\d+)", joined)
    rating: int | None = None
    level: int | None = None
    for idx, line in enumerate(cleaned):
        if line.lower() == name.lower() and idx + 1 < len(cleaned):
            if cleaned[idx + 1].isdigit():
                rating = int(cleaned[idx + 1])
            if idx + 2 < len(cleaned) and cleaned[idx + 2].isdigit():
                level = int(cleaned[idx + 2])
            break

    title = ""
    bio_parts: list[str] = []
    for line in cleaned:
        low = line.lower()
        if not title and (
            low.startswith("the ")
            or (
                len(line.split()) in (2, 3, 4)
                and line[0].isupper()
                and low
                not in (
                    name.lower(),
                    "stamina regen",
                    "critical damage",
                    "start of combat",
                    "sale chance",
                    "xp bonus",
                    "hero path",
                )
                and not any(ch.isdigit() for ch in line)
            )
        ):
            title = line
            continue
        if title and low == "health":
            break
        if title and len(line) > 15:
            bio_parts.append(line)

    return {
        "name": name,
        "owned": True,
        "rating": rating,
        "level": level,
        "xp": xp_match.group(1).replace(" ", "") if xp_match else None,
        "title": title,
        "bio": " ".join(bio_parts),
        "stats": stats,
        "raw_ocr": cleaned,
    }


def parse_catalog_item_detail(
    hero_bucket: str, texts: list[str]
) -> dict[str, Any] | None:
    """Parse structured item data from a Collection -> Item detail modal."""
    cleaned = [t.strip() for t in texts if t.strip()]
    if not cleaned:
        return None
    joined = " ".join(cleaned).lower()
    if "show " in joined and "items" in joined:
        return None  # Accidentally on filter screen

    name = ""
    rarity = "common"
    cost: int | None = None
    level: int | None = None

    for line in cleaned:
        low = line.lower()
        if any(
            skip in low
            for skip in (
                "8.0.",
                "level ",
                "upgrade",
                "next level",
                "damage",
                "accuracy",
                "rarity",
                "search item",
                "items",
            )
        ) or low in ("x", "i", "clear"):
            continue
        if not name and len(line) >= 2 and not re.fullmatch(r"[\d/.\s%+-]+", line) and low not in _RARITIES:
            name = line
            continue
        if low in _RARITIES:
            rarity = low
            continue
        if cost is None and line.isdigit() and 0 <= int(line) <= 30:
            cost = int(line)

    if not name:
        return None

    m_lvl = re.search(r"level\s*(\d+)", joined)
    if m_lvl:
        level = int(m_lvl.group(1))

    # Extract key numeric stats (Damage, Accuracy, Stamina cost, Cooldown, Crit)
    stat_fields: dict[str, str | None] = {}
    lower_lines = [c.lower() for c in cleaned]
    for label, key in (
        ("damage", "damage"),
        ("accuracy", "accuracy"),
        ("stamina cost", "stamina_cost"),
        ("cooldown", "cooldown"),
        ("critical chance", "crit_chance"),
        ("critical damage", "crit_damage"),
        ("armor", "armor"),
        ("block", "block"),
    ):
        if label in lower_lines:
            i = lower_lines.index(label)
            for cand in cleaned[i + 1 : i + 5]:
                if any(ch.isdigit() for ch in cand) and cand.lower() not in (
                    "stamina cost",
                    "cooldown",
                    "critical chance",
                    "critical damage",
                ):
                    stat_fields[key] = cand
                    break

    # Effect lines (everything after Cooldown/Crit stats up to Level Bonus / Upgrade)
    effects: list[str] = []
    in_effects = False
    for line in cleaned:
        low = line.lower()
        if low.startswith(("on ", "every ", "start of ", "when ", "while ", "passive", "gain ", "inflict ")):
            in_effects = True
        if low.startswith(("next level", "upgrade")):
            break
        if in_effects:
            effects.append(line)

    is_bag = any(
        bw in name.lower()
        for bw in ("bag", "pouch", "pack", "satchel", "sack", "belt", "quiver")
    )

    return {
        "name": name,
        "hero": hero_bucket,
        "rarity": rarity,
        "cost": cost,
        "level": level,
        "is_bag": is_bag,
        "stats": stat_fields,
        "effects": effects,
        "raw_ocr": cleaned,
    }


def crawl_heroes(
    ctrl: MaaAdbController,
    rec: BoardRecognizer,
    out_path: Path,
) -> list[dict[str, Any]]:
    """Crawl all 10 owned heroes from Collection -> Heroes."""
    f = ctrl.screencap()
    fh, fw = f.shape[:2]

    # Ensure we are on Collection -> Heroes (if on Enoch detail, tap Back first)
    boxes = rec.ocr_fn.detect_boxes(f)  # type: ignore[union-attr]
    txt = " ".join(b.text.lower() for b in boxes)
    if "the harvestman" in txt or "hero path" in txt:
        ctrl.click(int(fw * 0.085), int(fh * 0.962))
        time.sleep(0.8)

    heroes: list[dict[str, Any]] = []
    for name, xf, yf in OWNED_HERO_GRID:
        ctrl.click(int(fw * xf), int(fh * yf))
        time.sleep(0.75)
        fd = ctrl.screencap()
        dboxes = rec.ocr_fn.detect_boxes(fd[: int(fh * 0.85), :])  # type: ignore[union-attr]
        parsed = parse_hero_detail(name, [b.text for b in dboxes])
        heroes.append(parsed)
        print(
            f"[hero] {name:12s} | lvl={parsed['level']} rating={parsed['rating']} "
            f"hp={parsed['stats']['health']} arm={parsed['stats']['armor']} "
            f"stam={parsed['stats']['stamina']} regen={parsed['stats']['stamina_regen']}",
            flush=True,
        )
        ctrl.click(int(fw * 0.085), int(fh * 0.962))
        time.sleep(0.6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(heroes, indent=2, ensure_ascii=False), encoding="utf-8")
    return heroes


def _is_tile_unlocked(tile_bgr: np.ndarray) -> bool:
    """Return True if a Collection item tile is unlocked (colored, not dark silhouette)."""
    if tile_bgr.size == 0:
        return False
    hsv = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2HSV)
    # Unlocked tiles have bright colored icons/rarity frames; locked are dark low-sat silhouettes.
    sat_mean = float(hsv[:, :, 1].mean())
    val_mean = float(hsv[:, :, 2].mean())
    return sat_mean >= 32.0 and val_mean >= 65.0


def crawl_unlocked_items(
    ctrl: MaaAdbController,
    rec: BoardRecognizer,
    out_path: Path,
    sprites_dir: Path | None = None,
    hero_buckets: list[tuple[str, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Crawl unlocked items per hero bucket from Collection -> Items with checkpointing."""
    buckets = hero_buckets or FILTER_HERO_ICONS
    f = ctrl.screencap()
    fh, fw = f.shape[:2]

    # Switch to Collection -> Items sub-tab (x=50%, y=88%)
    ctrl.click(int(fw * 0.50), int(fh * 0.88))
    time.sleep(0.9)

    items_by_key: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            for it in existing:
                items_by_key[f"{it['hero']}::{it['name']}"] = it
        except (json.JSONDecodeError, KeyError):
            pass

    if sprites_dir is not None:
        sprites_dir.mkdir(parents=True, exist_ok=True)

    col_xs = (0.15, 0.385, 0.615, 0.85)
    row_ys = (0.26, 0.40, 0.54, 0.68)

    for hero_name, hxf, hyf in buckets:
        # Dismiss any stray modal/sub-modal before opening Item Filters
        _close_modal_via_x(ctrl, None, max_tries=1)
        # Ensure we are on Collection -> Items sub-tab (x=50%, y=88%)
        ctrl.click(int(fw * 0.50), int(fh * 0.88))
        time.sleep(0.35)
        # Open Item Filters (x=92%, y=16%)
        ctrl.click(int(fw * 0.92), int(fh * 0.16))
        time.sleep(0.65)
        # Clear previous filters (x=88%, y=3.2%)
        ctrl.click(int(fw * 0.88), int(fh * 0.032))
        time.sleep(0.35)
        # Tap hero filter icon
        ctrl.click(int(fw * hxf), int(fh * hyf))
        time.sleep(0.35)
        # Tap Show N items button (x=50%, y=95.5%)
        ctrl.click(int(fw * 0.50), int(fh * 0.955))
        time.sleep(0.8)

        seen_hashes: set[str] = set()
        prev_grid_hash = ""
        stale_scrolls = 0
        bucket_count = 0

        for page in range(45):
            grid_frame = ctrl.screencap()
            grid_crop = grid_frame[int(fh * 0.20) : int(fh * 0.82), int(fw * 0.05) : int(fw * 0.95)]
            g_hash = sprite_hash(grid_crop)
            if g_hash == prev_grid_hash:
                stale_scrolls += 1
                if stale_scrolls >= 2:
                    break
            else:
                stale_scrolls = 0
                prev_grid_hash = g_hash

            found_locked_in_page = 0
            new_on_page = 0

            for ry in row_ys:
                for cx in col_xs:
                    tx, ty = int(fw * cx), int(fh * ry)
                    w_half = int(fw * 0.09)
                    h_half = int(fh * 0.055)
                    tile = grid_frame[
                        max(0, ty - h_half) : min(fh, ty + h_half),
                        max(0, tx - w_half) : min(fw, tx + w_half),
                    ]
                    if not _is_tile_unlocked(tile):
                        found_locked_in_page += 1
                        continue
                    thash = sprite_hash(tile)
                    if thash in seen_hashes:
                        continue
                    seen_hashes.add(thash)

                    # Tap tile -> read detail modal -> close via OCR 'X' or top backdrop
                    ctrl.click(tx, ty)
                    time.sleep(0.35)
                    detail_frame = ctrl.screencap()
                    ox, oy = int(fw * 0.06), int(fh * 0.08)
                    card_crop = detail_frame[
                        oy : int(fh * 0.68),
                        ox : int(fw * 0.94),
                    ]
                    dboxes = rec.ocr_fn.detect_boxes(card_crop, offset_xy=(ox, oy))  # type: ignore[union-attr]
                    parsed = parse_catalog_item_detail(hero_name, [b.text for b in dboxes])
                    x_btn = next(
                        (
                            b
                            for b in dboxes
                            if b.text.strip().lower() == "x" and b.cx > int(fw * 0.72)
                        ),
                        None,
                    )
                    if x_btn is not None:
                        ctrl.click(x_btn.cx, x_btn.cy)
                    else:
                        ctrl.click(int(fw * 0.50), int(fh * 0.05))
                    time.sleep(0.28)

                    if parsed is not None:
                        key = f"{hero_name}::{parsed['name']}"
                        if key not in items_by_key:
                            new_on_page += 1
                            bucket_count += 1
                        items_by_key[key] = parsed
                        if sprites_dir is not None:
                            slug = re.sub(r"[^a-z0-9]+", "_", parsed["name"].lower()).strip("_")
                            if slug:
                                icon = detail_frame[
                                    int(fh * 0.11) : int(fh * 0.21),
                                    int(fw * 0.11) : int(fw * 0.30),
                                ]
                                if icon.size > 0:
                                    cv2.imwrite(str(sprites_dir / f"{slug}.png"), icon)

            if found_locked_in_page >= 8 and new_on_page == 0:
                break

            # Scroll down ~3 rows smoothly
            ctrl.drag(int(fw * 0.50), int(fh * 0.72), int(fw * 0.50), int(fh * 0.28), duration_ms=420)
            time.sleep(0.45)

        print(f"[bucket] {hero_name:12s}: +{bucket_count} items (total={len(items_by_key)})", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(list(items_by_key.values()), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return list(items_by_key.values())


def _close_modal_via_x(ctrl: MaaAdbController, x_tmpl: np.ndarray | None, max_tries: int = 2) -> None:
    """Close any open modal by matching the yellow X icon (never exits the app)."""
    for _ in range(max_tries):
        f = ctrl.screencap()
        fh, fw = f.shape[:2]
        if x_tmpl is not None and x_tmpl.size > 0:
            # Search right half of upper 65% where modal X always appears
            roi = f[: int(fh * 0.65), int(fw * 0.50) :]
            res = cv2.matchTemplate(roi, x_tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if float(max_val) >= 0.76:
                cx = int(fw * 0.50) + max_loc[0] + x_tmpl.shape[1] // 2
                cy = max_loc[1] + x_tmpl.shape[0] // 2
                ctrl.click(cx, cy)
                time.sleep(0.24)
                continue
        break


def capture_unlocked_item_cards(
    ctrl: MaaAdbController,
    cards_dir: Path,
    hero_buckets: list[tuple[str, float, float]] | None = None,
) -> int:
    """Fast capture-only pass (~0.9s/item, zero OCR): save item detail cards per hero bucket."""
    buckets = hero_buckets or FILTER_HERO_ICONS
    cards_dir.mkdir(parents=True, exist_ok=True)
    x_tmpl_path = Path("assets/templates/ui/modal_x.png")
    x_tmpl = cv2.imread(str(x_tmpl_path)) if x_tmpl_path.exists() else None
    f = ctrl.screencap()
    fh, fw = f.shape[:2]

    # Ensure we are on Collection -> Items sub-tab (x=50%, y=88%)
    ctrl.click(int(fw * 0.50), int(fh * 0.88))
    time.sleep(0.8)

    col_xs = (0.15, 0.385, 0.615, 0.85)
    row_ys = (0.26, 0.40, 0.54, 0.68)
    total_saved = 0

    for hero_name, hxf, hyf in buckets:
        # Dismiss any stray modal/sub-modal via yellow X before opening Item Filters
        _close_modal_via_x(ctrl, x_tmpl, max_tries=2)
        # Ensure we are on Collection -> Items sub-tab (x=50%, y=88%)
        ctrl.click(int(fw * 0.50), int(fh * 0.88))
        time.sleep(0.35)
        # Open Item Filters (x=92%, y=16%)
        ctrl.click(int(fw * 0.92), int(fh * 0.16))
        time.sleep(0.55)
        # Clear previous filters (x=88%, y=3.2%)
        ctrl.click(int(fw * 0.88), int(fh * 0.032))
        time.sleep(0.30)
        # Tap hero filter icon
        ctrl.click(int(fw * hxf), int(fh * hyf))
        time.sleep(0.30)
        # Tap Show N items button (x=50%, y=95.5%)
        ctrl.click(int(fw * 0.50), int(fh * 0.955))
        time.sleep(0.75)

        seen_hashes: set[str] = set()
        seen_card_hashes: set[str] = set()
        stale_pages = 0
        bucket_saved = 0

        for _page in range(45):
            grid_frame = ctrl.screencap()
            new_on_page = 0
            locked_on_page = 0

            for ry in row_ys:
                for cx in col_xs:
                    tx, ty = int(fw * cx), int(fh * ry)
                    w_half = int(fw * 0.09)
                    h_half = int(fh * 0.055)
                    tile = grid_frame[
                        max(0, ty - h_half) : min(fh, ty + h_half),
                        max(0, tx - w_half) : min(fw, tx + w_half),
                    ]
                    if not _is_tile_unlocked(tile):
                        locked_on_page += 1
                        continue
                    thash = sprite_hash(tile)
                    if thash in seen_hashes:
                        continue
                    seen_hashes.add(thash)

                    # Tap tile -> capture modal -> close via yellow X template
                    ctrl.click(tx, ty)
                    time.sleep(0.32)
                    detail_frame = ctrl.screencap()
                    _close_modal_via_x(ctrl, x_tmpl, max_tries=2)

                    card_crop = detail_frame[
                        int(fh * 0.08) : int(fh * 0.68),
                        int(fw * 0.06) : int(fw * 0.94),
                    ]
                    chash = sprite_hash(card_crop)
                    if chash in seen_card_hashes:
                        continue
                    seen_card_hashes.add(chash)
                    bucket_saved += 1
                    total_saved += 1
                    new_on_page += 1
                    cv2.imwrite(
                        str(cards_dir / f"{hero_name}__{bucket_saved:03d}.png"),
                        card_crop,
                    )

            if new_on_page == 0 or locked_on_page >= 8:
                stale_pages += 1
                if stale_pages >= 2 or locked_on_page >= 8:
                    break
            else:
                stale_pages = 0

            # Scroll down ~3 rows smoothly
            ctrl.drag(int(fw * 0.50), int(fh * 0.72), int(fw * 0.50), int(fh * 0.28), duration_ms=380)
            time.sleep(0.40)

        print(f"[capture] {hero_name:12s}: {bucket_saved} cards (total={total_saved})", flush=True)
    return total_saved


def parse_captured_cards_offline(
    cards_dir: Path,
    out_path: Path,
    sprites_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Run RapidOCR offline across all captured card PNGs and write unlocked_catalog.json."""
    ocr = build_default_ocr(Path("assets/templates"))
    if ocr is None or not hasattr(ocr, "detect_boxes"):
        raise RuntimeError("RapidOCR engine unavailable")

    if sprites_dir is not None:
        sprites_dir.mkdir(parents=True, exist_ok=True)

    items_by_key: dict[str, dict[str, Any]] = {}
    card_files = sorted(cards_dir.glob("*.png"))
    print(f"[ocr] Parsing {len(card_files)} captured item cards...", flush=True)
    for idx, p in enumerate(card_files, 1):
        hero_name = p.stem.split("__")[0]
        img = cv2.imread(str(p))
        if img is None:
            continue
        boxes = ocr.detect_boxes(img)
        parsed = parse_catalog_item_detail(hero_name, [b.text for b in boxes])
        if parsed is None:
            continue
        key = f"{hero_name}::{parsed['name']}"
        items_by_key[key] = parsed
        if sprites_dir is not None:
            slug = re.sub(r"[^a-z0-9]+", "_", parsed["name"].lower()).strip("_")
            if slug:
                ch, cw = img.shape[:2]
                icon = img[int(ch * 0.05) : int(ch * 0.22), int(cw * 0.05) : int(cw * 0.28)]
                if icon.size > 0:
                    cv2.imwrite(str(sprites_dir / f"{slug}.png"), icon)
        if idx % 50 == 0 or idx == len(card_files):
            print(f"[ocr] {idx}/{len(card_files)} -> {len(items_by_key)} unique items", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = list(items_by_key.values())
    out_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return items


def main() -> None:
    """Run fast capture-only pass (heroes if missing + all unlocked item cards)."""
    device = resolve_device_serial(None)
    ctrl = MaaAdbController(address=device)
    if not ctrl.connect():
        raise RuntimeError(f"Failed to connect to {device}")
    heroes_path = Path("data/unlocked_heroes.json")
    if not heroes_path.exists():
        rec = BoardRecognizer(
            cal=load_calibration(),
            templates=load_templates(Path("assets/templates")),
            catalog=load_catalog(),
            ocr_fn=build_default_ocr(Path("assets/templates")),
        )
        crawl_heroes(ctrl, rec, heroes_path)
    capture_unlocked_item_cards(ctrl, Path("captures/catalog_cards"))


if __name__ == "__main__":
    main()
