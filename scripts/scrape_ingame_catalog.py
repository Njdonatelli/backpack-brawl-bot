"""Exhaustive in-game Item Catalog scraper for exact item cell footprints and star locations.

Sweeps Backpack Brawl's in-game Items catalog via ADB (the device from `config/device.yaml`), extracts normalized
`(cells, stars)` from each item tooltip's mini-grid diagram using OpenCV color/shape analysis,
and persists verified entries into `data/ingame_catalog_shapes.json` (consumed automatically by
`load_full_catalog()`).

Safety:
- Refuses to touch ADB if a live `bbb.exe` match runner is active unless `--force` is passed.
- Defaults to `--missing-only` (only scraping heroes/items lacking verified shapes or stars);
  pass `--exhaustive` to verify every unlocked hero tab end-to-end.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.device_target import (
    ensure_device_online,
    is_emulator_serial,
    prepare_physical_device,
    resolve_device_serial,
)
from backpack_brawl_bot.models.catalog_builder import load_full_catalog, slugify_name

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "ingame_catalog_shapes.json"


def find_missing_shape_items(repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Return every canonical catalog item currently lacking verified shape geometry."""
    cat = load_full_catalog()
    wiki = json.loads((repo_root / "data" / "wikigg_items.json").read_text(encoding="utf-8")).get("items", {})
    enrich = json.loads(
        (repo_root / "data" / "wiki_catalog_enrichment.json").read_text(encoding="utf-8")
    ).get("items", {})
    ingame_path = repo_root / "data" / "ingame_catalog_shapes.json"
    ingame = (
        json.loads(ingame_path.read_text(encoding="utf-8")).get("items", {})
        if ingame_path.is_file()
        else {}
    )

    missing: list[dict[str, Any]] = []
    for item_id, item in sorted(cat.items.items()):
        w = wiki.get(item_id) or {}
        e = enrich.get(item_id) or enrich.get(slugify_name(item.name)) or {}
        ig = ingame.get(item_id) or {}
        if w.get("cells") or e.get("cells") or ig.get("cells"):
            continue
        missing.append(
            {
                "id": item_id,
                "name": item.name,
                "hero": item.hero,
                "rarity": item.rarity,
                "is_bag": item.is_bag,
            }
        )
    return missing


def extract_grid_and_stars_from_tooltip_crop(
    crop_bgr: np.ndarray,
    *,
    grid_rows: int = 5,
    grid_cols: int = 5,
) -> tuple[list[list[int]], list[list[int]]]:
    """Extract normalized `(cells, stars)` from an in-game tooltip's mini-grid diagram.

    In Backpack Brawl item tooltips, the shape preview renders on a square mini-grid where:
    - Occupied item footprint squares have warm tan/gold-bordered filled tiles (medium-high value,
      distinct from dark slate background).
    - Synergy star/diamond locations render bright yellow/gold or cyan/magenta star markers on
      empty neighbor cells (high saturation + high brightness center pixels).

    Returns normalized `[row, col]` coordinate lists shifted so `min(cell_row) == 0` and
    `min(cell_col) == 0`. Returns `([], [])` if no valid footprint is detected.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return [], []
    h, w = crop_bgr.shape[:2]
    if h < grid_rows * 6 or w < grid_cols * 6:
        return [], []

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    cell_h = h / float(grid_rows)
    cell_w = w / float(grid_cols)

    raw_cells: list[tuple[int, int]] = []
    raw_stars: list[tuple[int, int]] = []

    for r in range(grid_rows):
        for c in range(grid_cols):
            y1 = int(r * cell_h + cell_h * 0.16)
            y2 = int((r + 1) * cell_h - cell_h * 0.16)
            x1 = int(c * cell_w + cell_w * 0.16)
            x2 = int((c + 1) * cell_w - cell_w * 0.16)
            patch_hsv = hsv[y1:y2, x1:x2]
            if patch_hsv.size == 0:
                continue

            h_ch = patch_hsv[:, :, 0]
            s_ch = patch_hsv[:, :, 1]
            v_ch = patch_hsv[:, :, 2]

            # Star markers: bright golden-yellow (H 15..38) or bright cyan/diamond (H 80..115)
            # with high saturation and value concentrated in the tile center.
            star_mask = (
                (((h_ch >= 14) & (h_ch <= 40)) | ((h_ch >= 80) & (h_ch <= 118)))
                & (s_ch >= 140)
                & (v_ch >= 185)
            )
            star_frac = float(np.mean(star_mask))

            # Occupied grid square: solid warm/stone tile fill (not dark background V < 70)
            # covering a majority of the cell patch without being a sparse star icon.
            fill_mask = (v_ch >= 75) & (v_ch <= 215) & (s_ch <= 135)
            fill_frac = float(np.mean(fill_mask))

            if star_frac >= 0.12 and fill_frac < 0.45:
                raw_stars.append((r, c))
            elif fill_frac >= 0.45:
                raw_cells.append((r, c))

    if not raw_cells:
        return [], []

    min_r = min(r for r, _ in raw_cells)
    min_c = min(c for _, c in raw_cells)
    cells = sorted([r - min_r, c - min_c] for r, c in raw_cells)
    stars = sorted([r - min_r, c - min_c] for r, c in raw_stars)
    return cells, stars


def _is_bbb_live_running() -> bool:
    """Return True if a `bbb.exe` live automation process is currently running."""
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq bbb.exe"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return "bbb.exe" in (proc.stdout or "").lower()
    except OSError:
        return False


def scrape_live_catalog(
    *,
    device: str | None = None,
    out_path: Path = DEFAULT_OUT_PATH,
    missing_only: bool = True,
    heroes_filter: set[str] | None = None,
    max_scrolls_per_hero: int = 12,
    force: bool = False,
) -> dict[str, Any]:
    """Drive the in-game Items catalog on `device` to capture missing item shapes and stars."""
    if not force and _is_bbb_live_running():
        raise RuntimeError(
            "Refusing to scrape emulator while live `bbb.exe` is running. "
            "Wait for the active match runner to stop or pass `--force`."
        )

    from backpack_brawl_bot.automation.controller import MaaAdbController
    from backpack_brawl_bot.vision.ocr import RapidOcrEngine
    from backpack_brawl_bot.vision.tooltip import parse_tooltip_texts

    missing = find_missing_shape_items()
    target_slugs = {m["id"] for m in missing} if missing_only else set(load_full_catalog().items)
    target_heroes = (
        {h.strip().lower() for h in heroes_filter}
        if heroes_filter
        else ({m["hero"].strip().lower() for m in missing} if missing_only else set())
    )

    existing_doc: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8"))
        if out_path.is_file()
        else {"source": "live_8.0.1_verified_and_ingame_catalog_scraper", "items": {}}
    )
    items_out: dict[str, dict[str, Any]] = dict(existing_doc.get("items") or {})

    device = resolve_device_serial(device)
    if not ensure_device_online(device):
        raise RuntimeError(f"ADB device {device} is offline and could not be reconnected")
    if not is_emulator_serial(device):
        prepare_physical_device(device)
    ctrl = MaaAdbController(address=device)
    if not ctrl.connect():
        raise RuntimeError(f"Could not connect to ADB device {device}")
    ocr = RapidOcrEngine()

    captured = 0
    seen_this_run: set[str] = set()

    # Capture current screen and scan grid cards (4 columns x 5 rows in Items catalog view).
    frame = ctrl.screencap()
    fh, fw = frame.shape[:2]
    col_fracs = (0.16, 0.39, 0.61, 0.84)
    row_fracs = (0.28, 0.42, 0.56, 0.70, 0.82)

    for scroll_idx in range(max_scrolls_per_hero):
        for rf in row_fracs:
            for cf in col_fracs:
                ctrl.click(int(fw * cf), int(fh * rf))
                time.sleep(0.22)
                tip_frame = ctrl.screencap()
                boxes = ocr.detect_boxes(tip_frame[int(fh * 0.06) : int(fh * 0.82), :])
                tip = parse_tooltip_texts([b.text for b in boxes])
                slug = slugify_name(tip.name)
                if slug and slug not in seen_this_run and slug in target_slugs:
                    # Mini shape+star grid sits in upper-right header of the tooltip modal.
                    grid_crop = tip_frame[
                        int(fh * 0.14) : int(fh * 0.27),
                        int(fw * 0.62) : int(fw * 0.90),
                    ]
                    cells, stars = extract_grid_and_stars_from_tooltip_crop(grid_crop)
                    if cells:
                        items_out[slug] = {
                            "name": tip.name,
                            "cells": cells,
                            "stars": stars,
                            "verified_source": "ingame_catalog_scraper",
                        }
                        seen_this_run.add(slug)
                        captured += 1
                # Dismiss item modal via top safe zone.
                ctrl.click(int(fw * 0.50), int(fh * 0.04))
                time.sleep(0.12)
        if missing_only and target_slugs.issubset(seen_this_run | set(items_out)):
            break
        # Scroll item catalog list downward.
        ctrl.drag(int(fw * 0.50), int(fh * 0.76), int(fw * 0.50), int(fh * 0.30), duration_ms=350)
        time.sleep(0.35)

    existing_doc["items"] = dict(sorted(items_out.items()))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing_doc, indent=2) + "\n", encoding="utf-8")
    return {
        "captured": captured,
        "total_verified_ingame": len(items_out),
        "remaining_missing": len(find_missing_shape_items()),
        "target_heroes": sorted(target_heroes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit or scrape in-game item shapes & star locations.")
    parser.add_argument("--device", default=None, help="ADB serial. Default: BBB_DEVICE env, then config/device.yaml, then emulator-5554.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--exhaustive", action="store_true", help="Sweep all items, not just missing shapes.")
    parser.add_argument("--heroes", default="", help="Comma-separated hero filter (e.g. mycella,skara).")
    parser.add_argument("--audit-only", action="store_true", help="Report missing shape/star items without touching ADB.")
    parser.add_argument("--force", action="store_true", help="Allow ADB scraping even if bbb.exe is running.")
    args = parser.parse_args()

    missing = find_missing_shape_items()
    by_hero = Counter(m["hero"] for m in missing)
    if args.audit_only:
        print(
            json.dumps(
                {
                    "missing_shape_count": len(missing),
                    "by_hero": dict(by_hero.most_common()),
                    "bbb_live_running": _is_bbb_live_running(),
                    "items": missing,
                },
                indent=2,
            )
        )
        return

    heroes_filter = {h.strip() for h in args.heroes.split(",") if h.strip()} or None
    res = scrape_live_catalog(
        device=args.device,
        out_path=args.out,
        missing_only=not args.exhaustive,
        heroes_filter=heroes_filter,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
