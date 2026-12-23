"""Safe native-1752x2800 Tab S8+ Collection Auditor (Heroes, Relics, Items).

Audits the live Backpack Brawl Collection tabs on Galaxy Tab S8+ via ADB with
strict safety guards:
- Refuses to touch ADB if any `bbb.exe`, `backpack_brawl_bot.cli run`, or
  `run_all_heroes_campaign.py` process is active (unless `--force`).
- Never taps Upgrade or Store buttons; records gem count before and after.
- Sweeps all 20 hero filter buckets in Collection -> Items using DINOv2 sprite
  matching constrained to each bucket + RapidOCR for item levels, tapping only
  uncertain/duplicate tiles for ground-truth tooltip OCR verification.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.device_target import ensure_device_online, resolve_device_serial
from backpack_brawl_bot.models.catalog_builder import slugify_name
from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog
from backpack_brawl_bot.vision.ocr import RapidOcrEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ITEMS_OUT = REPO_ROOT / "data" / "unlocked_catalog.json"

# Native 1752x2800 (SM-X800) Item Filters -> 20 Hero icon circle centers (2 rows x 10 cols).
FILTER_HERO_COORDS_1752x2800: tuple[tuple[str, int, int], ...] = (
    ("Shared", 112, 667),
    ("Ronan", 270, 667),
    ("Enoch", 428, 667),
    ("Skara", 585, 667),
    ("Dorf", 743, 667),
    ("Mycella", 901, 667),
    ("Buzz", 1058, 667),
    ("Nymphedora", 1216, 667),
    ("Pepper", 1374, 667),
    ("Chana", 1532, 667),
    ("Zahir", 112, 826),
    ("Maximus", 270, 826),
    ("Tink", 428, 826),
    ("Celeste", 585, 826),
    ("Morrow", 743, 826),
    ("Fern", 901, 826),
    ("Harkon", 1058, 826),
    ("Hob Gang", 1216, 826),
    ("Kragg", 1374, 826),
    ("Sage", 1532, 826),
)

GRID_COLS_X: tuple[int, ...] = (278, 576, 876, 1175, 1474)
GRID_ROWS_Y: tuple[int, ...] = (755, 1145, 1535, 1925)


def find_active_bbb_processes() -> list[str]:
    """Return running live-bot process descriptions (`bbb.exe` or Python `cli run`)."""
    cmd = [
        "powershell",
        "-NoProfile",
        "-Command",
        (
            "Get-CimInstance Win32_Process | Where-Object { "
            "$_.CommandLine -match 'bbb\\.exe|backpack_brawl_bot\\.cli.*\\brun\\b|run_all_heroes_campaign' "
            "-and $_.CommandLine -notmatch 'Win32_Process|audit_s8_collection' } | "
            "ForEach-Object { \"$($_.ProcessId):$($_.Name)\" }"
        ),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    except OSError:
        return []
    return [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]


def _adb_tap(device: str, x: int, y: int, wait_s: float = 0.55) -> None:
    subprocess.run(["adb", "-s", device, "shell", "input", "tap", str(x), str(y)], check=True)
    time.sleep(wait_s)


def _adb_swipe(
    device: str, x1: int, y1: int, x2: int, y2: int, ms: int = 450, wait_s: float = 0.8
) -> None:
    subprocess.run(
        ["adb", "-s", device, "shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(ms)],
        check=True,
    )
    time.sleep(wait_s)


def _adb_screencap_bgr(device: str) -> np.ndarray:
    raw = subprocess.check_output(["adb", "-s", device, "exec-out", "screencap", "-p"])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode screencap from {device}")
    return img


def _is_card_present(img: np.ndarray, cx: int, cy: int) -> bool:
    """Return True if a card (unlocked, upgradable, or locked) exists at `(cx, cy)` rather than empty wood."""
    box = img[max(0, cy - 140) : min(img.shape[0], cy + 190), max(0, cx - 110) : min(img.shape[1], cx + 110)]
    if box.size == 0:
        return False
    hsv = cv2.cvtColor(box, cv2.COLOR_BGR2HSV)
    is_wood = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 24)
        & (hsv[:, :, 1] >= 55)
        & (hsv[:, :, 1] <= 165)
        & (hsv[:, :, 2] >= 120)
        & (hsv[:, :, 2] <= 220)
    )
    # Empty wood background is >80% wood pixels; any real card (even locked silhouette) is <35% wood.
    return float(np.mean(is_wood)) < 0.55


_HERO_LOCK_NAMES: frozenset[str] = frozenset(
    h.lower() for h, _, _ in FILTER_HERO_COORDS_1752x2800 if h.lower() != "shared"
)


def _is_tile_unlocked(img: np.ndarray, cx: int, cy: int, card_txt: list[str] | None = None) -> tuple[bool, bool]:
    """Return `(card_present, is_unlocked)` for tile centered at `(cx, cy)`."""
    if not _is_card_present(img, cx, cy):
        return False, False
    # Locked hero-level cards display "<HeroName> Level X" with NO shard progress bar ("X / Y").
    if card_txt:
        low_toks = [t.strip().lower() for t in card_txt if t.strip()]
        has_slash = any("/" in t for t in low_toks)
        has_hero_lock_label = any(t in _HERO_LOCK_NAMES for t in low_toks)
        if has_hero_lock_label and not has_slash:
            return True, False
        if has_slash:
            return True, True
    # Check lower progress bar (cy+135..cy+200) for green/cyan progress bar.
    bar = img[min(img.shape[0] - 1, cy + 135) : min(img.shape[0], cy + 200), cx - 110 : cx + 110]
    bar_hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV) if bar.size else None
    has_colored_bar = False
    if bar_hsv is not None:
        green_or_cyan = (
            (((bar_hsv[:, :, 0] >= 35) & (bar_hsv[:, :, 0] <= 75)) | ((bar_hsv[:, :, 0] >= 85) & (bar_hsv[:, :, 0] <= 115)))
            & (bar_hsv[:, :, 1] >= 90)
            & (bar_hsv[:, :, 2] >= 110)
        )
        has_colored_bar = float(np.mean(green_or_cyan)) >= 0.08
    if has_colored_bar:
        return True, True
    # Fallback: unlocked cards have bright rarity frame pixels in upper card interior (V >= 115).
    tile_bgr = img[max(0, cy - 150) : cy + 60, cx - 115 : cx + 115]
    hsv = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2HSV)
    bright_frac = float(np.mean((hsv[:, :, 2] >= 115) & (hsv[:, :, 1] >= 35)))
    return True, bright_frac >= 0.22


def _read_top_gems(img: np.ndarray, ocr: RapidOcrEngine) -> int | None:
    crop = img[20:130, 1120:1380]
    for box in ocr.detect_boxes(crop):
        tok = re.sub(r"[^0-9]", "", box.text)
        if tok.isdigit():
            return int(tok)
    return None


def _parse_level_and_shards(texts: list[str]) -> tuple[int | None, int | None, int | None]:
    level: int | None = None
    shards: int | None = None
    needed: int | None = None
    joined = " ".join(texts)
    m_lvl = re.search(r"Level\s*(\d+)", joined, re.IGNORECASE)
    if m_lvl:
        level = int(m_lvl.group(1))
    m_sh = re.search(r"(\d+)\s*/\s*(\d+)", joined)
    if m_sh:
        shards, needed = int(m_sh.group(1)), int(m_sh.group(2))
    return level, shards, needed


def _find_visible_row_ys(img: np.ndarray) -> list[int]:
    """Detect exact card-row icon centers on the 385px vertical lattice inside `y=580..2260`."""
    # Level/progress bars create strong horizontal dark bands every 385px across col 0..2.
    band_top, band_bot = 580, 2260
    # Sample first 3 columns (almost always populated when any row exists)
    hsv = cv2.cvtColor(img[band_top:band_bot, 145:1010], cv2.COLOR_BGR2HSV)
    # Dark progress bar sits at cy + 165 (approx 45px tall, very dark V < 55 or bright blue/green bar).
    # Even cleaner: thin horizontal card gap between rows is pure wood across all 5 cols!
    is_wood = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 24)
        & (hsv[:, :, 1] >= 55)
        & (hsv[:, :, 1] <= 160)
        & (hsv[:, :, 2] >= 120)
        & (hsv[:, :, 2] <= 215)
    )
    wood_frac = is_wood.mean(axis=1)
    # Find periodic gap phase modulo 385px that maximizes wood_frac in the ~18px gap between cards.
    pitch = 385
    best_phase = 0
    best_score = -1.0
    for phase in range(pitch):
        gap_ys = range(phase, len(wood_frac), pitch)
        score = float(np.mean([wood_frac[max(0, y - 4) : min(len(wood_frac), y + 5)].mean() for y in gap_ys]))
        if score > best_score:
            best_score = score
            best_phase = phase
    # Card icon center sits ~172px below the gap above it (gap -> +10px card top -> +162px icon center).
    rows: list[int] = []
    y = band_top + best_phase + 172 - pitch
    while y <= 2120:
        if 665 <= y <= 2110 and any(_is_card_present(img, cx, y) for cx in GRID_COLS_X):
            rows.append(y)
        y += pitch
    return rows or list(GRID_ROWS_Y)


def _ocr_grid_labels_by_tile(
    img: np.ndarray,
    ocr: RapidOcrEngine,
    row_ys: list[int],
) -> dict[tuple[int, int], list[str]]:
    """Run a single 0.5x-scaled OCR pass over the grid and assign boxes to each `(cx, ry)` tile."""
    y0, y1, x0, x1 = 580, 2260, 120, 1630
    crop = img[y0:y1, x0:x1]
    small = cv2.resize(crop, (crop.shape[1] // 2, crop.shape[0] // 2), interpolation=cv2.INTER_AREA)
    boxes = ocr.detect_boxes(small)
    by_tile: dict[tuple[int, int], list[str]] = {(cx, ry): [] for ry in row_ys for cx in GRID_COLS_X}
    for b in boxes:
        txt = b.text.strip()
        if not txt:
            continue
        bx = x0 + int((b.x + b.w * 0.5) * 2)
        by = y0 + int((b.y + b.h * 0.5) * 2)
        # Assign to nearest tile whose lower label band [ry+50..ry+225, cx-145..cx+145] contains (bx, by)
        best_key: tuple[int, int] | None = None
        best_dist = 10**9
        for ry in row_ys:
            if not (ry + 45 <= by <= ry + 230):
                continue
            for cx in GRID_COLS_X:
                if abs(bx - cx) <= 145:
                    d = abs(bx - cx) + abs(by - (ry + 135))
                    if d < best_dist:
                        best_dist = d
                        best_key = (cx, ry)
        if best_key is not None:
            by_tile[best_key].append(txt)
    return by_tile


def _read_found_banner(img: np.ndarray, ocr: RapidOcrEngine) -> tuple[int | None, int | None]:
    """Read `X of Y items found` from the bottom-center pill on the Items screen."""
    crop = img[2180:2360, 520:1240]
    joined = " ".join(b.text.strip() for b in ocr.detect_boxes(crop) if b.text.strip())
    m = re.search(r"(\d+)\s+of\s+(\d+)\s+items?\s+found", joined, re.IGNORECASE)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def audit_items_collection(
    *,
    device: str | None = None,
    out_path: Path = DEFAULT_ITEMS_OUT,
    heroes_filter: set[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Sweep Collection -> Items per hero bucket on Tab S8+ and update `unlocked_catalog.json`."""
    if not force:
        active = find_active_bbb_processes()
        if active:
            raise RuntimeError(
                f"Refusing to touch ADB while live bot process(es) active: {', '.join(active)}. "
                "Stop the live run first or pass --force."
            )

    serial = resolve_device_serial(device)
    if not ensure_device_online(serial):
        raise RuntimeError(f"ADB device {serial} is offline")

    from backpack_brawl_bot.vision.dinov2_item_matcher import Dinov2ItemMatcher

    cat = load_compiled_catalog(allow_stale=True)
    if cat is None:
        raise RuntimeError("Compiled catalog missing; run `bbb build-catalog` first.")
    ocr = RapidOcrEngine()
    matcher = Dinov2ItemMatcher(cat)

    idx_meta = json.loads((REPO_ROOT / "data" / "dinov2_sprite_index_v2.json").read_text(encoding="utf-8"))
    idx_npz = np.load(REPO_ROOT / "data" / "dinov2_sprite_index_v2.npz")
    all_embs = idx_npz[next(iter(idx_npz.keys()))]
    all_embs = all_embs / (np.linalg.norm(all_embs, axis=1, keepdims=True) + 1e-8)

    # Dismiss any open modal first via safe left margin
    _adb_tap(serial, 80, 500, 0.35)
    frame0 = _adb_screencap_bgr(serial)
    gems_before = _read_top_gems(frame0, ocr)
    print(f"[start] device={serial} gems_before={gems_before}", flush=True)

    # Open Collection -> Items
    _adb_tap(serial, 621, 2670, 0.7)
    _adb_tap(serial, 876, 2465, 0.7)

    existing_rows: list[dict[str, Any]] = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else []
    )
    prev_by_key: dict[str, dict[str, Any]] = {
        f"{r.get('hero', '')}::{slugify_name(str(r.get('name', '')))}": r
        for r in existing_rows
        if isinstance(r, dict) and r.get("name")
    }
    buckets = [
        b
        for b in FILTER_HERO_COORDS_1752x2800
        if not heroes_filter or b[0].lower() in heroes_filter or slugify_name(b[0]) in heroes_filter
    ]
    # Full sweep starts fresh; filtered sweep replaces only the targeted heroes.
    target_hero_lows = {b[0].lower() for b in buckets} if heroes_filter else set()
    by_key: dict[str, dict[str, Any]] = (
        {
            k: v
            for k, v in prev_by_key.items()
            if str(v.get("hero", "")).lower() not in target_hero_lows
        }
        if heroes_filter
        else {}
    )
    bucket_summaries: dict[str, dict[str, Any]] = {}

    for hero_name, fx, fy in buckets:
        # Dismiss any stray modal, then open Item Filters -> Clear -> select hero -> Show N items
        _adb_tap(serial, 80, 500, 0.2)
        _adb_tap(serial, 1655, 455, 0.55)
        _adb_tap(serial, 1605, 92, 0.35)
        _adb_tap(serial, fx, fy, 0.35)
        _adb_tap(serial, 876, 2685, 0.7)

        hero_low = hero_name.lower()
        cand_ids = {
            iid
            for iid, it in cat.items.items()
            if (it.hero or "Shared").strip().lower() == hero_low
            and it.rarity.lower() != "relic"
        }
        cand_indices = [i for i, m in enumerate(idx_meta) if m["item_id"] in cand_ids]
        cand_embs = all_embs[cand_indices] if cand_indices else None
        cand_id_list = [idx_meta[i]["item_id"] for i in cand_indices]

        seen_in_bucket: set[str] = set()
        banner_found: int | None = None
        banner_total: int | None = None
        prev_sig: bytes | None = None
        stale_pages = 0
        taps_used = 0

        for _page_idx in range(45):
            img = _adb_screencap_bgr(serial)
            if banner_found is None:
                banner_found, banner_total = _read_found_banner(img, ocr)
                if banner_found == 0:
                    break
            sig = cv2.resize(img[580:2220, 120:1630], (32, 32)).tobytes()
            if sig == prev_sig:
                stale_pages += 1
                if stale_pages >= 2:
                    break
            else:
                stale_pages = 0
                prev_sig = sig

            row_ys = _find_visible_row_ys(img)
            labels_by_tile = _ocr_grid_labels_by_tile(img, ocr, row_ys)
            unlocked_tiles: list[tuple[int, int, np.ndarray, list[str]]] = []
            locked_on_page = 0
            empty_on_page = 0
            for ry in row_ys:
                for cx in GRID_COLS_X:
                    card_txt = labels_by_tile.get((cx, ry), [])
                    present, is_unl = _is_tile_unlocked(img, cx, ry, card_txt)
                    if not present:
                        empty_on_page += 1
                        continue
                    if not is_unl:
                        locked_on_page += 1
                        continue
                    tile = img[max(0, ry - 150) : ry + 60, cx - 115 : cx + 115]
                    unlocked_tiles.append((cx, ry, tile, labels_by_tile.get((cx, ry), [])))

            seen_on_page: set[str] = set()
            if unlocked_tiles:
                vecs = matcher._embed_batch([t[2] for t in unlocked_tiles]) if cand_embs is not None else None
                if vecs is not None:
                    vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)

                for t_idx, (cx, ry, _tile, card_txt) in enumerate(unlocked_tiles):
                    top_id, top_s, margin = "", 0.0, 0.0
                    if vecs is not None and cand_embs is not None and len(cand_indices) > 0:
                        sims = cand_embs @ vecs[t_idx]
                        best_map: dict[str, float] = {}
                        for s, iid in zip(sims, cand_id_list, strict=True):
                            if iid not in best_map or float(s) > best_map[iid]:
                                best_map[iid] = float(s)
                        ranked = sorted(best_map.items(), key=lambda kv: -kv[1])
                        if ranked:
                            top_id, top_s = ranked[0]
                            margin = (top_s - ranked[1][1]) if len(ranked) > 1 else 1.0

                    # Skip high-confidence overlap rows already recorded on an earlier page
                    if top_id in seen_in_bucket and top_id not in seen_on_page and top_s >= 0.65 and margin >= 0.03:
                        seen_on_page.add(top_id)
                        continue

                    # Tap to verify ONLY if low confidence (e.g. missing from DINOv2 index), tiny margin, or collision
                    if not top_id or top_s < 0.62 or margin < 0.03 or top_id in seen_on_page:
                        _adb_tap(serial, cx, ry, 0.45)
                        taps_used += 1
                        m_img = _adb_screencap_bgr(serial)
                        hdr = [b.text.strip() for b in ocr.detect_boxes(m_img[580:920, 580:1420]) if b.text.strip()]
                        _adb_tap(serial, 80, 500, 0.3)
                        for cand_line in hdr:
                            tapped_id = slugify_name(cand_line)
                            if tapped_id in cat.items:
                                top_id = tapped_id
                                break

                    if not top_id or top_id not in cat.items:
                        continue
                    seen_in_bucket.add(top_id)
                    seen_on_page.add(top_id)
                    it = cat.items[top_id]
                    lvl, shards, needed = _parse_level_and_shards(card_txt)
                    key = f"{hero_name}::{top_id}"
                    prev = prev_by_key.get(key, {})
                    by_key[key] = {
                        "id": top_id,
                        "name": it.name,
                        "hero": hero_name,
                        "rarity": it.rarity,
                        "cost": it.cost,
                        "level": lvl if lvl is not None else prev.get("level"),
                        "shards": shards,
                        "shards_needed": needed,
                        "is_bag": it.is_bag,
                        "stats": prev.get("stats", {}),
                        "effects": prev.get("effects", []),
                        "raw_ocr": prev.get("raw_ocr", card_txt),
                        "audited_at": datetime.now(UTC).isoformat(),
                    }

            # Stop once we've captured all unlocked items reported by the hero banner, hit locked rows, or hit end
            if banner_found is not None and len(seen_in_bucket) >= banner_found:
                break
            if locked_on_page >= 5 or empty_on_page >= 1:
                break
            # Slow controlled 2-row drag (zero fling momentum so no rows are skipped)
            _adb_swipe(serial, 876, 1950, 876, 1180, 720, 0.65)

        bucket_summaries[hero_name] = {
            "unlocked_seen": len(seen_in_bucket),
            "banner_found": banner_found,
            "banner_total": banner_total,
            "catalog_hero_items": len(cand_ids),
            "verify_taps": taps_used,
        }
        print(
            f"[{hero_name:11s}] seen={len(seen_in_bucket):3d} banner={banner_found}/{banner_total} "
            f"taps={taps_used}",
            flush=True,
        )
        # Checkpoint atomically after each bucket so progress is never lost
        merged_ckpt = sorted(by_key.values(), key=lambda r: (str(r.get("hero", "")), str(r.get("name", ""))))
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(merged_ckpt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(out_path)

    # Clear filter back to All items before leaving
    _adb_tap(serial, 1655, 455, 0.55)
    _adb_tap(serial, 1605, 92, 0.35)
    _adb_tap(serial, 876, 2685, 0.65)

    frame_end = _adb_screencap_bgr(serial)
    gems_after = _read_top_gems(frame_end, ocr)
    print(f"[done] gems_before={gems_before} gems_after={gems_after} total_saved={len(by_key)}", flush=True)

    recalc_summary: dict[str, Any] | None = None
    if out_path.resolve() == DEFAULT_ITEMS_OUT.resolve():
        from backpack_brawl_bot.models.collection_registry import get_collection_registry

        rep = get_collection_registry().recalculate_if_needed(force=True)
        if rep is not None:
            recalc_summary = {
                "catalog_items": rep.catalog_items,
                "graph_nodes": rep.graph_nodes,
                "graph_edges": rep.graph_edges,
                "unlocked_relics_count": rep.unlocked_relics_count,
                "unlocked_items_count": rep.unlocked_items_count,
                "elapsed_ms": rep.elapsed_ms,
            }
            print(
                f"[recalc] catalog={rep.catalog_items} items | graph={rep.graph_nodes} nodes, "
                f"{rep.graph_edges} edges ({rep.elapsed_ms:.0f}ms)",
                flush=True,
            )

    return {
        "device": serial,
        "gems_before": gems_before,
        "gems_after": gems_after,
        "total_items_saved": len(by_key),
        "buckets": bucket_summaries,
        "recalculation": recalc_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit S8+ live item collection safely.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_ITEMS_OUT)
    parser.add_argument("--heroes", default="", help="Optional comma-separated hero filter.")
    parser.add_argument("--check-only", action="store_true", help="Only check for running live-bot processes.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.check_only:
        print(json.dumps({"active_bbb_processes": find_active_bbb_processes()}, indent=2))
        return

    heroes_filter = {h.strip().lower() for h in args.heroes.split(",") if h.strip()} or None
    res = audit_items_collection(
        device=args.device,
        out_path=args.out,
        heroes_filter=heroes_filter,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
