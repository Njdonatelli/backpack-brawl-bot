"""Generate synthetic Board+Storage OBB dataset from official wikigg sprites and train YOLO11n-OBB.

Outputs:
  - datasets/bbb_obb/ (auto-generated train/val YOLO-OBB dataset; gitignored)
  - models/bbb_obb.onnx (compact ONNX model for <20ms CPU onnxruntime inference)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.vision.calibration import load_calibration

# Normalized vertical slice covering Inventory Board + Storage strip (~1:1 aspect ratio).
ROI_Y0_FRAC = 0.495
ROI_Y1_FRAC = 1.000

OBB_CLASS_NAMES: tuple[str, ...] = (
    "bag_1x1",
    "bag_1x2",
    "bag_1x3",
    "bag_2x2",
    "bag_2x3",
    "item_1x1",
    "item_1x2",
    "item_1x3",
    "item_2x2",
    "item_2x3",
    "item_1x4",
)


def _shape_to_item_class(w: int, h: int) -> int:
    s, l = min(w, h), max(w, h)
    if s == 1 and l == 1:
        return 5  # item_1x1
    if s == 1 and l == 2:
        return 6  # item_1x2
    if s == 1 and l == 3:
        return 7  # item_1x3
    if s == 1 and l >= 4:
        return 10  # item_1x4
    if s == 2 and l == 2:
        return 8  # item_2x2
    return 9  # item_2x3 (also covers 2x3 / 3x3 large items)


def _extract_rgba_tight(path: Path) -> np.ndarray | None:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
        return None
    alpha = raw[:, :, 3]
    ys, xs = np.where(alpha > 25)
    if ys.size < 40 or xs.size < 40:
        return None
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    return raw[y1:y2, x1:x2].copy()


def _build_flat_bag_tile_sprites(repo: Path) -> dict[int, list[np.ndarray]]:
    """Build pixel-accurate flat-grid bag RGBA sprites for Storage (1x1, 1x2, 1x3, 2x2, 2x3)."""
    wiki_dir = repo / "assets" / "templates" / "items_wiki"
    wikigg_dir = repo / "assets" / "templates" / "items_wikigg"

    # Extract real single stitched bag cells from official flat-grid bag sprites (armor_pack, bag, etc.)
    base_tiles: list[np.ndarray] = []
    for cand in (
        wiki_dir / "armor_pack.png",
        wiki_dir / "bag.png",
        wiki_dir / "critical_sack.png",
        wiki_dir / "bolstering_bag.png",
        wikigg_dir / "armor_pack.png",
        wikigg_dir / "medium_bag.png",
        wikigg_dir / "bolstering_bag.png",
        wikigg_dir / "stamina_sack.png",
        wikigg_dir / "fanny_pack.png",
    ):
        rgba = _extract_rgba_tight(cand)
        if rgba is None:
            continue
        h, w = rgba.shape[:2]
        # Crop a clean single square tile from top-left cell of 2x2 or 1x1 flat bag sprites.
        if 0.85 <= w / max(1, h) <= 1.15 and w >= 260:
            tile = rgba[: h // 2, : w // 2].copy()
        elif 0.85 <= w / max(1, h) <= 1.15 and w >= 120:
            tile = rgba.copy()
        else:
            continue
        tile = cv2.resize(tile, (80, 80), interpolation=cv2.INTER_AREA)
        base_tiles.append(tile)

    # Create color-shifted realistic bag tile variants: brown leather, dark grey Armor Pack,
    # dark green Champion's Bag, olive-green Stamina Sack, dark red Critical/Pouch, tan Utility Pouch.
    tile_variants: list[np.ndarray] = list(base_tiles)
    if base_tiles:
        ref = base_tiles[0]
        hsv_ref = cv2.cvtColor(ref[:, :, :3], cv2.COLOR_BGR2HSV).astype(np.float32)
        alpha_ref = ref[:, :, 3]
        palettes = [
            (12.0, 0.55, 0.90),   # classic brown Leather Bag
            (18.0, 0.14, 0.88),   # dark grey steel Armor Pack
            (62.0, 0.55, 0.78),   # dark green Champion's Bag
            (32.0, 0.45, 0.82),   # olive-green Stamina Sack
            (2.0, 0.62, 0.78),    # dark crimson Critical/Red Pouch
            (21.0, 0.52, 1.05),   # warm tan Utility Pouch
        ]
        for hue, sat_scale, val_scale in palettes:
            hsv = hsv_ref.copy()
            hsv[:, :, 0] = hue
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (sat_scale / 0.45), 10, 175)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * val_scale, 25, 130)
            bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            rgba_v = np.dstack([bgr, alpha_ref])
            tile_variants.append(rgba_v)

    # Assemble tiled flat-grid bags for each bag footprint class: 0=1x1, 1=1x2, 2=1x3, 3=2x2, 4=2x3.
    bag_shapes: dict[int, tuple[int, int]] = {
        0: (1, 1),
        1: (2, 1),
        2: (3, 1),
        3: (2, 2),
        4: (3, 2),
    }
    by_class: dict[int, list[np.ndarray]] = {cid: [] for cid in bag_shapes}
    for cid, (gw, gh) in bag_shapes.items():
        for tile in tile_variants:
            th, tw = tile.shape[:2]
            canvas = np.zeros((gh * th, gw * tw, 4), dtype=np.uint8)
            for rr in range(gh):
                for cc in range(gw):
                    canvas[rr * th : (rr + 1) * th, cc * tw : (cc + 1) * tw] = tile
            by_class[cid].append(canvas)

    # Also include real official 2x2 / 1x1 / 1x3 wiki flat bags directly if square/rectangular
    for cand, cid in (
        (wiki_dir / "armor_pack.png", 3),
        (wiki_dir / "bag.png", 3),
        (wiki_dir / "critical_sack.png", 3),
        (wiki_dir / "bolstering_bag.png", 0),
        (wikigg_dir / "armor_pack.png", 3),
        (wikigg_dir / "medium_bag.png", 3),
        (wikigg_dir / "bolstering_bag.png", 0),
        (wikigg_dir / "fanny_pack.png", 1),
        (wikigg_dir / "stamina_sack.png", 2),
    ):
        rgba = _extract_rgba_tight(cand)
        if rgba is not None:
            by_class[cid].append(rgba)

    return by_class


def _load_item_sprites(repo: Path) -> dict[int, list[tuple[np.ndarray, int, int]]]:
    """Load official transparent item sprites grouped by footprint class (5..10)."""
    wikigg_meta = json.loads((repo / "data" / "wikigg_items.json").read_text(encoding="utf-8")).get(
        "items", {}
    )
    by_class: dict[int, list[tuple[np.ndarray, int, int]]] = {c: [] for c in range(5, 11)}
    seen: set[str] = set()

    for folder in (
        repo / "assets" / "templates" / "items_wikigg",
        repo / "assets" / "templates" / "items_wiki",
    ):
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.png")):
            iid = p.stem
            if iid in seen:
                continue
            meta = wikigg_meta.get(iid)
            if not meta:
                continue
            types = [str(t).lower() for t in (meta.get("types") or [])]
            if "bag" in types or any(k in iid for k in ("_bag", "_pack", "_pouch", "_sack", "_satchel")):
                continue
            cells = meta.get("cells") or []
            if not cells:
                continue
            rs = [c["row"] if isinstance(c, dict) else c[0] for c in cells]
            cs = [c["col"] if isinstance(c, dict) else c[1] for c in cells]
            w_cells = max(cs) - min(cs) + 1
            h_cells = max(rs) - min(rs) + 1
            rgba = _extract_rgba_tight(p)
            if rgba is None:
                continue
            # Match sprite orientation to (w_cells, h_cells)
            sh, sw = rgba.shape[:2]
            if (sw > sh and w_cells < h_cells) or (sh > sw and h_cells < w_cells):
                w_cells, h_cells = h_cells, w_cells
            cls_id = _shape_to_item_class(w_cells, h_cells)
            by_class[cls_id].append((rgba, w_cells, h_cells))
            seen.add(iid)

    return by_class


def _harvest_base_backgrounds(preview_glob_root: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Harvest clean real Board (locked stone) and clean real Storage canvases from live previews."""
    storage_bgs: list[np.ndarray] = []
    full_rois: list[np.ndarray] = []
    for p in sorted(preview_glob_root.glob("ronan_live_previews_v6*/ronan_*_r[12]_prefight.jpg")):
        im = cv2.imread(str(p))
        if im is None:
            continue
        fh, fw = im.shape[:2]
        roi = im[int(fh * ROI_Y0_FRAC) : int(fh * ROI_Y1_FRAC), :].copy()
        roi_std = cv2.resize(roi, (540, 606), interpolation=cv2.INTER_AREA)
        full_rois.append(roi_std)
        # Bottom storage strip of R1/R2 is usually completely empty!
        stor = roi_std[420:, :]
        if float(stor.std()) < 20.0:
            storage_bgs.append(roi_std.copy())
        if len(storage_bgs) >= 8:
            break
    if not storage_bgs and full_rois:
        storage_bgs = full_rois[:4]
    return storage_bgs, full_rois


def _paste_rotated_rgba(
    canvas: np.ndarray,
    rgba: np.ndarray,
    cx: float,
    cy: float,
    target_w: float,
    target_h: float,
    angle_deg: float,
    *,
    add_shadow: bool = True,
    jitter_brightness: bool = True,
) -> np.ndarray | None:
    """Alpha-composite rotated RGBA sprite onto `canvas` and return 4 OBB corners (4, 2) in px."""
    tw = max(14, int(round(target_w)))
    th = max(14, int(round(target_h)))
    resized = cv2.resize(rgba, (tw, th), interpolation=cv2.INTER_AREA)
    if jitter_brightness:
        gain = random.uniform(0.86, 1.14)
        beta = random.uniform(-8, 8)
        rgb = np.clip(resized[:, :, :3].astype(np.float32) * gain + beta, 0, 255).astype(np.uint8)
        resized = np.dstack([rgb, resized[:, :, 3]])

    # Compute rotated bounding canvas
    rad = math.radians(angle_deg)
    cos_a = abs(math.cos(rad))
    sin_a = abs(math.sin(rad))
    nw = int(math.ceil(tw * cos_a + th * sin_a)) + 4
    nh = int(math.ceil(tw * sin_a + th * cos_a)) + 4

    M = cv2.getRotationMatrix2D((tw / 2.0, th / 2.0), angle_deg, 1.0)
    M[0, 2] += nw / 2.0 - tw / 2.0
    M[1, 2] += nh / 2.0 - th / 2.0
    warped = cv2.warpAffine(
        resized,
        M,
        (nw, nh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    ch, cw = canvas.shape[:2]
    x0 = int(round(cx - nw / 2.0))
    y0 = int(round(cy - nh / 2.0))
    x1, y1 = x0 + nw, y0 + nh

    # Clip to canvas
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    sx1 = nw - max(0, x1 - cw)
    sy1 = nh - max(0, y1 - ch)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(cw, x1), min(ch, y1)
    if dx1 <= dx0 + 4 or dy1 <= dy0 + 4:
        return None

    alpha = warped[sy0:sy1, sx0:sx1, 3:4].astype(np.float32) / 255.0
    if float(alpha.mean()) < 0.03:
        return None

    if add_shadow:
        sh_dx, sh_dy = 3, 4
        sdx0 = min(cw, max(0, dx0 + sh_dx))
        sdy0 = min(ch, max(0, dy0 + sh_dy))
        sdx1 = min(cw, max(0, dx1 + sh_dx))
        sdy1 = min(ch, max(0, dy1 + sh_dy))
        sw_c = sdx1 - sdx0
        sh_c = sdy1 - sdy0
        if sw_c > 2 and sh_c > 2:
            sh_a = alpha[:sh_c, :sw_c] * 0.45
            canvas[sdy0:sdy1, sdx0:sdx1] = (
                canvas[sdy0:sdy1, sdx0:sdx1].astype(np.float32) * (1.0 - sh_a)
            ).astype(np.uint8)

    fg = warped[sy0:sy1, sx0:sx1, :3].astype(np.float32)
    bg = canvas[dy0:dy1, dx0:dx1].astype(np.float32)
    canvas[dy0:dy1, dx0:dx1] = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)

    # Exact 4 corners of the unpadded (tw x th) sprite rotated around (cx, cy)
    corners_local = np.array(
        [[0.0, 0.0], [tw, 0.0], [tw, th], [0.0, th]],
        dtype=np.float32,
    )
    ones = np.ones((4, 1), dtype=np.float32)
    corners_rot = (np.hstack([corners_local, ones]) @ M.T) + np.array([x0, y0], dtype=np.float32)
    corners_rot[:, 0] = np.clip(corners_rot[:, 0], 0.0, float(cw - 1))
    corners_rot[:, 1] = np.clip(corners_rot[:, 1], 0.0, float(ch - 1))
    return corners_rot


def generate_dataset(
    repo: Path,
    preview_root: Path,
    out_dir: Path,
    *,
    num_train: int = 2800,
    num_val: int = 350,
    seed: int = 42,
) -> Path:
    """Generate synthetic YOLO-OBB dataset for Board+Storage bags & items."""
    random.seed(seed)
    np.random.seed(seed)

    bag_sprites = _build_flat_bag_tile_sprites(repo)
    item_sprites = _load_item_sprites(repo)
    bg_rois, _ = _harvest_base_backgrounds(preview_root)
    if not bg_rois:
        raise RuntimeError(f"No clean R1/R2 preview frames found under {preview_root}")

    print(
        "Loaded sprites:",
        "bags=", {OBB_CLASS_NAMES[k]: len(v) for k, v in bag_sprites.items()},
        "items=", {OBB_CLASS_NAMES[k]: len(v) for k, v in item_sprites.items()},
        "backgrounds=", len(bg_rois),
    )

    # Calibrated 6x9 board grid inside the 540x606 ROI (scaled from 540x1200 full frame).
    cal = load_calibration().scale_to(1200, 540)
    roi_y0_px = int(1200 * ROI_Y0_FRAC)
    gx = cal.board_grid.x
    gy = cal.board_grid.y - roi_y0_px
    cell_w = cal.board_grid.width / cal.board_grid.cols
    cell_h = cal.board_grid.height / cal.board_grid.rows

    # Harvest clean locked-stone board canvas by cloning a clean top-left locked cell across 6x9.
    sample_bg = bg_rois[0]
    stone_tile = sample_bg[
        max(0, int(gy)) : max(10, int(gy + cell_h)),
        max(0, int(gx)) : max(10, int(gx + cell_w)),
    ].copy()
    stone_tile = cv2.resize(stone_tile, (int(round(cell_w)), int(round(cell_h))))
    single_bag_tiles = bag_sprites[0]

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    avail_item_classes = [c for c, lst in item_sprites.items() if lst]
    avail_bag_classes = [c for c, lst in bag_sprites.items() if lst]

    def _make_sample(idx: int, split: str) -> None:
        base = random.choice(bg_rois).copy()
        ch, cw = base.shape[:2]

        # 1. Rebuild realistic 6x9 board background: locked teal stone + random unlocked bag layout.
        for r in range(6):
            for c in range(9):
                x0 = int(round(gx + c * cell_w))
                y0 = int(round(gy + r * cell_h))
                x1 = min(cw, x0 + stone_tile.shape[1])
                y1 = min(ch, y0 + stone_tile.shape[0])
                if x1 > x0 and y1 > y0:
                    base[y0:y1, x0:x1] = stone_tile[: y1 - y0, : x1 - x0]

        unlocked = np.zeros((6, 9), dtype=bool)
        # Always unlock Champion's Bag center (rows 2..3, cols 4..6) + 2..9 random bag blocks
        unlocked[2:4, 4:7] = True
        n_bags_bg = random.randint(2, 9)
        for _ in range(n_bags_bg):
            bw, bh = random.choice([(2, 2), (2, 1), (1, 2), (3, 1), (1, 3), (1, 1)])
            r0 = random.randint(0, 6 - bh)
            c0 = random.randint(0, 9 - bw)
            unlocked[r0 : r0 + bh, c0 : c0 + bw] = True

        # Paint unlocked cells with realistic bag tiles (NEVER labeled — they are seated bags!)
        for r in range(6):
            for c in range(9):
                if not unlocked[r, c]:
                    continue
                tile = random.choice(single_bag_tiles)
                cx = gx + (c + 0.5) * cell_w
                cy = gy + (r + 0.5) * cell_h
                _paste_rotated_rgba(
                    base,
                    tile,
                    cx,
                    cy,
                    cell_w * 1.02,
                    cell_h * 1.02,
                    0.0,
                    add_shadow=False,
                    jitter_brightness=True,
                )

        labels: list[str] = []

        # 2. Place 4..16 items cleanly on unlocked Board cells (plus occasional crooked drop!).
        occ = np.zeros((6, 9), dtype=bool)
        n_board_items = random.randint(4, 16)
        for _ in range(n_board_items):
            cls_id = random.choice(avail_item_classes)
            rgba, iw, ih = random.choice(item_sprites[cls_id])
            rot = random.choice([0, 90, 180, 270])
            ew, eh = (ih, iw) if rot in (90, 270) else (iw, ih)
            # Find valid unlocked empty spot
            cands = [
                (r, c)
                for r in range(6 - eh + 1)
                for c in range(9 - ew + 1)
                if unlocked[r : r + eh, c : c + ew].all() and not occ[r : r + eh, c : c + ew].any()
            ]
            if not cands:
                continue
            r0, c0 = random.choice(cands)
            occ[r0 : r0 + eh, c0 : c0 + ew] = True
            cx = gx + (c0 + ew / 2.0) * cell_w + random.uniform(-1.5, 1.5)
            cy = gy + (r0 + eh / 2.0) * cell_h + random.uniform(-1.5, 1.5)
            # Small chance of a crooked/misplaced item like Image 1's Steel Bar
            jitter_ang = random.uniform(-25.0, 25.0) if random.random() < 0.06 else 0.0
            corners = _paste_rotated_rgba(
                base,
                rgba,
                cx,
                cy,
                iw * cell_w * random.uniform(0.86, 0.98),
                ih * cell_h * random.uniform(0.86, 0.98),
                float(rot) + jitter_ang,
            )
            if corners is not None:
                pts = " ".join(f"{x / cw:.5f} {y / ch:.5f}" for x, y in corners)
                labels.append(f"{cls_id} {pts}")

        # 3. Populate Storage strip (y_roi = 445..590) with 0..6 items AND 0..3 bags at arbitrary angles!
        stor_y_min = int(1200 * 0.865) - roi_y0_px
        stor_y_max = int(1200 * 0.965) - roi_y0_px
        placed_stor: list[tuple[float, float, float]] = []

        n_stor_bags = random.choices([0, 1, 2, 3], weights=[25, 45, 22, 8])[0]
        bag_dims = {0: (1, 1), 1: (2, 1), 2: (3, 1), 3: (2, 2), 4: (3, 2)}
        for _ in range(n_stor_bags):
            bcid = random.choice(avail_bag_classes)
            rgba = random.choice(bag_sprites[bcid])
            bw_c, bh_c = bag_dims[bcid]
            scale = random.uniform(0.82, 1.02)
            tw, th = bw_c * cell_w * scale, bh_c * cell_h * scale
            ang = random.choice([0.0, 90.0, random.uniform(0.0, 360.0), random.uniform(-35.0, 35.0)])
            for _try in range(12):
                cx = random.uniform(max(36.0, tw * 0.35), min(cw - 36.0, cw - tw * 0.35))
                cy = random.uniform(stor_y_min + 14.0, stor_y_max - 8.0)
                if all(math.hypot(cx - px, cy - py) > (max(tw, th) * 0.42 + pr * 0.42) for px, py, pr in placed_stor):
                    corners = _paste_rotated_rgba(base, rgba, cx, cy, tw, th, ang)
                    if corners is not None:
                        placed_stor.append((cx, cy, max(tw, th)))
                        pts = " ".join(f"{x / cw:.5f} {y / ch:.5f}" for x, y in corners)
                        labels.append(f"{bcid} {pts}")
                    break

        n_stor_items = random.randint(0, 6)
        for _ in range(n_stor_items):
            icid = random.choice(avail_item_classes)
            rgba, iw, ih = random.choice(item_sprites[icid])
            scale = random.uniform(0.80, 1.02)
            tw, th = iw * cell_w * scale, ih * cell_h * scale
            ang = random.uniform(0.0, 360.0)
            for _try in range(12):
                cx = random.uniform(28.0, cw - 28.0)
                cy = random.uniform(stor_y_min + 10.0, stor_y_max - 6.0)
                if all(math.hypot(cx - px, cy - py) > (max(tw, th) * 0.34 + pr * 0.34) for px, py, pr in placed_stor):
                    corners = _paste_rotated_rgba(base, rgba, cx, cy, tw, th, ang)
                    if corners is not None:
                        placed_stor.append((cx, cy, max(tw, th)))
                        pts = " ".join(f"{x / cw:.5f} {y / ch:.5f}" for x, y in corners)
                        labels.append(f"{icid} {pts}")
                    break

        img_path = out_dir / "images" / split / f"syn_{idx:05d}.jpg"
        lbl_path = out_dir / "labels" / split / f"syn_{idx:05d}.txt"
        cv2.imwrite(str(img_path), base, [cv2.IMWRITE_JPEG_QUALITY, random.randint(78, 95)])
        lbl_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")

    for i in range(num_train):
        _make_sample(i, "train")
    for i in range(num_val):
        _make_sample(i, "val")

    yaml_path = out_dir / "dataset.yaml"
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(OBB_CLASS_NAMES))
    yaml_path.write_text(
        f"path: {out_dir.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names_block}\n",
        encoding="utf-8",
    )
    print(f"Generated {num_train} train + {num_val} val synthetic OBB frames -> {yaml_path}")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic OBB dataset and train YOLO11n-OBB.")
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--preview-root",
        type=Path,
        default=Path(r"C:\Users\nicol\.gemini\antigravity\brain\6c25336f-0752-4d5f-872a-6a4d3e592605"),
    )
    parser.add_argument("--dataset-dir", type=Path, default=repo / "datasets" / "bbb_obb")
    parser.add_argument("--out-onnx", type=Path, default=repo / "models" / "bbb_obb.onnx")
    parser.add_argument("--num-train", type=int, default=2800)
    parser.add_argument("--num-val", type=int, default=350)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--skip-gen", action="store_true")
    args = parser.parse_args()

    yaml_path = args.dataset_dir / "dataset.yaml"
    if not args.skip_gen or not yaml_path.exists():
        yaml_path = generate_dataset(
            repo,
            args.preview_root,
            args.dataset_dir,
            num_train=args.num_train,
            num_val=args.num_val,
        )

    from ultralytics import YOLO

    model = YOLO("yolo11n-obb.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        device=0,
        workers=4,
        project=str(repo / "runs_obb"),
        name="bbb_obb_v1",
        exist_ok=True,
        degrees=0.0,
        mosaic=0.0,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.30,
        patience=10,
        verbose=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    exported = Path(best_model.export(format="onnx", imgsz=640, simplify=True, opset=17))
    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    args.out_onnx.write_bytes(exported.read_bytes())
    print(f"Exported ONNX model -> {args.out_onnx} ({args.out_onnx.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
