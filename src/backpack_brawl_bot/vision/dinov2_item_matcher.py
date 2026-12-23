"""GPU-accelerated DINOv2-small ONNX + Stage-2 foreground-masked HSV/NCC item-ID matcher."""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import Coord, PlacedItem, Rotation, rotate_cells
from backpack_brawl_bot.vision.calibration import CalibrationConfig
from backpack_brawl_bot.vision.obb_detector import ObbDetector

_LOGGER = logging.getLogger(__name__)
_MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
DEFAULT_DINOV2_FP16 = _MODELS_DIR / "dinov2_small_fp16.onnx"
DEFAULT_DINOV2_INT8 = _MODELS_DIR / "dinov2_small_int8.onnx"
DEFAULT_INDEX_NPZ = Path(__file__).resolve().parents[3] / "data" / "dinov2_sprite_index_v2.npz"
DEFAULT_INDEX_META = Path(__file__).resolve().parents[3] / "data" / "dinov2_sprite_index_v2.json"
DEFAULT_SHOP_INDEX_NPZ = Path(__file__).resolve().parents[3] / "data" / "dinov2_shop_index_v1.npz"
DEFAULT_SHOP_INDEX_META = Path(__file__).resolve().parents[3] / "data" / "dinov2_shop_index_v1.json"

# Neutral empty-bag BGR backdrop matching in-game backpack cells.
_BAG_BACKDROP_BGR = (42, 54, 68)
# Warm wooden shop-shelf BGR backdrop measured from live Tab S8+ & phone shop frames.
_SHOP_WOOD_BGR = (93, 135, 192)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_ALL_ROTATIONS: tuple[Rotation, ...] = (0, 90, 180, 270)
_STAGE2_SIZE = 48


@dataclass(frozen=True)
class MatchCandidate:
    item_id: str
    rotation: Rotation
    score: float
    dino_cos: float
    hsv_cos: float
    ncc_score: float
    source: str


def _rotate_img(img: np.ndarray, rot: Rotation) -> np.ndarray:
    if rot == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _letterbox_square(
    img: np.ndarray,
    size: int = 224,
    pad_value: tuple[int, ...] = _BAG_BACKDROP_BGR,
) -> np.ndarray:
    """Aspect-preserving resize + center pad into a `(size, size)` canvas."""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        channels = img.shape[2] if img.ndim == 3 else 1
        return np.zeros((size, size, channels) if channels > 1 else (size, size), dtype=np.uint8)
    scale = min(size / float(w), size / float(h))
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if img.ndim == 2:
        canvas = np.full((size, size), pad_value[0], dtype=np.uint8)
    else:
        canvas = np.empty((size, size, img.shape[2]), dtype=np.uint8)
        canvas[:] = pad_value[: img.shape[2]]
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _composite_sprite_cell_padded(
    raw: np.ndarray,
    margin_frac: float = 0.10,
    backdrop_bgr: tuple[int, int, int] = _BAG_BACKDROP_BGR,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad RGBA/BGR sprite with realistic bag-cell margin and composite onto bag backdrop."""
    h, w = raw.shape[:2]
    pad_y = max(2, round(h * margin_frac))
    pad_x = max(2, round(w * margin_frac))

    if raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        mask = np.full((h, w), 255, dtype=np.uint8)
    elif raw.shape[2] == 3:
        bgr = raw
        mask = np.full((h, w), 255, dtype=np.uint8)
    else:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        fg = raw[:, :, :3].astype(np.float32)
        bg = np.array(backdrop_bgr, dtype=np.float32).reshape(1, 1, 3)
        bgr = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        mask = (raw[:, :, 3] > 30).astype(np.uint8) * 255

    padded_bgr = cv2.copyMakeBorder(
        bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=backdrop_bgr
    )
    padded_mask = cv2.copyMakeBorder(
        mask, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(0,)
    )
    return padded_bgr, padded_mask


def _hsv_hist(bgr: np.ndarray, mask_u8: np.ndarray | None = None) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask_u8, [18, 8], [0, 180, 0, 256]).reshape(-1)
    norm = float(np.linalg.norm(hist))
    if norm > 1e-6:
        hist = hist / norm
    return hist.astype(np.float32)


_PORTRAIT_EXTENSIONS: tuple[str, ...] = (".png", ".webp", ".jpg", ".jpeg")
_PORTRAIT_VARIANT_SUFFIX_RE = re.compile(
    r"(?:_skin\d+|_alt\d*|_learned_[0-9a-f]+|_\d+)$",
    re.IGNORECASE,
)


def _resolve_portrait_hero_name(p_file: Path, root: Path) -> str:
    """Resolve canonical hero ID from a portrait path inside `root` or `root/<hero>/`.

    Subdirectory layout (`root/<hero>/any_skin.png`) takes the subdirectory name verbatim;
    flat files (`root/<hero>_skin01.png`) strip trailing variant suffixes while preserving
    multi-word hero IDs such as `hob_gang`.
    """
    try:
        rel = p_file.resolve().relative_to(root.resolve())
    except ValueError:
        try:
            rel = p_file.relative_to(root)
        except ValueError:
            rel = Path(p_file.name)

    if len(rel.parts) >= 2:
        raw_hero = rel.parts[0].strip().lower().replace(" ", "_").replace("-", "_")
        return raw_hero.strip("_")

    stem = p_file.stem.strip().lower().replace(" ", "_").replace("-", "_")
    while True:
        stripped = _PORTRAIT_VARIANT_SUFFIX_RE.sub("", stem)
        if stripped == stem or not stripped:
            break
        stem = stripped
    return stem.strip("_")


def _iter_portrait_files(root: Path) -> list[Path]:
    """Return sorted portrait image files in `root/*` and `root/*/*`."""
    if not root.is_dir():
        return []
    files: list[Path] = []
    for child in sorted(root.iterdir()):
        if child.name.startswith("."):
            continue
        if child.is_file() and child.suffix.lower() in _PORTRAIT_EXTENSIONS:
            files.append(child)
        elif child.is_dir():
            for sub in sorted(child.iterdir()):
                if sub.name.startswith("."):
                    continue
                if sub.is_file() and sub.suffix.lower() in _PORTRAIT_EXTENSIONS:
                    files.append(sub)
    return files


def _portrait_dir_signature(files: Sequence[Path]) -> tuple[int, int, int]:
    """Lightweight directory signature `(count, max_mtime_ns, total_bytes)` for cache validation."""
    max_mtime = 0
    total_bytes = 0
    for p in files:
        try:
            st = p.stat()
        except OSError:
            continue
        max_mtime = max(max_mtime, st.st_mtime_ns)
        total_bytes += int(st.st_size)
    return (len(files), max_mtime, total_bytes)


def _load_normalized_portrait_bgr(
    p_file: Path,
    *,
    backdrop_bgr: tuple[int, int, int] = _BAG_BACKDROP_BGR,
) -> np.ndarray | None:
    """Load a hero portrait (BGR, Gray, or RGBA) and square-crop non-square skins around the head."""
    raw = cv2.imread(str(p_file), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.size == 0:
        return None
    if raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        fg = raw[:, :, :3].astype(np.float32)
        bg = np.array(backdrop_bgr, dtype=np.float32).reshape(1, 1, 3)
        bgr = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    else:
        bgr = raw[:, :, :3]

    rh, rw = int(bgr.shape[0]), int(bgr.shape[1])
    short_side = min(rh, rw)
    long_side = max(rh, rw)
    if short_side > 0 and (long_side / float(short_side)) > 1.08:
        if rw > rh:
            x0 = (rw - short_side) // 2
            bgr = bgr[:, x0 : x0 + short_side]
        else:
            y0 = max(0, int((rh - short_side) * 0.25))
            bgr = bgr[y0 : y0 + short_side, :]
    return bgr


def _aggregate_portrait_scores(
    hero_names: Sequence[str],
    scores: Sequence[float],
) -> tuple[str | None, float, float]:
    """Aggregate per-portrait scores by canonical hero (`max`) before computing margin over second."""
    best_by_hero: dict[str, float] = {}
    for hero, score in zip(hero_names, scores, strict=True):
        if not hero:
            continue
        s = float(score)
        prev = best_by_hero.get(hero)
        if prev is None or s > prev:
            best_by_hero[hero] = s
    if not best_by_hero:
        return None, 0.0, 0.0
    ranked = sorted(best_by_hero.items(), key=lambda kv: kv[1], reverse=True)
    best_hero, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) >= 2 else 0.0
    return best_hero, best_score, best_score - second_score


def _masked_ncc(query_bgr: np.ndarray, tmpl_bgr: np.ndarray, mask_u8: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation strictly over foreground mask pixels."""
    fg = mask_u8 > 0
    if int(fg.sum()) < 16:
        return 0.0
    if query_bgr.shape[:2] != tmpl_bgr.shape[:2]:
        query_bgr = cv2.resize(
            query_bgr, (tmpl_bgr.shape[1], tmpl_bgr.shape[0]), interpolation=cv2.INTER_AREA
        )
    q = query_bgr[fg].astype(np.float32).reshape(-1)
    t = tmpl_bgr[fg].astype(np.float32).reshape(-1)
    q -= q.mean()
    t -= t.mean()
    denom = float(np.linalg.norm(q) * np.linalg.norm(t))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(q, t) / denom)


def _preprocess_batch(
    bgr_list: list[np.ndarray],
    size: int = 224,
    pad_value: tuple[int, ...] = _BAG_BACKDROP_BGR,
) -> np.ndarray:
    """Aspect-preserving letterbox + vectorized ImageNet normalization to (N, 3, size, size) float32."""
    n = len(bgr_list)
    rgb_u8 = np.empty((n, size, size, 3), dtype=np.uint8)
    for i, bgr in enumerate(bgr_list):
        sq = _letterbox_square(bgr, size=size, pad_value=pad_value)
        rgb_u8[i] = sq[:, :, ::-1]
    normed = (rgb_u8.astype(np.float32) * (1.0 / 255.0) - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.ascontiguousarray(np.transpose(normed, (0, 3, 1, 2)))


def _shop_cost_plausible_and_bonus(
    cat_cost: int,
    offer_cost: int | None,
    on_sale: bool,
) -> tuple[bool, float]:
    """Soft cost plausibility gate + exact-cost bonus tolerant of +/-3g patch cost drift."""
    if offer_cost is None or offer_cost <= 0:
        return True, 0.0
    if cat_cost <= 0:
        return True, -0.04
    if on_sale:
        if offer_cost > cat_cost + 1 or cat_cost > offer_cost * 2 + 4:
            return False, 0.0
        expected_sale = max(1, round(cat_cost * 0.5))
        diff = abs(offer_cost - expected_sale)
        return True, (0.03 if diff <= 1 else -0.02 * (diff - 1))
    diff = abs(cat_cost - offer_cost)
    if diff > 3:
        return False, 0.0
    if diff == 0:
        return True, 0.04
    if diff == 1:
        return True, 0.01
    return True, -0.02 * (diff - 1)


def _segment_shop_offer_crop(
    frame: np.ndarray,
    drag_xy: tuple[int, int],
    *,
    on_sale: bool = False,
    all_coin_xys: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Extract a coin-anchored, wood-normalized tight foreground crop for a shop offer.

    Uses row-wise Lab wood medians to cancel horizontal wooden plank seams, masks out the
    coin/SALE badge and Voronoi neighbor regions, fills black-ink item contours (preserving
    wood-colored items like Wooden Sword/Club), and returns ``(crop_bgr, mask, aspect_ratio, used_fallback)``.
    """
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    u = fh / 2400.0 if fh > 400 else (1151.0 / 2400.0)
    sx, sy = int(drag_xy[0]), int(drag_xy[1])
    cb_x = round(sx - 45.0 * u)
    cb_y = round(sy - 65.0 * u)

    x0 = max(0, cb_x - round(34.0 * u))
    y0 = max(0, cb_y - round(32.0 * u))
    x1 = min(fw, cb_x + round(290.0 * u))
    y1 = min(fh, cb_y + round(310.0 * u))
    if fh > 400:
        y0 = max(y0, round(305.0 * u))
        y1 = min(y1, round(1115.0 * u))
    patch = frame[y0:y1, x0:x1].copy()
    ph, pw = int(patch.shape[0]), int(patch.shape[1])
    if ph < 16 or pw < 16:
        return patch, np.full((max(1, ph), max(1, pw)), 255, dtype=np.uint8), 1.0, True

    p_lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    if fh > 400:
        margin_x = max(0, int(20.0 * u))
        row_strip = frame[y0:y1, margin_x : max(margin_x + 1, fw - margin_x)]
        row_med_lab = np.median(
            cv2.cvtColor(row_strip, cv2.COLOR_BGR2LAB).astype(np.float32),
            axis=1,
            keepdims=True,
        )
    else:
        row_med_lab = np.median(
            cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3),
            axis=0,
        ).reshape(1, 1, 3)

    da = np.abs(p_lab[:, :, 1] - row_med_lab[:, :, 1])
    db = np.abs(p_lab[:, :, 2] - row_med_lab[:, :, 2])
    fg = (
        (p_lab[:, :, 0] < 74.0)
        | (da >= 7.5)
        | (db >= 9.5)
        | ((p_lab[:, :, 0] - row_med_lab[:, :, 0]) >= 18.0)
    ).astype(np.uint8) * 255

    lx, ly = cb_x - x0, cb_y - y0
    coin_r = max(10, round(27.0 * u))
    badge_mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.circle(badge_mask, (lx, ly), coin_r, 255, -1)
    if on_sale:
        pill_hw = max(10, round(26.0 * u))
        cv2.rectangle(
            badge_mask,
            (lx - pill_hw, ly + round(12.0 * u)),
            (lx + pill_hw, ly + round(36.0 * u)),
            255,
            -1,
        )

    if all_coin_xys:
        yy, xx = np.ogrid[:ph, :pw]
        d_self_sq = (xx - lx) ** 2 + (yy - ly) ** 2
        for ox, oy in all_coin_xys:
            if abs(ox - cb_x) < 10 and abs(oy - cb_y) < 10:
                continue
            d_other_sq = (xx - (ox - x0)) ** 2 + (yy - (oy - y0)) ** 2
            fg[d_other_sq < d_self_sq * 0.65] = 0

    fg[badge_mask > 0] = 0
    patch_clean = patch.copy()
    patch_clean[badge_mask > 0] = _SHOP_WOOD_BGR

    fg_clean = cv2.morphologyEx(
        fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    fg_clean = cv2.morphologyEx(
        fg_clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)
    anchor_x = lx + round(24.0 * u)
    anchor_y = ly + round(24.0 * u)
    best_lbl = -1
    best_dist = 1e9
    min_area = max(60, int(180.0 * u * u))
    for lbl in range(1, n_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) < min_area:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw_c = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bx + bw_c < lx + round(4.0 * u) or by + bh_c < ly - round(10.0 * u):
            continue
        if bw_c > pw * 0.90 and bh_c > ph * 0.90:
            continue
        dx = max(0, bx - anchor_x, anchor_x - (bx + bw_c))
        dy = max(0, by - anchor_y, anchor_y - (by + bh_c))
        dist = math.hypot(dx, dy)
        if dist < best_dist:
            best_dist = dist
            best_lbl = lbl

    if best_lbl < 0 or best_dist > 70.0 * u:
        return patch_clean, np.full((ph, pw), 255, dtype=np.uint8), 1.0, True

    comp_mask = (labels == best_lbl).astype(np.uint8) * 255
    pbx = int(stats[best_lbl, cv2.CC_STAT_LEFT])
    pby = int(stats[best_lbl, cv2.CC_STAT_TOP])
    pbw = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
    pbh = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
    merge_gap = max(8, round(22.0 * u))
    sub_min_area = max(30, int(90.0 * u * u))
    for lbl in range(1, n_lbl):
        if lbl == best_lbl or int(stats[lbl, cv2.CC_STAT_AREA]) < sub_min_area:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw_c = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if bx + bw_c < lx + round(4.0 * u):
            continue
        if (
            max(0, bx - (pbx + pbw), pbx - (bx + bw_c)) <= merge_gap
            and max(0, by - (pby + pbh), pby - (by + bh_c)) <= merge_gap
        ):
            comp_mask[labels == lbl] = 255

    contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp_mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    ys, xs = np.nonzero(filled)
    if len(ys) == 0:
        return patch_clean, np.full((ph, pw), 255, dtype=np.uint8), 1.0, True
    xm0, xm1 = int(xs.min()), int(xs.max()) + 1
    ym0, ym1 = int(ys.min()), int(ys.max()) + 1
    sub_bgr = patch_clean[ym0:ym1, xm0:xm1].copy()
    sub_mask = filled[ym0:ym1, xm0:xm1]
    sub_bgr[sub_mask == 0] = _SHOP_WOOD_BGR
    crop_ar = float(ym1 - ym0) / max(1.0, float(xm1 - xm0))
    pad_y = max(2, round((ym1 - ym0) * 0.10))
    pad_x = max(2, round((xm1 - xm0) * 0.10))
    out_bgr = cv2.copyMakeBorder(
        sub_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=_SHOP_WOOD_BGR
    )
    out_mask = cv2.copyMakeBorder(
        sub_mask, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(0,)
    )
    return out_bgr, out_mask, crop_ar, False


def _segment_reward_modal_slot_crop(
    frame: np.ndarray,
    *,
    cx: int,
    cy: int,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    card_bg_bgr: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Segment one Relic/Unique sprite from the matte-brown reward modal card onto `_BAG_BACKDROP_BGR`."""
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    x0_c = max(0, min(fw - 1, x0))
    x1_c = max(x0_c + 1, min(fw, x1))
    y0_c = max(0, min(fh - 1, y0))
    y1_c = max(y0_c + 1, min(fh, y1))
    patch = frame[y0_c:y1_c, x0_c:x1_c]
    if patch.size == 0 or float(patch.std()) < 5.0:
        return None
    ph, pw = int(patch.shape[0]), int(patch.shape[1])
    if ph < 12 or pw < 12:
        return None

    u = fh / 2400.0 if fh > 400 else (1151.0 / 2400.0)
    bg = (
        card_bg_bgr
        if card_bg_bgr is not None
        else np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
    )
    bg_mean = float(bg.mean())
    if not (20.0 <= bg_mean <= 95.0):
        # Non-standard background: fall back to a centered square crop inside the slot window.
        half = min(pw // 2, ph // 2)
        lx = max(half, min(pw - half, cx - x0_c))
        ly = max(half, min(ph - half, cy - y0_c))
        sub = patch[max(0, ly - half) : min(ph, ly + half), max(0, lx - half) : min(pw, lx + half)]
        if sub.size == 0 or float(sub.std()) < 5.0:
            return None
        return sub.copy(), np.full(sub.shape[:2], 255, dtype=np.uint8)

    diff = np.linalg.norm(patch.astype(np.float32) - bg.astype(np.float32), axis=2)
    fg = (diff > 22.0).astype(np.uint8) * 255
    k = max(5, int(13 * u)) | 1
    fg_clean = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n_lbl, labels, stats, _centroids = cv2.connectedComponentsWithStats(fg_clean, connectivity=8)

    anchor_x = cx - x0_c
    anchor_y = cy - y0_c
    min_area = max(60, int(180.0 * u * u))
    best_lbl = -1
    best_dist = 1e9
    for lbl in range(1, n_lbl):
        if int(stats[lbl, cv2.CC_STAT_AREA]) < min_area:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw_c = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        dx = max(0, bx - anchor_x, anchor_x - (bx + bw_c))
        dy = max(0, by - anchor_y, anchor_y - (by + bh_c))
        dist = math.hypot(dx, dy)
        if dist < best_dist:
            best_dist = dist
            best_lbl = lbl

    if best_lbl < 0 or best_dist > max(36.0, 90.0 * u):
        return None

    comp_mask = (labels == best_lbl).astype(np.uint8) * 255
    pbx = int(stats[best_lbl, cv2.CC_STAT_LEFT])
    pby = int(stats[best_lbl, cv2.CC_STAT_TOP])
    pbw = int(stats[best_lbl, cv2.CC_STAT_WIDTH])
    pbh = int(stats[best_lbl, cv2.CC_STAT_HEIGHT])
    merge_gap = max(8, round(20.0 * u))
    sub_min_area = max(25, int(75.0 * u * u))
    for lbl in range(1, n_lbl):
        if lbl == best_lbl or int(stats[lbl, cv2.CC_STAT_AREA]) < sub_min_area:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw_c = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if (
            max(0, bx - (pbx + pbw), pbx - (bx + bw_c)) <= merge_gap
            and max(0, by - (pby + pbh), pby - (by + bh_c)) <= merge_gap
        ):
            comp_mask[labels == lbl] = 255

    contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp_mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    ys, xs = np.nonzero(filled)
    if len(ys) == 0:
        return None

    xm0, xm1 = int(xs.min()), int(xs.max()) + 1
    ym0, ym1 = int(ys.min()), int(ys.max()) + 1
    sub_bgr = patch[ym0:ym1, xm0:xm1].copy()
    sub_mask = filled[ym0:ym1, xm0:xm1]
    sub_bgr[sub_mask == 0] = _BAG_BACKDROP_BGR
    pad_y = max(2, round((ym1 - ym0) * 0.10))
    pad_x = max(2, round((xm1 - xm0) * 0.10))
    out_bgr = cv2.copyMakeBorder(
        sub_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=_BAG_BACKDROP_BGR
    )
    out_mask = cv2.copyMakeBorder(
        sub_mask, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0
    )
    return out_bgr, out_mask


def _create_ort_session(model_path: Path, dml_device_id: int | None = None) -> tuple[ort.InferenceSession, str]:
    """Create ONNXRuntime session preferring CUDA (RTX GPU), then DirectML, then CPU."""
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except (OSError, RuntimeError, ValueError) as exc:
            _LOGGER.debug("ORT preload_dlls skipped: %s", exc)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    avail = ort.get_available_providers()

    if "CUDAExecutionProvider" in avail:
        try:
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=so,
                providers=[
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                    "CPUExecutionProvider",
                ],
            )
            if "CUDAExecutionProvider" in sess.get_providers():
                return sess, "CUDAExecutionProvider"
        except (OSError, RuntimeError, ValueError) as exc:
            _LOGGER.debug("CUDAExecutionProvider unavailable for %s: %s", model_path.name, exc)

    if "DmlExecutionProvider" in avail:
        probe_ids = [dml_device_id] if dml_device_id is not None else [1, 0]
        for dev_id in probe_ids:
            try:
                sess = ort.InferenceSession(
                    str(model_path),
                    sess_options=so,
                    providers=[("DmlExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"],
                )
                return sess, f"DmlExecutionProvider(device_id={dev_id})"
            except (OSError, RuntimeError, ValueError) as exc:
                _LOGGER.debug("DmlExecutionProvider(device_id=%s) failed: %s", dev_id, exc)
                continue

    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess, "CPUExecutionProvider"


class Dinov2ItemMatcher:
    """GPU-accelerated DINOv2-small ONNX + hero-pool + Stage-2 masked HSV/NCC matcher."""

    def __init__(
        self,
        catalog: Catalog,
        model_path: Path | None = None,
        template_dirs: tuple[Path, ...] | None = None,
        index_npz: Path | None = DEFAULT_INDEX_NPZ,
        index_meta: Path | None = DEFAULT_INDEX_META,
        rebuild_index: bool = False,
        dml_device_id: int | None = None,
    ) -> None:
        self._catalog = catalog
        if model_path is None:
            model_path = DEFAULT_DINOV2_FP16 if DEFAULT_DINOV2_FP16.exists() else DEFAULT_DINOV2_INT8
        self._model_path = Path(model_path)
        if not self._model_path.exists():
            raise FileNotFoundError(f"Missing DINOv2 ONNX model: {self._model_path}")

        self._sess, self.active_provider = _create_ort_session(
            self._model_path, dml_device_id=dml_device_id
        )
        self._input_name = self._sess.get_inputs()[0].name
        self._output_name = self._sess.get_outputs()[0].name

        if template_dirs is None:
            root = Path(__file__).resolve().parents[3] / "assets" / "templates"
            template_dirs = (
                root / "items_apk",
                root / "items_wikigg",
                root / "items_catalog",
                root / "items_wiki",
            )
        self._template_dirs = template_dirs

        if (
            not rebuild_index
            and index_npz is not None
            and index_meta is not None
            and index_npz.exists()
            and index_meta.exists()
        ):
            npz = np.load(index_npz)
            self._emb_matrix = npz["embeddings"].astype(np.float32)
            self._hsv_matrix = npz["hsv_hists"].astype(np.float32)
            self._thumb_bgr = npz["thumb_bgr"].astype(np.uint8)
            self._thumb_mask = npz["thumb_mask"].astype(np.uint8)
            self._entries: list[dict[str, object]] = json.loads(index_meta.read_text(encoding="utf-8"))
        else:
            self._build_index(index_npz, index_meta)

        self._entry_item_ids = [str(e["item_id"]) for e in self._entries]
        self._entry_rots = [int(e["rotation"]) for e in self._entries]
        self._entry_sources = [str(e["source"]) for e in self._entries]
        # Sync hero and bounding-box dimensions from the live canonical catalog so cached
        # index metadata never drifts from verified wiki/in-game item geometry.
        synced_heroes: list[str] = []
        synced_short: list[int] = []
        synced_long: list[int] = []
        for e in self._entries:
            iid = str(e["item_id"])
            cat_item = self._catalog.items.get(iid)
            if cat_item is not None and cat_item.cells:
                rs = [c.row for c in cat_item.cells]
                cs = [c.col for c in cat_item.cells]
                h0 = max(rs) - min(rs) + 1
                w0 = max(cs) - min(cs) + 1
                s_dim, l_dim = min(h0, w0), max(h0, w0)
                h_str = (cat_item.hero or "shared").strip().lower()
            else:
                s_dim = int(e["short_dim"])
                l_dim = int(e["long_dim"])
                h_str = str(e.get("hero", "shared")).lower()
            synced_heroes.append(h_str)
            synced_short.append(s_dim)
            synced_long.append(l_dim)
        self._entry_heroes = np.array(synced_heroes)
        self._entry_short_dims = np.array(synced_short, dtype=np.int16)
        self._entry_long_dims = np.array(synced_long, dtype=np.int16)
        self._entry_dims = list(zip(synced_short, synced_long, strict=True))
        self._hero_slice_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._shop_index_npz: Path | None = DEFAULT_SHOP_INDEX_NPZ if index_npz is not None else None
        self._shop_index_meta: Path | None = DEFAULT_SHOP_INDEX_META if index_meta is not None else None
        self._shop_loaded: bool = False
        self._shop_emb_matrix: np.ndarray = np.zeros((0, 384), dtype=np.float32)
        self._shop_hsv_matrix: np.ndarray = np.zeros((0, 144), dtype=np.float32)
        self._shop_thumb_bgr: np.ndarray = np.zeros((0, _STAGE2_SIZE, _STAGE2_SIZE, 3), dtype=np.uint8)
        self._shop_thumb_mask: np.ndarray = np.zeros((0, _STAGE2_SIZE, _STAGE2_SIZE), dtype=np.uint8)
        self._shop_entries: list[dict[str, object]] = []
        self._portrait_cache: dict[
            str, tuple[tuple[int, int, int], list[str], np.ndarray, np.ndarray]
        ] = {}

    def embed_images(
        self,
        bgr_list: Sequence[np.ndarray],
        *,
        pad_value: tuple[int, ...] = _BAG_BACKDROP_BGR,
    ) -> np.ndarray:
        """Public helper returning L2-normalized DINOv2 embeddings for BGR image crops."""
        return self._embed_batch(list(bgr_list), pad_value=pad_value)

    def match_hero_portrait(
        self,
        portrait_bgr: np.ndarray,
        portraits_dir: Path | str = Path("data/hero_portraits"),
        *,
        mask_u8: np.ndarray | None = None,
        dino_weight: float = 0.65,
    ) -> tuple[str | None, float, float]:
        """Match a circular SHOP hero portrait crop against `data/hero_portraits` (flat & per-hero subdirs).

        Combines DINOv2 cosine similarity with circular-masked HSV Hue-Sat cosine similarity,
        aggregating per-hero max scores before computing `margin_over_second`.
        Returns `(best_hero, best_score, margin_over_second)`.
        """
        if portrait_bgr is None or getattr(portrait_bgr, "size", 0) == 0:
            return None, 0.0, 0.0
        pdir = Path(portraits_dir)
        files = _iter_portrait_files(pdir)
        if not files:
            return None, 0.0, 0.0
        dir_sig = _portrait_dir_signature(files)
        cache_key = str(pdir.resolve())
        cached = self._portrait_cache.get(cache_key)
        if cached is None or cached[0] != dir_sig:
            ref_names: list[str] = []
            ref_bgrs: list[np.ndarray] = []
            ref_hsvs: list[np.ndarray] = []
            for p_file in files:
                hero_id = _resolve_portrait_hero_name(p_file, pdir)
                if not hero_id:
                    continue
                ref = _load_normalized_portrait_bgr(p_file)
                if ref is None or ref.size == 0:
                    continue
                rh, rw = int(ref.shape[0]), int(ref.shape[1])
                rmask = np.zeros((rh, rw), dtype=np.uint8)
                cv2.circle(rmask, (rw // 2, rh // 2), max(4, int(min(rh, rw) * 0.46)), 255, -1)
                masked_ref = ref.copy()
                masked_ref[rmask == 0] = _BAG_BACKDROP_BGR
                ref_names.append(hero_id)
                ref_bgrs.append(masked_ref)
                ref_hsvs.append(_hsv_hist(ref, rmask))
            if not ref_names:
                return None, 0.0, 0.0
            ref_embs = self._embed_batch(ref_bgrs)
            ref_hsv_mat = np.vstack(ref_hsvs).astype(np.float32)
            cached = (dir_sig, ref_names, ref_embs, ref_hsv_mat)
            self._portrait_cache[cache_key] = cached

        _sig, ref_names, ref_embs, ref_hsv_mat = cached
        qh, qw = int(portrait_bgr.shape[0]), int(portrait_bgr.shape[1])
        if mask_u8 is not None and mask_u8.shape[:2] == (qh, qw):
            qmask = mask_u8
        else:
            qmask = np.zeros((qh, qw), dtype=np.uint8)
            cv2.circle(qmask, (qw // 2, qh // 2), max(4, int(min(qh, qw) * 0.46)), 255, -1)
        q_hsv = _hsv_hist(portrait_bgr, qmask)
        q_masked = portrait_bgr.copy()
        q_masked[qmask == 0] = _BAG_BACKDROP_BGR
        q_emb = self._embed_batch([q_masked])[0]

        dino_sims = ref_embs @ q_emb
        hsv_sims = ref_hsv_mat @ q_hsv
        w_dino = max(0.0, min(1.0, float(dino_weight)))
        combo = w_dino * dino_sims + (1.0 - w_dino) * hsv_sims
        return _aggregate_portrait_scores(ref_names, combo.tolist())

    def _embed_batch(
        self,
        bgr_list: list[np.ndarray],
        *,
        pad_value: tuple[int, ...] = _BAG_BACKDROP_BGR,
    ) -> np.ndarray:
        if not bgr_list:
            return np.zeros((0, 384), dtype=np.float32)
        n = len(bgr_list)
        inp = _preprocess_batch(bgr_list, pad_value=pad_value)
        # Pad dynamic DirectML batches to fixed chunk size 16 so DML compiles only ONE shader graph.
        if self.active_provider.startswith("DmlExecutionProvider"):
            outs: list[np.ndarray] = []
            for start in range(0, n, 16):
                chunk = inp[start : start + 16]
                cn = chunk.shape[0]
                if cn < 16:
                    padded = np.zeros((16, 3, 224, 224), dtype=np.float32)
                    padded[:cn] = chunk
                    out_c = self._sess.run([self._output_name], {self._input_name: padded})[0][:cn]
                else:
                    out_c = self._sess.run([self._output_name], {self._input_name: chunk})[0]
                outs.append(out_c)
            out = np.concatenate(outs, axis=0)
        else:
            out = self._sess.run([self._output_name], {self._input_name: inp})[0]
        if out.ndim == 3:
            emb = out[:, 0, :].astype(np.float32)
        else:
            emb = out.astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.maximum(norms, 1e-6)

    def _build_index(self, index_npz: Path | None, index_meta: Path | None) -> None:
        chosen: dict[str, tuple[Path, str]] = {}
        for d in self._template_dirs:
            if not d.exists():
                continue
            src_name = d.name
            for p in sorted(d.glob("*.png")):
                item_id = p.stem
                if item_id in self._catalog.items and item_id not in chosen:
                    chosen[item_id] = (p, src_name)

        bgrs: list[np.ndarray] = []
        hsvs: list[np.ndarray] = []
        thumb_bgrs: list[np.ndarray] = []
        thumb_masks: list[np.ndarray] = []
        entries: list[dict[str, object]] = []

        for item_id, (png_path, src_name) in sorted(chosen.items()):
            raw = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.size == 0:
                continue
            item = self._catalog.get_item(item_id)
            rs = [c.row for c in item.cells] or [0]
            cs = [c.col for c in item.cells] or [0]
            h0 = max(rs) - min(rs) + 1
            w0 = max(cs) - min(cs) + 1
            short_dim, long_dim = min(h0, w0), max(h0, w0)
            hero_low = (item.hero or "shared").strip().lower()

            for rot in _ALL_ROTATIONS:
                rot_raw = _rotate_img(raw, rot)
                comp_bgr, fg_mask = _composite_sprite_cell_padded(rot_raw)
                bgrs.append(comp_bgr)
                hsvs.append(_hsv_hist(comp_bgr, fg_mask))
                thumb_bgrs.append(_letterbox_square(comp_bgr, size=_STAGE2_SIZE, pad_value=_BAG_BACKDROP_BGR))
                thumb_masks.append(_letterbox_square(fg_mask, size=_STAGE2_SIZE, pad_value=(0,)))
                entries.append(
                    {
                        "item_id": item_id,
                        "rotation": int(rot),
                        "source": src_name,
                        "hero": hero_low,
                        "short_dim": short_dim,
                        "long_dim": long_dim,
                    }
                )

        emb_chunks: list[np.ndarray] = []
        for i in range(0, len(bgrs), 32):
            emb_chunks.append(self._embed_batch(bgrs[i : i + 32]))
        self._emb_matrix = np.vstack(emb_chunks) if emb_chunks else np.zeros((0, 384), dtype=np.float32)
        self._hsv_matrix = np.vstack(hsvs).astype(np.float32) if hsvs else np.zeros((0, 144), dtype=np.float32)
        self._thumb_bgr = np.stack(thumb_bgrs, axis=0) if thumb_bgrs else np.zeros((0, _STAGE2_SIZE, _STAGE2_SIZE, 3), dtype=np.uint8)
        self._thumb_mask = np.stack(thumb_masks, axis=0) if thumb_masks else np.zeros((0, _STAGE2_SIZE, _STAGE2_SIZE), dtype=np.uint8)
        self._entries = entries

        if index_npz is not None and index_meta is not None:
            index_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                index_npz,
                embeddings=self._emb_matrix,
                hsv_hists=self._hsv_matrix,
                thumb_bgr=self._thumb_bgr,
                thumb_mask=self._thumb_mask,
            )
            index_meta.write_text(json.dumps(entries), encoding="utf-8")

    @property
    def index_size(self) -> int:
        return len(self._entries)

    @property
    def unique_item_count(self) -> int:
        return len(set(self._entry_item_ids))

    def identify_crops(
        self,
        crops_bgr: list[np.ndarray],
        cell_dims_list: list[tuple[int, int] | None] | None = None,
        hero: str | None = None,
        top_k: int = 5,
        stage2_top_n: int = 6,
        hsv_weight: float = 0.18,
        ncc_weight: float = 0.25,
    ) -> list[list[MatchCandidate]]:
        if not crops_bgr or self._emb_matrix.shape[0] == 0:
            return [[] for _ in crops_bgr]

        q_embs = self._embed_batch(crops_bgr)
        q_sqs = [_letterbox_square(c, size=_STAGE2_SIZE, pad_value=_BAG_BACKDROP_BGR) for c in crops_bgr]
        q_hsv_imgs = [cv2.cvtColor(sq, cv2.COLOR_BGR2HSV) for sq in q_sqs]
        q_hsvs = np.empty((len(crops_bgr), 144), dtype=np.float32)
        for i, h_img in enumerate(q_hsv_imgs):
            h = cv2.calcHist([h_img], [0, 1], None, [18, 8], [0, 180, 0, 256]).reshape(-1)
            norm = float(np.linalg.norm(h))
            q_hsvs[i] = h / norm if norm > 1e-6 else h

        if hero is not None:
            hk = hero.strip().lower()
            cached = self._hero_slice_cache.get(hk)
            if cached is None:
                idxs = np.flatnonzero((self._entry_heroes == "shared") | (self._entry_heroes == hk))
                cached = (
                    idxs,
                    np.ascontiguousarray(self._emb_matrix[idxs]),
                    np.ascontiguousarray(self._hsv_matrix[idxs]),
                    self._entry_short_dims[idxs],
                    self._entry_long_dims[idxs],
                )
                self._hero_slice_cache[hk] = cached
            g_idxs, emb_mat, hsv_mat, s_dims, l_dims = cached
        else:
            g_idxs = None
            emb_mat = self._emb_matrix
            hsv_mat = self._hsv_matrix
            s_dims = self._entry_short_dims
            l_dims = self._entry_long_dims

        dino_sims = q_embs @ emb_mat.T
        hsv_sims = q_hsvs @ hsv_mat.T
        combined_mat = (1.0 - hsv_weight) * dino_sims + hsv_weight * hsv_sims

        results: list[list[MatchCandidate]] = []
        for idx in range(len(crops_bgr)):
            base_scores = combined_mat[idx]
            dims = cell_dims_list[idx] if cell_dims_list is not None else None
            if dims is not None:
                s_q, l_q = min(dims), max(dims)
                dim_mask = (s_dims == s_q) & (l_dims == l_q)
                if dim_mask.any():
                    base_scores = np.where(dim_mask, base_scores, base_scores - 0.25)

            k_part = min(len(base_scores), max(24, stage2_top_n * 4))
            top_part = np.argpartition(-base_scores, k_part - 1)[:k_part]
            order = top_part[np.argsort(-base_scores[top_part])]
            shortlist_pairs: list[tuple[int, int]] = []
            seen_ids: set[str] = set()
            for loc_j in order:
                glob_j = int(g_idxs[loc_j]) if g_idxs is not None else int(loc_j)
                iid = self._entry_item_ids[glob_j]
                if iid in seen_ids:
                    continue
                seen_ids.add(iid)
                shortlist_pairs.append((int(loc_j), glob_j))
                if len(shortlist_pairs) >= max(top_k, stage2_top_n):
                    break

            q_sq = q_sqs[idx]
            q_hsv_img = q_hsv_imgs[idx]
            reranked: list[MatchCandidate] = []
            for loc_j, glob_j in shortlist_pairs:
                t_bgr = self._thumb_bgr[glob_j]
                t_mask = self._thumb_mask[glob_j]
                ncc = _masked_ncc(q_sq, t_bgr, t_mask)
                fg_h = cv2.calcHist([q_hsv_img], [0, 1], t_mask, [18, 8], [0, 180, 0, 256]).reshape(-1)
                hn = float(np.linalg.norm(fg_h))
                fg_hsv_cos = float(np.dot(fg_h / hn, self._hsv_matrix[glob_j])) if hn > 1e-6 else 0.0
                d_cos = float(dino_sims[idx, loc_j])
                final_score = (
                    (1.0 - hsv_weight - ncc_weight) * d_cos
                    + hsv_weight * fg_hsv_cos
                    + ncc_weight * max(0.0, ncc)
                )
                if dims is not None and self._entry_dims[glob_j] != (min(dims), max(dims)):
                    final_score -= 0.25
                reranked.append(
                    MatchCandidate(
                        item_id=self._entry_item_ids[glob_j],
                        rotation=self._entry_rots[glob_j],  # type: ignore[arg-type]
                        score=final_score,
                        dino_cos=d_cos,
                        hsv_cos=fg_hsv_cos,
                        ncc_score=ncc,
                        source=self._entry_sources[glob_j],
                    )
                )
            reranked.sort(key=lambda c: c.score, reverse=True)
            results.append(reranked[:top_k])
        return results

    def _ensure_shop_index(self, *, rebuild: bool = False) -> None:
        """Lazily load or build the rot=0 wood-shelf shop index (~830 buyable sprites)."""
        if self._shop_loaded and not rebuild:
            return
        if (
            not rebuild
            and self._shop_index_npz is not None
            and self._shop_index_meta is not None
            and self._shop_index_npz.exists()
            and self._shop_index_meta.exists()
        ):
            npz = np.load(self._shop_index_npz)
            self._shop_emb_matrix = npz["embeddings"].astype(np.float32)
            self._shop_hsv_matrix = npz["hsv_hists"].astype(np.float32)
            self._shop_thumb_bgr = npz["thumb_bgr"].astype(np.uint8)
            self._shop_thumb_mask = npz["thumb_mask"].astype(np.uint8)
            self._shop_entries = json.loads(self._shop_index_meta.read_text(encoding="utf-8"))
            self._shop_loaded = True
            return

        chosen: dict[str, Path] = {}
        for d in self._template_dirs:
            if not d.exists():
                continue
            for p in sorted(d.glob("*.png")):
                iid = p.stem
                if iid in self._catalog.items and iid not in chosen:
                    chosen[iid] = p

        bgrs: list[np.ndarray] = []
        hsvs: list[np.ndarray] = []
        thumbs: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        entries: list[dict[str, object]] = []
        for iid, png_path in sorted(chosen.items()):
            cat = self._catalog.items[iid]
            if str(cat.rarity).lower() == "unique":
                continue
            raw = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.size == 0:
                continue
            if raw.ndim == 3 and raw.shape[2] == 4:
                ys, xs = np.nonzero(raw[:, :, 3] > 30)
                raw_tight = (
                    raw[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
                    if len(ys) > 10
                    else raw
                )
            else:
                raw_tight = raw
            sh, sw = int(raw_tight.shape[0]), int(raw_tight.shape[1])
            ar = float(sh) / max(1.0, float(sw))
            comp_w, mask_w = _composite_sprite_cell_padded(
                raw_tight, margin_frac=0.10, backdrop_bgr=_SHOP_WOOD_BGR
            )
            bgrs.append(comp_w)
            hsvs.append(_hsv_hist(comp_w, mask_w))
            thumbs.append(_letterbox_square(comp_w, size=_STAGE2_SIZE, pad_value=_SHOP_WOOD_BGR))
            masks.append(_letterbox_square(mask_w, size=_STAGE2_SIZE, pad_value=(0,)))
            entries.append(
                {
                    "item_id": iid,
                    "hero": (cat.hero or "shared").strip().lower(),
                    "ar": round(ar, 4),
                }
            )

        emb_chunks: list[np.ndarray] = []
        for i in range(0, len(bgrs), 32):
            emb_chunks.append(self._embed_batch(bgrs[i : i + 32], pad_value=_SHOP_WOOD_BGR))
        self._shop_emb_matrix = (
            np.vstack(emb_chunks) if emb_chunks else np.zeros((0, 384), dtype=np.float32)
        )
        self._shop_hsv_matrix = (
            np.vstack(hsvs).astype(np.float32) if hsvs else np.zeros((0, 144), dtype=np.float32)
        )
        self._shop_thumb_bgr = (
            np.stack(thumbs, axis=0)
            if thumbs
            else np.zeros((0, _STAGE2_SIZE, _STAGE2_SIZE, 3), dtype=np.uint8)
        )
        self._shop_thumb_mask = (
            np.stack(masks, axis=0)
            if masks
            else np.zeros((0, _STAGE2_SIZE, _STAGE2_SIZE), dtype=np.uint8)
        )
        self._shop_entries = entries
        self._shop_loaded = True

        if self._shop_index_npz is not None and self._shop_index_meta is not None:
            self._shop_index_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                self._shop_index_npz,
                embeddings=self._shop_emb_matrix,
                hsv_hists=self._shop_hsv_matrix,
                thumb_bgr=self._shop_thumb_bgr,
                thumb_mask=self._shop_thumb_mask,
            )
            self._shop_index_meta.write_text(json.dumps(entries), encoding="utf-8")

    def identify_shop_offers(
        self,
        frame: np.ndarray,
        offers: list[Any],
        *,
        hero: str | None = None,
        score_threshold: float = 0.66,
        bag_score_threshold: float = 0.76,
        margin_threshold: float = 0.08,
    ) -> dict[int, tuple[str, float]]:
        """Batch-match live shop offers using wood-shelf rot=0 DINOv2 + cost/aspect priors."""
        if frame is None or getattr(frame, "ndim", 0) < 3 or not offers:
            return {}
        self._ensure_shop_index()
        if self._shop_emb_matrix.shape[0] == 0:
            return {}

        fh = int(frame.shape[0])
        u = fh / 2400.0 if fh > 400 else (1151.0 / 2400.0)
        all_coins: list[tuple[int, int]] = []
        valid_offers: list[Any] = []
        for o in offers:
            dxy = getattr(o, "drag_xy", None)
            if dxy is None:
                continue
            valid_offers.append(o)
            all_coins.append((round(int(dxy[0]) - 45.0 * u), round(int(dxy[1]) - 65.0 * u)))
        if not valid_offers:
            return {}

        crops: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        ars: list[float] = []
        fbs: list[bool] = []
        for o in valid_offers:
            dxy = o.drag_xy
            crop, mask, crop_ar, fb = _segment_shop_offer_crop(
                frame,
                (int(dxy[0]), int(dxy[1])),
                on_sale=bool(getattr(o, "on_sale", False)),
                all_coin_xys=all_coins,
            )
            crops.append(crop)
            masks.append(mask)
            ars.append(crop_ar)
            fbs.append(fb)

        q_embs = self._embed_batch(crops, pad_value=_SHOP_WOOD_BGR)
        dino_mat = q_embs @ self._shop_emb_matrix.T
        hero_low = hero.strip().lower() if hero else None
        hits: dict[int, tuple[str, float]] = {}

        for qi, o in enumerate(valid_offers):
            q_sq = _letterbox_square(crops[qi], size=_STAGE2_SIZE, pad_value=_SHOP_WOOD_BGR)
            q_m_sq = _letterbox_square(masks[qi], size=_STAGE2_SIZE, pad_value=(0,))
            q_hsv = _hsv_hist(q_sq, q_m_sq)
            offer_cost = getattr(o, "cost", None)
            on_sale = bool(getattr(o, "on_sale", False))
            crop_ar = ars[qi]
            fb = fbs[qi]

            cands: list[tuple[float, float, float, float, int, str, bool]] = []
            for idx, e in enumerate(self._shop_entries):
                e_hero = str(e["hero"])
                if hero_low is not None and e_hero not in ("shared", hero_low):
                    continue
                iid = str(e["item_id"])
                cat = self._catalog.items.get(iid)
                if cat is None or str(cat.rarity).lower() == "unique":
                    continue
                ok_c, c_bonus = _shop_cost_plausible_and_bonus(int(cat.cost), offer_cost, on_sale)
                if not ok_c:
                    continue
                ar_d = abs(math.log(max(0.1, crop_ar) / max(0.1, float(e["ar"]))))
                if not fb and ar_d > 0.72:
                    continue
                d_cos = float(dino_mat[qi, idx])
                h_cos = float(np.dot(self._shop_hsv_matrix[idx], q_hsv))
                cands.append((d_cos, h_cos, ar_d, c_bonus, idx, iid, bool(cat.is_bag)))

            if not cands:
                continue
            cands.sort(key=lambda x: x[0], reverse=True)
            scored: list[tuple[float, str, bool]] = []
            for d_cos, h_cos, ar_d, c_bonus, idx, iid, is_bag in cands[:12]:
                ncc = max(0.0, _masked_ncc(q_sq, self._shop_thumb_bgr[idx], self._shop_thumb_mask[idx]))
                tot = (
                    0.68 * d_cos
                    + 0.16 * h_cos
                    + 0.16 * ncc
                    + c_bonus
                    - (0.05 * ar_d if not fb else 0.0)
                )
                scored.append((tot, iid, is_bag))
            scored.sort(key=lambda x: x[0], reverse=True)
            top_sc, top_id, top_is_bag = scored[0]
            margin = (top_sc - scored[1][0]) if len(scored) >= 2 else 1.0
            req_sc = bag_score_threshold if top_is_bag else score_threshold
            if top_sc >= req_sc and margin >= margin_threshold:
                hits[int(o.slot_index)] = (top_id, float(top_sc))

        return hits

    def identify_reward_modal_slots(
        self,
        frame: np.ndarray,
        slot_xs: Sequence[float],
        *,
        is_unique_modal: bool,
        hero: str | None = None,
        icon_y_frac: float | None = None,
        cal: CalibrationConfig | None = None,
        score_threshold: float = 0.68,
        dino_threshold: float = 0.58,
        margin_threshold: float = 0.08,
    ) -> dict[float, tuple[str, float]]:
        """Batch-match unlabeled Relic/Unique modal sprites via rot=0 DINOv2 + Stage-2 HSV/NCC.

        Relic modals match against ALL rot=0 catalog Relics (cross-hero shared Relic pool);
        Unique modals restrict strictly to rot=0 hero-specific Uniques. Returns
        `{x_frac: (item_id, score)}` only for visually confident, non-duplicate matches.
        """
        if (
            frame is None
            or getattr(frame, "ndim", 0) < 3
            or not slot_xs
            or self._emb_matrix.shape[0] == 0
        ):
            return {}

        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        if fh < 200 or fw < 100:
            return {}

        target_rarity = "unique" if is_unique_modal else "relic"
        hero_norm = (
            " ".join(hero.strip().lower().replace("_", " ").replace("-", " ").split())
            if hero
            else None
        )

        cand_indices: list[int] = []
        for idx in range(len(self._entries)):
            if self._entry_rots[idx] != 0:
                continue
            iid = self._entry_item_ids[idx]
            cat_item = self._catalog.items.get(iid)
            if cat_item is None or str(cat_item.rarity).lower() != target_rarity:
                continue
            if is_unique_modal and hero_norm is not None:
                e_hero = " ".join(
                    str(self._entry_heroes[idx]).strip().lower().replace("_", " ").replace("-", " ").split()
                )
                if e_hero != hero_norm:
                    continue
            cand_indices.append(idx)

        if not cand_indices:
            return {}

        y_frac = (
            float(icon_y_frac)
            if icon_y_frac is not None
            else (0.325 if is_unique_modal else 0.323)
        )
        cy = int(fh * y_frac)
        y0 = max(0, int(fh * 0.232))
        y1 = min(fh, int(fh * 0.405))

        if cal is not None:
            scaled = cal.scale_to(fh, fw)
            play_x = int(scaled.board_grid.x)
            play_w = max(1, int(scaled.board_grid.width))
        else:
            play_x, play_w = 0, fw

        band_x0 = max(0, play_x + int(play_w * 0.08))
        band_x1 = min(fw, play_x + int(play_w * 0.92))
        band_roi = frame[y0:y1, band_x0:band_x1]
        if band_roi.size == 0 or float(band_roi.std()) < 5.0:
            return {}
        card_bg = np.median(band_roi.reshape(-1, 3), axis=0).astype(np.float32)

        sorted_pairs = sorted(enumerate(slot_xs), key=lambda pair: float(pair[1]))
        cxs = [int(fw * float(xf)) for _i, xf in sorted_pairs]
        default_hw = max(32, int(play_w * (0.14 if is_unique_modal else 0.11)))

        valid_xfs: list[float] = []
        crops: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for pos, (_orig_i, xf) in enumerate(sorted_pairs):
            cx = cxs[pos]
            left_bound = (
                max(band_x0, (cxs[pos - 1] + cx) // 2) if pos > 0 else max(band_x0, cx - default_hw)
            )
            right_bound = (
                min(band_x1, (cx + cxs[pos + 1]) // 2)
                if pos + 1 < len(cxs)
                else min(band_x1, cx + default_hw)
            )
            seg = _segment_reward_modal_slot_crop(
                frame,
                cx=cx,
                cy=cy,
                x0=left_bound,
                x1=right_bound,
                y0=y0,
                y1=y1,
                card_bg_bgr=card_bg,
            )
            if seg is None:
                continue
            crop_bgr, fg_mask = seg
            valid_xfs.append(float(xf))
            crops.append(crop_bgr)
            masks.append(fg_mask)

        if not crops:
            return {}

        idx_arr = np.array(cand_indices, dtype=np.int64)
        cand_embs = np.ascontiguousarray(self._emb_matrix[idx_arr])
        cand_hsvs = np.ascontiguousarray(self._hsv_matrix[idx_arr])

        q_embs = self._embed_batch(crops, pad_value=_BAG_BACKDROP_BGR)
        dino_mat = q_embs @ cand_embs.T

        raw_hits: dict[float, tuple[str, float]] = {}
        for qi, xf in enumerate(valid_xfs):
            q_sq = _letterbox_square(crops[qi], size=_STAGE2_SIZE, pad_value=_BAG_BACKDROP_BGR)
            q_m_sq = _letterbox_square(masks[qi], size=_STAGE2_SIZE, pad_value=(0,))
            q_hsv = _hsv_hist(q_sq, q_m_sq)
            q_hsv_img = cv2.cvtColor(q_sq, cv2.COLOR_BGR2HSV)

            d_vec = dino_mat[qi]
            h_vec = cand_hsvs @ q_hsv
            pre = 0.82 * d_vec + 0.18 * h_vec
            top_n = min(len(cand_indices), 8)
            order = np.argsort(-pre)[:top_n]

            scored: list[tuple[float, float, str]] = []
            for loc_j in order:
                glob_j = cand_indices[int(loc_j)]
                t_bgr = self._thumb_bgr[glob_j]
                t_mask = self._thumb_mask[glob_j]
                ncc = max(0.0, _masked_ncc(q_sq, t_bgr, t_mask))
                fg_h = cv2.calcHist([q_hsv_img], [0, 1], t_mask, [18, 8], [0, 180, 0, 256]).reshape(-1)
                hn = float(np.linalg.norm(fg_h))
                fg_hsv_cos = float(np.dot(fg_h / hn, self._hsv_matrix[glob_j])) if hn > 1e-6 else 0.0
                d_cos = float(d_vec[int(loc_j)])
                final_sc = 0.57 * d_cos + 0.18 * fg_hsv_cos + 0.25 * ncc
                scored.append((final_sc, d_cos, self._entry_item_ids[glob_j]))

            if not scored:
                continue
            # Keep the highest Stage-2 score per distinct item_id so multi-entry indices never
            # compare an item against another copy of itself when computing top-2 margin.
            best_per_id: dict[str, tuple[float, float]] = {}
            for sc_v, d_v, iid_v in scored:
                prev = best_per_id.get(iid_v)
                if prev is None or sc_v > prev[0]:
                    best_per_id[iid_v] = (sc_v, d_v)
            ranked = sorted(
                ((sc_v, d_v, iid_v) for iid_v, (sc_v, d_v) in best_per_id.items()),
                key=lambda item: item[0],
                reverse=True,
            )
            top_sc, top_dino, top_id = ranked[0]
            margin = (top_sc - ranked[1][0]) if len(ranked) >= 2 else 1.0
            if top_sc >= score_threshold and top_dino >= dino_threshold and margin >= margin_threshold:
                raw_hits[xf] = (top_id, float(top_sc))

        # Deduplication guard: a Relic/Unique modal never offers duplicate items.
        by_item: dict[str, list[tuple[float, float]]] = {}
        for xf, (iid, sc) in raw_hits.items():
            by_item.setdefault(iid, []).append((sc, xf))

        final_hits: dict[float, tuple[str, float]] = {}
        for iid, entries in by_item.items():
            if len(entries) == 1:
                sc, xf = entries[0]
                final_hits[xf] = (iid, sc)
            else:
                entries.sort(key=lambda item: item[0], reverse=True)
                if entries[0][0] - entries[1][0] >= 0.05:
                    final_hits[entries[0][1]] = (iid, entries[0][0])
        return final_hits

    def recognize_board_and_storage(
        self,
        frame: np.ndarray,
        cal: CalibrationConfig,
        unlocked_mask: list[list[bool]],
        obb_detector: ObbDetector,
        *,
        occupied_cells: set[Coord] | None = None,
        hero: str | None = None,
        conf_threshold: float = 0.35,
        board_min_score: float = 0.50,
        storage_min_score: float = 0.45,
    ) -> tuple[list[PlacedItem], list[str], dict[str, object]]:
        """Run OBB + batched CUDA DINOv2+Stage-2 matching on all non-bag board & storage items."""
        import time

        t0 = time.perf_counter()
        if frame is None or getattr(frame, "ndim", 0) < 3 or not obb_detector.is_available:
            return [], [], {"elapsed_ms": 0.0, "board_count": 0, "storage_count": 0, "scanned_storage": False}

        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        scaled_cal = cal.scale_to(fh, fw)
        dets = obb_detector.detect(frame, scaled_cal, conf_threshold=conf_threshold)
        item_dets = [d for d in dets if not d.is_bag]
        if not item_dets:
            return (
                [],
                [],
                {
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "board_count": 0,
                    "storage_count": 0,
                    "scanned_storage": True,
                },
            )

        crops: list[np.ndarray] = []
        dims: list[tuple[int, int]] = []
        kept_dets = []
        for d in item_dets:
            rad = math.radians(d.angle_deg)
            ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
            box_w = d.w_px * ca + d.h_px * sa
            box_h = d.w_px * sa + d.h_px * ca
            x1 = max(0, int(d.cx - box_w / 2.0))
            y1 = max(0, int(d.cy - box_h / 2.0))
            x2 = min(fw, int(d.cx + box_w / 2.0))
            y2 = min(fh, int(d.cy + box_h / 2.0))
            if x2 - x1 >= 12 and y2 - y1 >= 12:
                crops.append(frame[y1:y2, x1:x2])
                dims.append((d.w_cells, d.h_cells))
                kept_dets.append(d)

        preds = self.identify_crops(crops, cell_dims_list=dims, hero=hero, top_k=1)

        rows = min(len(unlocked_mask), scaled_cal.board_grid.rows)
        cols = min(len(unlocked_mask[0]), scaled_cal.board_grid.cols) if rows else 0
        cell_w = float(scaled_cal.board_grid.width) / max(1, cols)
        cell_h = float(scaled_cal.board_grid.height) / max(1, rows)

        # Pair detections with predictions and process board items highest-score first to avoid overlaps.
        board_pairs: list[tuple[float, object, MatchCandidate]] = []
        storage_pairs: list[tuple[int, int, str, float]] = []
        for d, cands in zip(kept_dets, preds):
            if not cands:
                continue
            top = cands[0]
            if top.item_id not in self._catalog.items:
                continue
            if d.region == "board":
                # PM-056: Bags live in the board's bag layer under items, never as placed items;
                # skip board detections whose top DINOv2 match is a bag (e.g. Sporeweaver's Sac)
                # while keeping bags enabled in d.region == "storage".
                cat_top = self._catalog.items[top.item_id]
                if cat_top.is_bag or "bag" in cat_top.tags:
                    continue
                if top.score >= board_min_score:
                    board_pairs.append((top.score, d, top))
            elif d.region == "storage" and top.score >= storage_min_score:
                storage_pairs.append((int(d.cx), int(d.cy), top.item_id, float(top.score)))

        board_pairs.sort(key=lambda x: x[0], reverse=True)
        claimed: set[Coord] = set()
        placed: list[PlacedItem] = []

        for idx, (_score, d, top) in enumerate(board_pairs):
            if rows == 0 or cols == 0:
                break
            item_def = self._catalog.get_item(top.item_id)
            rot: Rotation = top.rotation
            rot_cells = rotate_cells(item_def.cells, rot)
            h_item = max(c.row for c in rot_cells) + 1
            w_item = max(c.col for c in rot_cells) + 1

            # If predicted rotation orientation doesn't match OBB box orientation, check 90-deg swap.
            if (h_item, w_item) != (d.h_cells, d.w_cells) and (w_item, h_item) == (d.h_cells, d.w_cells):
                alt_rot: Rotation = 90 if rot in (0, 180) else 0
                alt_cells = rotate_cells(item_def.cells, alt_rot)
                if (max(c.row for c in alt_cells) + 1, max(c.col for c in alt_cells) + 1) == (d.h_cells, d.w_cells):
                    rot = alt_rot
                    rot_cells = alt_cells
                    h_item, w_item = d.h_cells, d.w_cells

            col_f = (d.cx - scaled_cal.board_grid.x) / cell_w - w_item / 2.0
            row_f = (d.cy - scaled_cal.board_grid.y) / cell_h - h_item / 2.0
            c0 = max(0, min(cols - w_item, round(col_f)))
            r0 = max(0, min(rows - h_item, round(row_f)))

            fit_origin: Coord | None = None
            fit_cells: tuple[Coord, ...] = ()
            for dr, dc in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
                rr0, cc0 = r0 + dr, c0 + dc
                if rr0 < 0 or cc0 < 0 or rr0 + h_item > rows or cc0 + w_item > cols:
                    continue
                cand = tuple(Coord(row=rr0 + c.row, col=cc0 + c.col) for c in rot_cells)
                if all(unlocked_mask[c.row][c.col] and c not in claimed for c in cand) and (
                    occupied_cells is None or any(c in occupied_cells for c in cand)
                ):
                    fit_origin = Coord(row=rr0, col=cc0)
                    fit_cells = cand
                    break

            if fit_origin is None:
                continue
            claimed.update(fit_cells)
            placed.append(
                PlacedItem(
                    instance_id=f"dino_{top.item_id}_{idx}",
                    item_id=top.item_id,
                    origin=fit_origin,
                    rotation=rot,
                )
            )

        storage_pairs.sort(key=lambda x: x[0])
        storage_ids = [iid for _x, _y, iid, _sc in storage_pairs]
        storage_detections = [
            {"x": x, "y": y, "item_id": iid, "score": round(sc, 3)}
            for x, y, iid, sc in storage_pairs
        ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        meta: dict[str, object] = {
            "elapsed_ms": elapsed_ms,
            "provider": self.active_provider,
            "board_count": len(placed),
            "storage_count": len(storage_ids),
            "board_ids": [p.item_id for p in placed],
            "storage_ids": list(storage_ids),
            "storage_detections": storage_detections,
            "scanned_storage": True,
        }
        return placed, storage_ids, meta
