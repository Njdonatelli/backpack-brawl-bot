"""Shop utility actions: weak-item purging, Banishing Stone, offer locking, and Crafting Hammer."""

from __future__ import annotations

import logging
import re
import time
from collections import Counter
from typing import Any

logger = logging.getLogger(__name__)

from backpack_brawl_bot.automation.board_geometry import (
    _banish_drop_xy,
    _board_candidate_targets,
    _button_center,
    _cell_center,
    _drag_offset_y,
    _find_empty_unlocked_cells,
    _item_row_span,
    _sell_drop_xy,
)
from backpack_brawl_bot.automation.storage_vision import (
    _is_dimmed_modal_open,
    is_crafting_hammer_ready,
)
from backpack_brawl_bot.models import Coord, GameState, PlacedItem, ScreenState
from backpack_brawl_bot.solver.board_ev import best_swap_for_offer
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.solver.hero_strategy import (
    build_relic_unique_score_text,
    relic_reroll_ev,
    score_hero_boon,
    score_hero_relic_or_unique,
)
from backpack_brawl_bot.solver.macro_director import MacroCandidate
from backpack_brawl_bot.state import TrackedItem
from backpack_brawl_bot.vision import CalibrationConfig
from backpack_brawl_bot.vision.tooltip import (
    ItemTooltip,
    capture_tooltip_frame,
    parse_tooltip_texts,
    sanitize_tooltip,
)

_BANISH_RARITY_RANK: dict[str, int] = {
    "mythic": 4,
    "legendary": 3,
    "epic": 2,
    "rare": 1,
    "uncommon": 0,
    "common": 0,
}

# Max Banishing Stone gold cost worth paying to permanently thin each rarity pool.
# Commons/Uncommons are skipped (0g) when rarity is known so cheap stones stay available
# for tighter Rare/Epic/Legendary/Mythic pools.
_BANISH_MAX_COST_BY_RARITY: dict[str, int] = {
    "mythic": 5,
    "legendary": 5,
    "epic": 3,
    "rare": 2,
    "uncommon": 0,
    "common": 0,
}


def banish_rarity_rank(rarity: str | None) -> int:
    """Return strategic banish priority rank (Mythic=4 .. Rare=1, Common/Uncommon=0)."""
    return _BANISH_RARITY_RANK.get((rarity or "").strip().lower(), 0)


def banish_max_cost_for_rarity(rarity: str | None) -> int:
    """Return the maximum Banishing Stone cost justified for thinning `rarity`'s pool."""
    return _BANISH_MAX_COST_BY_RARITY.get((rarity or "").strip().lower(), 0)


_BANISH_OVERLAY_OCR_RX = re.compile(
    r"\b(?:banish\w*|vortex|drag|destroy|remove|pool)\b",
    flags=re.IGNORECASE,
)


def _is_banish_overlay_open(
    before_frame: Any,
    cand_frame: Any,
    cal: CalibrationConfig,
    *,
    ocr_fn: Any = None,
    recognizer: Any = None,
) -> bool:
    """Fail-closed detector for whether the Banishing Stone vortex overlay is open.

    Returns True only on positive evidence over the board/overlay region:
    1. Significant board dimming relative to `before_frame`, or clean->dimmed scrim transition.
    2. Prominent purple/violet vortex pixels appearing in the board center vs `before_frame`.
    3. Screen classification leaving clean `SHOP` into a darkened overlay.
    4. OCR inside the overlay/board region matching Banish keywords.
    """
    if (
        cand_frame is None
        or getattr(cand_frame, "ndim", 0) != 3
        or getattr(cand_frame, "size", 0) == 0
    ):
        return False
    fh, fw = int(cand_frame.shape[0]), int(cand_frame.shape[1])
    if fh < 200 or fw < 100:
        return False

    import cv2
    import numpy as np

    scaled = cal.scale_to(fh, fw)
    bx0 = max(0, scaled.board_grid.x)
    by0 = max(0, scaled.board_grid.y)
    bx1 = min(fw, scaled.board_grid.x + scaled.board_grid.width)
    by1 = min(fh, scaled.board_grid.y + scaled.board_grid.height)
    if bx1 - bx0 < 20 or by1 - by0 < 20:
        return False

    cand_board = cand_frame[by0:by1, bx0:bx1]
    cand_mean = float(cand_board.mean())

    def _purple_frac(patch: Any) -> float:
        if patch is None or getattr(patch, "size", 0) == 0:
            return 0.0
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = (
            (hsv[:, :, 0] >= 120)
            & (hsv[:, :, 0] <= 165)
            & (hsv[:, :, 1] >= 65)
            & (hsv[:, :, 2] >= 45)
        )
        return float(np.mean(mask))

    bw = bx1 - bx0
    bh = by1 - by0
    vx0 = bx0 + int(bw * 0.18)
    vx1 = bx1 - int(bw * 0.18)
    vy0 = by0 + int(bh * 0.12)
    vy1 = by1 - int(bh * 0.12)
    cand_purple = _purple_frac(cand_frame[vy0:vy1, vx0:vx1])

    has_before = (
        before_frame is not None
        and getattr(before_frame, "ndim", 0) == 3
        and getattr(before_frame, "shape", None) == cand_frame.shape
    )
    if has_before:
        before_board = before_frame[by0:by1, bx0:bx1]
        before_mean = float(before_board.mean())
        if (
            before_mean >= 35.0
            and (before_mean - cand_mean) >= 16.0
            and cand_mean <= before_mean * 0.85
        ):
            return True
        if _is_dimmed_modal_open(cand_frame) and not _is_dimmed_modal_open(before_frame):
            return True
        before_purple = _purple_frac(before_frame[vy0:vy1, vx0:vx1])
        if cand_purple >= 0.12 and (cand_purple - before_purple) >= 0.08:
            return True
        classify_fn = getattr(recognizer, "classify_screen", None)
        if callable(classify_fn):
            try:
                before_scr, _ = classify_fn(before_frame)
                cand_scr, _ = classify_fn(cand_frame)
                if (
                    before_scr == ScreenState.SHOP
                    and cand_scr != ScreenState.SHOP
                    and (cand_mean <= before_mean - 10.0 or _is_dimmed_modal_open(cand_frame))
                ):
                    return True
            except (ValueError, TypeError, RuntimeError):
                pass
    else:
        if cand_purple >= 0.22:
            return True

    if ocr_fn is not None:
        oy0 = max(0, by0 - int(fh * 0.05))
        oy1 = min(fh, by1 + int(fh * 0.04))
        overlay_roi = cand_frame[oy0:oy1, bx0:bx1]
        if overlay_roi.size > 0:
            text = ""
            detect_boxes = getattr(ocr_fn, "detect_boxes", None)
            if callable(detect_boxes):
                try:
                    boxes = detect_boxes(overlay_roi)
                    text = " ".join(str(getattr(b, "text", "")) for b in boxes)
                except (ValueError, TypeError, RuntimeError):
                    text = ""
            elif callable(ocr_fn):
                try:
                    text = str(ocr_fn(overlay_roi) or "")
                except (ValueError, TypeError, RuntimeError):
                    text = ""
            if text and _BANISH_OVERLAY_OCR_RX.search(text):
                return True

    return False


def _say(
    owner: Any,
    tag: str,
    message: str,
    *,
    level: str | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Emit a live thought if the host action exposes `_think` (Opus R9b W3: never break control flow)."""
    fn = getattr(owner, "_think", None)
    if callable(fn):
        try:
            fn(tag, message, level=level, meta=meta)
        except (RuntimeError, ValueError, TypeError, OSError, KeyError, AttributeError) as exc:
            logger.debug("Ignoring telemetry _think error (%s): %s", tag, exc)


def _detect_reward_modal_slots_x(
    frame: Any,
    *,
    is_unique_modal: bool,
    cal: CalibrationConfig | None = None,
) -> tuple[float, ...]:
    """PM-068: Dynamically locate horizontal centers (x/w) of Unique/Relic sprites on the matte brown card.

    Handles narrow/asymmetric Unique sprites (e.g. Minecart + Tongs + Bird at 0.337/0.562/0.726w)
    where static 0.215/0.500/0.790 fractions miss the sprite bodies. When `cal` is provided,
    bounds the horizontal scan inside the height-locked playfield (`cal.board_grid.x..x+w`) so
    16:10 tablet wood borders never skew the matte-brown card background median.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return ()
    h, w = int(frame.shape[0]), int(frame.shape[1])
    if h < 400 or w < 200:
        return ()
    import cv2
    import numpy as np

    y0, y1 = int(h * 0.25), int(h * 0.40)
    if cal is not None:
        scaled = cal.scale_to(h, w)
        gx, gw = scaled.board_grid.x, scaled.board_grid.width
        x0 = max(0, gx + int(gw * 0.08))
        x1 = min(w, gx + int(gw * 0.92))
    else:
        gx, gw = 0, w
        x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return ()
    bg = np.median(roi.reshape(-1, 3), axis=0)
    bg_mean = float(bg.mean())
    # Real Backpack Brawl Relic/Unique card is uniform dark matte brown (~35-75 BGR mean).
    if not (20.0 <= bg_mean <= 95.0):
        return ()
    diff = np.linalg.norm(roi.astype(np.float32) - bg.astype(np.float32), axis=2)
    mask = (diff > 22.0).astype(np.uint8)
    k = max(5, int(15 * gw / 1080)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = int(h * gw * 0.0008)
    min_bw = int(gw * 0.035)
    min_bh = int(h * 0.022)
    blobs: list[tuple[int, float]] = []
    for idx in range(1, num):
        _bx, _by, bw, bh, area = stats[idx]
        if int(area) >= min_area and int(bw) >= min_bw and int(bh) >= min_bh:
            cx_frac = round(float(x0 + centroids[idx][0]) / float(w), 3)
            blobs.append((int(area), cx_frac))
    expected = 3 if is_unique_modal else 4
    if len(blobs) < 2 or len(blobs) > expected + 1:
        return ()
    if len(blobs) > expected:
        blobs.sort(key=lambda item: item[0], reverse=True)
        blobs = blobs[:expected]
    xs = sorted(cx for _area, cx in blobs)
    return tuple(xs)


_FORBIDDEN_RELIC_REROLL_RX = re.compile(
    r"[$€£]|\b(?:gem|gems|buy|unlock|watch|ad|ads|usd)\b",
    flags=re.IGNORECASE,
)


def _verify_relic_reroll_button(
    frame: Any,
    top_boxes: list[Any],
    reroll_btn: Any,
) -> tuple[bool, int, str]:
    """Fail-closed zero-gem check for a Relic modal Reroll button (explicit Free or verified 6g coin).

    Returns `(is_safe, cost_gold, reason)`:
    - Rejects any real-money / gem / ad text on the button or sibling boxes.
    - Accepts explicit word-boundary `free` (`cost_gold=0`) unless gem pixels are visible.
    - Accepts `6` gold coin reroll (`cost_gold=6`) ONLY on a live non-blank 3-channel frame with
      exact integer `6` (no other numbers), active saturated button pixels, zero blue/purple gem
      icon pixels, and positive warm gold-yellow coin badge pixels (`H in [16,36], S>=125, V>=155`).
    """
    if reroll_btn is None:
        return False, 0, "no_reroll_btn"

    btn_txt = str(getattr(reroll_btn, "text", "")).strip()
    if not btn_txt or "reroll" not in btn_txt.lower():
        return False, 0, "not_reroll_text"

    has_live_frame = (
        frame is not None
        and getattr(frame, "ndim", 0) == 3
        and getattr(frame, "size", 0) > 0
        and int(frame.shape[0]) >= 200
        and int(frame.shape[1]) >= 100
    )
    fh = int(frame.shape[0]) if has_live_frame else 2400
    fw = int(frame.shape[1]) if has_live_frame else 1080
    u = fh / 2400.0

    bx = int(getattr(reroll_btn, "x", 0))
    by = int(getattr(reroll_btn, "y", 0))
    bw = max(1, int(getattr(reroll_btn, "w", 1)))
    bh = max(1, int(getattr(reroll_btn, "h", 1)))
    bcx = float(getattr(reroll_btn, "cx", bx + bw / 2.0))
    bcy = float(getattr(reroll_btn, "cy", by + bh / 2.0))

    dx_lim = max(120.0, fw * 0.18)
    dy_lim = max(45.0, fh * 0.045)
    nearby = [
        b
        for b in top_boxes
        if abs(float(getattr(b, "cx", -1e9)) - bcx) <= dx_lim
        and abs(float(getattr(b, "cy", -1e9)) - bcy) <= dy_lim
    ]

    for nb in nearby:
        if _FORBIDDEN_RELIC_REROLL_RX.search(str(getattr(nb, "text", ""))):
            return False, 0, "forbidden_currency_text"

    coin_ref_area = max(256.0, (36.0 * u) ** 2)
    min_gem_px = max(10, int(0.05 * coin_ref_area))

    def _has_gem_pixels(patch: Any) -> bool:
        import cv2

        if patch.size == 0 or float(patch.std()) < 5.0:
            return False
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        gem_mask = (
            (hsv[:, :, 0] >= 95)
            & (hsv[:, :, 0] <= 155)
            & (hsv[:, :, 1] >= 85)
            & (hsv[:, :, 2] >= 85)
        )
        return int(gem_mask.sum()) >= min_gem_px or float(gem_mask.mean()) >= 0.025

    # 1. Explicit word-boundary "free" token on the button or a same-row sibling box (Opus R5 C1 + R9b W1).
    # Reject if any numeric price box also sits on the same row (e.g. a paid button near "Free" text).
    row_dy = max(36.0, fh * 0.035)
    same_row = [
        nb
        for nb in nearby
        if nb is reroll_btn or abs(float(getattr(nb, "cy", -1e9)) - bcy) <= row_dy
    ]
    row_nums: list[str] = []
    for nb in same_row:
        row_nums.extend(re.findall(r"\d+", str(getattr(nb, "text", ""))))
    has_free_token = any(
        re.search(r"(?:^|\b)free\b", str(getattr(nb, "text", "")).lower()) is not None
        for nb in same_row
    )
    if has_free_token and not row_nums:
        if has_live_frame:
            pad_x = max(20, int(48 * u))
            pad_y = max(12, int(24 * u))
            ux0_f = max(0, min(int(getattr(nb, "x", bx)) for nb in same_row) - pad_x)
            ux1_f = min(
                fw,
                max(
                    int(getattr(nb, "x", bx)) + max(1, int(getattr(nb, "w", bw)))
                    for nb in same_row
                )
                + pad_x,
            )
            uy0_f = max(0, min(int(getattr(nb, "y", by)) for nb in same_row) - pad_y)
            uy1_f = min(
                fh,
                max(
                    int(getattr(nb, "y", by)) + max(1, int(getattr(nb, "h", bh)))
                    for nb in same_row
                )
                + pad_y,
            )
            patch = frame[uy0_f:uy1_f, ux0_f:ux1_f]
            if _has_gem_pixels(patch):
                return False, 0, "gem_icon_on_free_button"
        return True, 0, "free"

    # 2. Paid 6-gold Relic reroll: require exact token "6" with no competing price digits.
    price_box = None
    all_nums: list[str] = re.findall(r"\d+", btn_txt)
    if all_nums == ["6"]:
        price_box = reroll_btn
    else:
        for nb in same_row:
            if nb is reroll_btn:
                continue
            nb_nums = re.findall(r"\d+", str(getattr(nb, "text", "")))
            if not nb_nums:
                continue
            all_nums.extend(nb_nums)
            if nb_nums == ["6"] and price_box is None:
                price_box = nb

    if price_box is None or not all_nums or any(tok != "6" for tok in all_nums):
        return False, 0, "no_exact_6g_price"

    # Visual HSV verification is mandatory for any paid reroll (fail closed on missing/blank frames).
    if not has_live_frame:
        return False, 0, "no_frame_for_coin_check"

    import cv2

    px = int(getattr(price_box, "x", bx))
    py = int(getattr(price_box, "y", by))
    pw = max(1, int(getattr(price_box, "w", bw)))
    ph = max(1, int(getattr(price_box, "h", bh)))

    # Button-wide patch (covers both "Reroll" and "6" + icon) for saturation & gem veto.
    btn_pad_x = max(24, int(52 * u))
    btn_pad_y = max(12, int(24 * u))
    ux0 = max(0, min(bx, px) - btn_pad_x)
    ux1 = min(fw, max(bx + bw, px + pw) + btn_pad_x)
    uy0 = max(0, min(by, py) - btn_pad_y)
    uy1 = min(fh, max(by + bh, py + ph) + btn_pad_y)
    btn_patch = frame[uy0:uy1, ux0:ux1]
    if btn_patch.size == 0 or float(btn_patch.std()) < 5.0:
        return False, 0, "blank_patch_fail_closed"

    btn_hsv = cv2.cvtColor(btn_patch, cv2.COLOR_BGR2HSV)
    if _has_gem_pixels(btn_patch):
        return False, 0, "gem_icon_detected"
    if float(btn_hsv[:, :, 1].mean()) < 35.0:
        return False, 0, "button_disabled_grey"

    # Coin-badge patch centered on the "6" price box (extended left/right for the gold coin sprite).
    coin_x0 = max(0, px - max(28, int(68 * u)))
    coin_x1 = min(fw, px + pw + max(16, int(36 * u)))
    coin_y0 = max(0, py - max(14, int(28 * u)))
    coin_y1 = min(fh, py + ph + max(14, int(28 * u)))
    coin_patch = frame[coin_y0:coin_y1, coin_x0:coin_x1]
    if coin_patch.size == 0 or float(coin_patch.std()) < 5.0:
        return False, 0, "blank_coin_patch_fail_closed"
    if _has_gem_pixels(coin_patch):
        return False, 0, "gem_icon_on_price_badge"

    coin_hsv = cv2.cvtColor(coin_patch, cv2.COLOR_BGR2HSV)
    gold_mask = (
        (coin_hsv[:, :, 0] >= 16)
        & (coin_hsv[:, :, 0] <= 36)
        & (coin_hsv[:, :, 1] >= 125)
        & (coin_hsv[:, :, 2] >= 155)
    )
    gold_px = int(gold_mask.sum())
    min_gold_px = max(15, int(0.14 * coin_ref_area))
    if gold_px < min_gold_px:
        return False, 0, "missing_gold_coin_badge"

    # Require a coherent gold coin cluster (rejects scattered yellow noise across a wide box).
    num_cc, _labels, stats, _ = cv2.connectedComponentsWithStats(
        gold_mask.astype("uint8"), connectivity=8
    )
    largest_blob = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_cc)), default=0)
    if largest_blob < max(12, int(0.08 * coin_ref_area)):
        return False, 0, "fragmented_gold_noise"

    return True, 6, "verified_6g_coin_badge"


def _detect_and_verify_relic_reroll_button(
    frame: Any,
    top_boxes: list[Any],
    detect_boxes: Any,
    *,
    cal: CalibrationConfig | None = None,
) -> tuple[bool, int, str, tuple[int, int] | None]:
    """Detect and fail-closed verify the Relic modal Reroll button (text OR live golden 6g icon).

    In live Backpack Brawl, the Relic modal Reroll control is a textless golden square button
    with white recycle arrows and a small gold coin badge `"6"` anchored at the top-right corner
    of the `"Choose a Relic"` card (around `play_x + 0.86..0.99*play_w`, aligned with header `cy`).
    Full-frame OCR omits the small `"6"`, so we verify pixels in that height-locked ROI first
    (zero extra OCR on non-matching/blank frames) and run cropped ROI OCR only when a golden
    recycle-arrow button with zero gem pixels is present.
    """
    # Path A: Text-labeled Reroll button (e.g. "Free Reroll" or "Reroll 6"); iterate all candidates
    # so a subtitle or description containing "reroll" above the real button never hides it.
    last_reason = "no_reroll_btn"
    for cand in top_boxes:
        cand_txt = str(getattr(cand, "text", "")).strip()
        if not cand_txt or len(cand_txt) > 32 or "reroll" not in cand_txt.lower():
            continue
        ok, cost, reason = _verify_relic_reroll_button(frame, top_boxes, cand)
        if ok:
            return True, cost, reason, (int(getattr(cand, "cx", 0)), int(getattr(cand, "cy", 0)))
        last_reason = reason

    # Path B: Real live icon-only golden 6g Relic Reroll button at top-right of the Relic card.
    if (
        frame is None
        or detect_boxes is None
        or getattr(frame, "ndim", 0) != 3
        or getattr(frame, "size", 0) == 0
    ):
        return False, 0, last_reason, None

    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if fh < 200 or fw < 100:
        return False, 0, last_reason, None

    import cv2
    import numpy as np

    if cal is not None:
        scaled = cal.scale_to(fh, fw)
        play_x = int(scaled.board_grid.x)
        play_w = max(1, int(scaled.board_grid.width))
    else:
        play_x, play_w = 0, fw

    header_box = next(
        (b for b in top_boxes if "relic" in str(getattr(b, "text", "")).lower()),
        None,
    )
    header_cy = float(getattr(header_box, "cy", fh * 0.191)) if header_box is not None else fh * 0.191

    rx0 = max(0, play_x + int(play_w * 0.84))
    rx1 = min(fw, play_x + int(play_w * 1.00))
    ry0 = max(0, int(header_cy - fh * 0.025))
    ry1 = min(fh, int(header_cy + fh * 0.068))
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return False, 0, last_reason, None

    roi = frame[ry0:ry1, rx0:rx1]
    if roi.size == 0 or float(roi.std()) < 8.0:
        return False, 0, last_reason, None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gem_mask = (
        (hsv[:, :, 0] >= 95)
        & (hsv[:, :, 0] <= 155)
        & (hsv[:, :, 1] >= 85)
        & (hsv[:, :, 2] >= 85)
    )
    u = fh / 2400.0
    min_gem_px = max(8, int(0.04 * max(256.0, (36.0 * u) ** 2)))
    if int(gem_mask.sum()) >= min_gem_px or float(gem_mask.mean()) >= 0.015:
        return False, 0, "gem_icon_detected", None

    if float(hsv[:, :, 1].mean()) < 45.0:
        return False, 0, "icon_button_disabled_grey", None

    # Measured across 33/33 real live Relic modals: gold_frac=0.279..0.291, white_frac=0.028..0.029.
    gold_mask = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 36)
        & (hsv[:, :, 1] >= 120)
        & (hsv[:, :, 2] >= 150)
    )
    gold_frac = float(gold_mask.mean())
    if gold_frac < 0.16:
        return False, 0, last_reason, None

    white_mask = (hsv[:, :, 1] <= 65) & (hsv[:, :, 2] >= 205)
    if float(white_mask.mean()) < 0.012:
        return False, 0, "missing_reroll_arrows_icon", None

    num_cc, _labels, stats, _ = cv2.connectedComponentsWithStats(
        gold_mask.astype("uint8"), connectivity=8
    )
    largest_blob = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_cc)), default=0)
    if largest_blob < max(40, int(0.10 * roi.shape[0] * roi.shape[1])):
        return False, 0, "fragmented_gold_icon", None

    try:
        roi_boxes = detect_boxes(roi, offset_xy=(rx0, ry0))
    except TypeError:
        roi_boxes = detect_boxes(roi)

    roi_nums: list[str] = []
    six_box = None
    for rb in roi_boxes or ():
        rtxt = str(getattr(rb, "text", "")).strip()
        if not rtxt:
            continue
        if _FORBIDDEN_RELIC_REROLL_RX.search(rtxt):
            return False, 0, "forbidden_currency_text", None
        nums = re.findall(r"\d+", rtxt)
        if nums:
            roi_nums.extend(nums)
            if nums == ["6"] and six_box is None:
                six_box = rb

    if six_box is None or roi_nums != ["6"]:
        return False, 0, "no_exact_6g_icon_price", None

    # Confirm the gold coin badge around the "6" digit itself has gold pixels and zero gem pixels.
    sx = int(getattr(six_box, "x", rx0))
    sy = int(getattr(six_box, "y", ry0))
    sw = max(1, int(getattr(six_box, "w", 1)))
    sh = max(1, int(getattr(six_box, "h", 1)))
    # If a stub OCR ignored offset_xy, shift local ROI coordinates into full-frame coordinates.
    if sx < rx0 and sy < ry0:
        sx += rx0
        sy += ry0
    pad_c = max(6, int(14 * u))
    coin_sub = frame[
        max(0, sy - pad_c) : min(fh, sy + sh + pad_c),
        max(0, sx - pad_c) : min(fw, sx + sw + pad_c),
    ]
    if coin_sub.size == 0 or float(coin_sub.std()) < 5.0:
        return False, 0, "blank_icon_coin_badge", None
    coin_hsv = cv2.cvtColor(coin_sub, cv2.COLOR_BGR2HSV)
    coin_gem = (
        (coin_hsv[:, :, 0] >= 95)
        & (coin_hsv[:, :, 0] <= 155)
        & (coin_hsv[:, :, 1] >= 85)
        & (coin_hsv[:, :, 2] >= 85)
    )
    if float(coin_gem.mean()) >= 0.015:
        return False, 0, "gem_icon_on_price_badge", None
    coin_gold = (
        (coin_hsv[:, :, 0] >= 14)
        & (coin_hsv[:, :, 0] <= 36)
        & (coin_hsv[:, :, 1] >= 100)
        & (coin_hsv[:, :, 2] >= 130)
    )
    if float(coin_gold.mean()) < 0.12:
        return False, 0, "missing_gold_coin_badge", None

    ys_g, xs_g = np.nonzero(gold_mask)
    btn_cx = rx0 + round(float(xs_g.mean()))
    btn_cy = ry0 + round(float(ys_g.mean()))
    return True, 6, "verified_6g_icon_badge", (btn_cx, btn_cy)


# Raw base minerals/ores Dorf mines/spawns in surplus. Kept strictly separate from forged/smelted
# gear (bars, pickaxes, forge hammers, armor, gems/crystals) which must remain protected.
_DORF_RAW_MINERALS = frozenset(
    {
        "iron_ore",
        "adamantite_ore",
        "gold_ore",
        "lumps_of_coal",
        "lava_rock",
        "rock",
        "pebble",
        "coal",
    }
)


class ShopOpsMixin:
    """Mixin supplying weak-cell selling, Banishing Stone, offer locking, and Crafting Hammer."""

    def _handle_preturn_relic_or_boon(
        self,
        last_frame: Any,
        current_state: GameState,
        cal: CalibrationConfig,
        weapons_bought: int,
        executed_ops: list[dict[str, Any]],
        recognize_fn: Any,
    ) -> tuple[Any, GameState, int]:
        """Handle in-shop Boon / Relic / Unique choice modal before starting normal shopping."""
        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        if last_frame is None or detect_boxes is None:
            return last_frame, current_state, weapons_bought

        fh_top = int(last_frame.shape[0] * 0.5)
        fw_f, fh_f = int(last_frame.shape[1]), int(last_frame.shape[0])
        top_boxes = detect_boxes(last_frame[:fh_top, :])
        top_joined = " ".join(b.text.lower() for b in top_boxes)

        # Positive evidence that the Relic modal is no longer on screen (e.g. normal shop turn
        # after a late drag dismiss) clears the open-modal reroll guard; blank OCR frames do not.
        if top_boxes and "relic" not in top_joined:
            self._relic_modal_rerolled_open = None

        if "relic" in top_joined or "unique" in top_joined:
            is_unique_modal = "unique" in top_joined
            modal_kind = "Unique" if is_unique_modal else "Relic"
            _say(
                self,
                "THINK",
                f"Detected {modal_kind} choice modal — inspecting all options before picking",
                meta={"modal": modal_kind.lower()},
            )
            # PM-068: Prefer dynamically detected sprite centers on the matte brown card so
            # narrow/asymmetric Uniques never miss tooltips or drags; anchor static fallbacks
            # to the height-locked playfield (`cal.board_grid.x + frac * width`) for 16:10 tablets.
            scaled_modal_cal = cal.scale_to(fh_f, fw_f)
            play_x = float(scaled_modal_cal.board_grid.x)
            play_w = float(scaled_modal_cal.board_grid.width)
            raw_defaults = (0.215, 0.500, 0.790) if is_unique_modal else (0.255, 0.422, 0.588, 0.756)
            default_slots = tuple(
                round((play_x + f * play_w) / float(fw_f), 4) for f in raw_defaults
            )
            detected_slots = _detect_reward_modal_slots_x(
                last_frame, is_unique_modal=is_unique_modal, cal=scaled_modal_cal
            )
            inspect_slots = detected_slots if detected_slots else default_slots
            icon_y = int(fh_f * (0.325 if is_unique_modal else 0.323))
            dismiss_xy = (int(fw_f * 0.05), int(fh_f * 0.22))

            text_by_x: dict[float, str] = {}

            def _inspect_modal_choices() -> list[tuple[float, float, str]]:
                """Identify each Relic/Unique icon via DINOv2 first, tapping only uncertain slots."""
                scored_choices: list[tuple[float, float, str]] = []
                text_by_x.clear()
                if self._settle_delay_s <= 0:
                    return scored_choices

                dinov2_modal_hits: dict[float, tuple[str, float]] = {}
                dino_matcher = getattr(self, "_dinov2_matcher", None)
                if (
                    dino_matcher is not None
                    and last_frame is not None
                    and hasattr(dino_matcher, "identify_reward_modal_slots")
                ):
                    try:
                        dinov2_modal_hits = dino_matcher.identify_reward_modal_slots(
                            last_frame,
                            inspect_slots,
                            is_unique_modal=is_unique_modal,
                            hero=self._hero,
                            icon_y_frac=(0.325 if is_unique_modal else 0.323),
                            cal=scaled_modal_cal,
                        )
                    except (OSError, RuntimeError, ValueError, IndexError, TypeError, AttributeError):
                        dinov2_modal_hits = {}

                for slot_i, xf in enumerate(inspect_slots, start=1):
                    dino_hit = dinov2_modal_hits.get(float(xf))
                    if dino_hit is not None:
                        hit_id, hit_conf = dino_hit
                        cat_item = self._catalog.items.get(hit_id)
                        name_clean = (
                            cat_item.name.strip()
                            if cat_item is not None and cat_item.name
                            else hit_id.replace("_s_", "'s ").replace("_", " ").title()
                        )
                        full_txt = build_relic_unique_score_text(hit_id, display_name=name_clean)
                        boon_sc = score_hero_relic_or_unique(self._hero, full_txt)
                        _say(
                            self,
                            "INSPECT",
                            (
                                f"DINOv2 matched {modal_kind} #{slot_i}: {name_clean} "
                                f"({hit_conf:.2f}) -> hero score {boon_sc:+.1f} (0 taps)"
                            ),
                            meta={
                                "modal": modal_kind.lower(),
                                "slot": slot_i,
                                "name": name_clean,
                                "item_id": hit_id,
                                "score": round(boon_sc, 2),
                                "conf": round(hit_conf, 3),
                                "source": "dinov2",
                            },
                        )
                        scored_choices.append((round(boon_sc, 2), xf, name_clean))
                        text_by_x[xf] = full_txt
                        continue

                    tx = int(fw_f * xf)
                    _say(
                        self,
                        "INSPECT",
                        f"Clicking {modal_kind} #{slot_i}/{len(inspect_slots)} @({tx},{icon_y}) to read tooltip",
                        meta={"modal": modal_kind.lower(), "slot": slot_i, "xy": [tx, icon_y]},
                    )
                    baseline_m = (
                        self._controller.screencap()
                        if type(self._controller).__name__ != "DryRunController"
                        else last_frame
                    )
                    self._controller.click(tx, icon_y)
                    tip_frame, modal_visible = capture_tooltip_frame(
                        self._controller,
                        baseline_m,
                        sleep_fn=self._sleep,
                    )
                    full_txt = ""
                    if modal_visible:
                        th, tw = int(tip_frame.shape[0]), int(tip_frame.shape[1])
                        tip_crop = tip_frame[int(th * 0.36) : int(th * 0.86), int(tw * 0.06) : int(tw * 0.94)]
                        tip_boxes = detect_boxes(tip_crop)
                        tip_texts = [b.text for b in tip_boxes]
                        tip = parse_tooltip_texts(tip_texts)
                        full_txt = " ".join(tip_texts)
                        boon_sc = score_hero_relic_or_unique(self._hero, full_txt) if full_txt else 0.0
                        # Bonus when the inspected tooltip resolves to a known hero-aligned catalog item.
                        name_clean = tip.name.strip() if tip.name and tip.name.lower() != "unknown" else ""
                        if name_clean and self._hero.lower() in full_txt.lower():
                            boon_sc += 2.0
                    else:
                        name_clean = ""
                        boon_sc = 0.0
                    # Always dismiss after every inspect tap so a late tooltip never lingers onto the next slot.
                    self._controller.click(*dismiss_xy)
                    self._sleep(0.30)
                    _say(
                        self,
                        "INSPECT",
                        f"Observed {modal_kind} #{slot_i}: {name_clean or 'unreadable'} -> hero score {boon_sc:+.1f}",
                        meta={
                            "modal": modal_kind.lower(),
                            "slot": slot_i,
                            "name": name_clean or "unknown",
                            "score": round(boon_sc, 2),
                        },
                    )
                    if modal_visible and (name_clean or full_txt):
                        scored_choices.append((round(boon_sc, 2), xf, name_clean))
                        text_by_x[xf] = full_txt or name_clean
                        if (
                            name_clean
                            and self._settle_delay_s > 0
                            and type(self._controller).__name__ != "DryRunController"
                        ):
                            try:
                                from backpack_brawl_bot.models.collection_registry import (
                                    extract_level_from_texts,
                                    get_collection_registry,
                                )

                                reg_res = get_collection_registry().register_observed_item(
                                    name_clean,
                                    catalog=self._catalog,
                                    level=extract_level_from_texts(full_txt),
                                    hero_hint=self._hero,
                                    source=f"{modal_kind.lower()}_modal",
                                )
                                if reg_res.was_new:
                                    _say(
                                        self,
                                        "DB",
                                        f"Registered newly unlocked {reg_res.kind}: {reg_res.item_name} ({reg_res.item_id})",
                                        meta={"item_id": reg_res.item_id, "kind": reg_res.kind},
                                    )
                            except Exception as exc:  # noqa: BLE001
                                _say(self, "DB", f"Unlock registration skipped: {exc}", level="muted")
                scored_choices.sort(key=lambda item: item[0], reverse=True)
                return scored_choices

            inspected = _inspect_modal_choices()

            # Evaluate inspected Relic offerings BEFORE deciding whether to reroll once (never blind-reroll
            # on blank "Choose a Relic" header text, and never click gem-priced buttons).
            # Opus R9b W1 + hypergeometric EV: re-scan top_boxes fresh right before checking the Reroll
            # button (supporting both text-labeled Free/6g buttons AND the live golden 6g icon button),
            # and enforce a match+round-scoped 1-reroll cap across re-entries in the same turn.
            rerolled_keys: set[tuple[int, int]] = getattr(self, "_relic_rerolled_keys", set())
            if not hasattr(self, "_relic_rerolled_keys"):
                self._relic_rerolled_keys = rerolled_keys
            tracker_id = id(self._tracker)
            tracker_round = (
                getattr(self._tracker, "round_num", None)
                if self._tracker is not None
                else None
            )
            raw_round = (
                current_state.round_num
                if current_state.round_num is not None
                else tracker_round
            )
            rr_round = int(raw_round) if raw_round is not None else -1
            rr_key: tuple[int, int] = (tracker_id, rr_round)
            open_reroll: int | None = getattr(self, "_relic_modal_rerolled_open", None)
            already_rerolled = rr_key in rerolled_keys or open_reroll == tracker_id
            if self._settle_delay_s > 0 and not is_unique_modal and not already_rerolled:
                fresh_rr_frame = (
                    self._controller.screencap()
                    if type(self._controller).__name__ != "DryRunController"
                    else last_frame
                )
                rr_scan_h = min(fh_f, int(fh_f * 0.55))
                if fresh_rr_frame is not None and hasattr(fresh_rr_frame, "shape"):
                    last_frame = fresh_rr_frame
                    top_boxes = detect_boxes(last_frame[:rr_scan_h, :])
                    top_joined = " ".join(b.text.lower() for b in top_boxes)
                best_inspected_score = (
                    inspected[0][0] if inspected else score_hero_relic_or_unique(self._hero, top_joined)
                )
                btn_safe, rr_cost, rr_reason, rr_xy = _detect_and_verify_relic_reroll_button(
                    last_frame, top_boxes, detect_boxes, cal=scaled_modal_cal
                )
                if btn_safe and rr_xy is not None and len(inspected) >= 2:
                    acct_relics_live = None
                    if self._settle_delay_s > 0 and type(self._controller).__name__ != "DryRunController":
                        try:
                            from backpack_brawl_bot.synergy_engine import (
                                load_account_unlocked_relics,
                            )

                            acct_relics_live = load_account_unlocked_relics()
                        except Exception:  # noqa: BLE001
                            acct_relics_live = None
                    rr_ev = relic_reroll_ev(
                        self._hero,
                        best_inspected_score,
                        offered_relic_ids=[nm for _sc, _xf, nm in inspected if nm],
                        reroll_cost_gold=rr_cost,
                        gold_available=current_state.gold,
                        unlocked_relics=acct_relics_live,
                    )
                    if rr_ev.should_reroll:
                        rerolled_keys.add(rr_key)
                        self._relic_modal_rerolled_open = tracker_id
                        cost_lbl = "free" if rr_cost == 0 else f"{rr_cost}g coin"
                        _say(
                            self,
                            "REROLL",
                            (
                                f"Rerolling Relics ({cost_lbl}, best={best_inspected_score:+.1f}, "
                                f"P(better)={rr_ev.p_better * 100:.0f}%, E[max4]={rr_ev.expected_max:+.1f}, "
                                f"net_ev={rr_ev.net_ev:+.1f})"
                            ),
                            meta={
                                "prev_score": round(best_inspected_score, 2),
                                "cost_gold": rr_cost,
                                "p_better": rr_ev.p_better,
                                "expected_max": rr_ev.expected_max,
                                "expected_gain": rr_ev.expected_gain,
                                "net_ev": rr_ev.net_ev,
                                "reason": rr_reason,
                            },
                        )
                        self._controller.click(int(rr_xy[0]), int(rr_xy[1]))
                        executed_ops.append(
                            {
                                "kind": "reroll_relic",
                                "prev_score": round(best_inspected_score, 2),
                                "cost_gold": rr_cost,
                                "p_better": rr_ev.p_better,
                                "expected_max": rr_ev.expected_max,
                                "expected_gain": rr_ev.expected_gain,
                                "net_ev": rr_ev.net_ev,
                                "reason": rr_reason,
                            }
                        )
                        if rr_cost > 0:
                            if current_state.gold is not None:
                                current_state = current_state.model_copy(
                                    update={"gold": max(0, int(current_state.gold) - rr_cost)}
                                )
                            if self._tracker is not None and self._tracker.gold is not None:
                                self._tracker.gold = max(0, int(self._tracker.gold) - rr_cost)
                        self._sleep(0.75)
                        last_frame = self._controller.screencap()
                        top_boxes = detect_boxes(last_frame[:fh_top, :])
                        top_joined = " ".join(b.text.lower() for b in top_boxes)
                        refreshed_slots = _detect_reward_modal_slots_x(
                            last_frame, is_unique_modal=is_unique_modal, cal=scaled_modal_cal
                        )
                        if refreshed_slots:
                            inspect_slots = refreshed_slots
                        inspected = _inspect_modal_choices()
                    else:
                        _say(
                            self,
                            "THINK",
                            (
                                f"Keeping current Relics (best={best_inspected_score:+.1f}, "
                                f"reroll={rr_cost}g, P(better)={rr_ev.p_better * 100:.0f}%, "
                                f"E[max4]={rr_ev.expected_max:+.1f}, net_ev={rr_ev.net_ev:+.1f})"
                            ),
                            meta={
                                "prev_score": round(best_inspected_score, 2),
                                "cost_gold": rr_cost,
                                "p_better": rr_ev.p_better,
                                "expected_max": rr_ev.expected_max,
                                "net_ev": rr_ev.net_ev,
                            },
                        )

            chosen_name_by_x: dict[float, str] = {xf: nm for _sc, xf, nm in inspected if nm}
            ordered_x: list[float] = self._apply_macro_choice_to_relics(
                is_unique_modal=is_unique_modal,
                inspected=inspected,
                text_by_x=text_by_x,
                current_state=current_state,
            )
            # Opus R9b W4 + PM-068: Keep fallback slots strictly per-modal-kind (preferring
            # dynamically detected sprite centers ordered center-first) and cap retries to 4.
            if inspect_slots != default_slots:
                fallback_x = tuple(sorted(inspect_slots, key=lambda xf: abs(xf - 0.50)))
            else:
                fallback_x = (
                    (0.500, 0.790, 0.215)
                    if is_unique_modal
                    else (0.756, 0.422, 0.255, 0.588)
                )
            for xf in fallback_x:
                if xf not in ordered_x:
                    ordered_x.append(xf)

            # PM-016: Always retry the top-scored Relic/Unique to Storage (center, then left slot)
            # before ever falling back to lower-ranked slots when the board lacks a fit pocket.
            drag_attempts: list[tuple[float, bool, int]] = []
            if ordered_x:
                drag_attempts.append((ordered_x[0], True, 0))
                drag_attempts.append((ordered_x[0], False, 0))
                drag_attempts.append((ordered_x[0], False, 1))
                for xf in ordered_x[1:3]:
                    drag_attempts.append((xf, False, 0))

            scaled_storage_slots = scaled_modal_cal.storage_slots
            for x_frac, prefer_board, storage_try in drag_attempts:
                occ_r = (
                    self._recognizer.detect_occupied_cells(
                        last_frame, current_state.grid.unlocked_mask
                    )
                    if hasattr(self._recognizer, "detect_occupied_cells")
                    else set()
                )
                empty_r = _find_empty_unlocked_cells(current_state.grid.unlocked_mask, occ_r)
                use_board = prefer_board and bool(empty_r)
                if use_board:
                    dx_r, dy_r = _board_candidate_targets(
                        cal,
                        current_state.grid.unlocked_mask,
                        empty_r,
                        is_2x2=False,
                        is_1x1=True,
                    )[0]
                    drop_x, drop_y = dx_r, min(fh_f - 110, dy_r + _drag_offset_y(cal, 1))
                elif scaled_storage_slots:
                    s_idx = (
                        len(scaled_storage_slots) // 2
                        if storage_try == 0
                        else 0
                    )
                    drop_x, drop_y = scaled_storage_slots[s_idx].center()
                else:
                    drop_x = int(fw_f * (0.50 if storage_try == 0 else 0.28))
                    drop_y = int(fh_f * 0.92)
                picked_label = chosen_name_by_x.get(x_frac, "")
                dest_lbl = "board" if use_board else "Storage"
                _say(
                    self,
                    "REWARD",
                    f"Dragging {modal_kind} '{picked_label or f'slot@{x_frac:.2f}'}' to {dest_lbl} @({drop_x},{drop_y})",
                    meta={"modal": modal_kind.lower(), "name": picked_label or None, "dest": dest_lbl},
                )
                self._controller.drag(
                    int(fw_f * x_frac), icon_y, drop_x, drop_y, duration_ms=300
                )
                op_entry: dict[str, Any] = {"kind": "choose_relic", "x_frac": x_frac}
                if picked_label:
                    op_entry["relic_name"] = picked_label
                if inspected:
                    op_entry["candidates"] = [
                        {"name": nm or f"slot@{xf:.2f}", "score": sc} for sc, xf, nm in inspected
                    ]
                executed_ops.append(op_entry)
                if self._settle_delay_s > 0:
                    self._sleep(0.55)
                last_frame = self._controller.screencap()
                chk_boxes = detect_boxes(last_frame[:fh_top, :])
                chk_joined = " ".join(b.text.lower() for b in chk_boxes)
                # Verify the Relic/Unique modal header actually disappeared. Never treat
                # `"fight" in chk_joined` as confirmation: Shop's top-right Fight! button stays
                # visible while "Choose a Unique" / "Choose a Relic" is still open.
                if "relic" not in chk_joined and "unique" not in chk_joined:
                    if not is_unique_modal and chk_boxes:
                        self._relic_modal_rerolled_open = None
                    _say(
                        self,
                        "REWARD",
                        f"Confirmed {modal_kind} picked: {picked_label or f'slot@{x_frac:.2f}'}",
                        level="ok",
                        meta={"modal": modal_kind.lower(), "name": picked_label or None},
                    )
                    if self._tracker is not None:
                        rec_id = (
                            picked_label.lower().replace(" ", "_")
                            if picked_label
                            else f"relic_r{current_state.round_num or 1}"
                        )
                        self._tracker.record_relic(rec_id)
                    refreshed = recognize_fn(self._recognizer, last_frame)
                    # PM-065 + PM-070: Count actionable priced offers (cost & drag_xy present),
                    # and re-poll once when < 5 so staggered 5th offers (e.g. top-right bags)
                    # finish sliding in after Relic/Unique dismiss.
                    ref_priced = sum(
                        1
                        for o in refreshed.shop_offers
                        if o.cost is not None and o.drag_xy is not None
                    )
                    if (
                        self._settle_delay_s > 0
                        and type(self._controller).__name__ != "DryRunController"
                        and ref_priced < 5
                    ):
                        # Wait for SwiftShader shop coin price badges to slide in after modal dismiss.
                        self._sleep(1.0 if ref_priced < 2 else 0.7)
                        retry_frame = self._controller.screencap()
                        if retry_frame is not None:
                            retry_ref = recognize_fn(self._recognizer, retry_frame)
                            retry_priced = sum(
                                1
                                for o in retry_ref.shop_offers
                                if o.cost is not None and o.drag_xy is not None
                            )
                            if retry_ref.screen == ScreenState.SHOP and retry_priced >= ref_priced:
                                last_frame = retry_frame
                                refreshed = retry_ref
                                ref_priced = retry_priced
                        if ref_priced < 2:
                            logger.warning(
                                "Post-%s shop settle still found only %d priced offer(s)",
                                modal_kind,
                                ref_priced,
                            )
                    if refreshed.screen == ScreenState.SHOP:
                        if self._tracker is not None:
                            current_state, weapons_bought = self._reconcile_tracker_state(
                                refreshed, last_frame
                            )
                        else:
                            current_state = refreshed
                    break
            return last_frame, current_state, weapons_bought

        if any("boon" in b.text.lower() or b.text.strip().lower() == "choose" for b in top_boxes):
            choose_btns = sorted(
                (b for b in top_boxes if b.text.strip().lower() == "choose"),
                key=lambda b: b.cx,
            )
            if choose_btns:
                best_btn = choose_btns[0]
                best_bscore = float("-inf")
                best_bidx = 1
                boon_texts: list[str] = []
                for idx_c, btn_c in enumerate(choose_btns):
                    col_x1 = int(fw_f * (idx_c / max(1, len(choose_btns))))
                    col_x2 = int(fw_f * ((idx_c + 1) / max(1, len(choose_btns))))
                    # Bound vertically to the Boon card itself (above Choose) so HUD text like
                    # "Gold 16" underneath center Boon #2 never leaks a phantom +3.0 "gold" bias.
                    card_y1 = max(0, int(btn_c.cy - fh_f * 0.22))
                    card_y2 = int(btn_c.cy - 4)
                    col_txt = " ".join(
                        b.text
                        for b in top_boxes
                        if col_x1 <= b.cx <= col_x2 and card_y1 <= b.cy <= card_y2
                    )
                    if not col_txt.strip():
                        col_txt = " ".join(b.text for b in top_boxes if col_x1 <= b.cx <= col_x2)
                    boon_texts.append(col_txt)
                    sc = score_hero_boon(self._hero, col_txt)
                    _say(
                        self,
                        "INSPECT",
                        f"Observed Boon #{idx_c + 1}: '{col_txt[:60]}' -> score {sc:+.1f}",
                        meta={"boon_slot": idx_c + 1, "score": round(sc, 2)},
                    )
                    if sc > best_bscore:
                        best_bscore = sc
                        best_btn = btn_c
                        best_bidx = idx_c + 1
                macro_boon_idx = self._apply_macro_choice_to_boons(boon_texts, current_state)
                if macro_boon_idx is not None and 0 <= macro_boon_idx < len(choose_btns):
                    best_btn = choose_btns[macro_boon_idx]
                    best_bidx = macro_boon_idx + 1
                _say(
                    self,
                    "REWARD",
                    f"Choosing Boon #{best_bidx} (best score {best_bscore:+.1f}) @({best_btn.cx},{best_btn.cy})",
                    level="ok",
                    meta={"boon_slot": best_bidx, "score": round(best_bscore, 2)},
                )
                self._controller.click(best_btn.cx, best_btn.cy)
                executed_ops.append({"kind": "choose_boon"})
                if self._tracker is not None:
                    self._tracker.record_boon(f"boon_r{current_state.round_num or 1}")
                if self._settle_delay_s > 0:
                    self._sleep(1.1)
                last_frame = self._controller.screencap()
                # PM-055 + Opus R9b C2: SwiftShader occasionally drops a single tap on the
                # "Choose a Boon" button, leaving the modal blocking Shop for ~60s. Require
                # POSITIVE evidence that the exact same Boon modal is still open ("boon" present,
                # same Choose button count, and every Choose button within +-25px of its pre-click x),
                # with gem/buy tokens kept as an extra veto (never as sole permission).
                if (
                    self._settle_delay_s > 0
                    and last_frame is not None
                    and hasattr(last_frame, "shape")
                    and len(last_frame.shape) >= 2
                ):
                    post_top_boxes = detect_boxes(last_frame[: int(last_frame.shape[0] * 0.5), :])
                    post_joined = " ".join(b.text.lower() for b in post_top_boxes)
                    still_choose = sorted(
                        (b for b in post_top_boxes if b.text.strip().lower() == "choose"),
                        key=lambda b: b.cx,
                    )
                    same_boon_modal = (
                        "boon" in post_joined
                        and len(still_choose) == len(choose_btns)
                        and all(
                            abs(int(a.cx) - int(b.cx)) <= 25
                            for a, b in zip(still_choose, choose_btns, strict=True)
                        )
                    )
                    if (
                        same_boon_modal
                        and not any(k in post_joined for k in ("buy", "gem", "unlock", "$"))
                    ):
                        retry_btn = min(still_choose, key=lambda b: abs(int(b.cx) - int(best_btn.cx)))
                        _say(
                            self,
                            "REWARD",
                            f"Boon modal still visible — retrying Choose @({retry_btn.cx},{retry_btn.cy})",
                            level="warn",
                        )
                        self._controller.click(int(retry_btn.cx), int(retry_btn.cy))
                        executed_ops.append({"kind": "choose_boon_retry"})
                        self._sleep(1.0)
                        retry_after = self._controller.screencap()
                        if retry_after is not None:
                            last_frame = retry_after
                refreshed = recognize_fn(self._recognizer, last_frame)
                ref_priced_b = sum(
                    1
                    for o in refreshed.shop_offers
                    if o.cost is not None and o.drag_xy is not None
                )
                if (
                    self._settle_delay_s > 0
                    and type(self._controller).__name__ != "DryRunController"
                    and ref_priced_b < 5
                ):
                    self._sleep(0.9 if ref_priced_b < 2 else 0.6)
                    retry_frame = self._controller.screencap()
                    if retry_frame is not None:
                        retry_ref = recognize_fn(self._recognizer, retry_frame)
                        retry_priced_b = sum(
                            1
                            for o in retry_ref.shop_offers
                            if o.cost is not None and o.drag_xy is not None
                        )
                        if retry_ref.screen == ScreenState.SHOP and retry_priced_b >= ref_priced_b:
                            last_frame = retry_frame
                            refreshed = retry_ref
                            ref_priced_b = retry_priced_b
                    if ref_priced_b < 2:
                        logger.warning(
                            "Post-Boon shop settle still found only %d priced offer(s)",
                            ref_priced_b,
                        )
                if refreshed.screen == ScreenState.SHOP:
                    if self._tracker is not None:
                        current_state, weapons_bought = self._reconcile_tracker_state(
                            refreshed, last_frame
                        )
                    else:
                        current_state = refreshed
        else:
            # Patch 8.1+ Special Shop modal (always R6 & R12; 16 APK-verified merchants).
            # Scan down to 58% of screen height so all 3 merchant Enter buttons + Skip are visible.
            sp_boxes = detect_boxes(last_frame[: int(fh_f * 0.58), :])
            sp_joined = " ".join(b.text.lower() for b in sp_boxes)
            _all_special_merchants = (
                "bladesmith",
                "quartermaster",
                "toolmaker",
                "fishmonger",
                "arcanist",
                "fletcher",
                "geologist",
                "outfitter",
                "armorer",
                "botanist",
                "alchemist",
                "bugcatcher",
                "provisioner",
                "beastmaster",
                "curator",
                "occultist",
            )
            matched_merchants = {
                name: next((b for b in sp_boxes if name in b.text.lower()), None)
                for name in _all_special_merchants
            }
            present_merchants = [m for m, b in matched_merchants.items() if b is not None]
            if "special shop" in sp_joined or len(present_merchants) >= 2:
                enter_btns = sorted(
                    (b for b in sp_boxes if b.text.strip().lower() == "enter"),
                    key=lambda b: b.cx,
                )
                skip_btn = next((b for b in sp_boxes if b.text.strip().lower() == "skip"), None)
                unlocked_now = sum(sum(r) for r in current_state.grid.unlocked_mask)
                round_now = int(current_state.round_num or 1)
                hero_low = str(getattr(self, "_hero", "")).strip().lower()

                _hero_merchant_prefs: dict[str, tuple[str, ...]] = {
                    "ronan": ("armorer", "bladesmith", "outfitter", "curator", "alchemist", "provisioner"),
                    "enoch": ("occultist", "alchemist", "outfitter", "armorer", "curator", "provisioner"),
                    "dorf": ("geologist", "toolmaker", "armorer", "outfitter", "curator", "quartermaster"),
                    "skara": ("quartermaster", "bladesmith", "armorer", "outfitter", "alchemist", "curator"),
                    "buzz": ("botanist", "beastmaster", "outfitter", "curator", "alchemist", "provisioner"),
                    "mycella": ("botanist", "occultist", "alchemist", "provisioner", "outfitter", "curator"),
                    "pepper": ("provisioner", "outfitter", "botanist", "bladesmith", "curator", "alchemist"),
                    "nymphedora": ("fletcher", "botanist", "outfitter", "bladesmith", "curator", "alchemist"),
                    "chana": ("arcanist", "occultist", "alchemist", "outfitter", "curator", "geologist"),
                    "zahir": ("curator", "outfitter", "arcanist", "alchemist", "bladesmith", "geologist"),
                }
                base_prefs = _hero_merchant_prefs.get(
                    hero_low,
                    ("outfitter", "curator", "armorer", "alchemist", "bladesmith", "provisioner"),
                )
                pref_order = (
                    ("outfitter", *tuple(m for m in base_prefs if m != "outfitter"))
                    if unlocked_now < 34
                    else base_prefs
                )

                chosen_merchant = ""
                chosen_btn = None
                if enter_btns:
                    for m_name in pref_order:
                        m_box = matched_merchants.get(m_name)
                        if m_box is not None:
                            chosen_btn = min(enter_btns, key=lambda b: abs(b.cx - m_box.cx))
                            chosen_merchant = m_name
                            break
                    # On R12, Skip if all 3 offered merchants are off-build; on R6, always enter.
                    if chosen_btn is None:
                        if round_now >= 11 and skip_btn is not None:
                            chosen_btn = skip_btn
                            chosen_merchant = "skip"
                        else:
                            chosen_btn = enter_btns[0]
                            chosen_merchant = present_merchants[0] if present_merchants else "merchant_0"

                if chosen_btn is not None and not any(
                    k in sp_joined for k in ("buy", "gem", "unlock", "$")
                ):
                    _say(
                        self,
                        "REWARD",
                        f"Special Shop detected ({present_merchants}) -> {chosen_merchant.title()} @({chosen_btn.cx},{chosen_btn.cy})",
                        meta={
                            "modal": "special_shop",
                            "merchant": chosen_merchant,
                            "offered": present_merchants,
                        },
                    )
                    self._controller.click(int(chosen_btn.cx), int(chosen_btn.cy))
                    executed_ops.append({"kind": "enter_special_shop", "merchant": chosen_merchant})
                    if self._settle_delay_s > 0:
                        self._sleep(1.1)
                    last_frame = self._controller.screencap()
                    refreshed = recognize_fn(self._recognizer, last_frame)
                    if refreshed.screen == ScreenState.SHOP:
                        if self._tracker is not None:
                            current_state, weapons_bought = self._reconcile_tracker_state(
                                refreshed, last_frame
                            )
                        else:
                            current_state = refreshed
        return last_frame, current_state, weapons_bought

    def _apply_macro_choice_to_relics(
        self,
        *,
        is_unique_modal: bool,
        inspected: list[tuple[float, float, str]],
        text_by_x: dict[float, str],
        current_state: GameState,
    ) -> list[float]:
        """Optionally promote a validated MacroDirector Relic/Unique pick to front of `ordered_x`."""
        ordered_x: list[float] = [xf for _sc, xf, _nm in inspected]
        director = getattr(self, "_macro_director", None)
        if director is None or not inspected:
            return ordered_x

        resolver = getattr(self, "_resolve_catalog_item_id", None)
        x_by_cid: dict[str, float] = {}
        cands: list[MacroCandidate] = []
        for idx, (_sc, xf, nm) in enumerate(inspected, start=1):
            resolved = resolver(None, nm) if callable(resolver) and nm else ""
            base_cid = resolved if resolved and resolved in self._catalog.items else f"slot_{idx}"
            cid = base_cid if base_cid not in x_by_cid else f"{base_cid}_{idx}"
            x_by_cid[cid] = xf
            cands.append(MacroCandidate(id=cid, name=nm or cid, text=text_by_x.get(xf, nm)))

        board_ids = (
            tuple(ti.item_id for ti in self._tracker.placed_items)
            if self._tracker is not None
            else tuple(p.item_id for p in current_state.grid.placed_items)
        )
        storage_ids = (
            tuple(self._tracker.storage_items)
            if self._tracker is not None
            else tuple(current_state.grid.storage_items)
        )
        try:
            directive = director.advise_choice(
                kind="unique" if is_unique_modal else "relic",
                hero=getattr(self, "_hero", "ronan"),
                round_num=int(current_state.round_num or 1),
                gold=int(current_state.gold or 0),
                lives=int(current_state.lives) if current_state.lives is not None else 5,
                board_item_ids=board_ids,
                storage_item_ids=storage_ids,
                candidates=cands,
                recent_battle=getattr(self, "_last_battle_assessment", None),
                allow_non_catalog_candidates=True,
            )
        except (RuntimeError, ValueError, TypeError, OSError, KeyError, AttributeError) as exc:
            logger.warning("MacroDirector relic/unique advise_choice failed; falling back to heuristic: %s", exc)
            return ordered_x
        if directive is None:
            return ordered_x
        self._active_macro_directive = directive
        pick = directive.relic_or_boon_pick
        if pick and pick in x_by_cid:
            pick_x = x_by_cid[pick]
            ordered_x = [pick_x] + [xf for xf in ordered_x if xf != pick_x]
            _say(
                self,
                "MACRO",
                f"MacroDirector picked '{pick}' (lat={directive.latency_s:.2f}s, tags={list(directive.priority_tags[:3])})",
                level="ok",
                meta={"pick": pick, "tags": list(directive.priority_tags[:4])},
            )
        return ordered_x

    def _apply_macro_choice_to_boons(
        self,
        boon_texts: list[str],
        current_state: GameState,
    ) -> int | None:
        """Optionally return 0-based Boon index chosen by MacroDirector; None falls back to heuristic."""
        director = getattr(self, "_macro_director", None)
        if director is None or not boon_texts:
            return None
        cands = [
            MacroCandidate(id=f"boon_{i + 1}", name=f"Boon {i + 1}", text=txt)
            for i, txt in enumerate(boon_texts)
        ]
        board_ids = (
            tuple(ti.item_id for ti in self._tracker.placed_items)
            if self._tracker is not None
            else tuple(p.item_id for p in current_state.grid.placed_items)
        )
        storage_ids = (
            tuple(self._tracker.storage_items)
            if self._tracker is not None
            else tuple(current_state.grid.storage_items)
        )
        try:
            directive = director.advise_choice(
                kind="boon",
                hero=getattr(self, "_hero", "ronan"),
                round_num=int(current_state.round_num or 1),
                gold=int(current_state.gold or 0),
                lives=int(current_state.lives) if current_state.lives is not None else 5,
                board_item_ids=board_ids,
                storage_item_ids=storage_ids,
                candidates=cands,
                recent_battle=getattr(self, "_last_battle_assessment", None),
                allow_non_catalog_candidates=True,
            )
        except (RuntimeError, ValueError, TypeError, OSError, KeyError, AttributeError) as exc:
            logger.warning("MacroDirector boon advise_choice failed; falling back to heuristic: %s", exc)
            return None
        if directive is None:
            return None
        self._active_macro_directive = directive
        pick = directive.relic_or_boon_pick or ""
        if pick.startswith("boon_"):
            try:
                idx = int(pick.split("_", 1)[1]) - 1
            except ValueError:
                return None
            if 0 <= idx < len(boon_texts):
                _say(
                    self,
                    "MACRO",
                    f"MacroDirector picked Boon #{idx + 1} (lat={directive.latency_s:.2f}s)",
                    level="ok",
                    meta={"boon_slot": idx + 1, "tags": list(directive.priority_tags[:4])},
                )
                return idx
        return None

    def _find_weakest_common_filler(
        self,
        *,
        round_num: int = 1,
        allow_uncommon: bool = False,
        offer_item_id: str | None = None,
        offer_cost: int = 1,
        unlocked_cells: int = 20,
    ) -> TrackedItem | None:
        """Find the weakest filler item on the tracked board safe to sell for an upgrade.

        When `offer_item_id` is supplied, ranks eligible unprotected weak fillers by exact
        marginal swap EV (`board_ev.best_swap_for_offer`), falling back to deterministic
        `(is_junk, rarity, base_power, sell_val)` ordering if no net-positive EV swap exists.
        """
        if self._tracker is None or not self._tracker.placed_items:
            return None
        weapon_cnt = self._tracker.weapon_count(self._catalog)
        board_counts = Counter(ti.item_id for ti in self._tracker.placed_items)
        # Protect at most 1 instance per active recipe ingredient (never lock duplicate copies,
        # and require >= 2 copies on board for self-merge recipes like (tusk, tusk)).
        protected_instance_ids: set[str] = set()
        protected_item_ids: set[str] = set()
        for recipe in self._catalog.recipes.values():
            ing_a, ing_b = recipe.ingredients
            if ing_a == ing_b:
                if board_counts[ing_a] >= 2:
                    protected_item_ids.add(ing_a)
            elif board_counts[ing_a] >= 1 and board_counts[ing_b] >= 1:
                protected_item_ids.add(ing_a)
                protected_item_ids.add(ing_b)
        for m_ings, _m_res in getattr(self._catalog, "multi_recipes", ()):
            req = Counter(m_ings)
            have_ing = sum(min(cnt, board_counts[k]) for k, cnt in req.items())
            if have_ing >= max(2, len(m_ings) - 1):
                for k in req:
                    if board_counts[k] >= 1:
                        protected_item_ids.add(k)
        if round_num <= 15:
            seen_prot: set[str] = set()
            for ti in self._tracker.placed_items:
                if ti.item_id in protected_item_ids and ti.item_id not in seen_prot:
                    protected_instance_ids.add(ti.instance_id)
                    seen_prot.add(ti.item_id)

        policy = getattr(self, "_hero_policy", None) or get_hero_policy(getattr(self, "_hero", "ronan"))
        # Opus R9b C1: Expire stale MacroDirector sell directives after 2 rounds so an R3 pick
        # can never steer R14 board sells, and never allow force_sell to override protected items or weapons.
        macro_dir = getattr(self, "_active_macro_directive", None)
        macro_round = getattr(macro_dir, "round_num", None) if macro_dir is not None else None
        macro_fresh = (
            macro_dir is not None
            and (macro_round is None or abs(int(round_num) - int(macro_round)) <= 2)
        )
        macro_sell_ids: frozenset[str] = (
            frozenset(macro_dir.force_sell_board_ids) if macro_fresh and macro_dir is not None else frozenset()
        )
        allowed_rarities = ("common", "uncommon") if allow_uncommon else ("common",)
        candidates: list[tuple[tuple[int, int, int, float, int], TrackedItem]] = []
        for ti in self._tracker.placed_items:
            item_def = self._catalog.items.get(ti.item_id)
            rarity = item_def.rarity.lower() if item_def is not None else "common"
            if rarity not in allowed_rarities:
                continue
            if item_def is not None and item_def.is_bag:
                continue
            if ti.instance_id in protected_instance_ids:
                continue
            low_id = ti.item_id.lower()
            if any(k in low_id for k in ("shield", "buckler", "aegis", "armor", "belt", "banana", "clover")):
                continue
            is_wpn = ti.is_weapon(self._catalog)
            if is_wpn and weapon_cnt <= 1:
                continue
            base_power = float(item_def.base_power) if item_def is not None else 1.0
            sell_val = int(item_def.sell_value) if item_def is not None else 1
            norm_name = low_id.replace("_", " ")
            hero_l = str(getattr(self, "_hero", "ronan") or "ronan").strip().lower()
            base_junk_words = (
                ("rat", "stick", "hook", "sausage", "torch", "skull")
                if hero_l == "dorf"
                else ("rock", "pebble", "coal", "rat", "stick", "hook", "sausage", "torch", "skull")
            )
            is_junk = policy.is_junk_board(norm_name) or any(k in low_id for k in base_junk_words)
            is_macro_sell = (
                ti.item_id in macro_sell_ids
                and not is_wpn
                and not policy.is_protected_board(norm_name)
            )
            candidates.append(
                (
                    (
                        0 if is_macro_sell else 1,
                        0 if is_junk else 1,
                        0 if rarity == "common" else 1,
                        base_power,
                        sell_val,
                    ),
                    ti,
                )
            )
        if not candidates:
            return None
        if offer_item_id and offer_item_id in self._catalog.items:
            eligible_ids = {ti.item_id for _, ti in candidates}
            board_ids = [ti.item_id for ti in self._tracker.placed_items]
            protected_non_eligible = frozenset(set(board_ids) - eligible_ids)
            swap = best_swap_for_offer(
                board_ids,
                offer_item_id,
                self._catalog,
                hero=getattr(self, "_hero", "enoch"),
                gold_cost=max(1, int(offer_cost)),
                round_num=round_num,
                unlocked_cells=unlocked_cells,
                protected_ids=protected_non_eligible,
            )
            if swap is not None and swap.drop_item_id is not None:
                matching = [pair for pair in candidates if pair[1].item_id == swap.drop_item_id]
                if matching:
                    matching.sort(key=lambda pair: pair[0])
                    return matching[0][1]
        candidates.sort(key=lambda pair: pair[0])
        return candidates[0][1]

    def _sell_untracked_weak_board_cell(
        self,
        last_frame: Any,
        cal: CalibrationConfig,
        occupied: set[Coord],
        *,
        round_num: int,
        offer_rarity: str,
        offer_category: str = "",
        executed_ops: list[dict[str, Any]],
        reason_label: str,
        preferred_cell: Coord | None = None,
        empty_cells: list[Coord] | None = None,
        already_scanned: set[Coord] | None = None,
        max_inspect: int = 5,
        deadline_ts: float | None = None,
    ) -> tuple[bool, Any]:
        """Inspect occupied board cells via tooltip and sell weak junk/common filler.

        Prioritizes cells orthogonally adjacent to existing empty cells so selling clutter
        (Snowballs, Rocks, Skulls, Apples, Cacti) carves contiguous 2x2 / 1x3 pockets for
        Epic/Mythic weapons & armor. Always verifies live tooltip OCR before dragging.
        """
        if last_frame is None or self._settle_delay_s <= 0 or not occupied:
            return False, last_frame
        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        if detect_boxes is None:
            return False, last_frame

        policy = getattr(self, "_hero_policy", None) or get_hero_policy(getattr(self, "_hero", "ronan"))
        hero_name_pre = str(getattr(policy, "hero", "") or getattr(self, "_hero", "ronan") or "ronan").lower()
        offer_rar_pre = (offer_rarity or "").strip().lower()
        offer_cat_pre = (offer_category or "").strip().lower()
        empty_set = set(empty_cells or [])
        excess_clutter_caps_pre: dict[str, int] = {
            "potato": 4,
            "starbloom": 4,
            "bag_of_flour": 2,
            "dragonleaf": 3,
            "sunflower": 3,
            "poppy": 3,
            "manuka_honey": 2,
            "carp": 2,
            "caterpillar": 3,
            "cactus": 3,
            "spore": 2,
            "bandage": 2,
        }
        if hero_name_pre != "dorf":
            excess_clutter_caps_pre.update(
                {"sheet_metal": 4, "scrap_metal": 4, "silver_sand": 4}
            )
        dorf_minerals_pre = _DORF_RAW_MINERALS
        tracked_occ: set[Coord] = set()
        protected_tracked_occ: set[Coord] = set()
        known_junk_tracked_occ: set[Coord] = set()
        tracked_item_cells_by_coord: dict[Coord, tuple[Coord, ...]] = {}
        if self._tracker is not None:
            item_id_counts = Counter(ti.item_id for ti in self._tracker.placed_items)
            stam_wpn_cnt_pre = self._tracker.stamina_weapon_count(self._catalog)
            dorf_total_min_pre = sum(
                1 for ti in self._tracker.placed_items if ti.item_id in dorf_minerals_pre
            )
            for ti in self._tracker.placed_items:
                ti_cells = (
                    tuple(ti.occupied_cells(self._catalog))
                    if ti.item_id in self._catalog.items
                    else (ti.origin,)
                )
                tracked_occ.update(ti_cells)
                for tc in ti_cells:
                    tracked_item_cells_by_coord[tc] = ti_cells
                ti_low = f"{ti.item_id.replace('_', ' ')} {ti.display_name or ''}".lower()
                ti_clean = ti.item_id.replace("_", " ").strip().lower()
                cat_def = self._catalog.items.get(ti.item_id)
                cat_rar = str(getattr(cat_def, "rarity", "common") or "common").lower()
                cat_tags = {str(t).lower() for t in getattr(cat_def, "tags", ())}
                is_wpn = bool(cat_tags & {"weapon", "melee", "ranged"})
                is_high_rar = cat_rar in ("epic", "legendary", "mythic", "unique", "special")
                # Raw Dorf minerals (including epic ores like adamantite_ore/gold_ore/lava_rock
                # and common iron_ore/lumps_of_coal/rock) may be purged once Dorf is crowded or
                # mid/late-game; forged/smelted gear (bars, pickaxes, hammers, gems) stays protected.
                is_dorf_raw_mineral_pre = (
                    hero_name_pre == "dorf"
                    and ti.item_id in dorf_minerals_pre
                    and cat_rar not in ("legendary", "mythic", "unique", "special")
                    and (
                        (
                            round_num >= 6
                            and len(empty_set) <= 2
                            and (item_id_counts[ti.item_id] >= 2 or dorf_total_min_pre >= 3)
                        )
                        or (
                            round_num >= 7
                            and (
                                item_id_counts[ti.item_id] >= 2
                                or (dorf_total_min_pre >= 4 and ti.item_id != "iron_ore")
                                or (round_num >= 9 and len(empty_set) == 0)
                            )
                        )
                    )
                )
                is_sellable_tracked = (
                    cat_def is not None
                    and not getattr(cat_def, "is_bag", False)
                    and (
                        is_dorf_raw_mineral_pre
                        or (
                            not is_high_rar
                            and (
                                policy.is_junk_board(ti_low)
                                or (
                                    not policy.is_tier_s(ti_low)
                                    and not policy.is_tier_a(ti_low)
                                    and cat_rar in ("common", "uncommon")
                                    and any(w in ti_low for w in ("brown rat", "muck rat", "stinkbug"))
                                )
                                or (
                                    policy.is_disposable_starter_weapon(ti_low)
                                    and stam_wpn_cnt_pre > 1
                                )
                                or (round_num >= 8 and ti_clean == "dagger" and cat_rar == "common")
                                or (round_num >= 9 and ti_clean == "broadsword" and stam_wpn_cnt_pre >= 2)
                                or (
                                    hero_name_pre == "ronan"
                                    and round_num >= 7
                                    and ti_clean == "fanged axe"
                                    and offer_rar_pre in ("epic", "legendary", "mythic")
                                    and offer_cat_pre == "weapon"
                                    and stam_wpn_cnt_pre >= 2
                                )
                                or (
                                    round_num >= 10
                                    and ti.item_id == "banana"
                                    and item_id_counts["banana"] >= 2
                                )
                                or (
                                    hero_name_pre == "enoch"
                                    and ti.item_id == "harvest_pumpkin"
                                    and item_id_counts["harvest_pumpkin"] >= 3
                                )
                                or (
                                    ti.item_id == "spore"
                                    and cat_rar == "common"
                                    and (round_num >= 5 or (hero_name_pre == "mycella" and len(empty_set) == 0))
                                )
                                or (
                                    ti.item_id in excess_clutter_caps_pre
                                    and round_num >= (5 if ti.item_id == "bandage" else 6)
                                    and not policy.is_protected_board(ti_low)
                                    and item_id_counts[ti.item_id] >= excess_clutter_caps_pre[ti.item_id]
                                )
                                or (
                                    round_num >= 7
                                    and offer_rar_pre in ("rare", "epic", "legendary", "mythic")
                                    and not policy.is_tier_s(ti_low)
                                    and any(
                                        w in ti_low
                                        for w in ("wooden sword", "training blade", "torch", "cactus")
                                    )
                                )
                            )
                        )
                    )
                )
                if is_sellable_tracked:
                    known_junk_tracked_occ.update(ti_cells)
                elif cat_def is not None or policy.is_protected_board(ti_low) or is_high_rar or is_wpn:
                    # Known tracked KEEP item (e.g. Mana Strudel, Longing Begonia, <4x Starbloom):
                    # skip tapping its tooltip; untracked cells still remain eligible for inspection.
                    protected_tracked_occ.update(ti_cells)

        scanned = already_scanned if already_scanned is not None else set()

        def _adj_empty(c: Coord) -> int:
            return sum(
                1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if Coord(row=c.row + dr, col=c.col + dc) in empty_set
            )

        # Scan occupied cells not yet inspected this turn; skip known KEEP tracked items and
        # prioritize known sellable tracked clutter before untracked cells. Never fall back to
        # tapping cells already verified as KEEP.
        pool_src = [
            c for c in occupied if c not in scanned and c not in protected_tracked_occ
        ]
        if not pool_src:
            return False, last_frame
        pool = sorted(
            pool_src,
            key=lambda c: (
                0 if c in known_junk_tracked_occ else 1,
                -_adj_empty(c),
                0 if c not in tracked_occ else 1,
                1 if (c.row in (2, 3) and c.col in (4, 5, 6)) else 0,
                -c.row,
                c.col,
            ),
        )
        sampled: list[Coord] = []
        sampled_owned: set[Coord] = set()
        if preferred_cell is not None and preferred_cell in occupied and preferred_cell not in scanned:
            sampled.append(preferred_cell)
            sampled_owned.update(tracked_item_cells_by_coord.get(preferred_cell, (preferred_cell,)))
        for cell in pool:
            if cell in sampled or cell in sampled_owned:
                continue
            min_dist = 1 if _adj_empty(cell) > 0 else 2
            if all(abs(cell.row - s.row) + abs(cell.col - s.col) >= min_dist for s in sampled):
                sampled.append(cell)
                sampled_owned.update(tracked_item_cells_by_coord.get(cell, (cell,)))
                if len(sampled) >= max_inspect:
                    break
        # Safe empty left wood margin (outside all shop/board tooltips & Craft Recipe icons).
        dismiss_xy = (
            int(cal.resolution.width * 0.05),
            int(cal.resolution.height * 0.22),
        )
        sell_x, sell_y = _sell_drop_xy(cal)
        cell_time_s = max(1.0, float(getattr(self, "_screencap_s", 0.6)) + 0.6)
        target_cells = min(max_inspect, 6) if max_inspect >= 6 else min(max_inspect, 4)
        scan_deadline = time.monotonic() + min(30.0, max(4.5, target_cells * cell_time_s))
        if deadline_ts is not None:
            scan_deadline = min(scan_deadline, deadline_ts)

        if sampled:
            _say(
                self,
                "THINK",
                f"Inspecting up to {len(sampled)} board cell(s) to find weak clutter to sell ({reason_label})",
                meta={"cells": len(sampled), "reason": reason_label},
            )

        unreadable_streak = 0
        for cell in sampled:
            if time.monotonic() >= scan_deadline:
                break
            scanned.add(cell)
            if cell in tracked_item_cells_by_coord:
                scanned.update(tracked_item_cells_by_coord[cell])
            cx, cy = _cell_center(cal, cell)
            _say(
                self,
                "INSPECT",
                f"Clicking board cell ({cell.row},{cell.col}) @({cx},{cy}) to inspect for sell-carve",
                meta={"cell": [cell.row, cell.col], "xy": [cx, cy]},
            )
            baseline_c = last_frame
            self._controller.click(cx, cy)
            tip_frame, modal_visible = capture_tooltip_frame(
                self._controller,
                baseline_c,
                sleep_fn=self._sleep,
            )
            if modal_visible:
                th, tw = tip_frame.shape[:2]
                overlay = tip_frame[int(th * 0.06) : int(th * 0.72), int(tw * 0.04) : int(tw * 0.96)]
                boxes = detect_boxes(overlay)
                raw_tip = parse_tooltip_texts([b.text for b in boxes])
                clean_tip = sanitize_tooltip(raw_tip, self._catalog)
                tip = clean_tip if clean_tip is not None else raw_tip
            else:
                clean_tip = None
                tip = ItemTooltip.unreadable()
            # Always dismiss after every inspect tap so a late tooltip never sells the next cell.
            self._controller.click(*dismiss_xy)
            self._sleep(0.30)

            low_name = tip.name.lower()
            if clean_tip is None or tip.is_bag or low_name in ("unknown", ""):
                _say(
                    self,
                    "INSPECT",
                    f"Board ({cell.row},{cell.col}) -> {tip.name} -> KEEP ({'bag' if tip.is_bag else 'unreadable tooltip'})",
                    level="muted",
                )
                if not tip.is_bag:
                    unreadable_streak += 1
                    if unreadable_streak >= 2:
                        break
                continue
            unreadable_streak = 0
            hero_name = str(getattr(policy, "hero", "") or getattr(self, "_hero", "ronan") or "ronan").lower()
            tip_slug = low_name.strip().replace(" ", "_")
            offer_rar = (offer_rarity or "").strip().lower()
            offer_cat = (offer_category or "").strip().lower()
            # Dorf mines/spawns raw minerals (iron_ore, adamantite_ore, gold_ore, lumps_of_coal,
            # lava_rock, rock) every turn. Protect all minerals early (R1-R5) and always protect
            # forged/smelted gear (bars, pickaxes, forge hammers, armor, gems/crystals). Allow
            # purging raw minerals once Dorf is crowded (R6+, <=2 empty) or mid/late-game surplus.
            _dorf_same_cnt = (
                sum(1 for ti in self._tracker.placed_items if ti.item_id == tip_slug)
                if self._tracker is not None
                else 0
            )
            _dorf_total_min_cnt = (
                sum(
                    1
                    for ti in self._tracker.placed_items
                    if ti.item_id in _DORF_RAW_MINERALS
                )
                if self._tracker is not None
                else 0
            )
            is_excess_dorf_mineral = (
                hero_name == "dorf"
                and tip_slug in _DORF_RAW_MINERALS
                and tip.rarity.lower() not in ("legendary", "mythic", "unique", "unknown", "")
                and (
                    (
                        round_num >= 6
                        and len(empty_set) <= 2
                        and (_dorf_same_cnt >= 2 or _dorf_total_min_cnt >= 3)
                    )
                    or (
                        round_num >= 7
                        and (
                            _dorf_same_cnt >= 2
                            or (_dorf_total_min_cnt >= 4 and tip_slug != "iron_ore")
                            or (
                                round_num >= 9
                                and len(empty_set) == 0
                                and (
                                    "late_rich" in reason_label
                                    or offer_cat == "weapon"
                                    or offer_rar in ("rare", "epic", "legendary", "mythic")
                                )
                            )
                        )
                    )
                )
            )
            if (
                tip.rarity.lower() in ("epic", "legendary", "mythic", "unique")
                and not is_excess_dorf_mineral
            ):
                _say(
                    self,
                    "INSPECT",
                    f"Board ({cell.row},{cell.col}) -> {tip.name} ({tip.rarity}) -> KEEP (high rarity)",
                    level="muted",
                )
                continue
            is_excess_late_banana = (
                round_num >= 10
                and low_name.strip() == "banana"
                and self._tracker is not None
                and sum(1 for ti in self._tracker.placed_items if ti.item_id == "banana") >= 2
            )
            excess_clutter_caps: dict[str, int] = {
                "potato": 4,
                "starbloom": 4,
                "bag_of_flour": 2,
                "dragonleaf": 3,
                "sunflower": 3,
                "poppy": 3,
                "manuka_honey": 2,
                "carp": 2,
                "caterpillar": 3,
                "cactus": 3,
                "spore": 2,
                "bandage": 2,
            }
            if hero_name != "dorf":
                excess_clutter_caps.update(
                    {
                        "sheet_metal": 4,
                        "scrap_metal": 4,
                        "silver_sand": 4,
                    }
                )
            tracked_slug_cnt = (
                sum(1 for ti in self._tracker.placed_items if ti.item_id == tip_slug)
                if self._tracker is not None
                else 0
            )
            # PM-071: Allow carving surplus common Bandages (Skara Ribbon Ripper / starter spawns)
            # from R5+ once >= 2 exist on board (keeping 1 safe for crafts); other generated clutter
            # stays R6+.
            clutter_min_round = 5 if tip_slug == "bandage" else 6
            is_excess_generated_clutter = (
                round_num >= clutter_min_round
                and tip_slug in excess_clutter_caps
                and not policy.is_protected_board(low_name)
                and (tip_slug != "bandage" or tip.rarity.lower() == "common")
                and self._tracker is not None
                and tracked_slug_cnt >= excess_clutter_caps[tip_slug]
            )
            # PM-043 / Opus R7 C2: At R7+, allow carving out Ronan's early-bridge Fanged Axe ONLY
            # when buying a higher-tier Epic+ WEAPON AND Ronan holds >=2 stamina weapons (never
            # sells Ronan's sole weapon or triggers on armor/bags/late_rich_board_purge!).
            is_replaceable_fanged_axe = (
                hero_name == "ronan"
                and round_num >= 7
                and low_name.strip() == "fanged axe"
                and offer_rar in ("epic", "legendary", "mythic")
                and offer_cat == "weapon"
                and self._tracker is not None
                and self._tracker.stamina_weapon_count(self._catalog) >= 2
            )
            if (
                policy.is_protected_board(low_name)
                and not is_excess_late_banana
                and not is_replaceable_fanged_axe
                and not is_excess_dorf_mineral
            ):
                _say(
                    self,
                    "INSPECT",
                    f"Board ({cell.row},{cell.col}) -> {tip.name} ({tip.rarity}) -> KEEP (protected core gear)",
                    level="muted",
                )
                continue
            # Never sell any real weapon (nor the last starter weapon!) during visual room carving.
            # Exception: on Round 8+, plain common "dagger" clutter (not upgraded Vampiric/Poison daggers)
            # and starter "broadsword" (when >=2 stamina weapons exist) may be carved to seat a high-tier carry weapon.
            is_disposable_starter_wpn = policy.is_disposable_starter_weapon(low_name)
            is_disposable_plain_dagger = (
                round_num >= 8
                and low_name.strip() == "dagger"
                and tip.rarity.lower() in ("common", "unknown", "")
            )
            is_disposable_broadsword = (
                round_num >= 9
                and low_name.strip() == "broadsword"
                and self._tracker is not None
                and self._tracker.stamina_weapon_count(self._catalog) >= 2
            )
            # Never sell a hero's last stamina weapon even if partial tooltip OCR missed category=="weapon"!
            if (
                (is_disposable_starter_wpn or is_disposable_broadsword or is_replaceable_fanged_axe)
                and self._tracker is not None
                and self._tracker.stamina_weapon_count(self._catalog) <= 1
            ):
                _say(
                    self,
                    "INSPECT",
                    f"Board ({cell.row},{cell.col}) -> {tip.name} -> KEEP (last stamina weapon)",
                    level="muted",
                )
                continue
            # PM-045 / Opus R7 W4: Pets/clutter (Brown Rat, Muck Rat, Stinkbug) mention Damage in
            # tooltips so OCR tags them category=="weapon"; exempt them (respecting hero tiers &
            # keeping Caterpillar governed solely by excess_clutter_caps above).
            is_junk_pet_or_clutter = policy.is_junk_board(low_name) or (
                not policy.is_tier_s(low_name)
                and not policy.is_tier_a(low_name)
                and tip.rarity.lower() in ("common", "uncommon")
                and any(w in low_name for w in ("brown rat", "muck rat", "stinkbug"))
            )
            if tip.category == "weapon" and not (
                is_disposable_starter_wpn
                or is_disposable_plain_dagger
                or is_disposable_broadsword
                or is_replaceable_fanged_axe
                or is_junk_pet_or_clutter
                or is_excess_dorf_mineral
            ):
                _say(
                    self,
                    "INSPECT",
                    f"Board ({cell.row},{cell.col}) -> {tip.name} ({tip.rarity} weapon) -> KEEP (real weapon)",
                    level="muted",
                )
                continue

            is_excess_enoch_pumpkin = (
                getattr(self, "_hero", "ronan") == "enoch"
                and "harvest pumpkin" in low_name
                and self._tracker is not None
                and sum(1 for ti in self._tracker.placed_items if ti.item_id == "harvest_pumpkin") >= 3
            )
            # PM-054 + PM-060 + Opus R9b W5: Free-spawned common 1x1 Spores (Mycella) are
            # auto-generated outside shop buys so tracker counts can lag; require explicit
            # common rarity (never unknown), and only carve full-board early Spores for Mycella
            # (or R5+ for any hero) while keeping >=1 tracked Spore on non-full boards when tracked.
            _tracked_spore_cnt = (
                sum(1 for ti in self._tracker.placed_items if ti.item_id == "spore")
                if self._tracker is not None
                else 0
            )
            is_disposable_free_spore = (
                low_name.strip() == "spore"
                and tip.rarity.lower() == "common"
                and not (hero_name == "mycella" and _tracked_spore_cnt == 1 and len(empty_set) > 0)
                and (
                    (
                        round_num >= 5
                        and (
                            offer_cat == "weapon"
                            or offer_rar in ("rare", "epic", "legendary", "mythic")
                            or round_num >= 6
                        )
                    )
                    or (
                        hero_name == "mycella"
                        and len(empty_set) == 0
                        and (
                            "late_rich" in reason_label
                            or offer_cat == "weapon"
                            or offer_rar in ("rare", "epic", "legendary", "mythic")
                        )
                    )
                )
            )
            # Policy junk plus explicit hero-scoped surplus overrides (Dorf R7+ base minerals,
            # Mycella free Spores, Ronan R7+ Fanged Axe, late-game starter weapons).
            is_known_junk = (
                is_junk_pet_or_clutter
                or is_excess_dorf_mineral
                or is_excess_enoch_pumpkin
                or is_excess_late_banana
                or is_excess_generated_clutter
                or is_disposable_free_spore
                or is_disposable_plain_dagger
                or is_disposable_broadsword
                or (
                    round_num >= 7
                    and offer_rar in ("rare", "epic", "legendary", "mythic")
                    and not policy.is_tier_s(low_name)
                    and any(
                        w in low_name
                        for w in ("wooden sword", "training blade", "torch", "cactus")
                    )
                )
                or (
                    round_num >= 9
                    and not policy.is_tier_s(low_name)
                    and any(
                        w in low_name
                        for w in (
                            "wooden sword",
                            "training blade",
                            "wooden club",
                            "throwing hatchet",
                            "torch",
                            "dagger",
                            "cactus",
                            "whetstone",
                            "treasure chest",
                            "tusk",
                            "leather cloak",
                            "creepy doll",
                            "bronze bar",
                            "seeds",
                            "cherry",
                            "wooden spoon",
                            "wild rose",
                            "witd rose",
                        )
                    )
                )
                or is_replaceable_fanged_axe
                or (
                    round_num >= 10
                    and offer_rar in ("rare", "epic", "legendary", "mythic")
                    and any(
                        w in low_name
                        for w in (
                            "lucky clover",
                            "quiver",
                            "leather boots",
                            "healing herb",
                            "orange",
                            "fly agaric",
                            "mushroom",
                        )
                    )
                )
            )
            # Strict allowlist: ONLY sell explicitly verified junk/starter names so a partial OCR
            # tooltip read (e.g. "Damage" or "Accuracy" on a Jagged Blade) can NEVER sell real gear!
            if not is_known_junk:
                _say(
                    self,
                    "INSPECT",
                    f"Board ({cell.row},{cell.col}) -> {tip.name} ({tip.rarity}, {tip.category}) -> KEEP (not on junk allowlist)",
                    level="muted",
                )
                continue

            _say(
                self,
                "SELL",
                f"Board ({cell.row},{cell.col}) -> {tip.name} ({tip.rarity}) -> SELLING ({reason_label})",
                meta={"name": tip.name, "rarity": tip.rarity, "cell": [cell.row, cell.col], "reason": reason_label},
            )
            before_occ_cnt = len(occupied)
            self._controller.drag(cx, cy, sell_x, sell_y, duration_ms=280)
            self._sleep(0.28)
            after_frame = self._controller.screencap()
            last_frame = after_frame
            executed_ops.append(
                {
                    "kind": "sell_visual_weak",
                    "name": tip.name,
                    "rarity": tip.rarity,
                    "cell": (cell.row, cell.col),
                    "reason": reason_label,
                }
            )
            if hasattr(self._recognizer, "detect_occupied_cells"):
                after_occ_cnt = len(
                    self._recognizer.detect_occupied_cells(
                        after_frame, self._tracker.unlocked_mask if self._tracker is not None else []
                    )
                )
                if after_occ_cnt < before_occ_cnt:
                    _say(
                        self,
                        "SELL",
                        f"Confirmed sold {tip.name} from ({cell.row},{cell.col}) (occupied {before_occ_cnt}->{after_occ_cnt})",
                        level="ok",
                        meta={"name": tip.name, "cell": [cell.row, cell.col]},
                    )
                    # Keep tracker synced so sold starter weapons/clutter stop inflating weapons_count!
                    sold_inst: TrackedItem | None = None
                    if self._tracker is not None:
                        sold_inst = next(
                            (
                                ti
                                for ti in self._tracker.placed_items
                                if cell in ti.occupied_cells(self._catalog)
                            ),
                            None,
                        )
                        if sold_inst is None and low_name:
                            sold_id = low_name.replace(" ", "_").replace("'", "_")
                            sold_inst = next(
                                (
                                    ti
                                    for ti in self._tracker.placed_items
                                    if ti.item_id == sold_id
                                    or (ti.display_name or "").lower() == low_name
                                ),
                                None,
                            )
                        if sold_inst is not None:
                            self._tracker.record_sell(
                                instance_id=sold_inst.instance_id, catalog=self._catalog
                            )
                    # Prune any cached visual placement covering the sold cell or sold_inst so
                    # downstream upgrade_swap / CP-SAT / star-rotation never act on stale caches.
                    vis_placed = getattr(self, "_last_visual_placed", None)
                    if isinstance(vis_placed, list):
                        kept_vis: list[Any] = []
                        for vp in vis_placed:
                            if sold_inst is not None and (
                                vp.item_id == sold_inst.item_id and vp.origin == sold_inst.origin
                            ):
                                continue
                            vdef = self._catalog.items.get(vp.item_id)
                            vp_cells = (
                                set(vp.occupied_cells(vdef)) if vdef is not None else {vp.origin}
                            )
                            if cell in vp_cells:
                                continue
                            kept_vis.append(vp)
                        self._last_visual_placed = kept_vis
                    vis_sync = getattr(self, "_last_visual_sync", None)
                    if isinstance(vis_sync, dict) and isinstance(
                        vis_sync.get("board_placements"), list
                    ):
                        kept_entries: list[Any] = []
                        for entry in vis_sync["board_placements"]:
                            if not isinstance(entry, dict):
                                kept_entries.append(entry)
                                continue
                            e_iid = entry.get("item_id")
                            e_orig = entry.get("origin")
                            e_rot = int(entry.get("rotation", 0) or 0)
                            if (
                                isinstance(e_iid, str)
                                and isinstance(e_orig, (list, tuple))
                                and len(e_orig) == 2
                            ):
                                orig_c = Coord(row=int(e_orig[0]), col=int(e_orig[1]))
                                if sold_inst is not None and (
                                    e_iid == sold_inst.item_id and orig_c == sold_inst.origin
                                ):
                                    continue
                                edef = self._catalog.items.get(e_iid)
                                e_cells = (
                                    set(
                                        PlacedItem(
                                            instance_id="_s",
                                            item_id=e_iid,
                                            origin=orig_c,
                                            rotation=e_rot,  # type: ignore[arg-type]
                                        ).occupied_cells(edef)
                                    )
                                    if edef is not None
                                    else {orig_c}
                                )
                                if cell in e_cells:
                                    continue
                            kept_entries.append(entry)
                        vis_sync["board_placements"] = kept_entries
                    scanned.discard(cell)
                    return True, after_frame
                _say(
                    self,
                    "SELL",
                    f"Sell drag of {tip.name} from ({cell.row},{cell.col}) did not free cells ({before_occ_cnt}->{after_occ_cnt})",
                    level="warn",
                )
            else:
                scanned.discard(cell)
                return True, after_frame
        return False, last_frame

    def _is_banish_overlay_open(
        self,
        before_frame: Any,
        cand_frame: Any,
        cal: CalibrationConfig,
    ) -> bool:
        """Check whether the Banish vortex overlay is positively open on `cand_frame`."""
        rec = getattr(self, "_recognizer", None)
        ocr_fn = getattr(rec, "ocr_fn", None) if rec is not None else None
        return _is_banish_overlay_open(
            before_frame,
            cand_frame,
            cal,
            ocr_fn=ocr_fn,
            recognizer=rec,
        )

    def _try_banish_junk(
        self,
        offer: Any,
        cal: CalibrationConfig,
        gold: int,
        executed_ops: list[dict[str, Any]],
        *,
        rarity: str | None = None,
        item_name: str = "",
    ) -> tuple[bool, int]:
        """Spend a Banishing Stone on an unwanted shop item to thin its rarity pool.

        When `rarity` is provided, skips Common/Uncommon items and cost-gates by rarity tier
        (Rare <= 2g, Epic <= 3g, Legendary/Mythic <= 5g) up to 5 banishes per match.
        Fail-closed on live runs (`settle_delay_s > 0`): verifies the Banish overlay opened
        before dragging, closes it only if still open after dragging, and never blindly toggles
        the Banish button on mismatch.
        """
        self._last_banish_after_gold = None
        banish_cost = 1 + self._banish_uses
        if offer.drag_xy is None or self._banish_uses >= 5:
            return False, 0
        norm_rar = rarity.strip().lower() if rarity is not None else ""
        if rarity is not None:
            max_cost = banish_max_cost_for_rarity(norm_rar)
            if max_cost <= 0 or banish_cost > max_cost:
                return False, 0
            min_reserve = 3 if norm_rar in ("legendary", "mythic") else 4
            if gold < banish_cost + min_reserve:
                return False, 0
        else:
            if self._banish_uses >= 2 or gold < banish_cost + 5:
                return False, 0
        btn = _button_center(cal, "banish")
        if btn is None:
            return False, 0

        label = item_name or f"slot #{offer.slot_index}"
        before_frame: Any = None
        if self._settle_delay_s > 0:
            before_frame = self._controller.screencap()
        _say(
            self,
            "BANISH",
            f"Opening Banish vortex & dragging {label} ({norm_rar or 'item'}, -{banish_cost}g)",
            meta={"slot": offer.slot_index, "name": item_name, "rarity": norm_rar, "cost": banish_cost},
        )
        self._controller.click(*btn)
        if self._settle_delay_s > 0:
            self._sleep(0.35)
            open_frame = self._controller.screencap()
            if not self._is_banish_overlay_open(before_frame, open_frame, cal):
                if open_frame is not None and hasattr(self._recognizer, "parse_hud_int"):
                    self._last_banish_after_gold = self._recognizer.parse_hud_int(
                        open_frame, "gold"
                    )
                _say(
                    self,
                    "BANISH",
                    f"Banish overlay did not open for {label} — aborting before drag",
                    level="warn",
                )
                return False, 0

        sx, sy = offer.drag_xy
        offer_id = getattr(offer, "item_id", None)
        resolver = getattr(self, "_resolve_catalog_item_id", None)
        resolved_id = resolver(offer_id, item_name) if callable(resolver) else (offer_id or "")
        item_def = self._catalog.items.get(resolved_id)
        # _item_row_span(None, 0) defaults to 2 rows to compensate for in-game "Enable drag offset".
        vx, vy = _banish_drop_xy(cal, _item_row_span(item_def, 0))
        self._controller.drag(int(sx), int(sy), vx, vy, duration_ms=300)
        if self._settle_delay_s > 0:
            self._sleep(0.45)
            chk_frame = self._controller.screencap()
            # Only close the Banish overlay if it is positively still open; blindly toggling
            # `btn` after auto-close re-opens the overlay and inverts the next Banish attempt.
            if self._is_banish_overlay_open(before_frame, chk_frame, cal):
                _say(
                    self,
                    "BANISH",
                    f"Banish overlay still open after dragging {label} — closing once",
                    level="muted",
                )
                self._controller.click(*btn)
                self._sleep(0.30)
                chk_frame = self._controller.screencap()
            after_g = (
                self._recognizer.parse_hud_int(chk_frame, "gold")
                if chk_frame is not None and hasattr(self._recognizer, "parse_hud_int")
                else None
            )
            if after_g is None:
                self._sleep(0.25)
                chk_frame = self._controller.screencap()
                after_g = (
                    self._recognizer.parse_hud_int(chk_frame, "gold")
                    if chk_frame is not None and hasattr(self._recognizer, "parse_hud_int")
                    else None
                )
            self._last_banish_after_gold = after_g
            # Require exact gold deduction (`gold - after_g == banish_cost`) so a mis-dropped
            # accidental purchase (different cost) is never booked as a Banish.
            if after_g is None or (gold - after_g) != banish_cost:
                _say(
                    self,
                    "BANISH",
                    f"Banish of {label} gold delta mismatch ({gold}g -> {after_g}g, expected -{banish_cost}g) — aborting without toggling button",
                    level="warn",
                )
                return False, 0
        self._banish_uses += 1
        op_rec: dict[str, Any] = {
            "kind": "banish",
            "slot_index": offer.slot_index,
            "cost": banish_cost,
        }
        if norm_rar:
            op_rec["rarity"] = norm_rar
        if item_name:
            op_rec["name"] = item_name
        executed_ops.append(op_rec)
        return True, banish_cost

    def _try_lock_offer(
        self,
        offer: Any,
        label: str,
        cal: CalibrationConfig,
        executed_ops: list[dict[str, Any]],
    ) -> bool:
        """Open a high-value unaffordable offer's tooltip and tap Lock/Reserve if present."""
        if offer.drag_xy is None or label.lower() in self._locked_item_names:
            return False
        detect_boxes = getattr(self._recognizer.ocr_fn, "detect_boxes", None)
        if detect_boxes is None:
            return False
        sx, sy = offer.drag_xy
        _say(
            self,
            "INSPECT",
            f"Clicking {label} (slot #{offer.slot_index}) @({int(sx)},{int(sy)}) to check Lock/Reserve button",
            meta={"slot": offer.slot_index, "name": label},
        )
        self._controller.click(int(sx), int(sy))
        if self._settle_delay_s > 0:
            self._sleep(0.18)
        tip_frame = self._controller.screencap()
        boxes = detect_boxes(tip_frame)
        lock_box = next(
            (
                b
                for b in boxes
                if any(kw in b.text.lower() for kw in ("reserve", "lock"))
                and "unlock" not in b.text.lower()
                and "unreserve" not in b.text.lower()
            ),
            None,
        )
        locked = False
        if lock_box is not None:
            self._controller.click(int(lock_box.cx), int(lock_box.cy))
            if self._settle_delay_s > 0:
                self._sleep(0.15)
            self._locked_item_names.add(label.lower())
            executed_ops.append(
                {"kind": "lock_offer", "slot_index": offer.slot_index, "name": label}
            )
            locked = True
        else:
            _say(
                self,
                "LOCK",
                f"No Lock/Reserve button found on {label} tooltip — dismissing",
                level="muted",
            )
        # Dismiss tooltip cleanly via safe left wood margin (outside all tooltips & Craft Recipe icons).
        self._controller.click(
            int(cal.resolution.width * 0.05), int(cal.resolution.height * 0.22)
        )
        if self._settle_delay_s > 0:
            self._sleep(0.10)
        return locked

    def _try_use_crafting_hammer(
        self,
        frame: Any,
        cal: CalibrationConfig,
        gold: int,
        round_num: int,
        lives: int | None,
        has_planned_craft: bool,
        executed_ops: list[dict[str, Any]],
    ) -> tuple[bool, int]:
        """Trigger Crafting Hammer before Fight! when lit and high-impact (5g, +5g/use)."""
        hammer_cost = 5 * (1 + self._hammer_uses)
        if gold < hammer_cost or hammer_cost > 10:
            return False, 0
        # RareCroqs rule: save 5g when at high hearts (4-5) instead of rushing crafts.
        if lives is not None and lives >= 4 and round_num < 13:
            return False, 0
        if not (round_num >= 6 or (lives is not None and lives <= 2) or has_planned_craft):
            return False, 0
        if not is_crafting_hammer_ready(frame, cal):
            return False, 0
        btn = _button_center(cal, "crafting_hammer")
        if btn is None:
            return False, 0
        _say(
            self,
            "CRAFT",
            f"Tapping Crafting Hammer (-{hammer_cost}g, use #{self._hammer_uses + 1}) to forge ready craft",
            level="ok",
            meta={"cost": hammer_cost},
        )
        self._controller.click(*btn)
        if self._settle_delay_s > 0:
            self._sleep(0.45)
        self._hammer_uses += 1
        executed_ops.append({"kind": "crafting_hammer", "cost": hammer_cost})
        return True, hammer_cost

