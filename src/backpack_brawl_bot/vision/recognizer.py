"""OpenCV template-matching recognizer for screens, shop, grid, and HUD."""

from __future__ import annotations

import re
from collections.abc import Callable

import cv2
import numpy as np

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    GridState,
    PlacedItem,
    Rotation,
    ScreenState,
    ShopOffer,
    unique_rotations,
)
from backpack_brawl_bot.vision.calibration import CalibrationConfig
from backpack_brawl_bot.vision.templates import TemplateLibrary, _crop_roi

_INT_RE = re.compile(r"\d+")


def _rotate_image(image: np.ndarray, rotation: Rotation) -> np.ndarray:
    """Rotate a BGR image clockwise by 0, 90, 180, or 270 degrees."""
    if rotation == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if rotation == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if rotation == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _match_best(
    roi: np.ndarray,
    candidates: dict[str, np.ndarray],
    scale: tuple[float, float] = (1.0, 1.0),
) -> tuple[str | None, float]:
    """Return `(best_name, best_score)` using `TM_CCOEFF_NORMED`."""
    if roi.size == 0 or not candidates:
        return None, 0.0

    roi_h, roi_w = roi.shape[:2]
    sx, sy = scale
    best_name: str | None = None
    best_score = 0.0

    for name, tmpl in candidates.items():
        if tmpl.size == 0:
            continue
        t_h, t_w = tmpl.shape[:2]
        if sx != 1.0 or sy != 1.0:
            t_w = max(1, round(t_w * sx))
            t_h = max(1, round(t_h * sy))
            tmpl = cv2.resize(tmpl, (t_w, t_h), interpolation=cv2.INTER_AREA)
        if t_h > roi_h or t_w > roi_w:
            tmpl = cv2.resize(
                tmpl,
                (min(t_w, roi_w), min(t_h, roi_h)),
                interpolation=cv2.INTER_AREA,
            )
        result = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        score = float(max_val)
        if score > best_score:
            best_score = score
            best_name = name

    return best_name, best_score


class BoardRecognizer:
    """Recognizes screen state, shop offers, board grid items, and HUD integers."""

    def __init__(
        self,
        cal: CalibrationConfig,
        templates: TemplateLibrary,
        screen_threshold: float = 0.75,
        item_threshold: float = 0.75,
        locked_threshold: float = 0.78,
        catalog: Catalog | None = None,
        multi_rotation: bool = False,
        ocr_fn: Callable[[np.ndarray], str] | None = None,
    ) -> None:
        self.cal = cal
        self.templates = templates
        self.screen_threshold = screen_threshold
        self.item_threshold = item_threshold
        self.locked_threshold = locked_threshold
        self.catalog = catalog
        self.multi_rotation = multi_rotation
        self.ocr_fn = ocr_fn
        self._screen_gray_half_cache: dict[tuple[str, int, int], np.ndarray] = {}

    def _scale_factors(self, image: np.ndarray) -> tuple[float, float]:
        height, width = image.shape[:2]
        return (width / self.cal.resolution.width, height / self.cal.resolution.height)

    def _match_screen_template_fast(
        self,
        half_gray: np.ndarray,
        name: str,
        tmpl: np.ndarray,
        scale: tuple[float, float],
    ) -> float:
        """Match one screen template on a 0.5x grayscale frame using cached downscaled templates."""
        if tmpl.size == 0 or half_gray.size == 0:
            return 0.0
        roi_h, roi_w = half_gray.shape[:2]
        sx, sy = scale
        t_w = max(1, min(roi_w, round(tmpl.shape[1] * sx * 0.5)))
        t_h = max(1, min(roi_h, round(tmpl.shape[0] * sy * 0.5)))
        cache_key = (name, t_w, t_h)
        t_gray = self._screen_gray_half_cache.get(cache_key)
        if t_gray is None:
            gray = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY) if tmpl.ndim == 3 else tmpl
            t_gray = cv2.resize(gray, (t_w, t_h), interpolation=cv2.INTER_AREA)
            self._screen_gray_half_cache[cache_key] = t_gray
        # The battle template is the top-bar Pause (||) icon (y ~ 2.8% of height).
        # Searching the full frame lets vertical gold shapes on Victory! (y ~ 29%)
        # false-match above 0.75 and trap the runner in BATTLE forever.
        search = half_gray
        if name == "battle":
            top_h = max(t_h + 1, int(roi_h * 0.14))
            search = half_gray[: min(roi_h, top_h), :]
        res = cv2.matchTemplate(search, t_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        return float(max_val)

    def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
        """Classify the current screen using `templates.screens`."""
        if not self.templates.screens:
            return ScreenState.UNKNOWN, 0.0

        height, width = image.shape[:2]
        scale = self._scale_factors(image)
        popup_tmpl = self.templates.screens.get("popup")
        non_popup = {k: v for k, v in self.templates.screens.items() if k != "popup"}

        if min(height, width) >= 480:
            # Screen templates were cropped at 1080x2400 and Unity renders UI height-locked
            # across aspect ratios (same u = height / 2400 law as shop offers at line 467).
            u = height / 2400.0
            screen_scale = (u, u)
            half_bgr = cv2.resize(
                image,
                (max(1, width // 2), max(1, height // 2)),
                interpolation=cv2.INTER_AREA,
            )
            half_gray = (
                cv2.cvtColor(half_bgr, cv2.COLOR_BGR2GRAY) if half_bgr.ndim == 3 else half_bgr
            )
            # Prioritize POPUP over SHOP since dimmed shop Fight! remains visible behind modals.
            if popup_tmpl is not None:
                popup_score = self._match_screen_template_fast(
                    half_gray, "popup", popup_tmpl, screen_scale
                )
                if popup_score >= self.screen_threshold:
                    return ScreenState.POPUP, popup_score

            best_name: str | None = None
            best_score = 0.0
            for name, tmpl in non_popup.items():
                score = self._match_screen_template_fast(half_gray, name, tmpl, screen_scale)
                if score > best_score:
                    best_score = score
                    best_name = name
        else:
            # Small synthetic/test frames: keep full-resolution template matching.
            if popup_tmpl is not None:
                _, popup_score = _match_best(image, {"popup": popup_tmpl}, scale=scale)
                if popup_score >= self.screen_threshold:
                    return ScreenState.POPUP, popup_score
            best_name, best_score = _match_best(image, non_popup, scale=scale)

        if best_name is None or best_score < self.screen_threshold:
            return ScreenState.UNKNOWN, best_score

        try:
            state = ScreenState(best_name.upper())
        except ValueError:
            return ScreenState.UNKNOWN, best_score

        # Guard against dark-brown screens (e.g. Fight statistics) matching the stretched
        # 9:20 shop template on 16:10 tablets: real Shop screens always have a green Fight!
        # button (green_frac ~0.74 bright, >0.25 even when dimmed under a Boon/Relic modal),
        # whereas Fight statistics has 0.000.
        if (
            state == ScreenState.SHOP
            and image.ndim == 3
            and min(height, width) >= 480
            and "fight" in self.cal.buttons
        ):
            scaled = self.cal.scale_to(height, width)
            fx, fy, fw, fh = scaled.buttons["fight"].to_tuple()
            fight_patch = _crop_roi(image, (fx, fy, fw, fh))
            if fight_patch.size > 0 and float(image.std()) >= 5.0:
                hsv = cv2.cvtColor(fight_patch, cv2.COLOR_BGR2HSV)
                h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
                green_frac = float(
                    ((h_ch >= 30) & (h_ch <= 88) & (s_ch >= 50) & (v_ch >= 35)).mean()
                )
                if green_frac < 0.12:
                    return ScreenState.UNKNOWN, best_score

        return state, best_score

    @staticmethod
    def _corner_median_bgr(cell: np.ndarray, bottom_only: bool = False) -> tuple[float, float, float]:
        """Return median (B, G, R) of the 4 inner corners (bag fabric vs teal-slate dungeon stone)."""
        h, w = cell.shape[:2]
        if min(h, w) < 4:
            return 0.0, 0.0, 0.0
        m1 = max(1, int(min(h, w) * 0.08))
        m2 = max(m1 + 2, int(min(h, w) * 0.25))
        if m2 >= min(h, w):
            return float(np.median(cell[:, :, 0])), float(np.median(cell[:, :, 1])), float(np.median(cell[:, :, 2]))
        parts = [
            cell[h - m2 : h - m1, m1:m2].reshape(-1, 3),
            cell[h - m2 : h - m1, w - m2 : w - m1].reshape(-1, 3),
        ]
        if not bottom_only:
            parts.extend(
                [
                    cell[m1:m2, m1:m2].reshape(-1, 3),
                    cell[m1:m2, w - m2 : w - m1].reshape(-1, 3),
                ]
            )
        corners = np.concatenate(parts, axis=0)
        med = np.median(corners, axis=0)
        return float(med[0]), float(med[1]), float(med[2])

    @staticmethod
    def _is_locked_stone_bgr(b: float, g: float, r: float) -> bool:
        """True iff inner-corner BGR matches desaturated teal-slate or cyan-lit dungeon stone.

        Opus R10 C2: Degenerate/pitch-black crops (max(B,G,R) < 12) fail closed as locked so
        truncated/blank crops never flip locked stone to unlocked. Excludes purple/indigo bags
        (G < R), brown/red/gold bags (G < R), saturated green/teal bags, bright blue bags, and
        charcoal/black bags (G - R < 4.5).
        """
        if max(b, g, r) < 12.0:
            return True
        base_stone = (
            (3.0 <= (g - r) <= 32.0)
            and (g - r >= 4.5 or (b >= 50.0 and g >= 50.0))
            and (b - r >= -5.0)
            and (-12.0 <= (b - g) <= 14.0)
            and not ((b - g) <= -7.0 and (g - r) >= 15.0)
            and not ((b - g) <= -7.0 and (b - r) <= -2.0 and b <= 38.0)
            and (b >= 24.0)
            and (g >= 22.0)
        )
        cyan_stone = (
            (2.0 <= (b - g) <= 14.0)
            and (32.0 < (g - r) <= 50.0)
            and (r <= 45.0)
            and (b >= 50.0)
        )
        return base_stone or cyan_stone

    @staticmethod
    def _is_classic_stone_bgr(b: float, g: float, r: float) -> bool:
        """True iff BGR matches the Classic default tan-brown locked tile background."""
        return (
            (40.0 <= b <= 66.0)
            and (56.0 <= g <= 96.0)
            and (82.0 <= r <= 142.0)
            and (22.0 <= (r - g) <= 48.0)
            and (14.0 <= (g - b) <= 34.0)
        )

    @classmethod
    def _is_classic_locked_cell(cls, crop: np.ndarray, *, bottom_only: bool = False) -> bool:
        """True iff a cell's corners and flat inner patch match the Classic locked tile skin."""
        if crop.size == 0 or crop.ndim != 3:
            return False
        cb, cg, cr = cls._corner_median_bgr(crop, bottom_only=bottom_only)
        if not cls._is_classic_stone_bgr(cb, cg, cr):
            return False
        h, w = crop.shape[:2]
        mx, my = max(2, int(w * 0.22)), max(2, int(h * 0.22))
        patch = crop[my : max(my + 1, h - my), mx : max(mx + 1, w - mx)]
        if patch.size == 0:
            return False
        if float(patch.std(axis=(0, 1)).max()) >= 10.0:
            return False
        pb, pg, pr = (float(v) for v in np.median(patch.reshape(-1, 3), axis=0))
        return cls._is_classic_stone_bgr(pb, pg, pr)

    @staticmethod
    def _corner_median_bmr(cell: np.ndarray, bottom_only: bool = False) -> float:
        """Return median (B - R) of inner corners (legacy helper kept for callers)."""
        b, _g, r = BoardRecognizer._corner_median_bgr(cell, bottom_only=bottom_only)
        return b - r

    @staticmethod
    def _corner_median_blue(cell: np.ndarray) -> float:
        """Return median blue channel of the 4 inner corners (bag fabric vs stone)."""
        h, w = cell.shape[:2]
        m1 = max(1, min(h, w) // 14)
        m2 = max(m1 + 2, min(h, w) // 5)
        corners = np.concatenate(
            [
                cell[m1:m2, m1:m2].reshape(-1, 3),
                cell[m1:m2, w - m2 : w - m1].reshape(-1, 3),
                cell[h - m2 : h - m1, m1:m2].reshape(-1, 3),
                cell[h - m2 : h - m1, w - m2 : w - m1].reshape(-1, 3),
            ],
            axis=0,
        )
        return float(np.median(corners[:, 0]))

    def detect_unlocked_mask(self, image: np.ndarray) -> list[list[bool]]:
        """Detect which board cells are unlocked using `templates.ui` if present."""
        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        rows = scaled.board_grid.rows
        cols = scaled.board_grid.cols
        locked_tmpl = self.templates.ui.get("cell_locked")
        unlocked_tmpl = self.templates.ui.get("cell_unlocked_empty")
        if locked_tmpl is None and unlocked_tmpl is None:
            return [[True] * cols for _ in range(rows)]

        use_corner_stone_bgr = False
        use_corner_blue = (
            locked_tmpl is not None
            and unlocked_tmpl is not None
            and locked_tmpl.ndim == 3
            and unlocked_tmpl.ndim == 3
        )
        blue_mid = 0.0
        locked_higher_blue = True
        if use_corner_blue:
            lb_b, lb_g, lb_r = self._corner_median_bgr(locked_tmpl)
            ub_b, ub_g, ub_r = self._corner_median_bgr(unlocked_tmpl)
            if (
                (lb_b - lb_r) >= 10.0
                and (lb_g - lb_r) >= 6.0
                and (ub_b - ub_r) <= 2.0
                and (ub_g - ub_r) <= 2.0
            ):
                use_corner_stone_bgr = True
            lb = self._corner_median_blue(locked_tmpl)
            ub = self._corner_median_blue(unlocked_tmpl)
            if abs(lb - ub) >= 12.0:
                blue_mid = (lb + ub) / 2.0
                locked_higher_blue = lb > ub
            else:
                use_corner_blue = False

        scale = self._scale_factors(image)
        mask: list[list[bool]] = []
        for r in range(rows):
            row_mask: list[bool] = []
            for c in range(cols):
                crop = _crop_roi(image, scaled.cell_rect(r, c))
                if use_corner_stone_bgr and crop.size > 0:
                    cb, cg, cr = self._corner_median_bgr(crop, bottom_only=(r == 0))
                    is_unlocked = not (
                        self._is_locked_stone_bgr(cb, cg, cr)
                        or self._is_classic_locked_cell(crop, bottom_only=(r == 0))
                    )
                elif use_corner_blue and crop.size > 0:
                    cb = self._corner_median_blue(crop)
                    is_unlocked = (cb < blue_mid) if locked_higher_blue else (cb > blue_mid)
                else:
                    locked_score = (
                        _match_best(crop, {"locked": locked_tmpl}, scale=scale)[1]
                        if locked_tmpl is not None
                        else 0.0
                    )
                    unlocked_score = (
                        _match_best(crop, {"unlocked": unlocked_tmpl}, scale=scale)[1]
                        if unlocked_tmpl is not None
                        else 0.0
                    )
                    is_unlocked = (locked_score < self.locked_threshold) or (
                        unlocked_score > locked_score
                    )
                row_mask.append(is_unlocked)
            mask.append(row_mask)

        # Keep the board-center component PLUS any real multi-cell (>=2) disconnected bag
        # component (e.g. a 2x2 Medium Bag placed on the far right), while still filtering
        # isolated 1-cell Storage-overflow or UI-border glitches.
        if rows > 0 and cols > 0:
            anchor: tuple[int, int] | None = (2, 4) if (2 < rows and 4 < cols and mask[2][4]) else None
            if anchor is None:
                for r in range(min(4, rows)):
                    for c in range(2, min(7, cols)):
                        if mask[r][c]:
                            anchor = (r, c)
                            break
                    if anchor is not None:
                        break
            if anchor is not None:
                visited: set[tuple[int, int]] = set()
                kept: set[tuple[int, int]] = set()
                nbrs = (
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                )
                for sr in range(rows):
                    for sc in range(cols):
                        if not mask[sr][sc] or (sr, sc) in visited:
                            continue
                        sub: set[tuple[int, int]] = {(sr, sc)}
                        stack = [(sr, sc)]
                        visited.add((sr, sc))
                        while stack:
                            cr, cc = stack.pop()
                            for dr, dc in nbrs:
                                nr, nc = cr + dr, cc + dc
                                if (
                                    0 <= nr < rows
                                    and 0 <= nc < cols
                                    and mask[nr][nc]
                                    and (nr, nc) not in visited
                                ):
                                    visited.add((nr, nc))
                                    sub.add((nr, nc))
                                    stack.append((nr, nc))
                        if anchor in sub or len(sub) >= 2:
                            kept.update(sub)
                mask = [[(r, c) in kept for c in range(cols)] for r in range(rows)]
        return mask

    def detect_open_floor_cells(self, image: np.ndarray, std_threshold: float = 21.0) -> set[Coord]:
        """Return empty cells whose corners and centre both read as teal stone floor.

        Stricter than `detect_unlocked_mask`: a pitch-black crop (fade, tooltip shadow) does not
        count, and a cell with anything drawn on it (an item, a glowing mushroom) does not count.
        Callers use it to demote tracked bag cells, so a false positive here shrinks the bag.
        """
        locked_tmpl = self.templates.ui.get("cell_locked")
        unlocked_tmpl = self.templates.ui.get("cell_unlocked_empty")
        if locked_tmpl is None or unlocked_tmpl is None:
            return set()
        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        out: set[Coord] = set()
        for r in range(scaled.board_grid.rows):
            for c in range(scaled.board_grid.cols):
                x, y, w, h = scaled.cell_rect(r, c)
                crop = _crop_roi(image, (x, y, w, h))
                if crop.size == 0 or crop.ndim != 3:
                    continue
                cb, cg, cr = self._corner_median_bgr(crop, bottom_only=(r == 0))
                if max(cb, cg, cr) < 12.0:
                    continue
                if self._is_classic_locked_cell(crop, bottom_only=(r == 0)):
                    out.add(Coord(row=r, col=c))
                    continue
                if not self._is_locked_stone_bgr(cb, cg, cr):
                    continue
                mx = max(2, int(w * 0.22))
                my = max(2, int(h * 0.22))
                patch = _crop_roi(image, (x + mx, y + my, max(1, w - 2 * mx), max(1, h - 2 * my)))
                if patch.size == 0:
                    continue
                pb, pg, pr = (float(v) for v in np.median(patch.reshape(-1, 3), axis=0))
                if max(pb, pg, pr) < 12.0 or not self._is_locked_stone_bgr(pb, pg, pr):
                    continue
                if float(patch.std(axis=(0, 1)).max()) < std_threshold:
                    out.add(Coord(row=r, col=c))
        return out

    def detect_occupied_cells(
        self,
        image: np.ndarray,
        unlocked_mask: list[list[bool]],
        std_threshold: float = 31.0,
    ) -> set[Coord]:
        """Return unlocked cells whose inner patch std-dev indicates an item is present."""
        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        occupied: set[Coord] = set()
        for r, row_mask in enumerate(unlocked_mask):
            for c, is_unlocked in enumerate(row_mask):
                if not is_unlocked:
                    continue
                x, y, w, h = scaled.cell_rect(r, c)
                mx = max(2, int(w * 0.22))
                my = max(2, int(h * 0.22))
                patch = _crop_roi(image, (x + mx, y + my, max(1, w - 2 * mx), max(1, h - 2 * my)))
                if patch.size > 0:
                    # PM-023: Use max per-channel spatial std so flat colored empty bags
                    # (e.g. gold/tan Critical Sack) don't trigger cross-channel BGR variance.
                    spatial_std = (
                        float(patch.std(axis=(0, 1)).max())
                        if patch.ndim == 3
                        else float(patch.std())
                    )
                    thresh = 21.0 if std_threshold == 31.0 else std_threshold
                    if spatial_std >= thresh:
                        occupied.add(Coord(row=r, col=c))
        return occupied

    def detect_live_shop_offers(self, image: np.ndarray) -> list[ShopOffer]:
        """Detect shop offers dynamically from coin OCR boxes in the shop table."""
        detect_boxes = getattr(self.ocr_fn, "detect_boxes", None)
        if detect_boxes is None:
            return []

        height, width = image.shape[:2]
        sx, sy = self._scale_factors(image)
        # Unity renders Backpack Brawl height-locked across aspect ratios (9:20 phone & 16:10 tablet).
        # Using u = height / 2400 matches sx==sy identically on 9:20 while preserving exact coin/drag
        # offsets on wider 16:10 screens (e.g. Tab S8+ native 1752x2800 -> 720x1151).
        u = height / 2400.0
        # PM-066 + Opus R10 C1: Scan x=0 on the left so left-edge 3x1 bags are never cropped out,
        # while trimming ~3.7% on the right edge (1040/1080) to exclude the Android sidebar.
        bx = 0
        by = max(0, int(330 * u))
        bw = max(1, min(width, int(width * (1040.0 / 1080.0))))
        bh = max(1, min(height - by, int(745 * u)))
        band = _crop_roi(image, (bx, by, bw, bh))
        boxes = detect_boxes(band, offset_xy=(bx, by))
        if not boxes:
            return []

        band_is_live = image.ndim == 3 and float(band.std()) >= 5.0

        def _has_coin_badge_xy(cx: float, cy: float) -> bool:
            """Opus R10 C1: Verify gold-yellow or SALE-green coin badge pixels around OCR cost."""
            if not band_is_live:
                return True
            if int(cx) > bx + bw:
                return False
            r_px = max(12, int(24 * u))
            y0_c = max(0, int(cy) - r_px)
            y1_c = min(height, int(cy) + r_px)
            x0_c = max(0, int(cx) - r_px)
            x1_c = min(width, int(cx) + r_px)
            patch = image[y0_c:y1_c, x0_c:x1_c]
            if patch.size == 0:
                return False
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            # Measured across live shop frames: bare wood = 0.000, real gold & SALE coins = 0.369-0.542.
            # Slightly wider green range + 0.14 floor catches SALE coins over dark/wooden sprites.
            gold = (h_ch >= 16) & (h_ch <= 36) & (s_ch >= 125) & (v_ch >= 155)
            sale_green = (h_ch >= 35) & (h_ch <= 90) & (s_ch >= 85) & (v_ch >= 100)
            return float((gold | sale_green).mean()) >= 0.14

        def _parse_coin_text(text: str) -> tuple[int | None, bool]:
            cleaned = text.strip()
            if cleaned.isdigit():
                val = int(cleaned)
                return (val, False) if 1 <= val <= 30 else (None, False)
            m = re.match(r"^(\d{1,2})\s*sale\b", cleaned, flags=re.IGNORECASE)
            if m:
                val = int(m.group(1))
                return (val, True) if 1 <= val <= 30 else (None, False)
            return None, False

        sale_boxes = [b for b in boxes if "sale" in b.text.lower()]
        # Tuples of (cx, cy, cost, inline_on_sale)
        coin_entries: list[tuple[float, float, int, bool]] = []
        for b in boxes:
            cost_val, inline_sale = _parse_coin_text(b.text)
            if cost_val is None:
                continue
            # Single-digit SALE coins ("1"/"2") often score 0.55-0.74; HSV badge gates false positives.
            min_score = 0.55 if band_is_live else 0.75
            if b.score >= min_score and _has_coin_badge_xy(b.cx, b.cy):
                coin_entries.append((float(b.cx), float(b.cy), cost_val, inline_sale))

        # Recover orphan SALE badges whose digit OCR was missed or below threshold.
        if band_is_live and sale_boxes:
            for sb in sale_boxes:
                already_matched = any(
                    abs(cx - sb.cx) < 60 * u and 0 < sb.cy - cy < 70 * u
                    for cx, cy, _cost, _sale in coin_entries
                )
                if already_matched:
                    continue
                cand_cx = float(sb.cx)
                cand_cy = max(10.0, float(sb.cy) - 28.0 * u)
                if not _has_coin_badge_xy(cand_cx, cand_cy):
                    continue
                r_crop = max(14, int(30 * u))
                coin_patch = _crop_roi(
                    image,
                    (
                        int(cand_cx) - r_crop,
                        int(cand_cy) - r_crop,
                        r_crop * 2,
                        r_crop * 2,
                    ),
                )
                recovered_cost: int | None = None
                if coin_patch.size > 0 and callable(self.ocr_fn):
                    upscaled = cv2.resize(
                        coin_patch,
                        (0, 0),
                        fx=2.0,
                        fy=2.0,
                        interpolation=cv2.INTER_CUBIC,
                    )
                    m = _INT_RE.search(str(self.ocr_fn(upscaled) or ""))
                    if m:
                        val = int(m.group(0))
                        if 1 <= val <= 30:
                            recovered_cost = val
                if recovered_cost is not None:
                    coin_entries.append((cand_cx, cand_cy, recovered_cost, True))

        row_bucket = max(1, int(220 * u))
        coin_entries.sort(key=lambda item: (item[1] // row_bucket, item[0]))

        offers: list[ShopOffer] = []
        win_w = max(1, int(240 * u))
        win_h = max(1, int(260 * u))
        edge_margin = max(10, int(80 * u))
        for idx, (cb_cx, cb_cy, cost, inline_sale) in enumerate(coin_entries):
            on_sale = inline_sale or any(
                abs(sb.cx - cb_cx) < 60 * u and 0 < sb.cy - cb_cy < 70 * u
                for sb in sale_boxes
            )
            # PM-066 + Opus R10 C1: Symmetric edge clamp [edge_margin, width - edge_margin] so
            # both left-edge and right-edge wide bags drag from inside the sprite body.
            drag_x = min(width - edge_margin, max(edge_margin, int(cb_cx + 45 * u)))
            drag_y = min(height - 10, max(10, int(cb_cy + 65 * u)))
            crop = _crop_roi(image, (drag_x - win_w // 2, drag_y - win_h // 2, win_w, win_h))
            best_name, best_score = _match_best(crop, self.templates.items, scale=(sx, sy))
            item_id = (
                best_name
                if best_name is not None and best_score >= self.item_threshold
                else None
            )
            offers.append(
                ShopOffer(
                    slot_index=idx,
                    item_id=item_id,
                    cost=cost,
                    on_sale=on_sale,
                    confidence=best_score,
                    drag_xy=(drag_x, drag_y),
                )
            )
        return offers

    def parse_shop(self, image: np.ndarray) -> list[ShopOffer]:
        """Match shop offers via dynamic coin OCR when available, else fixed ROIs."""
        if hasattr(self.ocr_fn, "detect_boxes"):
            live_offers = self.detect_live_shop_offers(image)
            if live_offers:
                return live_offers

        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        offers: list[ShopOffer] = []

        scale = self._scale_factors(image)
        for idx in sorted(scaled.shop_slots):
            slot_rect = scaled.shop_slot_rect(idx)
            crop = _crop_roi(image, slot_rect)
            best_name, best_score = _match_best(crop, self.templates.items, scale=scale)
            item_id = (
                best_name
                if best_name is not None and best_score >= self.item_threshold
                else None
            )
            cost: int | None = None
            if (
                self.ocr_fn is not None
                and item_id is not None
                and idx in scaled.shop_price_rois
            ):
                price_crop = _crop_roi(image, scaled.shop_price_rois[idx].to_tuple())
                if price_crop.size > 0:
                    m = _INT_RE.search(self.ocr_fn(price_crop))
                    if m:
                        cost = int(m.group(0))
            offers.append(
                ShopOffer(
                    slot_index=idx,
                    item_id=item_id,
                    cost=cost,
                    confidence=best_score,
                )
            )
        return offers

    def _candidate_rotations(self, item_id: str) -> list[Rotation]:
        if self.catalog is not None and item_id in self.catalog.items:
            item_def = self.catalog.items[item_id]
            return unique_rotations(item_def.cells, item_def.stars)
        if self.multi_rotation:
            return [0, 90, 180, 270]
        return [0]

    def parse_grid(
        self,
        image: np.ndarray,
        *,
        skip_item_templates: bool = False,
    ) -> GridState:
        """Match board items across rotations with greedy cell-level NMS."""
        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        rows = scaled.board_grid.rows
        cols = scaled.board_grid.cols
        unlocked_mask = self.detect_unlocked_mask(image)
        if skip_item_templates or not self.templates.items:
            return GridState(rows=rows, cols=cols, unlocked_mask=unlocked_mask, placed_items=[])

        board_crop = _crop_roi(image, scaled.board_rect())
        if board_crop.size == 0:
            return GridState(rows=rows, cols=cols, unlocked_mask=unlocked_mask, placed_items=[])

        b_h, b_w = board_crop.shape[:2]
        cell_w = scaled.board_grid.width / cols
        cell_h = scaled.board_grid.height / rows
        sx, sy = self._scale_factors(image)

        # (score, footprint_size, item_id, origin, rotation, occupied_cells)
        candidates: list[tuple[float, int, str, Coord, Rotation, tuple[Coord, ...]]] = []

        for item_id, base_tmpl in self.templates.items.items():
            if base_tmpl.size == 0:
                continue
            item_def = (
                self.catalog.items.get(item_id) if self.catalog is not None else None
            )
            for rot in self._candidate_rotations(item_id):
                rot_tmpl = _rotate_image(base_tmpl, rot)
                t_h, t_w = rot_tmpl.shape[:2]
                if sx != 1.0 or sy != 1.0:
                    t_w = max(1, round(t_w * sx))
                    t_h = max(1, round(t_h * sy))
                    rot_tmpl = cv2.resize(rot_tmpl, (t_w, t_h), interpolation=cv2.INTER_AREA)
                if t_h > b_h or t_w > b_w:
                    continue

                res = cv2.matchTemplate(board_crop, rot_tmpl, cv2.TM_CCOEFF_NORMED)
                ys, xs = np.where(res >= self.item_threshold)
                for py, px in zip(ys.tolist(), xs.tolist(), strict=True):
                    score = float(res[py, px])
                    col = max(0, min(cols - 1, round(px / cell_w)))
                    row = max(0, min(rows - 1, round(py / cell_h)))
                    origin = Coord(row=row, col=col)
                    placed_candidate = PlacedItem(
                        instance_id="_tmp",
                        item_id=item_id,
                        origin=origin,
                        rotation=rot,
                    )
                    occ = (
                        placed_candidate.occupied_cells(item_def)
                        if item_def is not None
                        else (origin,)
                    )
                    candidates.append((score, len(occ), item_id, origin, rot, occ))

        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        claimed: set[Coord] = set()
        placed: list[PlacedItem] = []

        for score, _size, item_id, origin, rot, occ in candidates:
            del score
            if any(
                not (0 <= c.row < rows and 0 <= c.col < cols)
                or not unlocked_mask[c.row][c.col]
                or c in claimed
                for c in occ
            ):
                continue
            claimed.update(occ)
            placed.append(
                PlacedItem(
                    instance_id=f"{item_id}_{origin.row}_{origin.col}",
                    item_id=item_id,
                    origin=origin,
                    rotation=rot,
                )
            )

        storage_items: list[str] = []
        for roi in scaled.storage_slots:
            scrop = _crop_roi(image, roi.to_tuple())
            s_name, s_score = _match_best(scrop, self.templates.items, scale=(sx, sy))
            if s_name is not None and s_score >= self.item_threshold:
                storage_items.append(s_name)

        return GridState(
            rows=rows,
            cols=cols,
            unlocked_mask=unlocked_mask,
            placed_items=placed,
            storage_items=storage_items,
        )

    def parse_hud_int(self, image: np.ndarray, roi_name: str) -> int | None:
        """Run `ocr_fn` on a named HUD ROI and return the first parsed integer."""
        if self.ocr_fn is None or roi_name not in self.cal.hud_rois:
            return None
        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        crop = _crop_roi(image, scaled.hud_rois[roi_name].to_tuple())
        if crop.size > 0:
            raw = self.ocr_fn(crop)
            match = _INT_RE.search(raw)
            if match:
                return int(match.group(0))
        if roi_name == "gold":
            detect_boxes = getattr(self.ocr_fn, "detect_boxes", None)
            if detect_boxes is not None:
                # Anchor the expanded fallback band to the calibrated gold ROI so 16:10 tablets
                # (1752x2800) and scaled frames never skew into shop slots or neighbor buttons.
                g_roi = scaled.hud_rois["gold"]
                bx = max(0, g_roi.x - g_roi.width)
                by = max(0, g_roi.y - 20)
                bx2 = min(width, g_roi.x + g_roi.width * 2)
                by2 = min(height, g_roi.y + g_roi.height + 20)
                band = _crop_roi(image, (bx, by, max(0, bx2 - bx), max(0, by2 - by)))
                if band.size > 0:
                    boxes = detect_boxes(band)
                    int_boxes = [b for b in boxes if _INT_RE.search(b.text)]
                    if int_boxes:
                        gold_cx_in_band = (g_roi.x + g_roi.width / 2.0) - bx
                        int_boxes.sort(key=lambda b: (abs(b.cx - gold_cx_in_band), -b.cx))
                        m = _INT_RE.search(int_boxes[0].text)
                        if m:
                            return int(m.group(0))
        return None

    def parse_hud(
        self,
        image: np.ndarray,
        *,
        gold_only: bool = False,
        previous_hud: dict[str, int | None] | None = None,
    ) -> dict[str, int | None]:
        """Parse `gold`, `round`, `lives`, and `trophies` from HUD ROIs.

        When `gold_only=True` (mid-shop refresh where round/lives/trophies cannot change), only
        OCRs `gold` and preserves the other 3 fields from `previous_hud`.
        """
        if gold_only:
            prev = previous_hud or {}
            hud: dict[str, int | None] = {
                "gold": self.parse_hud_int(image, "gold"),
                "round": prev.get("round"),
                "lives": prev.get("lives"),
                "trophies": prev.get("trophies"),
            }
        else:
            hud = {
                name: self.parse_hud_int(image, name)
                for name in ("gold", "round", "lives", "trophies")
            }
        if hud["round"] is not None and hud["round"] > 30:
            hud["round"] = None
        return hud
