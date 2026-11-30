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

    def _scale_factors(self, image: np.ndarray) -> tuple[float, float]:
        height, width = image.shape[:2]
        return (width / self.cal.resolution.width, height / self.cal.resolution.height)

    def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
        """Classify the current screen using `templates.screens`."""
        if not self.templates.screens:
            return ScreenState.UNKNOWN, 0.0

        scale = self._scale_factors(image)
        # Prioritize POPUP over SHOP since dimmed shop Fight! remains visible behind modals.
        popup_tmpl = self.templates.screens.get("popup")
        if popup_tmpl is not None:
            _, popup_score = _match_best(image, {"popup": popup_tmpl}, scale=scale)
            if popup_score >= self.screen_threshold:
                return ScreenState.POPUP, popup_score

        best_name, best_score = _match_best(image, self.templates.screens, scale=scale)
        if best_name is None or best_score < self.screen_threshold:
            return ScreenState.UNKNOWN, best_score

        try:
            state = ScreenState(best_name.upper())
        except ValueError:
            return ScreenState.UNKNOWN, best_score
        return state, best_score

    @staticmethod
    def _corner_median_bmr(cell: np.ndarray, bottom_only: bool = False) -> float:
        """Return median (B - R) of inner corners (gray/neutral bag fabric vs blue stone)."""
        h, w = cell.shape[:2]
        m1 = max(1, min(h, w) // 14)
        m2 = max(m1 + 2, min(h, w) // 5)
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
        return float(np.median(corners[:, 0].astype(np.float32) - corners[:, 2].astype(np.float32)))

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

        use_corner_bmr = False
        bmr_thresh = 7.0
        use_corner_blue = (
            locked_tmpl is not None
            and unlocked_tmpl is not None
            and locked_tmpl.ndim == 3
            and unlocked_tmpl.ndim == 3
        )
        blue_mid = 0.0
        locked_higher_blue = True
        if use_corner_blue:
            lb_bmr = self._corner_median_bmr(locked_tmpl)
            ub_bmr = self._corner_median_bmr(unlocked_tmpl)
            if lb_bmr >= 10.0 and ub_bmr <= 2.0 and (lb_bmr - ub_bmr) >= 12.0:
                use_corner_bmr = True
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
                if use_corner_bmr and crop.size > 0:
                    is_unlocked = self._corner_median_bmr(crop, bottom_only=(r == 0)) < bmr_thresh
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

        # Keep only the 4-connected component anchored at the board center (2, 4)
        # so Storage-overflow or UI edges never create disconnected phantom cells.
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
                comp: set[tuple[int, int]] = {anchor}
                stack = [anchor]
                while stack:
                    cr, cc = stack.pop()
                    for dr, dc in (
                        (-1, 0),
                        (1, 0),
                        (0, -1),
                        (0, 1),
                        (-1, -1),
                        (-1, 1),
                        (1, -1),
                        (1, 1),
                    ):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and mask[nr][nc] and (nr, nc) not in comp:
                            comp.add((nr, nc))
                            stack.append((nr, nc))
                mask = [[(r, c) in comp for c in range(cols)] for r in range(rows)]
        return mask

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
                    thresh = std_threshold
                    if std_threshold == 31.0:
                        thresh = 30.5 if (r in (2, 3) and c in (4, 5, 6)) else 22.0
                    if float(patch.std()) >= thresh:
                        occupied.add(Coord(row=r, col=c))
        return occupied

    def detect_live_shop_offers(self, image: np.ndarray) -> list[ShopOffer]:
        """Detect shop offers dynamically from coin OCR boxes in the shop table."""
        detect_boxes = getattr(self.ocr_fn, "detect_boxes", None)
        if detect_boxes is None:
            return []

        height, width = image.shape[:2]
        sx, sy = self._scale_factors(image)
        bx = max(0, int(40 * sx))
        by = max(0, int(330 * sy))
        bw = max(1, min(width - bx, int(1000 * sx)))
        bh = max(1, min(height - by, int(745 * sy)))
        band = _crop_roi(image, (bx, by, bw, bh))
        boxes = detect_boxes(band, offset_xy=(bx, by))
        if not boxes:
            return []

        coin_boxes = [
            b
            for b in boxes
            if b.text.isdigit() and 1 <= int(b.text) <= 30 and b.score >= 0.75
        ]
        sale_boxes = [b for b in boxes if "sale" in b.text.lower()]
        row_bucket = max(1, int(220 * sy))
        coin_boxes.sort(key=lambda b: (b.cy // row_bucket, b.cx))

        offers: list[ShopOffer] = []
        win_w = max(1, int(240 * sx))
        win_h = max(1, int(260 * sy))
        for idx, cb in enumerate(coin_boxes):
            cost = int(cb.text)
            on_sale = any(
                abs(sb.cx - cb.cx) < 60 * sx and 0 < sb.cy - cb.cy < 70 * sy
                for sb in sale_boxes
            )
            drag_x = min(width - 10, max(10, int(cb.cx + 45 * sx)))
            drag_y = min(height - 10, max(10, int(cb.cy + 65 * sy)))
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

    def parse_grid(self, image: np.ndarray) -> GridState:
        """Match board items across rotations with greedy cell-level NMS."""
        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        rows = scaled.board_grid.rows
        cols = scaled.board_grid.cols
        unlocked_mask = self.detect_unlocked_mask(image)
        if not self.templates.items:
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
                sx, sy = self._scale_factors(image)
                band = _crop_roi(
                    image,
                    (int(380 * sx), int(1090 * sy), int(320 * sx), int(115 * sy)),
                )
                if band.size > 0:
                    boxes = detect_boxes(band)
                    int_boxes = [b for b in boxes if _INT_RE.search(b.text)]
                    if int_boxes:
                        int_boxes.sort(key=lambda b: b.cx, reverse=True)
                        m = _INT_RE.search(int_boxes[0].text)
                        if m:
                            return int(m.group(0))
        return None

    def parse_hud(self, image: np.ndarray) -> dict[str, int | None]:
        """Parse `gold`, `round`, `lives`, and `trophies` from HUD ROIs."""
        hud = {
            name: self.parse_hud_int(image, name)
            for name in ("gold", "round", "lives", "trophies")
        }
        if hud["round"] is not None and hud["round"] > 30:
            hud["round"] = None
        return hud
