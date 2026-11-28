"""OpenCV template-matching recognizer for screens, shop, grid, and HUD."""

from __future__ import annotations

import re
from collections.abc import Callable

import cv2
import numpy as np

from backpack_brawl_bot.models.schemas import (
    Coord,
    GridState,
    PlacedItem,
    ScreenState,
    ShopOffer,
)
from backpack_brawl_bot.vision.calibration import CalibrationConfig
from backpack_brawl_bot.vision.templates import TemplateLibrary, _crop_roi

_INT_RE = re.compile(r"\d+")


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
        ocr_fn: Callable[[np.ndarray], str] | None = None,
    ) -> None:
        self.cal = cal
        self.templates = templates
        self.screen_threshold = screen_threshold
        self.item_threshold = item_threshold
        self.ocr_fn = ocr_fn

    def _scale_factors(self, image: np.ndarray) -> tuple[float, float]:
        height, width = image.shape[:2]
        return (width / self.cal.resolution.width, height / self.cal.resolution.height)

    def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
        """Classify the current screen using `templates.screens`."""
        if not self.templates.screens:
            return ScreenState.UNKNOWN, 0.0

        best_name, best_score = _match_best(
            image, self.templates.screens, scale=self._scale_factors(image)
        )
        if best_name is None or best_score < self.screen_threshold:
            return ScreenState.UNKNOWN, best_score

        try:
            state = ScreenState(best_name.upper())
        except ValueError:
            return ScreenState.UNKNOWN, best_score
        return state, best_score

    def parse_shop(self, image: np.ndarray) -> list[ShopOffer]:
        """Match each calibrated shop slot against `templates.items`."""
        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        offers: list[ShopOffer] = []

        scale = self._scale_factors(image)
        for idx in sorted(scaled.shop_slots):
            crop = _crop_roi(image, scaled.shop_slot_rect(idx))
            best_name, best_score = _match_best(crop, self.templates.items, scale=scale)
            item_id = (
                best_name
                if best_name is not None and best_score >= self.item_threshold
                else None
            )
            offers.append(
                ShopOffer(
                    slot_index=idx,
                    item_id=item_id,
                    confidence=best_score,
                )
            )
        return offers

    def parse_grid(self, image: np.ndarray) -> GridState:
        """Match each calibrated board cell against `templates.items`."""
        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        rows = scaled.board_grid.rows
        cols = scaled.board_grid.cols
        unlocked_mask = [[True] * cols for _ in range(rows)]
        placed: list[PlacedItem] = []

        scale = self._scale_factors(image)
        for r in range(rows):
            for c in range(cols):
                crop = _crop_roi(image, scaled.cell_rect(r, c))
                best_name, best_score = _match_best(crop, self.templates.items, scale=scale)
                if best_name is not None and best_score >= self.item_threshold:
                    placed.append(
                        PlacedItem(
                            instance_id=f"{best_name}_{r}_{c}",
                            item_id=best_name,
                            origin=Coord(row=r, col=c),
                            rotation=0,
                        )
                    )

        return GridState(
            rows=rows,
            cols=cols,
            unlocked_mask=unlocked_mask,
            placed_items=placed,
        )

    def parse_hud_int(self, image: np.ndarray, roi_name: str) -> int | None:
        """Run `ocr_fn` on a named HUD ROI and return the first parsed integer."""
        if self.ocr_fn is None or roi_name not in self.cal.hud_rois:
            return None
        height, width = image.shape[:2]
        scaled = self.cal.scale_to(height, width)
        crop = _crop_roi(image, scaled.hud_rois[roi_name].to_tuple())
        if crop.size == 0:
            return None
        raw = self.ocr_fn(crop)
        match = _INT_RE.search(raw)
        return int(match.group(0)) if match else None

    def parse_hud(self, image: np.ndarray) -> dict[str, int | None]:
        """Parse `gold`, `round`, `lives`, and `trophies` from HUD ROIs."""
        return {
            name: self.parse_hud_int(image, name)
            for name in ("gold", "round", "lives", "trophies")
        }
