"""Fast multi-scale OpenCV shop-slot sprite matcher."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from backpack_brawl_bot.vision.calibration import CalibrationConfig
from backpack_brawl_bot.vision.templates import _crop_roi


@dataclass(frozen=True)
class ShopMatchResult:
    """Result of matching a single shop slot crop against item templates."""

    item_id: str | None
    confidence: float
    is_confident: bool
    best_candidate: str | None = None
    scale: float = 1.0


@dataclass(frozen=True)
class _PreparedTemplate:
    """Preprocessed grayscale template at multiple scales plus a coarse thumbnail."""

    item_id: str
    coarse: np.ndarray
    scaled_grays: tuple[tuple[float, np.ndarray], ...]


def _tight_crop_gray(img: np.ndarray) -> np.ndarray | None:
    """Convert BGRA/BGR template to tight-cropped grayscale around non-transparent pixels."""
    if img is None or img.size == 0:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        ys, xs = np.where(alpha > 20)
        if ys.size == 0 or xs.size == 0:
            return None
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        bgr = img[y1:y2, x1:x2, :3]
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


class ShopMatcher:
    """Two-stage coarse-to-fine multi-scale OpenCV sprite matcher for shop slots."""

    def __init__(
        self,
        template_dir: Path | None = None,
        *,
        confidence_threshold: float = 0.55,
        scales: tuple[float, ...] = (0.45, 0.55, 0.65, 0.75, 0.85),
        coarse_size: int = 28,
        top_k: int = 12,
        allowed_ids: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.scales = scales
        self.coarse_size = coarse_size
        self.top_k = top_k
        self._allowed_ids: frozenset[str] | None = (
            frozenset(allowed_ids) if allowed_ids is not None else None
        )

        repo_root = Path(__file__).resolve().parents[3]
        self.template_dir = template_dir or (repo_root / "assets" / "templates" / "items_wiki")
        self._templates: list[_PreparedTemplate] = self._load_templates(self.template_dir)

    @property
    def template_count(self) -> int:
        """Number of loaded item templates."""
        return len(self._templates)

    def _load_templates(self, directory: Path) -> list[_PreparedTemplate]:
        if not directory.is_dir():
            return []
        prepared: list[_PreparedTemplate] = []
        for path in sorted(directory.glob("*.png")):
            if self._allowed_ids is not None and path.stem not in self._allowed_ids:
                continue
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            gray = _tight_crop_gray(raw)
            if gray is None or gray.shape[0] < 8 or gray.shape[1] < 8:
                continue
            coarse = cv2.resize(
                gray,
                (self.coarse_size, self.coarse_size),
                interpolation=cv2.INTER_AREA,
            )
            scaled_list: list[tuple[float, np.ndarray]] = []
            for s in self.scales:
                w = max(8, round(gray.shape[1] * s))
                h = max(8, round(gray.shape[0] * s))
                resized = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
                scaled_list.append((s, resized))
            prepared.append(
                _PreparedTemplate(
                    item_id=path.stem,
                    coarse=coarse,
                    scaled_grays=tuple(scaled_list),
                )
            )
        return prepared

    def match_slot(self, slot_bgr: np.ndarray) -> ShopMatchResult:
        """Match a single shop slot BGR crop against all loaded templates.

        Returns ShopMatchResult with `item_id=None` and `is_confident=False` when
        confidence is below `confidence_threshold` or no templates are loaded.
        """
        if slot_bgr is None or slot_bgr.size == 0 or not self._templates:
            return ShopMatchResult(item_id=None, confidence=0.0, is_confident=False)

        slot_gray = (
            cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY) if slot_bgr.ndim == 3 else slot_bgr
        )
        sh, sw = slot_gray.shape[:2]
        if sh < 12 or sw < 12 or int(slot_gray.max()) - int(slot_gray.min()) < 2:
            return ShopMatchResult(item_id=None, confidence=0.0, is_confident=False)

        # Stage 1: coarse ranking on downsampled slot
        coarse_slot_size = max(self.coarse_size + 8, round(self.coarse_size * 1.8))
        slot_coarse = cv2.resize(
            slot_gray,
            (coarse_slot_size, coarse_slot_size),
            interpolation=cv2.INTER_AREA,
        )
        coarse_scores: list[tuple[float, _PreparedTemplate]] = []
        for tmpl in self._templates:
            res = cv2.matchTemplate(slot_coarse, tmpl.coarse, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            coarse_scores.append((float(max_val), tmpl))

        coarse_scores.sort(key=lambda x: x[0], reverse=True)
        candidates = [tmpl for _, tmpl in coarse_scores[: self.top_k]]

        # Stage 2: fine multi-scale matching on top-K candidates
        best_score = -1.0
        best_id: str | None = None
        best_scale = 1.0

        for tmpl in candidates:
            for scale, tmpl_img in tmpl.scaled_grays:
                th, tw = tmpl_img.shape[:2]
                if th > sh or tw > sw:
                    continue
                res = cv2.matchTemplate(slot_gray, tmpl_img, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                if max_val > best_score:
                    best_score = float(max_val)
                    best_id = tmpl.item_id
                    best_scale = scale

        if best_id is None or best_score < self.confidence_threshold:
            return ShopMatchResult(
                item_id=None,
                confidence=max(0.0, best_score),
                is_confident=False,
                best_candidate=best_id,
                scale=best_scale,
            )

        return ShopMatchResult(
            item_id=best_id,
            confidence=best_score,
            is_confident=True,
            best_candidate=best_id,
            scale=best_scale,
        )

    def match_shop_slots(
        self,
        image_bgr: np.ndarray,
        cal: CalibrationConfig,
    ) -> dict[int, ShopMatchResult]:
        """Slice and match all calibrated shop slots in `image_bgr`."""
        height, width = image_bgr.shape[:2]
        scaled = cal.scale_to(height, width)
        results: dict[int, ShopMatchResult] = {}
        for idx in sorted(scaled.shop_slots):
            crop = _crop_roi(image_bgr, scaled.shop_slot_rect(idx))
            results[idx] = self.match_slot(crop)
        return results
