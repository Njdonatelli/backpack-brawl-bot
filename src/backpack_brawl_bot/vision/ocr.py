"""Pluggable OCR helpers for Backpack Brawl HUD and shop price crops."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def preprocess_hud_crop(crop: np.ndarray, scale: int = 3) -> np.ndarray:
    """Upscale and binarize a small HUD/price crop to isolate bright digits."""
    if crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop.copy()
    if scale > 1:
        gray = cv2.resize(
            gray,
            (gray.shape[1] * scale, gray.shape[0] * scale),
            interpolation=cv2.INTER_CUBIC,
        )
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


class DigitTemplateOcr:
    """Fast pure-OpenCV multi-digit matcher using 0-9 PNG templates."""

    def __init__(
        self,
        digit_templates: dict[str, np.ndarray],
        threshold: float = 0.72,
    ) -> None:
        self._digits = {k: v for k, v in digit_templates.items() if k in "0123456789" and v.size > 0}
        self._threshold = threshold

    @classmethod
    def from_dir(cls, directory: Path, threshold: float = 0.72) -> DigitTemplateOcr | None:
        """Load `0.png`..`9.png` from `directory`, returning None if empty."""
        if not directory.is_dir():
            return None
        loaded: dict[str, np.ndarray] = {}
        for d in "0123456789":
            p = directory / f"{d}.png"
            if p.is_file():
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is not None and img.size > 0:
                    loaded[d] = img
        return cls(loaded, threshold=threshold) if loaded else None

    def __call__(self, crop: np.ndarray) -> str:
        """Recognize left-to-right digits in `crop`."""
        if crop.size == 0 or not self._digits:
            return ""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        c_h, c_w = gray.shape[:2]
        hits: list[tuple[int, float, str, int]] = []
        for digit, tmpl in self._digits.items():
            t_h, t_w = tmpl.shape[:2]
            if t_h > c_h or t_w > c_w:
                continue
            res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= self._threshold)
            for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
                hits.append((int(x), float(res[y, x]), digit, t_w))

        if not hits:
            return ""
        hits.sort(key=lambda item: item[1], reverse=True)
        kept: list[tuple[int, str]] = []
        occupied_x: list[tuple[int, int]] = []
        for x, _score, digit, width in hits:
            if any(not (x + width * 0.6 <= ox1 or x >= ox2 - width * 0.4) for ox1, ox2 in occupied_x):
                continue
            occupied_x.append((x, x + width))
            kept.append((x, digit))
        kept.sort(key=lambda item: item[0])
        return "".join(d for _, d in kept)


class MaaOcrCallable:
    """Wrap MaaFramework's built-in Context OCR recognition for a cropped ROI."""

    def __init__(self, context: Any) -> None:
        self._context = context

    def __call__(self, crop: np.ndarray) -> str:
        """Run MaaFramework OCR on `crop` and return recognized text."""
        if crop.size == 0 or self._context is None:
            return ""
        h, w = crop.shape[:2]
        detail = self._context.run_recognition(
            "_hud_ocr",
            crop,
            pipeline_override={
                "_hud_ocr": {
                    "recognition": "OCR",
                    "roi": [0, 0, w, h],
                }
            },
        )
        if detail is None or not getattr(detail, "hit", False):
            return ""
        best = getattr(detail, "best_result", None)
        return str(getattr(best, "text", "") or "")


def build_default_ocr(templates_dir: Path | None = None) -> Callable[[np.ndarray], str] | None:
    """Return the best available local OCR callable, or None if unconfigured."""
    if templates_dir is not None:
        digit_ocr = DigitTemplateOcr.from_dir(templates_dir / "digits")
        if digit_ocr is not None:
            return digit_ocr
    return None
