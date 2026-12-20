"""Pluggable OCR helpers for Backpack Brawl HUD, shop coins, and modal buttons."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class OcrBox:
    """Single OCR detection with text, confidence, and pixel bounding box."""

    text: str
    score: float
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> int:
        """Horizontal center in pixels."""
        return self.x + self.w // 2

    @property
    def cy(self) -> int:
        """Vertical center in pixels."""
        return self.y + self.h // 2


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


_RAPID_SINGLETON: Any = None


def _get_rapid_ocr() -> Any:
    """Return a lazily initialized process-wide RapidOCR instance."""
    global _RAPID_SINGLETON
    if _RAPID_SINGLETON is None:
        from rapidocr import RapidOCR

        # Silence empty-crop WARNING spam, skip unnecessary 180-deg text-angle classifier, and cap
        # ORT CPU threads so OCR doesn't thrash against SwiftShader QEMU threads (stays on CPU to
        # avoid ORT/cuDNN CUDA failure 700 on dynamic-width rec crops).
        _RAPID_SINGLETON = RapidOCR(
            params={
                "Global.log_level": "error",
                "Global.use_cls": False,
                "EngineConfig.onnxruntime.intra_op_num_threads": 4,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )
    return _RAPID_SINGLETON


class RapidOcrEngine:
    """Local ONNX PP-OCR engine supporting both HUD crops and full-frame box detection."""

    def __init__(self, upscale_small: float = 2.0) -> None:
        self._upscale_small = upscale_small

    def detect_boxes(self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)) -> list[OcrBox]:
        """Run OCR on `image` and return bounding boxes offset by `offset_xy`."""
        if image.size == 0:
            return []
        h, w = image.shape[:2]
        if min(h, w) < 120:
            scale = self._upscale_small
        elif max(h, w) > 900:
            # Cap full-frame OCR long edge at 960px (high-res tablets stay fast without losing Victory!/Home text).
            scale = min(0.5, 960.0 / float(max(h, w)))
        else:
            scale = 1.0
        inp = (
            cv2.resize(
                image,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
            )
            if scale != 1.0
            else image
        )
        res = _get_rapid_ocr()(inp)
        if res is None or res.txts is None or res.boxes is None:
            return []
        scores = res.scores if res.scores is not None else [1.0] * len(res.txts)
        ox, oy = offset_xy
        out: list[OcrBox] = []
        for txt, box, sc in zip(res.txts, res.boxes, scores, strict=False):
            pts = np.asarray(box, dtype=np.float32)
            x1 = round(float(pts[:, 0].min()) / scale) + ox
            y1 = round(float(pts[:, 1].min()) / scale) + oy
            x2 = round(float(pts[:, 0].max()) / scale) + ox
            y2 = round(float(pts[:, 1].max()) / scale) + oy
            out.append(
                OcrBox(
                    text=str(txt).strip(),
                    score=float(sc),
                    x=x1,
                    y=y1,
                    w=max(1, x2 - x1),
                    h=max(1, y2 - y1),
                )
            )
        return out

    def __call__(self, crop: np.ndarray) -> str:
        """Recognize text in a cropped HUD or price ROI."""
        boxes = self.detect_boxes(crop)
        if not boxes:
            return ""
        joined = " ".join(b.text for b in boxes).strip()
        if joined.lower() == "o":
            return "0"
        return joined


def build_default_ocr(
    templates_dir: Path | None = None,
    prefer_rapidocr: bool = True,
) -> Callable[[np.ndarray], str] | None:
    """Return the best available local OCR callable, or None if unconfigured."""
    if prefer_rapidocr:
        try:
            import rapidocr  # noqa: F401

            return RapidOcrEngine()
        except ImportError:
            pass
    if templates_dir is not None:
        digit_ocr = DigitTemplateOcr.from_dir(templates_dir / "digits")
        if digit_ocr is not None:
            return digit_ocr
    return None
