"""OpenCV vision, calibration, OCR, and template matching for Backpack Brawl."""

from __future__ import annotations

from backpack_brawl_bot.vision.calibration import (
    BoardGridConfig,
    CalibrationConfig,
    RectROI,
    ResolutionConfig,
    load_calibration,
    render_debug_overlay,
)
from backpack_brawl_bot.vision.ocr import (
    DigitTemplateOcr,
    MaaOcrCallable,
    OcrBox,
    RapidOcrEngine,
    build_default_ocr,
    preprocess_hud_crop,
)
from backpack_brawl_bot.vision.recognizer import BoardRecognizer
from backpack_brawl_bot.vision.templates import (
    TemplateLibrary,
    load_templates,
    slice_board_and_shop,
)

__all__ = [
    "BoardGridConfig",
    "BoardRecognizer",
    "CalibrationConfig",
    "DigitTemplateOcr",
    "MaaOcrCallable",
    "OcrBox",
    "RapidOcrEngine",
    "RectROI",
    "ResolutionConfig",
    "TemplateLibrary",
    "build_default_ocr",
    "load_calibration",
    "load_templates",
    "preprocess_hud_crop",
    "render_debug_overlay",
    "slice_board_and_shop",
]
