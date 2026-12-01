"""OpenCV vision, calibration, OCR, and template matching for Backpack Brawl."""

from __future__ import annotations

from backpack_brawl_bot.vision.battle_log import (
    BattleLogAssessment,
    CombatSideStats,
    assess_battle_log,
    capture_and_assess_battle_log,
    detect_extra_heart_offer,
    parse_fight_statistics_boxes,
)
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
    "BattleLogAssessment",
    "BoardGridConfig",
    "BoardRecognizer",
    "CalibrationConfig",
    "CombatSideStats",
    "DigitTemplateOcr",
    "MaaOcrCallable",
    "OcrBox",
    "RapidOcrEngine",
    "RectROI",
    "ResolutionConfig",
    "TemplateLibrary",
    "assess_battle_log",
    "build_default_ocr",
    "capture_and_assess_battle_log",
    "detect_extra_heart_offer",
    "load_calibration",
    "load_templates",
    "parse_fight_statistics_boxes",
    "preprocess_hud_crop",
    "render_debug_overlay",
    "slice_board_and_shop",
]
