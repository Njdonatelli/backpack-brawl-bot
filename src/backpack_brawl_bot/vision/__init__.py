"""OpenCV vision, calibration, and template recognition pipeline."""

from backpack_brawl_bot.vision.calibration import (
    BoardGridConfig,
    CalibrationConfig,
    RectROI,
    ResolutionConfig,
    load_calibration,
    render_debug_overlay,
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
    "RectROI",
    "ResolutionConfig",
    "TemplateLibrary",
    "load_calibration",
    "load_templates",
    "render_debug_overlay",
    "slice_board_and_shop",
]
