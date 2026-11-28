"""Template loading and board/shop ROI slicing utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from backpack_brawl_bot.vision.calibration import CalibrationConfig


@dataclass(frozen=True)
class TemplateLibrary:
    """In-memory collection of BGR templates grouped by category."""

    screens: dict[str, np.ndarray] = field(default_factory=dict)
    items: dict[str, np.ndarray] = field(default_factory=dict)
    ui: dict[str, np.ndarray] = field(default_factory=dict)


def _load_png_dir(directory: Path) -> dict[str, np.ndarray]:
    """Load all readable PNG images in `directory` keyed by filename stem."""
    if not directory.is_dir():
        return {}
    loaded: dict[str, np.ndarray] = {}
    for path in sorted(directory.glob("*.png")):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            loaded[path.stem] = img
    return loaded


def load_templates(base_dir: Path | None = None) -> TemplateLibrary:
    """Load labeled PNG templates from `assets/templates/{screens,items,ui}/`."""
    repo_root = Path(__file__).resolve().parents[3]
    root = base_dir or (repo_root / "assets" / "templates")
    return TemplateLibrary(
        screens=_load_png_dir(root / "screens"),
        items=_load_png_dir(root / "items"),
        ui=_load_png_dir(root / "ui"),
    )


def _crop_roi(image: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    """Safely crop `(x, y, width, height)` from `image`."""
    img_h, img_w = image.shape[:2]
    x, y, w, h = rect
    x1 = max(0, min(x, img_w))
    y1 = max(0, min(y, img_h))
    x2 = max(x1, min(x + w, img_w))
    y2 = max(y1, min(y + h, img_h))
    return image[y1:y2, x1:x2]


def slice_board_and_shop(
    image: np.ndarray,
    cal: CalibrationConfig,
    out_dir: Path,
) -> list[Path]:
    """Crop every grid cell and shop slot into PNG files in `out_dir`."""
    height, width = image.shape[:2]
    scaled = cal.scale_to(height, width)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for row in range(scaled.board_grid.rows):
        for col in range(scaled.board_grid.cols):
            crop = _crop_roi(image, scaled.cell_rect(row, col))
            if crop.size == 0:
                continue
            out_path = out_dir / f"cell_r{row}_c{col}.png"
            if cv2.imwrite(str(out_path), crop):
                written.append(out_path)

    for idx in sorted(scaled.shop_slots):
        crop = _crop_roi(image, scaled.shop_slot_rect(idx))
        if crop.size == 0:
            continue
        out_path = out_dir / f"shop_{idx}.png"
        if cv2.imwrite(str(out_path), crop):
            written.append(out_path)

    return written
