"""Calibration loading, ROI scaling, and debug overlay rendering."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml
from pydantic import BaseModel, Field


class ResolutionConfig(BaseModel):
    """Reference screen resolution."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)


class BoardGridConfig(BaseModel):
    """Board grid dimensions and bounding box."""

    rows: int = Field(gt=0)
    cols: int = Field(gt=0)
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class RectROI(BaseModel):
    """Rectangular region of interest in pixel coordinates."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    def to_tuple(self) -> tuple[int, int, int, int]:
        """Return (x, y, width, height)."""
        return (self.x, self.y, self.width, self.height)

    def center(self) -> tuple[int, int]:
        """Return (cx, cy) center pixel coordinates."""
        return (self.x + self.width // 2, self.y + self.height // 2)

    def scaled(self, sx: float, sy: float) -> RectROI:
        """Scale ROI by (sx, sy) factors."""
        return RectROI(
            x=max(0, round(self.x * sx)),
            y=max(0, round(self.y * sy)),
            width=max(1, round(self.width * sx)),
            height=max(1, round(self.height * sy)),
        )


class CalibrationConfig(BaseModel):
    """Full screen calibration configuration."""

    resolution: ResolutionConfig
    board_grid: BoardGridConfig
    storage_slots: list[RectROI] = Field(default_factory=list)
    shop_slots: dict[int, RectROI] = Field(default_factory=dict)
    shop_price_rois: dict[int, RectROI] = Field(default_factory=dict)
    hud_rois: dict[str, RectROI] = Field(default_factory=dict)
    buttons: dict[str, RectROI] = Field(default_factory=dict)

    def scale_to(self, height: int, width: int) -> CalibrationConfig:
        """Scale all ROIs proportionally to a target (height, width) image."""
        if height <= 0 or width <= 0:
            raise ValueError(f"Target dimensions must be positive, got ({height}, {width})")
        if width == self.resolution.width and height == self.resolution.height:
            return self

        sx = width / self.resolution.width
        sy = height / self.resolution.height

        return CalibrationConfig(
            resolution=ResolutionConfig(width=width, height=height),
            board_grid=BoardGridConfig(
                rows=self.board_grid.rows,
                cols=self.board_grid.cols,
                x=max(0, round(self.board_grid.x * sx)),
                y=max(0, round(self.board_grid.y * sy)),
                width=max(1, round(self.board_grid.width * sx)),
                height=max(1, round(self.board_grid.height * sy)),
            ),
            storage_slots=[slot.scaled(sx, sy) for slot in self.storage_slots],
            shop_slots={idx: roi.scaled(sx, sy) for idx, roi in self.shop_slots.items()},
            shop_price_rois={idx: roi.scaled(sx, sy) for idx, roi in self.shop_price_rois.items()},
            hud_rois={name: roi.scaled(sx, sy) for name, roi in self.hud_rois.items()},
            buttons={name: roi.scaled(sx, sy) for name, roi in self.buttons.items()},
        )

    def board_rect(self) -> tuple[int, int, int, int]:
        """Return (x, y, width, height) of the entire board grid."""
        g = self.board_grid
        return (g.x, g.y, g.width, g.height)

    def cell_rect(self, row: int, col: int) -> tuple[int, int, int, int]:
        """Return (x, y, width, height) for the given board cell."""
        if not (0 <= row < self.board_grid.rows and 0 <= col < self.board_grid.cols):
            raise IndexError(
                f"Cell ({row}, {col}) out of bounds for "
                f"{self.board_grid.rows}x{self.board_grid.cols} grid"
            )
        cell_w = self.board_grid.width / self.board_grid.cols
        cell_h = self.board_grid.height / self.board_grid.rows
        x = round(self.board_grid.x + col * cell_w)
        y = round(self.board_grid.y + row * cell_h)
        next_x = round(self.board_grid.x + (col + 1) * cell_w)
        next_y = round(self.board_grid.y + (row + 1) * cell_h)
        return (x, y, max(1, next_x - x), max(1, next_y - y))

    def cell_center(self, row: int, col: int) -> tuple[int, int]:
        """Return (cx, cy) center pixel coordinates for the given board cell."""
        x, y, w, h = self.cell_rect(row, col)
        return (x + w // 2, y + h // 2)

    def shop_slot_rect(self, idx: int) -> tuple[int, int, int, int]:
        """Return (x, y, width, height) for the given shop slot index."""
        return self.shop_slots[idx].to_tuple()

    def button_center(self, name: str) -> tuple[int, int]:
        """Return (cx, cy) center pixel coordinates for the named button."""
        return self.buttons[name].center()


def load_calibration(path: Path | None = None) -> CalibrationConfig:
    """Load calibration YAML into a validated CalibrationConfig."""
    repo_root = Path(__file__).resolve().parents[3]
    resolved = path or (repo_root / "config" / "calibration_1080x2400.yaml")
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    return CalibrationConfig.model_validate(raw)


def render_debug_overlay(image: np.ndarray, cal: CalibrationConfig) -> np.ndarray:
    """Draw grid cells, shop slots, storage slots, HUD ROIs, and buttons on a copy."""
    height, width = image.shape[:2]
    scaled = cal.scale_to(height, width)
    canvas = image.copy()

    for r in range(scaled.board_grid.rows):
        for c in range(scaled.board_grid.cols):
            x, y, w, h = scaled.cell_rect(r, c)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 0), 1)

    for idx, roi in scaled.shop_slots.items():
        x, y, w, h = roi.to_tuple()
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 165, 0), 2)
        cv2.putText(
            canvas, f"shop_{idx}", (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1
        )

    for idx, roi in enumerate(scaled.storage_slots):
        x, y, w, h = roi.to_tuple()
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 255, 0), 2)
        cv2.putText(
            canvas, f"stor_{idx}", (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1
        )

    for name, roi in scaled.hud_rois.items():
        x, y, w, h = roi.to_tuple()
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 200, 255), 2)
        cv2.putText(
            canvas, name, (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1
        )

    for name, roi in scaled.buttons.items():
        x, y, w, h = roi.to_tuple()
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 100, 255), 2)
        cv2.putText(
            canvas, name, (x + 4, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 1
        )

    return canvas
