"""Fast ONNXRuntime YOLO-OBB detector for Backpack Brawl Board & Storage items and bags."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from backpack_brawl_bot.models.schemas import Coord
from backpack_brawl_bot.vision.calibration import CalibrationConfig

_LOGGER = logging.getLogger(__name__)
ROI_Y0_FRAC = 0.495
ROI_Y1_FRAC = 1.000

OBB_CLASS_NAMES: tuple[str, ...] = (
    "bag_1x1",
    "bag_1x2",
    "bag_1x3",
    "bag_2x2",
    "bag_2x3",
    "item_1x1",
    "item_1x2",
    "item_1x3",
    "item_2x2",
    "item_2x3",
    "item_1x4",
)

# Canonical (short_side, long_side) cell dimensions for each OBB class.
_CLASS_CELL_DIMS: dict[int, tuple[int, int]] = {
    0: (1, 1),  # bag_1x1
    1: (1, 2),  # bag_1x2
    2: (1, 3),  # bag_1x3
    3: (2, 2),  # bag_2x2
    4: (2, 3),  # bag_2x3
    5: (1, 1),  # item_1x1
    6: (1, 2),  # item_1x2
    7: (1, 3),  # item_1x3
    8: (2, 2),  # item_2x2
    9: (2, 3),  # item_2x3
    10: (1, 4),  # item_1x4
}

DEFAULT_ONNX_PATH = Path(__file__).resolve().parents[3] / "models" / "bbb_obb.onnx"


@dataclass(frozen=True)
class ObbDetection:
    """Single oriented bounding box detection mapped to full-frame pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    is_bag: bool
    cx: int
    cy: int
    w_px: float
    h_px: float
    angle_deg: float
    w_cells: int
    h_cells: int
    region: Literal["board", "storage"]
    is_crooked: bool


@dataclass(frozen=True)
class BoardObbObject:
    """Detected board item snapped onto its grid cells for OR-Tools CP-SAT repacking."""

    obj_id: str
    class_name: str
    confidence: float
    cx: int
    cy: int
    cells: tuple[Coord, ...]
    w_cells: int
    h_cells: int
    is_crooked: bool


def _letterbox(
    img: np.ndarray,
    new_shape: int = 640,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nw, nh = round(w * r), round(h * r)
    dw = (new_shape - nw) / 2.0
    dh = (new_shape - nh) / 2.0
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    out = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (dw, dh)


def storage_pill_bounds(
    scaled_cal: CalibrationConfig,
    fh: int,
    fw: int,
) -> tuple[int, int, int, int]:
    """Return `(x0, y0, x1, y1)` exclusion bounds for the 'Storage ▲' toggle pill.

    Derives bounds from the calibrated `storage_open` button ROI when present, falling back
    to the height-locked playfield (`board_grid`) center so 16:10 tablets (`1752x2800`) never
    over-mask Storage slots 2-3 with full-frame width fractions (`fw * 0.36..0.64`).
    """
    roi = scaled_cal.buttons.get("storage_open")
    if roi is not None and roi.width > 0 and roi.height > 0:
        pad_x = max(2, round(roi.width * 0.03))
        pad_y = max(2, round(roi.height * 0.05))
        x0 = max(0, roi.x - pad_x)
        y0 = max(0, roi.y - pad_y)
        x1 = min(fw, roi.x + roi.width + pad_x)
        y1 = min(fh, roi.y + roi.height + pad_y)
        return x0, y0, x1, y1

    play_x0 = int(scaled_cal.board_grid.x)
    play_w = max(64, int(scaled_cal.board_grid.width))
    board_bottom = int(scaled_cal.board_grid.y + scaled_cal.board_grid.height)
    cell_h = scaled_cal.board_grid.height / max(1, scaled_cal.board_grid.rows)
    x0 = max(0, play_x0 + round(play_w * 0.38))
    x1 = min(fw, play_x0 + round(play_w * 0.62))
    y0 = max(0, int(board_bottom + cell_h * 0.15))
    y1 = min(fh, max(int(fh * 0.880), int(board_bottom + cell_h * 0.85)))
    return x0, y0, x1, y1


def _oriented_cell_dims(class_id: int, w_px: float, h_px: float, angle_deg: float) -> tuple[int, int]:
    """Return current screen-oriented `(w_cells, h_cells)` accounting for box aspect & angle."""
    short_c, long_c = _CLASS_CELL_DIMS.get(class_id, (1, 1))
    if short_c == long_c:
        return short_c, long_c
    # Determine whether the long axis of the OBB is closer to horizontal or vertical on screen.
    rad = math.radians(angle_deg)
    if w_px >= h_px:
        dx, dy = abs(math.cos(rad)), abs(math.sin(rad))
    else:
        dx, dy = abs(math.sin(rad)), abs(math.cos(rad))
    if dx >= dy:
        return long_c, short_c
    return short_c, long_c


class ObbDetector:
    """CPU-fast ONNXRuntime YOLO11-OBB detector for Backpack Brawl Board & Storage."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        conf_threshold: float = 0.32,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
    ) -> None:
        self._model_path = Path(model_path) if model_path is not None else DEFAULT_ONNX_PATH
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        self._imgsz = imgsz
        self._session: Any = None
        self._input_name: str = "images"
        self._available = False
        self._load_session()

    def _load_session(self) -> None:
        if not self._model_path.exists():
            return
        try:
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except (OSError, RuntimeError, ValueError) as exc:
                    _LOGGER.debug("ORT preload_dlls skipped: %s", exc)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            avail = ort.get_available_providers()
            providers: list[Any] = (
                [
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                    "CPUExecutionProvider",
                ]
                if "CUDAExecutionProvider" in avail
                else ["CPUExecutionProvider"]
            )
            sess = ort.InferenceSession(
                str(self._model_path),
                sess_options=so,
                providers=providers,
            )
            self._session = sess
            self._input_name = sess.get_inputs()[0].name
            self._available = True
        except (ImportError, OSError, RuntimeError):
            self._session = None
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available and self._session is not None

    def detect(
        self,
        frame: np.ndarray,
        cal: CalibrationConfig,
        *,
        conf_threshold: float | None = None,
    ) -> list[ObbDetection]:
        """Run OBB detection on the Board+Storage region of a full phone screenshot."""
        if not self.is_available or frame is None or getattr(frame, "ndim", 0) < 3:
            return []
        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        if fh < 128 or fw < 128:
            return []

        y0 = int(fh * ROI_Y0_FRAC)
        y1 = int(fh * ROI_Y1_FRAC)
        roi = frame[y0:y1, :]
        if roi.size == 0:
            return []

        lb, ratio, (dw, dh) = _letterbox(roi, self._imgsz)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        raw_out = self._session.run(None, {self._input_name: blob})[0]
        # Ultralytics YOLO-OBB ONNX output: (1, 4 + nc + 1, N) -> transpose to (N, 4 + nc + 1)
        preds = raw_out[0]
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        nc = len(OBB_CLASS_NAMES)
        if preds.shape[1] < 5 + nc:
            return []

        cls_scores = preds[:, 4 : 4 + nc]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(preds)), cls_ids]
        thr = self._conf_threshold if conf_threshold is None else conf_threshold
        keep = confs >= thr
        if not np.any(keep):
            return []

        preds_k = preds[keep]
        cls_k = cls_ids[keep]
        confs_k = confs[keep]

        # Convert letterbox OBBs back to full-frame pixel coordinates.
        cx_arr = (preds_k[:, 0] - dw) / ratio
        cy_arr = (preds_k[:, 1] - dh) / ratio + y0
        w_arr = preds_k[:, 2] / ratio
        h_arr = preds_k[:, 3] / ratio
        ang_rad = preds_k[:, 4 + nc]
        ang_deg = np.degrees(ang_rad)

        # Rotated NMS per region/global to suppress duplicate overlapping boxes.
        rboxes = [
            ((float(cx_arr[i]), float(cy_arr[i])), (float(w_arr[i]), float(h_arr[i])), float(ang_deg[i]))
            for i in range(len(preds_k))
        ]
        indices = cv2.dnn.NMSBoxesRotated(
            rboxes,
            [float(c) for c in confs_k],
            score_threshold=float(thr),
            nms_threshold=float(self._iou_threshold),
        )
        if indices is None or len(indices) == 0:
            return []

        scaled_cal = cal.scale_to(fh, fw)
        board_bottom = scaled_cal.board_grid.y + scaled_cal.board_grid.height
        scaled_cell_h = scaled_cal.board_grid.height / max(1, scaled_cal.board_grid.rows)
        storage_y_thresh = max(int(fh * 0.844), int(board_bottom + scaled_cell_h * 0.35))
        pill_x0, pill_y0, pill_x1, pill_y1 = storage_pill_bounds(scaled_cal, fh, fw)

        detections: list[ObbDetection] = []
        for raw_idx in np.array(indices).reshape(-1):
            i = int(raw_idx)
            cid = int(cls_k[i])
            cx = round(float(cx_arr[i]))
            cy = round(float(cy_arr[i]))
            # Never emit a detection centered inside the "Storage ▲" toggle pill.
            if pill_x0 <= cx <= pill_x1 and min(storage_y_thresh, pill_y0) <= cy <= pill_y1:
                continue
            wp = float(w_arr[i])
            hp = float(h_arr[i])
            ad = float(ang_deg[i])
            region: Literal["board", "storage"] = "storage" if cy >= storage_y_thresh else "board"
            is_bag = cid < 5
            # On the board, seated bags are background — ignore any stray bag detections on board.
            if region == "board" and is_bag:
                continue
            wc, hc = _oriented_cell_dims(cid, wp, hp, ad)
            rem = abs(ad) % 90.0
            tilt_from_axis = min(rem, 90.0 - rem)
            is_crooked = region == "board" and tilt_from_axis > 12.0
            detections.append(
                ObbDetection(
                    class_id=cid,
                    class_name=OBB_CLASS_NAMES[cid],
                    confidence=float(confs_k[i]),
                    is_bag=is_bag,
                    cx=cx,
                    cy=cy,
                    w_px=wp,
                    h_px=hp,
                    angle_deg=ad,
                    w_cells=wc,
                    h_cells=hc,
                    region=region,
                    is_crooked=is_crooked,
                )
            )

        detections.sort(key=lambda d: (0 if d.region == "board" else 1, d.cx, d.cy))
        return detections

    def detect_storage_blobs(
        self,
        frame: np.ndarray,
        cal: CalibrationConfig,
        *,
        conf_threshold: float = 0.30,
    ) -> list[dict[str, Any]]:
        """Return Storage detections formatted as drop-in replacements for `_find_storage_item_blobs`."""
        dets = self.detect(frame, cal, conf_threshold=conf_threshold)
        out: list[dict[str, Any]] = []
        for d in dets:
            if d.region != "storage":
                continue
            bw = max(12, round(d.w_px))
            bh = max(12, round(d.h_px))
            out.append(
                {
                    "x": d.cx,
                    "y": d.cy,
                    "bx": max(0, d.cx - bw // 2),
                    "by": max(0, d.cy - bh // 2),
                    "w": bw,
                    "h": bh,
                    "area": bw * bh,
                    "is_likely_bag": d.is_bag,
                    "est_width_cells": d.w_cells,
                    "est_height_cells": d.h_cells,
                    "obb_class": d.class_name,
                    "obb_conf": round(d.confidence, 3),
                    "obb_angle_deg": round(d.angle_deg, 1),
                }
            )
        out.sort(key=lambda b: (b["x"], b["y"]))
        return out

    def detect_board_objects(
        self,
        frame: np.ndarray,
        cal: CalibrationConfig,
        unlocked_mask: list[list[bool]],
        *,
        occupied_cells: set[Coord] | None = None,
        conf_threshold: float = 0.34,
    ) -> list[BoardObbObject]:
        """Snap detected board items onto exact non-overlapping occupied unlocked `Coord` footprints."""
        dets = [d for d in self.detect(frame, cal, conf_threshold=conf_threshold) if d.region == "board"]
        if not dets:
            return []
        rows = min(len(unlocked_mask), cal.board_grid.rows)
        cols = min(len(unlocked_mask[0]), cal.board_grid.cols) if rows else 0
        if rows == 0 or cols == 0:
            return []
        cell_w = float(cal.board_grid.width) / cols
        cell_h = float(cal.board_grid.height) / rows

        # Process highest-confidence detections first so cells are claimed cleanly.
        dets.sort(key=lambda d: d.confidence, reverse=True)
        claimed: set[Coord] = set()
        objects: list[BoardObbObject] = []

        for idx, d in enumerate(dets):
            # Snap oriented `(w_cells, h_cells)` top-left origin around `(cx, cy)`.
            col_f = (d.cx - cal.board_grid.x) / cell_w - d.w_cells / 2.0
            row_f = (d.cy - cal.board_grid.y) / cell_h - d.h_cells / 2.0
            c0 = max(0, min(cols - d.w_cells, round(col_f)))
            r0 = max(0, min(rows - d.h_cells, round(row_f)))

            # Try exact snapped footprint; if clipped by locked/claimed cells, check ±1 shift.
            best_cells: tuple[Coord, ...] | None = None
            for dr, dc in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
                rr0, cc0 = r0 + dr, c0 + dc
                if rr0 < 0 or cc0 < 0 or rr0 + d.h_cells > rows or cc0 + d.w_cells > cols:
                    continue
                cand = tuple(
                    Coord(row=rr, col=cc)
                    for rr in range(rr0, rr0 + d.h_cells)
                    for cc in range(cc0, cc0 + d.w_cells)
                )
                if all(
                    unlocked_mask[c.row][c.col]
                    and c not in claimed
                    and (occupied_cells is None or c in occupied_cells)
                    for c in cand
                ):
                    best_cells = cand
                    break

            if best_cells is None:
                continue
            claimed.update(best_cells)
            objects.append(
                BoardObbObject(
                    obj_id=f"obb_{idx}_{d.class_name}",
                    class_name=d.class_name,
                    confidence=d.confidence,
                    cx=d.cx,
                    cy=d.cy,
                    cells=best_cells,
                    w_cells=d.w_cells,
                    h_cells=d.h_cells,
                    is_crooked=d.is_crooked,
                )
            )
        return objects


_SINGLETON_DETECTOR: ObbDetector | None = None


def get_default_obb_detector() -> ObbDetector:
    """Return cached default ObbDetector (reloading if model appeared since startup)."""
    global _SINGLETON_DETECTOR
    if _SINGLETON_DETECTOR is None or (
        not _SINGLETON_DETECTOR.is_available and DEFAULT_ONNX_PATH.exists()
    ):
        _SINGLETON_DETECTOR = ObbDetector()
    return _SINGLETON_DETECTOR
