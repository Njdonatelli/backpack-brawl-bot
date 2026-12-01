"""Fast rotation-aware, self-learning board-cell item recognizer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import (
    Coord,
    PlacedItem,
    Rotation,
    rotate_cells,
    unique_rotations,
)
from backpack_brawl_bot.vision.calibration import CalibrationConfig


@dataclass(frozen=True)
class BoardMatchHit:
    """Single visually recognized item on the board grid."""

    item_id: str
    origin: Coord
    rotation: Rotation
    confidence: float
    occupied_cells: tuple[Coord, ...]


@dataclass(frozen=True)
class _PreparedBoardSprite:
    """Preprocessed sprite for a specific `(item_id, rotation)`."""

    item_id: str
    rotation: Rotation
    h_cells: int
    w_cells: int
    rel_cells: tuple[Coord, ...]
    bgr: np.ndarray
    mask: np.ndarray
    hsv_hist: np.ndarray
    thumb_vec: np.ndarray
    thumb_mask: np.ndarray


def _rotate_img(img: np.ndarray, rot: Rotation) -> np.ndarray:
    if rot == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _tight_crop_bgra(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Return tight-cropped `(bgr, alpha_mask_u8)` around non-transparent pixels."""
    if raw is None or raw.size == 0:
        return None
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3]
        ys, xs = np.where(alpha > 30)
        if ys.size == 0 or xs.size == 0:
            return None
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        bgr = raw[y1:y2, x1:x2, :3].copy()
        mask = (alpha[y1:y2, x1:x2] > 30).astype(np.uint8) * 255
        return bgr, mask
    if raw.ndim == 3:
        mask = np.full(raw.shape[:2], 255, dtype=np.uint8)
        return raw.copy(), mask
    bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    mask = np.full(raw.shape[:2], 255, dtype=np.uint8)
    return bgr, mask


def _hsv_hist(bgr: np.ndarray, mask_u8: np.ndarray | None = None) -> np.ndarray:
    """Compute normalized 2D Hue-Saturation histogram for color consistency verification."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask_u8, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L2)
    return hist.astype(np.float32)


def _masked_ncc(patch_bgr: np.ndarray, tmpl_bgr: np.ndarray, mask_u8: np.ndarray) -> float:
    """Compute normalized cross-correlation over foreground pixels (`mask_u8 > 0`)."""
    if patch_bgr.shape != tmpl_bgr.shape:
        patch_bgr = cv2.resize(
            patch_bgr,
            (tmpl_bgr.shape[1], tmpl_bgr.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    fg = mask_u8 > 0
    if int(fg.sum()) < 16:
        return 0.0
    p = patch_bgr[fg].astype(np.float32).reshape(-1)
    t = tmpl_bgr[fg].astype(np.float32).reshape(-1)
    p -= p.mean()
    t -= t.mean()
    denom = float(np.linalg.norm(p) * np.linalg.norm(t))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(p, t) / denom)


class BoardItemRecognizer:
    """Identifies placed items and rotations on occupied board cells.

    Loads templates from `items_live/` (self-learned exact in-game crops), `items/`
    (calibrated starter crops), and `items_wiki/` (catalog-filtered wiki icons).
    """

    def __init__(
        self,
        catalog: Catalog,
        template_dirs: tuple[Path, ...] | None = None,
        *,
        live_save_dir: Path | None = None,
        confidence_threshold: float = 0.66,
        min_color_corr: float = 0.42,
        thumb_size: int = 24,
        fine_size: int = 56,
        top_k: int = 6,
    ) -> None:
        self._catalog = catalog
        self.confidence_threshold = confidence_threshold
        self.min_color_corr = min_color_corr
        self._thumb_size = thumb_size
        self._fine_size = fine_size
        self._top_k = top_k

        repo_root = Path(__file__).resolve().parents[3]
        self._live_save_dir = live_save_dir or (repo_root / "assets" / "templates" / "items_live")
        self.template_dirs = (
            (
                self._live_save_dir,
                repo_root / "assets" / "templates" / "items",
                repo_root / "assets" / "templates" / "items_wiki",
            )
            if template_dirs is None
            else template_dirs
        )
        self._by_shape: dict[tuple[int, int], list[_PreparedBoardSprite]] = {}
        self._loaded_ids: set[str] = set()
        self._total_sprites = 0
        for d in self.template_dirs:
            self._load_templates(d)

    @property
    def sprite_count(self) -> int:
        """Total `(item_id, rotation)` sprites loaded."""
        return self._total_sprites

    @property
    def loaded_item_ids(self) -> frozenset[str]:
        """Set of canonical item IDs currently known to the board recognizer."""
        return frozenset(self._loaded_ids)

    def _register_item_image(self, item_id: str, raw: np.ndarray, *, overwrite: bool = False) -> bool:
        item_def = self._catalog.items.get(item_id)
        if item_def is None or item_def.is_bag:
            return False
        if item_id in self._loaded_ids and not overwrite:
            return False
        cropped = _tight_crop_bgra(raw)
        if cropped is None:
            return False
        base_bgr, base_mask = cropped
        if base_bgr.shape[0] < 8 or base_bgr.shape[1] < 8:
            return False

        if overwrite and item_id in self._loaded_ids:
            for shape_key, lst in list(self._by_shape.items()):
                before = len(lst)
                self._by_shape[shape_key] = [sp for sp in lst if sp.item_id != item_id]
                self._total_sprites -= before - len(self._by_shape[shape_key])

        ts = self._thumb_size
        fs = self._fine_size
        added = 0
        for rot in unique_rotations(item_def.cells, item_def.stars):
            rcells = rotate_cells(item_def.cells, rot)
            if not rcells:
                continue
            h_cells = max(c.row for c in rcells) + 1
            w_cells = max(c.col for c in rcells) + 1
            rbgr = _rotate_img(base_bgr, rot)
            rmask = _rotate_img(base_mask, rot)

            fine_w = max(16, min(140, w_cells * fs))
            fine_h = max(16, min(140, h_cells * fs))
            fbgr = cv2.resize(rbgr, (fine_w, fine_h), interpolation=cv2.INTER_AREA)
            fmask = cv2.resize(rmask, (fine_w, fine_h), interpolation=cv2.INTER_NEAREST)
            fhist = _hsv_hist(fbgr, fmask)

            tbgr = cv2.resize(rbgr, (ts, ts), interpolation=cv2.INTER_AREA)
            tmask = cv2.resize(rmask, (ts, ts), interpolation=cv2.INTER_NEAREST) > 0
            if int(tmask.sum()) < 16:
                continue
            tvec = tbgr[tmask].astype(np.float32).reshape(-1)
            tvec -= tvec.mean()
            norm = float(np.linalg.norm(tvec))
            if norm < 1e-6:
                continue
            tvec /= norm

            sprite = _PreparedBoardSprite(
                item_id=item_id,
                rotation=rot,
                h_cells=h_cells,
                w_cells=w_cells,
                rel_cells=tuple(rcells),
                bgr=fbgr,
                mask=fmask,
                hsv_hist=fhist,
                thumb_vec=tvec,
                thumb_mask=tmask,
            )
            self._by_shape.setdefault((h_cells, w_cells), []).append(sprite)
            self._total_sprites += 1
            added += 1

        if added > 0:
            self._loaded_ids.add(item_id)
            return True
        return False

    def _load_templates(self, directory: Path) -> None:
        if not directory.is_dir():
            return
        for path in sorted(directory.glob("*.png")):
            raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if raw is not None:
                self._register_item_image(path.stem, raw, overwrite=False)

    def learn_from_board_crop(
        self,
        item_id: str,
        image_bgr: np.ndarray,
        cells: set[Coord] | list[Coord] | tuple[Coord, ...],
        cal: CalibrationConfig,
        *,
        rotation: Rotation = 0,
        persist: bool = True,
    ) -> bool:
        """Capture an exact in-game board sprite after a verified buy/drop for future closed-loop matching."""
        item_def = self._catalog.items.get(item_id)
        if item_def is None or item_def.is_bag or not cells or image_bgr is None or image_bgr.size == 0:
            return False
        rcells = rotate_cells(item_def.cells, rotation)
        exp_h = max(c.row for c in rcells) + 1
        exp_w = max(c.col for c in rcells) + 1
        min_r = min(c.row for c in cells)
        max_r = max(c.row for c in cells)
        min_c = min(c.col for c in cells)
        max_c = max(c.col for c in cells)
        if (max_r - min_r + 1) != exp_h or (max_c - min_c + 1) != exp_w:
            return False

        fh, fw = image_bgr.shape[:2]
        scaled = cal.scale_to(fh, fw)
        if max_r >= scaled.board_grid.rows or max_c >= scaled.board_grid.cols:
            return False
        x1, y1, _, _ = scaled.cell_rect(min_r, min_c)
        x2, y2, cw2, ch2 = scaled.cell_rect(max_r, max_c)
        rx1, ry1 = max(0, x1), max(0, y1)
        rx2, ry2 = min(fw, x2 + cw2), min(fh, y2 + ch2)
        mx = max(1, round((rx2 - rx1) * 0.06))
        my = max(1, round((ry2 - ry1) * 0.06))
        crop = image_bgr[ry1 + my : ry2 - my, rx1 + mx : rx2 - mx]
        if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
            return False

        # Un-rotate back to canonical rotation=0 before registering/persisting.
        inv_rot: Rotation = ((360 - rotation) % 360)  # type: ignore[assignment]
        canonical = _rotate_img(crop, inv_rot)
        ok = self._register_item_image(item_id, canonical, overwrite=True)
        if ok and persist:
            try:
                self._live_save_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self._live_save_dir / f"{item_id}.png"), canonical)
            except OSError:
                pass
        return ok

    def recognize_board_items(
        self,
        image_bgr: np.ndarray,
        cal: CalibrationConfig,
        unlocked_mask: list[list[bool]],
        occupied_cells: set[Coord],
        *,
        allowed_ids: set[str] | None = None,
    ) -> list[BoardMatchHit]:
        """Identify items sitting on `occupied_cells` across valid shapes and rotations."""
        if image_bgr is None or image_bgr.size == 0 or not occupied_cells or not self._by_shape:
            return []

        fh, fw = image_bgr.shape[:2]
        scaled = cal.scale_to(fh, fw)
        rows = min(len(unlocked_mask), scaled.board_grid.rows)
        cols = min(len(unlocked_mask[0]), scaled.board_grid.cols) if rows else 0
        if rows == 0 or cols == 0:
            return []

        ts = self._thumb_size
        candidates: list[BoardMatchHit] = []

        for (h_cells, w_cells), sprites in self._by_shape.items():
            active_sprites = (
                [s for s in sprites if s.item_id in allowed_ids]
                if allowed_ids is not None
                else sprites
            )
            if not active_sprites:
                continue
            for r in range(rows - h_cells + 1):
                for c in range(cols - w_cells + 1):
                    box_coords = [
                        Coord(row=r + dr, col=c + dc)
                        for dr in range(h_cells)
                        for dc in range(w_cells)
                    ]
                    if not any(cc in occupied_cells for cc in box_coords):
                        continue

                    x1, y1, _, _ = scaled.cell_rect(r, c)
                    x2, y2, cw2, ch2 = scaled.cell_rect(r + h_cells - 1, c + w_cells - 1)
                    rx1, ry1 = max(0, x1), max(0, y1)
                    rx2, ry2 = min(fw, x2 + cw2), min(fh, y2 + ch2)
                    if rx2 - rx1 < 12 or ry2 - ry1 < 12:
                        continue
                    mx = max(1, round((rx2 - rx1) * 0.06))
                    my = max(1, round((ry2 - ry1) * 0.06))
                    patch = image_bgr[ry1 + my : ry2 - my, rx1 + mx : rx2 - mx]
                    if patch.size == 0:
                        continue
                    p_thumb = cv2.resize(patch, (ts, ts), interpolation=cv2.INTER_AREA)

                    coarse_hits: list[tuple[float, _PreparedBoardSprite, tuple[Coord, ...]]] = []
                    for sp in active_sprites:
                        abs_cells = tuple(
                            Coord(row=r + dc.row, col=c + dc.col) for dc in sp.rel_cells
                        )
                        if not all(
                            unlocked_mask[ac.row][ac.col] and ac in occupied_cells
                            for ac in abs_cells
                        ):
                            continue
                        pvec = p_thumb[sp.thumb_mask].astype(np.float32).reshape(-1)
                        pvec -= pvec.mean()
                        pnorm = float(np.linalg.norm(pvec))
                        if pnorm < 1e-6:
                            continue
                        cscore = float(np.dot(pvec / pnorm, sp.thumb_vec))
                        coarse_hits.append((cscore, sp, abs_cells))

                    if not coarse_hits:
                        continue
                    coarse_hits.sort(key=lambda item: item[0], reverse=True)

                    best_hit: BoardMatchHit | None = None
                    for _cs, sp, abs_cells in coarse_hits[: self._top_k]:
                        ncc = _masked_ncc(patch, sp.bgr, sp.mask)
                        if ncc < 0.45:
                            continue
                        p_resized = cv2.resize(
                            patch,
                            (sp.bgr.shape[1], sp.bgr.shape[0]),
                            interpolation=cv2.INTER_AREA,
                        )
                        phist = _hsv_hist(p_resized, sp.mask)
                        ccorr = float(cv2.compareHist(phist, sp.hsv_hist, cv2.HISTCMP_CORREL))
                        if ccorr < self.min_color_corr:
                            continue
                        combined = 0.65 * ncc + 0.35 * ccorr
                        if combined >= self.confidence_threshold and (
                            best_hit is None or combined > best_hit.confidence
                        ):
                            best_hit = BoardMatchHit(
                                item_id=sp.item_id,
                                origin=Coord(row=r, col=c),
                                rotation=sp.rotation,
                                confidence=combined,
                                occupied_cells=abs_cells,
                            )
                    if best_hit is not None:
                        candidates.append(best_hit)

        candidates.sort(
            key=lambda h: (h.confidence + 0.04 * (len(h.occupied_cells) - 1), len(h.occupied_cells)),
            reverse=True,
        )
        claimed: set[Coord] = set()
        accepted: list[BoardMatchHit] = []
        for hit in candidates:
            if any(c in claimed for c in hit.occupied_cells):
                continue
            claimed.update(hit.occupied_cells)
            accepted.append(hit)
        return accepted

    def to_placed_items(self, hits: list[BoardMatchHit]) -> list[PlacedItem]:
        """Convert recognized hits into `PlacedItem` instances."""
        return [
            PlacedItem(
                instance_id=f"vis_{h.item_id}_{h.origin.row}_{h.origin.col}",
                item_id=h.item_id,
                origin=h.origin,
                rotation=h.rotation,
            )
            for h in hits
        ]
