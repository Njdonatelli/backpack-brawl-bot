"""GPU-accelerated DINOv2-small ONNX + Stage-2 foreground-masked HSV/NCC item-ID matcher."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from backpack_brawl_bot.models.catalog import Catalog
from backpack_brawl_bot.models.schemas import Coord, PlacedItem, Rotation, rotate_cells
from backpack_brawl_bot.vision.calibration import CalibrationConfig
from backpack_brawl_bot.vision.obb_detector import ObbDetector

_LOGGER = logging.getLogger(__name__)
_MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
DEFAULT_DINOV2_FP16 = _MODELS_DIR / "dinov2_small_fp16.onnx"
DEFAULT_DINOV2_INT8 = _MODELS_DIR / "dinov2_small_int8.onnx"
DEFAULT_INDEX_NPZ = Path(__file__).resolve().parents[3] / "data" / "dinov2_sprite_index_v2.npz"
DEFAULT_INDEX_META = Path(__file__).resolve().parents[3] / "data" / "dinov2_sprite_index_v2.json"

# Neutral empty-bag BGR backdrop matching in-game backpack cells.
_BAG_BACKDROP_BGR = (42, 54, 68)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_ALL_ROTATIONS: tuple[Rotation, ...] = (0, 90, 180, 270)
_STAGE2_SIZE = 48


@dataclass(frozen=True)
class MatchCandidate:
    item_id: str
    rotation: Rotation
    score: float
    dino_cos: float
    hsv_cos: float
    ncc_score: float
    source: str


def _rotate_img(img: np.ndarray, rot: Rotation) -> np.ndarray:
    if rot == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rot == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if rot == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _letterbox_square(
    img: np.ndarray,
    size: int = 224,
    pad_value: tuple[int, ...] = _BAG_BACKDROP_BGR,
) -> np.ndarray:
    """Aspect-preserving resize + center pad into a `(size, size)` canvas."""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        channels = img.shape[2] if img.ndim == 3 else 1
        return np.zeros((size, size, channels) if channels > 1 else (size, size), dtype=np.uint8)
    scale = min(size / float(w), size / float(h))
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if img.ndim == 2:
        canvas = np.full((size, size), pad_value[0], dtype=np.uint8)
    else:
        canvas = np.empty((size, size, img.shape[2]), dtype=np.uint8)
        canvas[:] = pad_value[: img.shape[2]]
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _composite_sprite_cell_padded(
    raw: np.ndarray,
    margin_frac: float = 0.10,
    backdrop_bgr: tuple[int, int, int] = _BAG_BACKDROP_BGR,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad RGBA/BGR sprite with realistic bag-cell margin and composite onto bag backdrop."""
    h, w = raw.shape[:2]
    pad_y = max(2, round(h * margin_frac))
    pad_x = max(2, round(w * margin_frac))

    if raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        mask = np.full((h, w), 255, dtype=np.uint8)
    elif raw.shape[2] == 3:
        bgr = raw
        mask = np.full((h, w), 255, dtype=np.uint8)
    else:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        fg = raw[:, :, :3].astype(np.float32)
        bg = np.array(backdrop_bgr, dtype=np.float32).reshape(1, 1, 3)
        bgr = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        mask = (raw[:, :, 3] > 30).astype(np.uint8) * 255

    padded_bgr = cv2.copyMakeBorder(
        bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=backdrop_bgr
    )
    padded_mask = cv2.copyMakeBorder(
        mask, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(0,)
    )
    return padded_bgr, padded_mask


def _hsv_hist(bgr: np.ndarray, mask_u8: np.ndarray | None = None) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask_u8, [18, 8], [0, 180, 0, 256]).reshape(-1)
    norm = float(np.linalg.norm(hist))
    if norm > 1e-6:
        hist = hist / norm
    return hist.astype(np.float32)


def _masked_ncc(query_bgr: np.ndarray, tmpl_bgr: np.ndarray, mask_u8: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation strictly over foreground mask pixels."""
    fg = mask_u8 > 0
    if int(fg.sum()) < 16:
        return 0.0
    if query_bgr.shape[:2] != tmpl_bgr.shape[:2]:
        query_bgr = cv2.resize(
            query_bgr, (tmpl_bgr.shape[1], tmpl_bgr.shape[0]), interpolation=cv2.INTER_AREA
        )
    q = query_bgr[fg].astype(np.float32).reshape(-1)
    t = tmpl_bgr[fg].astype(np.float32).reshape(-1)
    q -= q.mean()
    t -= t.mean()
    denom = float(np.linalg.norm(q) * np.linalg.norm(t))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(q, t) / denom)


def _preprocess_batch(bgr_list: list[np.ndarray], size: int = 224) -> np.ndarray:
    """Aspect-preserving letterbox + vectorized ImageNet normalization to (N, 3, size, size) float32."""
    n = len(bgr_list)
    rgb_u8 = np.empty((n, size, size, 3), dtype=np.uint8)
    for i, bgr in enumerate(bgr_list):
        sq = _letterbox_square(bgr, size=size, pad_value=_BAG_BACKDROP_BGR)
        rgb_u8[i] = sq[:, :, ::-1]
    normed = (rgb_u8.astype(np.float32) * (1.0 / 255.0) - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.ascontiguousarray(np.transpose(normed, (0, 3, 1, 2)))


def _create_ort_session(model_path: Path, dml_device_id: int | None = None) -> tuple[ort.InferenceSession, str]:
    """Create ONNXRuntime session preferring CUDA (RTX GPU), then DirectML, then CPU."""
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except (OSError, RuntimeError, ValueError) as exc:
            _LOGGER.debug("ORT preload_dlls skipped: %s", exc)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    avail = ort.get_available_providers()

    if "CUDAExecutionProvider" in avail:
        try:
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=so,
                providers=[
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                    "CPUExecutionProvider",
                ],
            )
            if "CUDAExecutionProvider" in sess.get_providers():
                return sess, "CUDAExecutionProvider"
        except (OSError, RuntimeError, ValueError) as exc:
            _LOGGER.debug("CUDAExecutionProvider unavailable for %s: %s", model_path.name, exc)

    if "DmlExecutionProvider" in avail:
        probe_ids = [dml_device_id] if dml_device_id is not None else [1, 0]
        for dev_id in probe_ids:
            try:
                sess = ort.InferenceSession(
                    str(model_path),
                    sess_options=so,
                    providers=[("DmlExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"],
                )
                return sess, f"DmlExecutionProvider(device_id={dev_id})"
            except (OSError, RuntimeError, ValueError) as exc:
                _LOGGER.debug("DmlExecutionProvider(device_id=%s) failed: %s", dev_id, exc)
                continue

    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    return sess, "CPUExecutionProvider"


class Dinov2ItemMatcher:
    """GPU-accelerated DINOv2-small ONNX + hero-pool + Stage-2 masked HSV/NCC matcher."""

    def __init__(
        self,
        catalog: Catalog,
        model_path: Path | None = None,
        template_dirs: tuple[Path, ...] | None = None,
        index_npz: Path | None = DEFAULT_INDEX_NPZ,
        index_meta: Path | None = DEFAULT_INDEX_META,
        rebuild_index: bool = False,
        dml_device_id: int | None = None,
    ) -> None:
        self._catalog = catalog
        if model_path is None:
            model_path = DEFAULT_DINOV2_FP16 if DEFAULT_DINOV2_FP16.exists() else DEFAULT_DINOV2_INT8
        self._model_path = Path(model_path)
        if not self._model_path.exists():
            raise FileNotFoundError(f"Missing DINOv2 ONNX model: {self._model_path}")

        self._sess, self.active_provider = _create_ort_session(
            self._model_path, dml_device_id=dml_device_id
        )
        self._input_name = self._sess.get_inputs()[0].name
        self._output_name = self._sess.get_outputs()[0].name

        if template_dirs is None:
            root = Path(__file__).resolve().parents[3] / "assets" / "templates"
            template_dirs = (
                root / "items_apk",
                root / "items_wikigg",
                root / "items_catalog",
                root / "items_wiki",
            )
        self._template_dirs = template_dirs

        if (
            not rebuild_index
            and index_npz is not None
            and index_meta is not None
            and index_npz.exists()
            and index_meta.exists()
        ):
            npz = np.load(index_npz)
            self._emb_matrix = npz["embeddings"].astype(np.float32)
            self._hsv_matrix = npz["hsv_hists"].astype(np.float32)
            self._thumb_bgr = npz["thumb_bgr"].astype(np.uint8)
            self._thumb_mask = npz["thumb_mask"].astype(np.uint8)
            self._entries: list[dict[str, object]] = json.loads(index_meta.read_text(encoding="utf-8"))
        else:
            self._build_index(index_npz, index_meta)

        self._entry_item_ids = [str(e["item_id"]) for e in self._entries]
        self._entry_rots = [int(e["rotation"]) for e in self._entries]
        self._entry_sources = [str(e["source"]) for e in self._entries]
        # Sync hero and bounding-box dimensions from the live canonical catalog so cached
        # index metadata never drifts from verified wiki/in-game item geometry.
        synced_heroes: list[str] = []
        synced_short: list[int] = []
        synced_long: list[int] = []
        for e in self._entries:
            iid = str(e["item_id"])
            cat_item = self._catalog.items.get(iid)
            if cat_item is not None and cat_item.cells:
                rs = [c.row for c in cat_item.cells]
                cs = [c.col for c in cat_item.cells]
                h0 = max(rs) - min(rs) + 1
                w0 = max(cs) - min(cs) + 1
                s_dim, l_dim = min(h0, w0), max(h0, w0)
                h_str = (cat_item.hero or "shared").strip().lower()
            else:
                s_dim = int(e["short_dim"])
                l_dim = int(e["long_dim"])
                h_str = str(e.get("hero", "shared")).lower()
            synced_heroes.append(h_str)
            synced_short.append(s_dim)
            synced_long.append(l_dim)
        self._entry_heroes = np.array(synced_heroes)
        self._entry_short_dims = np.array(synced_short, dtype=np.int16)
        self._entry_long_dims = np.array(synced_long, dtype=np.int16)
        self._entry_dims = list(zip(synced_short, synced_long, strict=True))
        self._hero_slice_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _embed_batch(self, bgr_list: list[np.ndarray]) -> np.ndarray:
        if not bgr_list:
            return np.zeros((0, 384), dtype=np.float32)
        n = len(bgr_list)
        inp = _preprocess_batch(bgr_list)
        # Pad dynamic DirectML batches to fixed chunk size 16 so DML compiles only ONE shader graph.
        if self.active_provider.startswith("DmlExecutionProvider"):
            outs: list[np.ndarray] = []
            for start in range(0, n, 16):
                chunk = inp[start : start + 16]
                cn = chunk.shape[0]
                if cn < 16:
                    padded = np.zeros((16, 3, 224, 224), dtype=np.float32)
                    padded[:cn] = chunk
                    out_c = self._sess.run([self._output_name], {self._input_name: padded})[0][:cn]
                else:
                    out_c = self._sess.run([self._output_name], {self._input_name: chunk})[0]
                outs.append(out_c)
            out = np.concatenate(outs, axis=0)
        else:
            out = self._sess.run([self._output_name], {self._input_name: inp})[0]
        if out.ndim == 3:
            emb = out[:, 0, :].astype(np.float32)
        else:
            emb = out.astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.maximum(norms, 1e-6)

    def _build_index(self, index_npz: Path | None, index_meta: Path | None) -> None:
        chosen: dict[str, tuple[Path, str]] = {}
        for d in self._template_dirs:
            if not d.exists():
                continue
            src_name = d.name
            for p in sorted(d.glob("*.png")):
                item_id = p.stem
                if item_id in self._catalog.items and item_id not in chosen:
                    chosen[item_id] = (p, src_name)

        bgrs: list[np.ndarray] = []
        hsvs: list[np.ndarray] = []
        thumb_bgrs: list[np.ndarray] = []
        thumb_masks: list[np.ndarray] = []
        entries: list[dict[str, object]] = []

        for item_id, (png_path, src_name) in sorted(chosen.items()):
            raw = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.size == 0:
                continue
            item = self._catalog.get_item(item_id)
            rs = [c.row for c in item.cells] or [0]
            cs = [c.col for c in item.cells] or [0]
            h0 = max(rs) - min(rs) + 1
            w0 = max(cs) - min(cs) + 1
            short_dim, long_dim = min(h0, w0), max(h0, w0)
            hero_low = (item.hero or "shared").strip().lower()

            for rot in _ALL_ROTATIONS:
                rot_raw = _rotate_img(raw, rot)
                comp_bgr, fg_mask = _composite_sprite_cell_padded(rot_raw)
                bgrs.append(comp_bgr)
                hsvs.append(_hsv_hist(comp_bgr, fg_mask))
                thumb_bgrs.append(_letterbox_square(comp_bgr, size=_STAGE2_SIZE, pad_value=_BAG_BACKDROP_BGR))
                thumb_masks.append(_letterbox_square(fg_mask, size=_STAGE2_SIZE, pad_value=(0,)))
                entries.append(
                    {
                        "item_id": item_id,
                        "rotation": int(rot),
                        "source": src_name,
                        "hero": hero_low,
                        "short_dim": short_dim,
                        "long_dim": long_dim,
                    }
                )

        emb_chunks: list[np.ndarray] = []
        for i in range(0, len(bgrs), 32):
            emb_chunks.append(self._embed_batch(bgrs[i : i + 32]))
        self._emb_matrix = np.vstack(emb_chunks) if emb_chunks else np.zeros((0, 384), dtype=np.float32)
        self._hsv_matrix = np.vstack(hsvs).astype(np.float32) if hsvs else np.zeros((0, 144), dtype=np.float32)
        self._thumb_bgr = np.stack(thumb_bgrs, axis=0) if thumb_bgrs else np.zeros((0, _STAGE2_SIZE, _STAGE2_SIZE, 3), dtype=np.uint8)
        self._thumb_mask = np.stack(thumb_masks, axis=0) if thumb_masks else np.zeros((0, _STAGE2_SIZE, _STAGE2_SIZE), dtype=np.uint8)
        self._entries = entries

        if index_npz is not None and index_meta is not None:
            index_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                index_npz,
                embeddings=self._emb_matrix,
                hsv_hists=self._hsv_matrix,
                thumb_bgr=self._thumb_bgr,
                thumb_mask=self._thumb_mask,
            )
            index_meta.write_text(json.dumps(entries), encoding="utf-8")

    @property
    def index_size(self) -> int:
        return len(self._entries)

    @property
    def unique_item_count(self) -> int:
        return len(set(self._entry_item_ids))

    def identify_crops(
        self,
        crops_bgr: list[np.ndarray],
        cell_dims_list: list[tuple[int, int] | None] | None = None,
        hero: str | None = None,
        top_k: int = 5,
        stage2_top_n: int = 6,
        hsv_weight: float = 0.18,
        ncc_weight: float = 0.25,
    ) -> list[list[MatchCandidate]]:
        if not crops_bgr or self._emb_matrix.shape[0] == 0:
            return [[] for _ in crops_bgr]

        q_embs = self._embed_batch(crops_bgr)
        q_sqs = [_letterbox_square(c, size=_STAGE2_SIZE, pad_value=_BAG_BACKDROP_BGR) for c in crops_bgr]
        q_hsv_imgs = [cv2.cvtColor(sq, cv2.COLOR_BGR2HSV) for sq in q_sqs]
        q_hsvs = np.empty((len(crops_bgr), 144), dtype=np.float32)
        for i, h_img in enumerate(q_hsv_imgs):
            h = cv2.calcHist([h_img], [0, 1], None, [18, 8], [0, 180, 0, 256]).reshape(-1)
            norm = float(np.linalg.norm(h))
            q_hsvs[i] = h / norm if norm > 1e-6 else h

        if hero is not None:
            hk = hero.strip().lower()
            cached = self._hero_slice_cache.get(hk)
            if cached is None:
                idxs = np.flatnonzero((self._entry_heroes == "shared") | (self._entry_heroes == hk))
                cached = (
                    idxs,
                    np.ascontiguousarray(self._emb_matrix[idxs]),
                    np.ascontiguousarray(self._hsv_matrix[idxs]),
                    self._entry_short_dims[idxs],
                    self._entry_long_dims[idxs],
                )
                self._hero_slice_cache[hk] = cached
            g_idxs, emb_mat, hsv_mat, s_dims, l_dims = cached
        else:
            g_idxs = None
            emb_mat = self._emb_matrix
            hsv_mat = self._hsv_matrix
            s_dims = self._entry_short_dims
            l_dims = self._entry_long_dims

        dino_sims = q_embs @ emb_mat.T
        hsv_sims = q_hsvs @ hsv_mat.T
        combined_mat = (1.0 - hsv_weight) * dino_sims + hsv_weight * hsv_sims

        results: list[list[MatchCandidate]] = []
        for idx in range(len(crops_bgr)):
            base_scores = combined_mat[idx]
            dims = cell_dims_list[idx] if cell_dims_list is not None else None
            if dims is not None:
                s_q, l_q = min(dims), max(dims)
                dim_mask = (s_dims == s_q) & (l_dims == l_q)
                if dim_mask.any():
                    base_scores = np.where(dim_mask, base_scores, base_scores - 0.25)

            k_part = min(len(base_scores), max(24, stage2_top_n * 4))
            top_part = np.argpartition(-base_scores, k_part - 1)[:k_part]
            order = top_part[np.argsort(-base_scores[top_part])]
            shortlist_pairs: list[tuple[int, int]] = []
            seen_ids: set[str] = set()
            for loc_j in order:
                glob_j = int(g_idxs[loc_j]) if g_idxs is not None else int(loc_j)
                iid = self._entry_item_ids[glob_j]
                if iid in seen_ids:
                    continue
                seen_ids.add(iid)
                shortlist_pairs.append((int(loc_j), glob_j))
                if len(shortlist_pairs) >= max(top_k, stage2_top_n):
                    break

            q_sq = q_sqs[idx]
            q_hsv_img = q_hsv_imgs[idx]
            reranked: list[MatchCandidate] = []
            for loc_j, glob_j in shortlist_pairs:
                t_bgr = self._thumb_bgr[glob_j]
                t_mask = self._thumb_mask[glob_j]
                ncc = _masked_ncc(q_sq, t_bgr, t_mask)
                fg_h = cv2.calcHist([q_hsv_img], [0, 1], t_mask, [18, 8], [0, 180, 0, 256]).reshape(-1)
                hn = float(np.linalg.norm(fg_h))
                fg_hsv_cos = float(np.dot(fg_h / hn, self._hsv_matrix[glob_j])) if hn > 1e-6 else 0.0
                d_cos = float(dino_sims[idx, loc_j])
                final_score = (
                    (1.0 - hsv_weight - ncc_weight) * d_cos
                    + hsv_weight * fg_hsv_cos
                    + ncc_weight * max(0.0, ncc)
                )
                if dims is not None and self._entry_dims[glob_j] != (min(dims), max(dims)):
                    final_score -= 0.25
                reranked.append(
                    MatchCandidate(
                        item_id=self._entry_item_ids[glob_j],
                        rotation=self._entry_rots[glob_j],  # type: ignore[arg-type]
                        score=final_score,
                        dino_cos=d_cos,
                        hsv_cos=fg_hsv_cos,
                        ncc_score=ncc,
                        source=self._entry_sources[glob_j],
                    )
                )
            reranked.sort(key=lambda c: c.score, reverse=True)
            results.append(reranked[:top_k])
        return results

    def recognize_board_and_storage(
        self,
        frame: np.ndarray,
        cal: CalibrationConfig,
        unlocked_mask: list[list[bool]],
        obb_detector: ObbDetector,
        *,
        occupied_cells: set[Coord] | None = None,
        hero: str | None = None,
        conf_threshold: float = 0.35,
        board_min_score: float = 0.50,
        storage_min_score: float = 0.45,
    ) -> tuple[list[PlacedItem], list[str], dict[str, object]]:
        """Run OBB + batched CUDA DINOv2+Stage-2 matching on all non-bag board & storage items."""
        import time

        t0 = time.perf_counter()
        if frame is None or getattr(frame, "ndim", 0) < 3 or not obb_detector.is_available:
            return [], [], {"elapsed_ms": 0.0, "board_count": 0, "storage_count": 0, "scanned_storage": False}

        fh, fw = int(frame.shape[0]), int(frame.shape[1])
        scaled_cal = cal.scale_to(fh, fw)
        dets = obb_detector.detect(frame, scaled_cal, conf_threshold=conf_threshold)
        item_dets = [d for d in dets if not d.is_bag]
        if not item_dets:
            return (
                [],
                [],
                {
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "board_count": 0,
                    "storage_count": 0,
                    "scanned_storage": True,
                },
            )

        crops: list[np.ndarray] = []
        dims: list[tuple[int, int]] = []
        kept_dets = []
        for d in item_dets:
            rad = math.radians(d.angle_deg)
            ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
            box_w = d.w_px * ca + d.h_px * sa
            box_h = d.w_px * sa + d.h_px * ca
            x1 = max(0, int(d.cx - box_w / 2.0))
            y1 = max(0, int(d.cy - box_h / 2.0))
            x2 = min(fw, int(d.cx + box_w / 2.0))
            y2 = min(fh, int(d.cy + box_h / 2.0))
            if x2 - x1 >= 12 and y2 - y1 >= 12:
                crops.append(frame[y1:y2, x1:x2])
                dims.append((d.w_cells, d.h_cells))
                kept_dets.append(d)

        preds = self.identify_crops(crops, cell_dims_list=dims, hero=hero, top_k=1)

        rows = min(len(unlocked_mask), scaled_cal.board_grid.rows)
        cols = min(len(unlocked_mask[0]), scaled_cal.board_grid.cols) if rows else 0
        cell_w = float(scaled_cal.board_grid.width) / max(1, cols)
        cell_h = float(scaled_cal.board_grid.height) / max(1, rows)

        # Pair detections with predictions and process board items highest-score first to avoid overlaps.
        board_pairs: list[tuple[float, object, MatchCandidate]] = []
        storage_pairs: list[tuple[int, str, float]] = []
        for d, cands in zip(kept_dets, preds):
            if not cands:
                continue
            top = cands[0]
            if top.item_id not in self._catalog.items:
                continue
            if d.region == "board":
                # PM-056: Bags live in the board's bag layer under items, never as placed items;
                # skip board detections whose top DINOv2 match is a bag (e.g. Sporeweaver's Sac)
                # while keeping bags enabled in d.region == "storage".
                cat_top = self._catalog.items[top.item_id]
                if cat_top.is_bag or "bag" in cat_top.tags:
                    continue
                if top.score >= board_min_score:
                    board_pairs.append((top.score, d, top))
            elif d.region == "storage" and top.score >= storage_min_score:
                storage_pairs.append((int(d.cx), top.item_id, top.score))

        board_pairs.sort(key=lambda x: x[0], reverse=True)
        claimed: set[Coord] = set()
        placed: list[PlacedItem] = []

        for idx, (_score, d, top) in enumerate(board_pairs):
            if rows == 0 or cols == 0:
                break
            item_def = self._catalog.get_item(top.item_id)
            rot: Rotation = top.rotation
            rot_cells = rotate_cells(item_def.cells, rot)
            h_item = max(c.row for c in rot_cells) + 1
            w_item = max(c.col for c in rot_cells) + 1

            # If predicted rotation orientation doesn't match OBB box orientation, check 90-deg swap.
            if (h_item, w_item) != (d.h_cells, d.w_cells) and (w_item, h_item) == (d.h_cells, d.w_cells):
                alt_rot: Rotation = 90 if rot in (0, 180) else 0
                alt_cells = rotate_cells(item_def.cells, alt_rot)
                if (max(c.row for c in alt_cells) + 1, max(c.col for c in alt_cells) + 1) == (d.h_cells, d.w_cells):
                    rot = alt_rot
                    rot_cells = alt_cells
                    h_item, w_item = d.h_cells, d.w_cells

            col_f = (d.cx - scaled_cal.board_grid.x) / cell_w - w_item / 2.0
            row_f = (d.cy - scaled_cal.board_grid.y) / cell_h - h_item / 2.0
            c0 = max(0, min(cols - w_item, round(col_f)))
            r0 = max(0, min(rows - h_item, round(row_f)))

            fit_origin: Coord | None = None
            fit_cells: tuple[Coord, ...] = ()
            for dr, dc in ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)):
                rr0, cc0 = r0 + dr, c0 + dc
                if rr0 < 0 or cc0 < 0 or rr0 + h_item > rows or cc0 + w_item > cols:
                    continue
                cand = tuple(Coord(row=rr0 + c.row, col=cc0 + c.col) for c in rot_cells)
                if all(unlocked_mask[c.row][c.col] and c not in claimed for c in cand) and (
                    occupied_cells is None or any(c in occupied_cells for c in cand)
                ):
                    fit_origin = Coord(row=rr0, col=cc0)
                    fit_cells = cand
                    break

            if fit_origin is None:
                continue
            claimed.update(fit_cells)
            placed.append(
                PlacedItem(
                    instance_id=f"dino_{top.item_id}_{idx}",
                    item_id=top.item_id,
                    origin=fit_origin,
                    rotation=rot,
                )
            )

        storage_pairs.sort(key=lambda x: x[0])
        storage_ids = [iid for _x, iid, _sc in storage_pairs]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        meta: dict[str, object] = {
            "elapsed_ms": elapsed_ms,
            "provider": self.active_provider,
            "board_count": len(placed),
            "storage_count": len(storage_ids),
            "board_ids": [p.item_id for p in placed],
            "storage_ids": list(storage_ids),
            "scanned_storage": True,
        }
        return placed, storage_ids, meta
