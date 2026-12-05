"""Offline Gate 1 v2 Benchmark: RTX 3080 DML DINOv2-FP16 + Hero-Pool + Stage-2 Masked HSV/NCC."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from backpack_brawl_bot.models.catalog_builder import load_full_catalog
from backpack_brawl_bot.vision.calibration import load_calibration
from backpack_brawl_bot.vision.dinov2_item_matcher import Dinov2ItemMatcher
from backpack_brawl_bot.vision.obb_detector import ObbDetector

REPO = Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot")
LIVE_HOLDOUT_DIR = REPO / "assets" / "templates" / "items_live"
PREVIEWS_ROOT = Path(r"C:\Users\nicol\.gemini\antigravity\brain\6c25336f-0752-4d5f-872a-6a4d3e592605")
ARTIFACT_DIR = Path(r"C:\Users\nicol\.gemini\antigravity\brain\c157825e-a6c4-489a-9102-074cf5ba177e")


def main() -> None:
    cat = load_full_catalog()
    t_build = time.perf_counter()
    matcher = Dinov2ItemMatcher(cat, rebuild_index=False)
    build_s = time.perf_counter() - t_build
    print(
        f"Provider={matcher.active_provider} | Index built in {build_s:.2f}s: "
        f"{matcher.unique_item_count} unique items, {matcher.index_size} rotated templates"
    )

    # Benchmark A: Strict holdout on items_live/*.png (54 Shared + 12 Ronan, NEVER in index!)
    holdout_files = sorted(LIVE_HOLDOUT_DIR.glob("*.png"))
    crops: list[np.ndarray] = []
    gt_ids: list[str] = []
    gt_dims: list[tuple[int, int] | None] = []
    for p in holdout_files:
        if p.stem not in cat.items:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        item = cat.get_item(p.stem)
        rs = [c.row for c in item.cells] or [0]
        cs = [c.col for c in item.cells] or [0]
        crops.append(img)
        gt_ids.append(p.stem)
        gt_dims.append((max(rs) - min(rs) + 1, max(cs) - min(cs) + 1))

    # Warmup GPU session
    _ = matcher.identify_crops(crops[:4], cell_dims_list=gt_dims[:4], hero="ronan", top_k=5)

    t0 = time.perf_counter()
    preds_all = matcher.identify_crops(crops, cell_dims_list=gt_dims, hero=None, top_k=5)
    t_all_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    preds_ronan = matcher.identify_crops(crops, cell_dims_list=gt_dims, hero="ronan", top_k=5)
    t_ronan_ms = (time.perf_counter() - t1) * 1000.0

    def _acc(preds: list, k: int) -> float:
        hits = sum(1 for gt, cands in zip(gt_ids, preds) if gt in [c.item_id for c in cands[:k]])
        return 100.0 * hits / max(1, len(gt_ids))

    misses_ronan = []
    for gt, cands in zip(gt_ids, preds_ronan):
        top1 = cands[0].item_id if cands else "NONE"
        if top1 != gt:
            misses_ronan.append(
                {
                    "gt": gt,
                    "pred": top1,
                    "score": round(cands[0].score, 3) if cands else 0.0,
                    "dino": round(cands[0].dino_cos, 3) if cands else 0.0,
                    "ncc": round(cands[0].ncc_score, 3) if cands else 0.0,
                }
            )

    # Benchmark B: 30 real archived *_prefight.jpg SHOP frames (Ronan hero pool)
    board_frames = sorted(PREVIEWS_ROOT.rglob("*_prefight.jpg"))[-30:]

    cal = load_calibration(REPO / "config" / "calibration_1080x2400.yaml")
    obb = ObbDetector()
    frame_times_ms: list[float] = []
    det_counts: list[int] = []
    high_conf = 0
    total_dets = 0
    weapon_hits = 0

    # Warmup OBB once
    if board_frames:
        wf = cv2.imread(str(board_frames[0]), cv2.IMREAD_COLOR)
        if wf is not None:
            _ = obb.detect(wf, cal, conf_threshold=0.35)

    for idx, bf in enumerate(board_frames):
        frame = cv2.imread(str(bf), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        fh, fw = frame.shape[:2]
        ts = time.perf_counter()
        dets = obb.detect(frame, cal, conf_threshold=0.35)
        item_dets = [d for d in dets if not d.is_bag]
        b_crops: list[np.ndarray] = []
        b_dims: list[tuple[int, int]] = []
        valid_dets = []
        for d in item_dets:
            rad = math.radians(d.angle_deg)
            ca, sa = abs(math.cos(rad)), abs(math.sin(rad))
            box_w = d.w_px * ca + d.h_px * sa
            box_h = d.w_px * sa + d.h_px * ca
            x1 = max(0, int(d.cx - box_w / 2))
            y1 = max(0, int(d.cy - box_h / 2))
            x2 = min(fw, int(d.cx + box_w / 2))
            y2 = min(fh, int(d.cy + box_h / 2))
            if x2 - x1 >= 12 and y2 - y1 >= 12:
                b_crops.append(frame[y1:y2, x1:x2])
                b_dims.append((d.w_cells, d.h_cells))
                valid_dets.append((d, x1, y1, x2, y2))
        b_preds = matcher.identify_crops(b_crops, cell_dims_list=b_dims, hero="ronan", top_k=1)
        elapsed_ms = (time.perf_counter() - ts) * 1000.0
        frame_times_ms.append(elapsed_ms)
        det_counts.append(len(valid_dets))

        vis = frame.copy()
        for (d, x1, y1, x2, y2), cands in zip(valid_dets, b_preds):
            total_dets += 1
            if cands:
                top = cands[0]
                if top.score >= 0.70:
                    high_conf += 1
                if top.item_id in cat.items and "weapon" in cat.get_item(top.item_id).tags:
                    weapon_hits += 1
                label = f"{top.item_id} {top.score:.2f}"
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 120), 2)
                cv2.putText(vis, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 160), 1)
        if idx < 3:
            cv2.imwrite(str(ARTIFACT_DIR / f"gate1_v2_preview_{idx + 1}.jpg"), vis)

    summary = {
        "provider": matcher.active_provider,
        "index_build_s": round(build_s, 2),
        "unique_items_indexed": matcher.unique_item_count,
        "rotated_templates": matcher.index_size,
        "holdout_count": len(gt_ids),
        "holdout_all_heroes_top1_pct": round(_acc(preds_all, 1), 1),
        "holdout_all_heroes_top3_pct": round(_acc(preds_all, 3), 1),
        "holdout_ronan_pool_top1_pct": round(_acc(preds_ronan, 1), 1),
        "holdout_ronan_pool_top3_pct": round(_acc(preds_ronan, 3), 1),
        "holdout_ronan_pool_top5_pct": round(_acc(preds_ronan, 5), 1),
        "holdout_batch_ms": round(t_ronan_ms, 1),
        "misses_ronan": misses_ronan,
        "boards_evaluated": len(frame_times_ms),
        "mean_ms_per_frame": round(float(np.mean(frame_times_ms)), 1) if frame_times_ms else 0.0,
        "p95_ms_per_frame": round(float(np.percentile(frame_times_ms, 95)), 1) if frame_times_ms else 0.0,
        "mean_item_dets_per_board": round(float(np.mean(det_counts)), 1) if det_counts else 0.0,
        "high_conf_ge_070_pct": round(100.0 * high_conf / max(1, total_dets), 1),
        "weapon_hits": weapon_hits,
        "total_dets": total_dets,
    }
    print(json.dumps(summary, indent=2))
    (ARTIFACT_DIR / "gate1_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
