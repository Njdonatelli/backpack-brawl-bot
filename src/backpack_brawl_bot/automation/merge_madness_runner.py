"""Autonomous Grandmaster Merge Madness runner: plays 2048 runs until all event rewards are collected."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.controller import DeviceController
from backpack_brawl_bot.automation.daily_revenue import _is_gem_priced_button
from backpack_brawl_bot.automation.notifications import push_event_result
from backpack_brawl_bot.automation.rewards import (
    _is_on_home_screen,
    _mean_frame_diff,
)
from backpack_brawl_bot.automation.scrcpy_stream import (
    ScrcpyFrameStream,
    _env_scrcpy_enabled,
)
from backpack_brawl_bot.solver.merge_madness_solver import (
    Direction,
    MergeMadnessBoardReader,
    Sota2048Engine,
    apply_move,
    choose_best_swipe,
    evaluate_board,
    resolve_mm_board_roi,
)
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.recognizer import BoardRecognizer

_SWIPE_VECS: dict[Direction, tuple[float, float, float, float]] = {
    "up": (0.50, 0.62, 0.50, 0.36),
    "down": (0.50, 0.36, 0.50, 0.62),
    "left": (0.72, 0.50, 0.28, 0.50),
    "right": (0.28, 0.50, 0.72, 0.50),
}
_ALL_DIRS: tuple[Direction, ...] = ("up", "left", "right", "down")
_INT_RE = re.compile(r"^\d[\d,]*$")
_CURRENCY_RE = re.compile(r"[$€£¥]|\busd\b|\bgems?\b", re.IGNORECASE)


def _board_diff(
    prev: np.ndarray,
    cur: np.ndarray,
    roi: tuple[float, float, float, float],
) -> float:
    """Mean pixel difference strictly inside the 4x4 board ROI (avoids 75%-static tablet background)."""
    fh, fw = int(prev.shape[0]), int(prev.shape[1])
    if cur.shape[:2] != prev.shape[:2]:
        return _mean_frame_diff(prev, cur)
    x0, y0, x1, y1 = roi
    bx0, by0 = max(0, int(fw * x0)), max(0, int(fh * y0))
    bx1, by1 = min(fw, int(fw * x1)), min(fh, int(fh * y1))
    if bx1 <= bx0 or by1 <= by0:
        return _mean_frame_diff(prev, cur)
    return _mean_frame_diff(prev[by0:by1, bx0:bx1], cur[by0:by1, bx0:bx1])


def _is_wide_tablet(fw: int, fh: int) -> bool:
    return (float(fw) / max(1.0, float(fh))) >= 0.54


def _back_arrow_xy(fw: int, fh: int) -> tuple[int, int]:
    if _is_wide_tablet(fw, fh):
        return int(fw * 0.066), int(fh * 0.934)
    return int(fw * 0.082), int(fh * 0.935)


def _parse_top_bar_gems(boxes: list[OcrBox], fh: int, fw: int) -> int | None:
    """Parse Gem balance from the top HUD bar (Event page or Home screen)."""
    cands: list[tuple[float, int]] = []
    for b in boxes:
        xf = b.cx / max(1, fw)
        yf = b.cy / max(1, fh)
        tok = b.text.strip().replace(",", "")
        if yf <= 0.065 and 0.58 <= xf <= 0.78 and _INT_RE.match(tok):
            val = int(tok)
            if val <= 100_000:
                cands.append((abs(xf - 0.696), val))
    if not cands:
        return None
    cands.sort(key=lambda item: item[0])
    return cands[0][1]


def _detect_mm_theme(boxes: list[OcrBox], fh: int, fw: int) -> str | None:
    """Detect the Merge Madness theme subtitle (e.g. 'Ratapocalypse!' -> 'ratapocalypse')."""
    mm_box = next(
        (b for b in boxes if "merge madness" in b.text.lower() and 0.15 <= (b.cy / max(1, fh)) <= 0.30),
        None,
    )
    if mm_box is None:
        return None
    for b in boxes:
        dy = (b.cy - mm_box.cy) / max(1, fh)
        if 0.012 <= dy <= 0.06 and (b.cx / max(1, fw)) <= 0.55:
            slug = re.sub(r"[^a-z0-9]+", "_", b.text.strip().lower()).strip("_")
            if slug and slug not in ("rewards", "leaderboard") and not _INT_RE.match(slug):
                return slug
    return None


def _templates_dir_for_theme(theme: str | None) -> Path:
    if theme:
        slug = re.sub(r"[^a-z0-9]+", "_", theme.strip().lower()).strip("_")
        if slug:
            return Path("data/mm_tier_templates") / slug
    return Path("data/mm_tier_templates")


def _handle_choose_progress(
    ctrl: DeviceController,
    boxes: list[OcrBox],
) -> str | None:
    """KI-01 guard: ONLY tap 'Get from cloud' on Choose Progress; NEVER 'Upload to cloud'."""
    joined = " ".join(b.text.lower() for b in boxes)
    if "get from cloud" in joined or "upload to cloud" in joined or (
        "choose progress" in joined and "cloud" in joined
    ):
        for b in boxes:
            if "get from cloud" in b.text.lower():
                ctrl.click(int(b.cx), int(b.cy))
                return "get_from_cloud"
        return "cloud_sync_needs_human"
    return None


@dataclass
class MergeMadnessReport:
    """Summary of an autonomous Merge Madness reward/leaderboard session."""

    runs_completed: int = 0
    total_moves: int = 0
    run_scores: list[int] = field(default_factory=list)
    best_run_score: int = 0
    cumulative_score: int = 0
    target_score: int = 135_000
    leaderboard_top_score: int = 0
    leaderboard_rank: int | None = None
    gems_start: int | None = None
    gems_end: int | None = None
    solver_engine: str = "expectimax"
    rewards_claimed_taps: int = 0
    all_rewards_collected: bool = False
    returned_home: bool = False
    elapsed_s: float = 0.0
    stop_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs_completed": self.runs_completed,
            "total_moves": self.total_moves,
            "run_scores": list(self.run_scores),
            "best_run_score": self.best_run_score,
            "cumulative_score": self.cumulative_score,
            "target_score": self.target_score,
            "leaderboard_top_score": self.leaderboard_top_score,
            "leaderboard_rank": self.leaderboard_rank,
            "gems_start": self.gems_start,
            "gems_end": self.gems_end,
            "solver_engine": self.solver_engine,
            "rewards_claimed_taps": self.rewards_claimed_taps,
            "all_rewards_collected": self.all_rewards_collected,
            "returned_home": self.returned_home,
            "elapsed_s": round(self.elapsed_s, 1),
            "stop_reason": self.stop_reason,
        }


def _save_jpg(frame: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]
    scale = min(1.0, 540.0 / max(1, w))
    small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])


def _parse_board_score(boxes: list[OcrBox], fh: int, fw: int) -> int | None:
    """Parse current run score right below 'Moves: N' on the Merge Madness board."""
    for b in boxes:
        xf = b.cx / fw
        yf = b.cy / fh
        if 0.16 <= xf <= 0.45 and 0.24 <= yf <= 0.305:
            tok = b.text.strip().replace(",", "")
            if _INT_RE.match(tok):
                return int(tok)
    return None


def _parse_event_cumulative_score(boxes: list[OcrBox], fh: int, fw: int) -> int | None:
    """Parse cumulative score badge on the Merge Madness Rewards page (yellow pill near x~0.48, y in [0.27, 0.85])."""
    # Look for a standalone integer near the center-left score indicator or below 'Continue'/'Play'.
    cands: list[tuple[float, int]] = []
    for b in boxes:
        xf = b.cx / fw
        yf = b.cy / fh
        tok = b.text.strip().replace(",", "")
        if not _INT_RE.match(tok):
            continue
        val = int(tok)
        # Yellow score pill sits right along the progress track (x in [0.42, 0.62], y in [0.26, 0.82]).
        if 0.42 <= xf <= 0.62 and 0.26 <= yf <= 0.82 and val <= 2_000_000:
            cands.append((yf, val))
    if not cands:
        return None
    # Pick the largest plausible value on the yellow score tag.
    return max(v for _, v in cands)


def _is_on_mm_board(boxes: list[OcrBox]) -> bool:
    joined = " ".join(b.text.lower() for b in boxes)
    return (
        "moves:" in joined
        and "well played" not in joined
        and "retry" not in joined
        and "empty tiles" not in joined
        and "rewards" not in joined
        and "leaderboard" not in joined
        and "battle" not in joined
        and "guilds" not in joined
    )


def _is_on_mm_event_page(boxes: list[OcrBox]) -> bool:
    joined = " ".join(b.text.lower() for b in boxes)
    return (
        "merge madness" in joined
        and ("rewards" in joined or "leaderboard" in joined)
        and "well played" not in joined
        and "empty tiles" not in joined
    )


def _dismiss_end_overlays(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    *,
    delay_s: float = 0.60,
    max_taps: int = 8,
) -> np.ndarray:
    """Safely dismiss Merge Madness Game Over / reward modals back to the Event page — NEVER taps Gem Continue."""
    cur = frame
    for _ in range(max_taps):
        fh, fw = int(cur.shape[0]), int(cur.shape[1])
        boxes = detect_boxes(cur)
        if _is_on_mm_event_page(boxes) or _is_on_mm_board(boxes):
            break
        joined = " ".join(b.text.lower() for b in boxes)
        # 1. CRITICAL GEM GUARD: if 'Continue with 3 empty tiles' (40 Gems) modal is open, ALWAYS tap Cancel!
        if "empty tiles" in joined or "cancel" in joined:
            cancel_b = next((b for b in boxes if b.text.strip().lower() == "cancel"), None)
            if cancel_b is not None:
                ctrl.click(int(cancel_b.cx), int(cancel_b.cy))
            else:
                ctrl.click(int(fw * 0.28), int(fh * 0.568))
            time.sleep(delay_s)
            cur = ctrl.screencap()
            continue
        # 2. Merge Madness 'Well played!' Game Over screen: tap Back arrow at bottom-left (NEVER 'Continue 40'!).
        if "well played" in joined or "retry" in joined:
            bx, by = _back_arrow_xy(fw, fh)
            ctrl.click(bx, by)
            time.sleep(delay_s + 0.35)
            cur = ctrl.screencap()
            continue
        # 3. Generic reward/milestone popups ('Tap to continue', 'OK', 'Claim', 'Collect', 'Finish') — never bare 'Continue 40'.
        cont = next(
            (
                b
                for b in boxes
                if any(
                    k in b.text.lower()
                    for k in ("tap to continue", "tap anywhere", "collect", "claim", "ok", "finish")
                )
                and not _CURRENCY_RE.search(b.text)
                and not re.search(r"\bcontinue\s+\d+", b.text, re.IGNORECASE)
            ),
            None,
        )
        if cont is not None:
            ctrl.click(int(cont.cx), int(cont.cy))
        else:
            # Safe non-destructive fallback: bottom-left Back arrow (NEVER tap (0.50, 0.84) Continue 40 Gems!).
            bx, by = _back_arrow_xy(fw, fh)
            ctrl.click(bx, by)
        time.sleep(delay_s)
        cur = ctrl.screencap()
    return cur


def _read_leaderboard_status(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    *,
    player_name: str = "kergimity",
    save_dir: Path | None = None,
) -> tuple[np.ndarray, int, int | None, int | None]:
    """Open Leaderboard tab, parse #1 best score and our own rank/score."""
    cur = frame
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    boxes = detect_boxes(cur)
    lb_tab = next(
        (b for b in boxes if b.text.strip().lower() == "leaderboard" and (b.cy / max(1, fh)) >= 0.80),
        None,
    )
    if lb_tab is not None:
        ctrl.click(int(lb_tab.cx), int(lb_tab.cy))
        time.sleep(0.8)
        cur = ctrl.screencap()
        boxes = detect_boxes(cur)
    if save_dir is not None:
        _save_jpg(cur, save_dir / "mm_leaderboard.jpg")

    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    # Right-side score column on Leaderboard rows (x >= 0.72, y in [0.33, 0.84]).
    row_scores: list[tuple[float, int]] = []
    for b in boxes:
        xf = b.cx / max(1, fw)
        yf = b.cy / max(1, fh)
        tok = b.text.strip().replace(",", "")
        if xf >= 0.72 and 0.33 <= yf <= 0.84 and _INT_RE.match(tok):
            val = int(tok)
            if 100 <= val <= 5_000_000:
                row_scores.append((yf, val))
    row_scores.sort(key=lambda item: item[0])
    top1_score = row_scores[0][1] if row_scores else 0

    my_rank: int | None = None
    my_score: int | None = None
    my_box = next((b for b in boxes if player_name.lower() in b.text.lower()), None)
    if my_box is not None:
        my_y = my_box.cy / max(1, fh)
        # Same row rank (left column x <= 0.16) and score (right column x >= 0.72).
        for b in boxes:
            if abs((b.cy / max(1, fh)) - my_y) <= 0.032:
                tok = b.text.strip().replace(",", "")
                xf = b.cx / max(1, fw)
                if xf <= 0.26 and _INT_RE.match(tok):
                    r_val = int(tok)
                    if 1 <= r_val <= 10000:
                        my_rank = r_val
                elif xf >= 0.72 and _INT_RE.match(tok):
                    s_val = int(tok)
                    if 1 <= s_val <= 5_000_000:
                        my_score = s_val
    return cur, top1_score, my_rank, my_score


def _claim_all_mm_rewards(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    *,
    save_dir: Path | None = None,
) -> tuple[np.ndarray, int, int | None, bool]:
    """Scroll Merge Madness Rewards track top-to-bottom, claim all unlocked rewards, and check Milestone 15."""
    cur = frame
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    claim_taps = 0
    cum_score: int | None = None

    # Ensure Rewards tab is active.
    boxes = detect_boxes(cur)
    rew_tab = next((b for b in boxes if b.text.strip().lower() == "rewards" and (b.cy / fh) >= 0.80), None)
    if rew_tab is not None:
        ctrl.click(int(rew_tab.cx), int(rew_tab.cy))
        time.sleep(0.5)
        cur = ctrl.screencap()

    # Scroll to top first (either tap up-arrow at (0.935, 0.17) or swipe down 4 times).
    for _ in range(4):
        ctrl.drag(int(fw * 0.50), int(fh * 0.36), int(fw * 0.50), int(fh * 0.78), duration_ms=200)
        time.sleep(0.28)
    cur = ctrl.screencap()
    boxes = detect_boxes(cur)
    sc_top = _parse_event_cumulative_score(boxes, fh, fw)
    if sc_top is not None:
        cum_score = max(cum_score or 0, sc_top)
    if save_dir is not None:
        _save_jpg(cur, save_dir / "mm_rewards_top.jpg")

    # Scroll down in 5 steps, tapping any bright/glowing unlocked reward tile (right column x~0.74)
    # or explicit 'Claim!' button, and checking if milestone 15 (135000) is reached!
    milestone_15_visible = False
    milestone_15_claimed = False
    for page_i in range(6):
        fh, fw = int(cur.shape[0]), int(cur.shape[1])
        boxes = detect_boxes(cur)
        sc_p = _parse_event_cumulative_score(boxes, fh, fw)
        if sc_p is not None:
            cum_score = max(cum_score or 0, sc_p)

        # Tap any explicit Claim / Collect button on the rewards track.
        for _ in range(4):
            boxes = detect_boxes(cur)
            c_btn = next(
                (
                    b
                    for b in boxes
                    if b.text.strip().lower() in ("claim", "claim!", "collect", "claim all")
                    and 0.25 <= (b.cy / fh) <= 0.84
                    and not _CURRENCY_RE.search(b.text)
                ),
                None,
            )
            if c_btn is None:
                break
            prev = cur
            ctrl.click(int(c_btn.cx), int(c_btn.cy))
            time.sleep(0.55)
            cur = ctrl.screencap()
            cur = _dismiss_end_overlays(ctrl, detect_boxes, cur)
            if _mean_frame_diff(prev, cur) >= 1.5:
                claim_taps += 1
            else:
                break

        # Also tap any glowing/claimable reward icon box on the right column (x~0.684 tablet / 0.745 phone).
        # Unlocked unclaimed reward tiles glow bright yellow/green along their border (`HSV V >= 210` & `S >= 120`).
        rew_cx = 0.684 if _is_wide_tablet(fw, fh) else 0.745
        for row_y in (0.38, 0.48, 0.58, 0.68, 0.77):
            rx0, rx1 = int(fw * (rew_cx - 0.09)), int(fw * (rew_cx + 0.09))
            ry0, ry1 = int(fh * (row_y - 0.04)), int(fh * (row_y + 0.04))
            patch = cur[ry0:ry1, rx0:rx1]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            ring_s = np.concatenate([hsv[:6, :, 1].ravel(), hsv[-6:, :, 1].ravel(), hsv[:, :6, 1].ravel(), hsv[:, -6:, 1].ravel()])
            ring_v = np.concatenate([hsv[:6, :, 2].ravel(), hsv[-6:, :, 2].ravel(), hsv[:, :6, 2].ravel(), hsv[:, -6:, 2].ravel()])
            glow = float(((ring_v >= 200) & (ring_s >= 110)).mean())
            if glow >= 0.25:
                prev = cur
                ctrl.click(int(fw * rew_cx), int(fh * row_y))
                time.sleep(0.55)
                cur = ctrl.screencap()
                cur = _dismiss_end_overlays(ctrl, detect_boxes, cur)
                if _mean_frame_diff(prev, cur) >= 1.8:
                    claim_taps += 1

        boxes_after = detect_boxes(cur)
        joined_a = " ".join(b.text.lower() for b in boxes_after)
        if "135000" in joined_a or "135,000" in joined_a:
            milestone_15_visible = True
            if save_dir is not None:
                _save_jpg(cur, save_dir / "mm_rewards_bottom.jpg")
            # Check if green checkmark appears on milestone 15 row or cumulative_score >= 135000.
            m15_box = next((b for b in boxes_after if "135000" in b.text.replace(",", "")), None)
            if m15_box is not None:
                # Sample milestone 15 reward box on right (x~0.745, y=m15_box.cy) for green checkmark pixels.
                py0 = max(0, int(m15_box.cy) - int(fh * 0.04))
                py1 = min(fh, int(m15_box.cy) + int(fh * 0.04))
                px0, px1 = int(fw * 0.66), int(fw * 0.83)
                m15_patch = cur[py0:py1, px0:px1]
                if m15_patch.size > 0:
                    # Also check the circle '15' or line left of it: lit blue/gold progress bar vs dark grey.
                    bar_patch = cur[py0:py1, int(fw * 0.34) : int(fw * 0.41)]
                    bhsv = cv2.cvtColor(bar_patch, cv2.COLOR_BGR2HSV)
                    if float(((bhsv[:, :, 0] >= 15) & (bhsv[:, :, 0] <= 45) & (bhsv[:, :, 1] >= 120)).mean()) >= 0.12:
                        milestone_15_claimed = True
            break

        if page_i < 5:
            ctrl.drag(int(fw * 0.50), int(fh * 0.74), int(fw * 0.50), int(fh * 0.34), duration_ms=240)
            time.sleep(0.32)
            cur = ctrl.screencap()

    all_done = bool((cum_score is not None and cum_score >= 135_000) or (milestone_15_visible and milestone_15_claimed))
    return cur, claim_taps, cum_score, all_done


def _fast_swipe(
    ctrl: DeviceController,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    duration_ms: int = 42,
) -> bool:
    """Use atomic zero-hold `ctrl.flick()` when supported, else fall back to `ctrl.drag()`."""
    flick_fn = getattr(ctrl, "flick", None)
    if callable(flick_fn):
        return bool(flick_fn(x1, y1, x2, y2, duration_ms=duration_ms))
    return bool(ctrl.drag(x1, y1, x2, y2, duration_ms=duration_ms))


def play_single_merge_madness_run(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    *,
    max_moves: int = 80_000,
    run_idx: int = 1,
    save_dir: Path | None = None,
    log_path: Path | None = None,
    reader: MergeMadnessBoardReader | None = None,
    solver: Sota2048Engine | None = None,
    templates_dir: Path | None = None,
    stream: ScrcpyFrameStream | None = None,
) -> tuple[np.ndarray, int, int]:
    """Play one complete Merge Madness 2048 game to Game Over using SOTA 2048EndgameTablebase or Expectimax.

    Returns `(post_run_frame, final_score, moves_played)`.
    """
    cur = frame
    if stream is not None and stream.is_alive:
        _, s_frame = stream.latest()
        if s_frame is not None and s_frame.size > 0:
            cur = s_frame
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    if reader is None:
        reader = MergeMadnessBoardReader(
            board_roi=resolve_mm_board_roi(fw, fh),
            templates_dir=templates_dir or Path("data/mm_tier_templates"),
        )
    if solver is not None:
        solver.reset()

    def _grab_fresh(prev_frame: np.ndarray, after_seq: int) -> tuple[np.ndarray, float]:
        if stream is not None and stream.is_alive:
            s_cur, s_diff = stream.wait_for_settled_change(
                prev_frame,
                reader._roi,
                after_seq=after_seq,
                min_diff=0.7,
                settle_diff=0.35,
                min_wait_s=0.11,
                max_wait_s=0.40,
            )
            if s_cur is not None and s_cur.size > 0:
                return s_cur, s_diff
        time.sleep(0.18)
        f_cap = ctrl.screencap()
        return f_cap, _board_diff(prev_frame, f_cap, reader._roi)

    def _cap_now() -> np.ndarray:
        if stream is not None and stream.is_alive:
            _, s_f = stream.latest()
            if s_f is not None and s_f.size > 0:
                return s_f
        return ctrl.screencap()

    # Initialize board cleanly: on a fresh 2-tile start without templates, register both identical tiles as Tier 1.
    patches0 = reader._cell_patches(cur)
    nonempty0: list[tuple[int, int, np.ndarray]] = []
    for r in range(4):
        for c in range(4):
            if not reader._is_empty_cell(patches0[r][c]):
                nonempty0.append((r, c, patches0[r][c]))

    board: list[list[int]] = [[0] * 4 for _ in range(4)]
    if len(nonempty0) == 2 and not reader._tier_sigs:
        sig_a = reader._cell_sig(nonempty0[0][2])
        sig_b = reader._cell_sig(nonempty0[1][2])
        if reader._sig_similarity(sig_a, sig_b) >= 0.80:
            # Fresh 2-tile start: both are identical Tier-1 tiles!
            for r, c, p in nonempty0:
                board[r][c] = 1
                reader.register_tier_patch(1, p)
        else:
            # Rare fresh 1+2 start without templates: assign 1 and 2 consistently by brightness.
            m0 = float(nonempty0[0][2].mean())
            m1 = float(nonempty0[1][2].mean())
            t0, t1 = (1, 2) if m0 >= m1 else (2, 1)
            board[nonempty0[0][0]][nonempty0[0][1]] = t0
            board[nonempty0[1][0]][nonempty0[1][1]] = t1
            reader.register_tier_patch(t0, nonempty0[0][2])
            reader.register_tier_patch(t1, nonempty0[1][2])
    else:
        board = reader.read_board(cur, allow_mint_unknown=(len(reader._tier_sigs) < 2))

    moves = 0
    best_seen_score = 0
    unchanged_streak = 0
    blocked_dirs: set[Direction] = set()
    last_src = "expectimax"

    def _pick_dir(b: list[list[int]], exclude: set[Direction] | None = None) -> Direction | None:
        nonlocal last_src
        ex = exclude or set()
        if solver is not None:
            d, src = solver.choose_move(b)
            if d is not None and d not in ex:
                last_src = src
                return d
        if not ex:
            last_src = "expectimax"
            return choose_best_swipe(b)
        # Pick highest-evaluated remaining legal direction (never blindly cycle into corner-breaking moves).
        scored: list[tuple[float, Direction]] = []
        for cand in _ALL_DIRS:
            if cand in ex:
                continue
            nb, _, legal = apply_move(b, cand)
            if legal:
                scored.append((evaluate_board(nb), cand))
        if not scored:
            return None
        scored.sort(key=lambda item: item[0], reverse=True)
        last_src = "eval_fallback"
        return scored[0][1]

    for _ in range(max_moves):
        direction = _pick_dir(board, exclude=blocked_dirs)
        if direction is None and blocked_dirs:
            # All believed-legal directions failed to move -> resync board visually and clear blocks.
            blocked_dirs.clear()
            board = reader.read_board(cur, allow_mint_unknown=False)
            direction = _pick_dir(board)
        if direction is None:
            # Verify via visual resync + trying all 4 directions before declaring game over.
            board = reader.read_board(cur, allow_mint_unknown=False)
            direction = _pick_dir(board)
            if direction is None:
                # Try one sweep across all 4 directions in case a visual misread hid a legal merge.
                any_moved = False
                for fd in _ALL_DIRS:
                    x1f, y1f, x2f, y2f = _SWIPE_VECS[fd]
                    prev = cur
                    seq0 = stream.frame_seq if (stream is not None and stream.is_alive) else 0
                    _fast_swipe(ctrl, int(fw * x1f), int(fh * y1f), int(fw * x2f), int(fh * y2f), duration_ms=45)
                    cur, sw_diff = _grab_fresh(prev, seq0)
                    if sw_diff >= 1.2:
                        board = reader.read_board(cur, allow_mint_unknown=False)
                        moves += 1
                        any_moved = True
                        break
                if not any_moved:
                    break
                continue

        x1f, y1f, x2f, y2f = _SWIPE_VECS[direction]
        prev = cur
        seq0 = stream.frame_seq if (stream is not None and stream.is_alive) else 0
        _fast_swipe(ctrl, int(fw * x1f), int(fh * y1f), int(fw * x2f), int(fh * y2f), duration_ms=56)
        cur, diff = _grab_fresh(prev, seq0)

        if diff < 0.7:
            # Brief settle retry in case swipe animation just started.
            time.sleep(0.14)
            cur = _cap_now()
            diff = _board_diff(prev, cur, reader._roi)
        if diff < 0.7:
            unchanged_streak += 1
            blocked_dirs.add(direction)
            if unchanged_streak >= 2:
                boxes = detect_boxes(cur)
                if not _is_on_mm_board(boxes):
                    break
                sc_now = _parse_board_score(boxes, fh, fw)
                if sc_now is not None:
                    best_seen_score = max(best_seen_score, sc_now)
                board = reader.read_board(cur, allow_mint_unknown=False)
                if unchanged_streak >= 6:
                    break
            continue

        unchanged_streak = 0
        blocked_dirs.clear()
        prev_board = board
        prev_known_max = max(reader._tier_sigs.keys(), default=0)
        board, _ = reader.update_after_swipe(prev_board, direction, cur)
        if not reader.last_was_exact:
            # Wait briefly for swipe/merge animation to finish and re-verify once before trusting fallback read.
            time.sleep(0.14)
            cur = _cap_now()
            board, _ = reader.update_after_swipe(prev_board, direction, cur)
        new_known_max = max(reader._tier_sigs.keys(), default=0)
        if new_known_max > prev_known_max and new_known_max >= 10:
            # New high-tier discovery triggers ~0.6s cyan starburst particles over the tile; wait once
            # for particles to clear and replace the template with a clean sparkle-free crop.
            time.sleep(0.75)
            cur = _cap_now()
            clean_patches = reader._cell_patches(cur)
            for rr in range(4):
                for cc in range(4):
                    if board[rr][cc] == new_known_max:
                        reader.register_tier_patch(new_known_max, clean_patches[rr][cc], replace=True)
                        break
        moves += 1

        # Periodically check live score & save progress snapshot every 40 moves.
        if moves % 40 == 0:
            boxes = detect_boxes(cur)
            if not _is_on_mm_board(boxes):
                break
            sc_now = _parse_board_score(boxes, fh, fw)
            if sc_now is not None:
                best_seen_score = max(best_seen_score, sc_now)
            mx = max(max(row) for row in board)
            if log_path is not None:
                with log_path.open("a", encoding="utf-8") as fh_l:
                    fh_l.write(
                        json.dumps(
                            {
                                "event": "mm_progress",
                                "run": run_idx,
                                "moves": moves,
                                "score": best_seen_score,
                                "max_tier": mx,
                                "solver": last_src,
                                "exact": reader.last_was_exact,
                                "known_tiers": sorted(reader._tier_sigs.keys()),
                            }
                        )
                        + "\n"
                    )
            if save_dir is not None and moves % 80 == 0:
                _save_jpg(cur, save_dir / f"mm_run{run_idx}_m{moves}.jpg")

    # Final score read + dismiss Game Over overlay back to Merge Madness event page.
    boxes_end = detect_boxes(cur)
    sc_end = _parse_board_score(boxes_end, fh, fw)
    if sc_end is not None:
        best_seen_score = max(best_seen_score, sc_end)
    if save_dir is not None:
        _save_jpg(cur, save_dir / f"mm_run{run_idx}_end.jpg")

    # Wait briefly for Game Over modal to settle, then dismiss back to Event page.
    time.sleep(1.0)
    cur = ctrl.screencap()
    boxes_go = detect_boxes(cur)
    for b in boxes_go:
        tok = b.text.strip().replace(",", "")
        if _INT_RE.match(tok):
            val = int(tok)
            if best_seen_score < val <= 1_000_000 and 0.25 <= (b.cy / fh) <= 0.70:
                best_seen_score = val
    cur = _dismiss_end_overlays(ctrl, detect_boxes, cur)
    return cur, best_seen_score, moves


def run_merge_madness_until_all_rewards(
    ctrl: DeviceController,
    recognizer: BoardRecognizer,
    *,
    target_score: int = 135_000,
    max_runs: int = 8,
    max_total_minutes: float = 90.0,
    save_dir: Path | None = None,
    log_path: Path | None = None,
    notify_sms: str | None = None,
    send_notifications: bool = True,
    leaderboard_mode: bool = False,
    min_best_score: int = 0,
    theme: str | None = None,
    time_ratio: float = 0.5,
    use_sota_engine: bool = True,
) -> MergeMadnessReport:
    """Navigate to Merge Madness, play SOTA 2048 runs for rewards or Leaderboard #1, and return safely."""
    t0 = time.monotonic()
    deadline = t0 + max_total_minutes * 60.0
    report = MergeMadnessReport(target_score=target_score)
    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        report.stop_reason = "no_ocr"
        return report

    solver: Sota2048Engine | None = None
    if use_sota_engine:
        solver = Sota2048Engine(time_ratio=time_ratio)
        if solver.is_available:
            report.solver_engine = solver.engine_name
        else:
            solver.close()
            solver = None

    stream: ScrcpyFrameStream | None = None
    adb_p = getattr(ctrl, "_resolved_adb_path", None)
    adb_addr = getattr(ctrl, "_resolved_address", None)
    if _env_scrcpy_enabled() and adb_p and adb_addr:
        cand_stream = ScrcpyFrameStream(adb_path=adb_p, serial=str(adb_addr))
        if cand_stream.start():
            stream = cand_stream
        else:
            cand_stream.close()

    try:
        return _run_merge_madness_body(
            ctrl=ctrl,
            recognizer=recognizer,
            detect_boxes=detect_boxes,
            report=report,
            t0=t0,
            deadline=deadline,
            target_score=target_score,
            max_runs=max_runs,
            save_dir=save_dir,
            log_path=log_path,
            notify_sms=notify_sms,
            send_notifications=send_notifications,
            leaderboard_mode=leaderboard_mode,
            min_best_score=min_best_score,
            theme=theme,
            solver=solver,
            stream=stream,
        )
    finally:
        if stream is not None:
            stream.close()
        if solver is not None:
            solver.close()


def _run_merge_madness_body(
    *,
    ctrl: DeviceController,
    recognizer: BoardRecognizer,
    detect_boxes: Any,
    report: MergeMadnessReport,
    t0: float,
    deadline: float,
    target_score: int,
    max_runs: int,
    save_dir: Path | None,
    log_path: Path | None,
    notify_sms: str | None,
    send_notifications: bool,
    leaderboard_mode: bool,
    min_best_score: int,
    theme: str | None,
    solver: Sota2048Engine | None,
    stream: ScrcpyFrameStream | None = None,
) -> MergeMadnessReport:
    ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
    time.sleep(2.0)
    cur = ctrl.screencap()
    fh, fw = int(cur.shape[0]), int(cur.shape[1])

    # Wait out Unity 'Loading..' splash if cold-starting; handle KI-01 Choose Progress safely.
    for _ in range(15):
        boxes0 = detect_boxes(cur)
        cs = _handle_choose_progress(ctrl, boxes0)
        if cs == "cloud_sync_needs_human":
            report.stop_reason = "cloud_sync_needs_human"
            report.elapsed_s = time.monotonic() - t0
            return report
        if cs == "get_from_cloud":
            time.sleep(4.0)
            cur = ctrl.screencap()
            continue
        j0 = " ".join(b.text.lower() for b in boxes0)
        if "loading" not in j0 and (
            _is_on_mm_board(boxes0)
            or _is_on_mm_event_page(boxes0)
            or _is_on_home_screen(cur, boxes0, recognizer)
            or "events" in j0
        ):
            break
        time.sleep(2.0)
        cur = ctrl.screencap()

    detected_theme = theme

    # 1. Navigate to Merge Madness from Home or Events tab if not already inside.
    for _ in range(8):
        boxes = detect_boxes(cur)
        cs = _handle_choose_progress(ctrl, boxes)
        if cs == "cloud_sync_needs_human":
            report.stop_reason = "cloud_sync_needs_human"
            report.elapsed_s = time.monotonic() - t0
            return report
        if cs == "get_from_cloud":
            time.sleep(4.0)
            cur = ctrl.screencap()
            continue
        gems_now = _parse_top_bar_gems(boxes, fh, fw)
        if gems_now is not None and report.gems_start is None:
            report.gems_start = gems_now
        if _is_on_mm_board(boxes) or _is_on_mm_event_page(boxes):
            if detected_theme is None:
                detected_theme = _detect_mm_theme(boxes, fh, fw)
            break
        joined = " ".join(b.text.lower() for b in boxes)
        if "merge madness" in joined and ("battle" in joined or "events" in joined):
            mm_b = next((b for b in boxes if "merge madness" in b.text.lower()), None)
            if mm_b is not None:
                ctrl.click(int(mm_b.cx), int(mm_b.cy))
                time.sleep(1.2)
                cur = ctrl.screencap()
                cur = _dismiss_end_overlays(ctrl, detect_boxes, cur, max_taps=2)
                continue
        if "upcoming" in joined or "ended" in joined:
            # Events list scrolled down — swipe down to bring Merge Madness back into view.
            ctrl.drag(int(fw * 0.50), int(fh * 0.35), int(fw * 0.50), int(fh * 0.80), duration_ms=220)
            time.sleep(0.5)
            cur = ctrl.screencap()
            continue
        if _is_on_home_screen(cur, boxes, recognizer) or "events" in joined:
            ev_b = next(
                (b for b in boxes if b.text.strip().lower() == "events" and (b.cy / max(1, fh)) >= 0.88),
                None,
            )
            if ev_b is not None:
                ctrl.click(int(ev_b.cx), int(ev_b.cy))
            else:
                ev_x = 0.796 if _is_wide_tablet(fw, fh) else 0.90
                ctrl.click(int(fw * ev_x), int(fh * 0.953))
            time.sleep(1.5)
            cur = ctrl.screencap()
            continue
        cur = _dismiss_end_overlays(ctrl, detect_boxes, cur, max_taps=2)

    # 2. Loop: play run -> claim rewards -> check Leaderboard #1 (or Milestone 15) -> repeat!
    tpl_dir = _templates_dir_for_theme(detected_theme)
    shared_reader = MergeMadnessBoardReader(
        board_roi=resolve_mm_board_roi(fw, fh),
        templates_dir=tpl_dir,
    )
    leaderboard_target = max(0, int(min_best_score))

    for run_idx in range(1, max_runs + 1):
        if time.monotonic() >= deadline:
            report.stop_reason = "time_limit"
            break
        boxes = detect_boxes(cur)
        gems_chk = _parse_top_bar_gems(boxes, fh, fw)
        if gems_chk is not None:
            if report.gems_start is None:
                report.gems_start = gems_chk
            report.gems_end = gems_chk
            if gems_chk < report.gems_start:
                report.stop_reason = f"gem_delta_abort:{report.gems_start}->{gems_chk}"
                break

        if not _is_on_mm_board(boxes):
            # Dismiss any leftover Well Played / modal first before touching Event page controls.
            if not _is_on_mm_event_page(boxes):
                cur = _dismiss_end_overlays(ctrl, detect_boxes, cur)
                boxes = detect_boxes(cur)
            if _is_on_mm_event_page(boxes):
                if detected_theme is None:
                    detected_theme = _detect_mm_theme(boxes, fh, fw)
                    if detected_theme:
                        shared_reader = MergeMadnessBoardReader(
                            board_roi=resolve_mm_board_roi(fw, fh),
                            templates_dir=_templates_dir_for_theme(detected_theme),
                        )
                # Read Leaderboard #1 score first in leaderboard_mode.
                if leaderboard_mode and report.leaderboard_top_score == 0:
                    cur, top1, my_rk, my_sc = _read_leaderboard_status(
                        ctrl, detect_boxes, cur, save_dir=save_dir
                    )
                    if top1 > 0:
                        report.leaderboard_top_score = top1
                        leaderboard_target = max(leaderboard_target, top1 + 1)
                    if my_rk is not None:
                        report.leaderboard_rank = my_rk
                    if my_sc is not None:
                        report.best_run_score = max(report.best_run_score, my_sc)
                    if report.leaderboard_rank == 1 and report.best_run_score >= leaderboard_target:
                        report.stop_reason = "leaderboard_rank_1_achieved"
                        break

                cur, c_taps, cum_sc, all_done = _claim_all_mm_rewards(
                    ctrl, detect_boxes, cur, save_dir=save_dir
                )
                report.rewards_claimed_taps += c_taps
                if cum_sc is not None:
                    report.cumulative_score = max(report.cumulative_score, cum_sc)
                if all_done or report.cumulative_score >= target_score:
                    report.all_rewards_collected = True
                    if not leaderboard_mode:
                        report.stop_reason = "all_rewards_collected"
                        break

            # Start or Continue next Merge Madness run (ONLY Free or Event Ticket entry on Event page — NEVER spend Gems!).
            boxes = detect_boxes(cur)
            if not _is_on_mm_event_page(boxes):
                report.stop_reason = "not_on_mm_event_page"
                break
            start_btn = next(
                (
                    b
                    for b in boxes
                    if re.match(r"^(play(\s+free!?|\s+1)?|continue!?)$", b.text.strip(), re.IGNORECASE)
                    and 0.25 <= (b.cx / fw) <= 0.75
                    and (b.cy / fh) >= 0.88
                    and not _CURRENCY_RE.search(b.text)
                    and not (
                        any(ch.isdigit() for ch in b.text)
                        and _is_gem_priced_button(cur, b)
                    )
                ),
                None,
            )
            if start_btn is None:
                report.stop_reason = "no_free_or_ticket_play_button"
                break
            ctrl.click(int(start_btn.cx), int(start_btn.cy))
            time.sleep(1.5)
            cur = ctrl.screencap()
            # Guard: if a 'Shop / Event Tickets' gem-purchase popup opened (0 tickets left), abort safely!
            chk_boxes = detect_boxes(cur)
            if any("event tickets" in b.text.lower() for b in chk_boxes):
                close_x = next((b for b in chk_boxes if b.text.strip().lower() == "x"), None)
                if close_x is not None:
                    ctrl.click(int(close_x.cx), int(close_x.cy))
                    time.sleep(0.5)
                    cur = ctrl.screencap()
                report.stop_reason = "out_of_event_tickets"
                break

        # Play full SOTA 2048 run!
        cur, run_sc, run_mv = play_single_merge_madness_run(
            ctrl,
            detect_boxes,
            cur,
            run_idx=run_idx,
            save_dir=save_dir,
            log_path=log_path,
            reader=shared_reader,
            solver=solver,
            stream=stream,
        )
        report.runs_completed += 1
        report.total_moves += run_mv
        report.run_scores.append(run_sc)
        report.best_run_score = max(report.best_run_score, run_sc)
        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as fh_l:
                fh_l.write(
                    json.dumps(
                        {
                            "event": "mm_run_complete",
                            "run": run_idx,
                            "score": run_sc,
                            "moves": run_mv,
                            "best_score": report.best_run_score,
                            "leaderboard_top": report.leaderboard_top_score,
                            "solver_engine": report.solver_engine,
                        }
                    )
                    + "\n"
                )

        # Check gems on event page right after run ends.
        boxes_post = detect_boxes(cur)
        gems_post = _parse_top_bar_gems(boxes_post, fh, fw)
        if gems_post is not None:
            if report.gems_start is None:
                report.gems_start = gems_post
            report.gems_end = gems_post

        # After run completes, claim all newly unlocked rewards!
        cur, c_taps, cum_sc, all_done = _claim_all_mm_rewards(
            ctrl, detect_boxes, cur, save_dir=save_dir
        )
        report.rewards_claimed_taps += c_taps
        if cum_sc is not None:
            report.cumulative_score = max(report.cumulative_score, cum_sc)
        if all_done or report.cumulative_score >= target_score:
            report.all_rewards_collected = True

        # In leaderboard_mode, refresh Leaderboard tab to confirm our live rank & #1 threshold!
        if leaderboard_mode:
            cur, top1, my_rk, my_sc = _read_leaderboard_status(
                ctrl, detect_boxes, cur, save_dir=save_dir
            )
            if top1 > 0:
                report.leaderboard_top_score = max(report.leaderboard_top_score, top1)
                leaderboard_target = max(leaderboard_target, top1 + 1)
            if my_rk is not None:
                report.leaderboard_rank = my_rk
            if my_sc is not None:
                report.best_run_score = max(report.best_run_score, my_sc)
            if log_path is not None:
                with log_path.open("a", encoding="utf-8") as fh_l:
                    fh_l.write(
                        json.dumps(
                            {
                                "event": "mm_leaderboard_check",
                                "run": run_idx,
                                "top1_score": report.leaderboard_top_score,
                                "my_rank": report.leaderboard_rank,
                                "my_best": report.best_run_score,
                                "gems": report.gems_end,
                            }
                        )
                        + "\n"
                    )

        if send_notifications:
            push_event_result(
                f"Merge Madness Run #{run_idx}",
                (
                    f"Score {run_sc:,} ({run_mv} moves) | Best {report.best_run_score:,} "
                    f"| Rank #{report.leaderboard_rank or '?'} (Top {report.leaderboard_top_score:,}) "
                    f"| Claims {c_taps}"
                ),
                tag="MINIGAME",
                sms_to=notify_sms,
                meta=report.to_dict(),
                send_sms=False,
            )

        if report.gems_start is not None and report.gems_end is not None and report.gems_end < report.gems_start:
            report.stop_reason = f"gem_delta_abort:{report.gems_start}->{report.gems_end}"
            break

        if leaderboard_mode:
            if (
                report.leaderboard_rank == 1
                and report.best_run_score >= max(1, min_best_score)
            ) or (
                report.leaderboard_top_score > 0
                and report.best_run_score > report.leaderboard_top_score
                and report.best_run_score >= min_best_score
            ):
                report.stop_reason = "leaderboard_rank_1_achieved"
                break
        elif report.all_rewards_collected:
            report.stop_reason = "all_rewards_collected"
            break

    # 3. Exit cleanly back to Home Battle screen.
    for _ in range(5):
        boxes = detect_boxes(cur)
        gems_f = _parse_top_bar_gems(boxes, fh, fw)
        if gems_f is not None:
            report.gems_end = gems_f
        if _is_on_home_screen(cur, boxes, recognizer):
            report.returned_home = True
            break
        if any(b.text.strip().lower() == "battle" and (b.cy / fh) >= 0.90 for b in boxes):
            ctrl.click(int(fw * 0.50), int(fh * 0.953))
        else:
            bx, by = _back_arrow_xy(fw, fh)
            ctrl.click(bx, by)
        time.sleep(0.8)
        cur = ctrl.screencap()
    if not report.returned_home:
        report.returned_home = _is_on_home_screen(cur, detect_boxes(cur), recognizer)

    report.elapsed_s = time.monotonic() - t0
    if not report.stop_reason:
        report.stop_reason = "max_runs_reached"
    if send_notifications and (report.runs_completed > 0 or report.rewards_claimed_taps > 0):
        status = "RANK #1 ACHIEVED" if report.stop_reason == "leaderboard_rank_1_achieved" else (
            "ALL REWARDS COLLECTED" if report.all_rewards_collected else report.stop_reason
        )
        push_event_result(
            f"Merge Madness Done ({status})",
            (
                f"{report.runs_completed} run(s) | Best {report.best_run_score:,} | "
                f"Rank #{report.leaderboard_rank or '?'} | "
                f"Total {report.cumulative_score:,}/{report.target_score:,} | "
                f"Rewards claimed: {report.rewards_claimed_taps} ({report.elapsed_s / 60.0:.1f}m)"
            ),
            tag="MINIGAME",
            sms_to=notify_sms,
            image_frame=cur,
            meta=report.to_dict(),
            send_sms=True,
        )
    return report
