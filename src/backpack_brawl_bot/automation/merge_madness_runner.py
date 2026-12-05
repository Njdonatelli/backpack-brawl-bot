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
from backpack_brawl_bot.solver.merge_madness_solver import (
    Direction,
    MergeMadnessBoardReader,
    apply_move,
    choose_best_swipe,
)
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.recognizer import BoardRecognizer

_SWIPE_VECS: dict[Direction, tuple[float, float, float, float]] = {
    "up": (0.50, 0.62, 0.50, 0.36),
    "down": (0.50, 0.36, 0.50, 0.62),
    "left": (0.74, 0.50, 0.26, 0.50),
    "right": (0.26, 0.50, 0.74, 0.50),
}
_ALL_DIRS: tuple[Direction, ...] = ("up", "left", "right", "down")
_INT_RE = re.compile(r"^\d[\d,]*$")
_CURRENCY_RE = re.compile(r"[$€£¥]|\busd\b|\bgems?\b", re.IGNORECASE)


@dataclass
class MergeMadnessReport:
    """Summary of an autonomous Merge Madness reward-completion session."""

    runs_completed: int = 0
    total_moves: int = 0
    run_scores: list[int] = field(default_factory=list)
    best_run_score: int = 0
    cumulative_score: int = 0
    target_score: int = 135_000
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
            ctrl.click(int(fw * 0.082), int(fh * 0.935))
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
            ctrl.click(int(fw * 0.082), int(fh * 0.935))
        time.sleep(delay_s)
        cur = ctrl.screencap()
    return cur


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

        # Also tap any glowing/claimable reward icon box on the right column (x~0.74, y in [0.32, 0.80]).
        # Unlocked unclaimed reward tiles glow bright yellow/green along their border (`HSV V >= 210` & `S >= 120`).
        for row_y in (0.38, 0.48, 0.58, 0.68, 0.77):
            rx0, rx1 = int(fw * 0.65), int(fw * 0.84)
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
                ctrl.click(int(fw * 0.745), int(fh * row_y))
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


def play_single_merge_madness_run(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    *,
    max_moves: int = 4000,
    run_idx: int = 1,
    save_dir: Path | None = None,
    log_path: Path | None = None,
    reader: MergeMadnessBoardReader | None = None,
) -> tuple[np.ndarray, int, int]:
    """Play one complete Merge Madness 2048 game to Game Over using Grandmaster bitboard Expectimax.

    Returns `(post_run_frame, final_score, moves_played)`.
    """
    cur = frame
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    # Verified emulator 1080x2400 board ROI from live_rev_events_exit.png & mm_undimmed_end.png.
    if reader is None:
        reader = MergeMadnessBoardReader(
            board_roi=(0.068, 0.305, 0.932, 0.692),
            templates_dir=Path("data/mm_tier_templates"),
        )

    # Initialize board cleanly: if starting from existing Moves: 1 / Score: 8 board, seed exact Tier 1 & Tier 2
    # by hue (Blue flower = Tier 1, Purple dahlia = Tier 2); on a fresh game both starting tiles are Tier 1.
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
            # 1-move-in board (e.g. Tier 1 Blue Flower + Tier 2 Purple Dahlia): Tier 1 has higher B-R ratio.
            b_minus_r_0 = float(nonempty0[0][2][:, :, 0].mean() - nonempty0[0][2][:, :, 2].mean())
            b_minus_r_1 = float(nonempty0[1][2][:, :, 0].mean() - nonempty0[1][2][:, :, 2].mean())
            t0, t1 = (1, 2) if b_minus_r_0 >= b_minus_r_1 else (2, 1)
            board[nonempty0[0][0]][nonempty0[0][1]] = t0
            board[nonempty0[1][0]][nonempty0[1][1]] = t1
            reader.register_tier_patch(t0, nonempty0[0][2])
            reader.register_tier_patch(t1, nonempty0[1][2])
    else:
        board = reader.read_board(cur)

    moves = 0
    best_seen_score = 0
    unchanged_streak = 0
    dir_retry_idx = 0

    for _ in range(max_moves):
        direction = choose_best_swipe(board)
        if direction is None:
            # Verify via visual resync + trying all 4 directions before declaring game over.
            board = reader.read_board(cur)
            direction = choose_best_swipe(board)
            if direction is None:
                # Try one sweep across all 4 directions in case a visual misread hid a legal merge.
                any_moved = False
                for fd in _ALL_DIRS:
                    x1f, y1f, x2f, y2f = _SWIPE_VECS[fd]
                    prev = cur
                    ctrl.drag(int(fw * x1f), int(fh * y1f), int(fw * x2f), int(fh * y2f), duration_ms=110)
                    time.sleep(0.24)
                    cur = ctrl.screencap()
                    if _mean_frame_diff(prev, cur) >= 2.0:
                        board = reader.read_board(cur)
                        moves += 1
                        any_moved = True
                        break
                if not any_moved:
                    break
                continue

        if unchanged_streak > 0:
            # If the preferred swipe didn't change pixels, cycle through legal directions.
            legal_dirs = [d for d in _ALL_DIRS if apply_move(board, d)[2]]
            if legal_dirs:
                direction = legal_dirs[dir_retry_idx % len(legal_dirs)]
                dir_retry_idx += 1

        x1f, y1f, x2f, y2f = _SWIPE_VECS[direction]
        prev = cur
        ctrl.drag(int(fw * x1f), int(fh * y1f), int(fw * x2f), int(fh * y2f), duration_ms=105)
        time.sleep(0.24)
        cur = ctrl.screencap()

        diff = _mean_frame_diff(prev, cur)
        if diff < 1.2:
            unchanged_streak += 1
            if unchanged_streak >= 3:
                boxes = detect_boxes(cur)
                if not _is_on_mm_board(boxes):
                    break
                sc_now = _parse_board_score(boxes, fh, fw)
                if sc_now is not None:
                    best_seen_score = max(best_seen_score, sc_now)
                board = reader.read_board(cur)
                if unchanged_streak >= 7:
                    break
            continue

        unchanged_streak = 0
        dir_retry_idx = 0
        board, _ = reader.update_after_swipe(board, direction, cur)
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
) -> MergeMadnessReport:
    """Navigate to Merge Madness, play Grandmaster 2048 runs until all rewards are collected, and return to Home."""
    t0 = time.monotonic()
    deadline = t0 + max_total_minutes * 60.0
    report = MergeMadnessReport(target_score=target_score)
    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        report.stop_reason = "no_ocr"
        return report

    ctrl.start_app("com.rapidfiregames.backpackbrawl/com.unity3d.player.UnityPlayerActivity")
    time.sleep(2.0)
    cur = ctrl.screencap()
    fh, fw = int(cur.shape[0]), int(cur.shape[1])

    # Wait out Unity 'Loading..' splash if cold-starting.
    for _ in range(15):
        boxes0 = detect_boxes(cur)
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

    # 1. Navigate to Merge Madness from Home or Events tab if not already inside.
    for _ in range(8):
        boxes = detect_boxes(cur)
        if _is_on_mm_board(boxes) or _is_on_mm_event_page(boxes):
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
            ctrl.click(int(fw * 0.90), int(fh * 0.953))
            time.sleep(1.5)
            cur = ctrl.screencap()
            continue
        cur = _dismiss_end_overlays(ctrl, detect_boxes, cur, max_taps=2)

    # 2. Loop: play run -> claim rewards -> check Milestone 15 (135,000) -> repeat until all rewards collected!
    shared_reader = MergeMadnessBoardReader(
        board_roi=(0.068, 0.305, 0.932, 0.692),
        templates_dir=Path("data/mm_tier_templates"),
    )
    for run_idx in range(1, max_runs + 1):
        if time.monotonic() >= deadline:
            report.stop_reason = "time_limit"
            break
        boxes = detect_boxes(cur)
        if not _is_on_mm_board(boxes):
            # Dismiss any leftover Well Played / modal first before touching Event page controls.
            if not _is_on_mm_event_page(boxes):
                cur = _dismiss_end_overlays(ctrl, detect_boxes, cur)
                boxes = detect_boxes(cur)
            # On Event page: first check/claim any already-unlocked rewards!
            if _is_on_mm_event_page(boxes):
                cur, c_taps, cum_sc, all_done = _claim_all_mm_rewards(
                    ctrl, detect_boxes, cur, save_dir=save_dir
                )
                report.rewards_claimed_taps += c_taps
                if cum_sc is not None:
                    report.cumulative_score = max(report.cumulative_score, cum_sc)
                if all_done or report.cumulative_score >= target_score:
                    report.all_rewards_collected = True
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
                    if re.match(r"^(play(\s+free|\s+1)?|continue)$", b.text.strip(), re.IGNORECASE)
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

        # Play full Grandmaster 2048 run!
        cur, run_sc, run_mv = play_single_merge_madness_run(
            ctrl,
            detect_boxes,
            cur,
            run_idx=run_idx,
            save_dir=save_dir,
            log_path=log_path,
            reader=shared_reader,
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
                        }
                    )
                    + "\n"
                )

        # After run completes, claim all newly unlocked rewards and verify if Milestone 15 is done!
        cur, c_taps, cum_sc, all_done = _claim_all_mm_rewards(
            ctrl, detect_boxes, cur, save_dir=save_dir
        )
        report.rewards_claimed_taps += c_taps
        if cum_sc is not None:
            report.cumulative_score = max(report.cumulative_score, cum_sc)
        if send_notifications:
            push_event_result(
                f"Merge Madness Run #{run_idx}",
                (
                    f"Score {run_sc:,} ({run_mv} moves) | Total {report.cumulative_score:,}/{target_score:,} "
                    f"| Claims {c_taps}"
                ),
                tag="MINIGAME",
                sms_to=notify_sms,
                meta={
                    "minigame": "merge_madness",
                    "run": run_idx,
                    "score": run_sc,
                    "moves": run_mv,
                    "cumulative_score": report.cumulative_score,
                    "rewards_claimed": c_taps,
                },
                send_sms=False,
            )
        if all_done or report.cumulative_score >= target_score:
            report.all_rewards_collected = True
            report.stop_reason = "all_rewards_collected"
            break

    # 3. Exit cleanly back to Home Battle screen.
    for _ in range(5):
        boxes = detect_boxes(cur)
        if _is_on_home_screen(cur, boxes, recognizer):
            report.returned_home = True
            break
        if any(b.text.strip().lower() == "battle" and (b.cy / fh) >= 0.92 for b in boxes):
            ctrl.click(int(fw * 0.50), int(fh * 0.953))
        else:
            ctrl.click(int(fw * 0.075), int(fh * 0.940))
        time.sleep(0.8)
        cur = ctrl.screencap()
    if not report.returned_home:
        report.returned_home = _is_on_home_screen(cur, detect_boxes(cur), recognizer)

    report.elapsed_s = time.monotonic() - t0
    if not report.stop_reason:
        report.stop_reason = "max_runs_reached"
    if send_notifications and (report.runs_completed > 0 or report.rewards_claimed_taps > 0):
        status = "ALL REWARDS COLLECTED" if report.all_rewards_collected else report.stop_reason
        push_event_result(
            f"Merge Madness Done ({status})",
            (
                f"{report.runs_completed} run(s) | Best {report.best_run_score:,} | "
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
