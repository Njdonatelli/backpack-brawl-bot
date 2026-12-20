"""Autonomous Backpack Blitz runner: high-speed H.264 stream vision + Maatouch swipes until Event Chest is claimed."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.controller import (
    MAA_INPUT_TIMEOUT_S,
    DeviceController,
    _wait_job,
)
from backpack_brawl_bot.automation.daily_revenue import _is_gem_priced_button
from backpack_brawl_bot.automation.rewards import _is_on_home_screen, _mean_frame_diff
from backpack_brawl_bot.solver.backpack_blitz_solver import (
    BlitzBoardGeometry,
    BlitzBoardReader,
    BlitzMove,
    choose_disjoint_blitz_moves,
    rank_blitz_moves,
)
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.recognizer import BoardRecognizer

_INT_RE = re.compile(r"^\d[\d,]*$")
_CURRENCY_RE = re.compile(r"[$€£¥]|\busd\b|\bgems?\b", re.IGNORECASE)
_DEFAULT_TARGET_SCORE = 1_500_000


@dataclass
class BackpackBlitzReport:
    """Summary of an autonomous Backpack Blitz Event Chest session."""

    runs_completed: int = 0
    total_moves: int = 0
    run_scores: list[int] = field(default_factory=list)
    best_run_score: int = 0
    cumulative_score: int = 0
    target_score: int = _DEFAULT_TARGET_SCORE
    rewards_claimed_taps: int = 0
    event_chest_earned: bool = False
    gem_baseline: int | None = None
    gem_final: int | None = None
    tickets_start: int | None = None
    tickets_end: int | None = None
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
            "event_chest_earned": self.event_chest_earned,
            "gem_baseline": self.gem_baseline,
            "gem_final": self.gem_final,
            "tickets_start": self.tickets_start,
            "tickets_end": self.tickets_end,
            "returned_home": self.returned_home,
            "elapsed_s": round(self.elapsed_s, 1),
            "stop_reason": self.stop_reason,
        }


class H264StreamGrabber:
    """Low-latency Android screenrecord H.264 -> ffmpeg rawvideo BGR frame grabber (~60-120 FPS)."""

    def __init__(
        self,
        serial: str,
        width: int = 320,
        height: int = 512,
        bitrate: int = 350_000,
        time_limit_s: int = 180,
    ) -> None:
        self._serial = serial
        self._width = int(width)
        self._height = int(height)
        self._bitrate = int(bitrate)
        self._time_limit_s = int(time_limit_s)
        self._cond = threading.Condition()
        self._latest: np.ndarray | None = None
        self._frame_seq: int = 0
        self._latest_ts: float = 0.0
        self._stop_evt = threading.Event()
        self._p_adb: subprocess.Popen[bytes] | None = None
        self._p_ff: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start background H.264 capture + decode pipeline."""
        self.stop()
        self._stop_evt.clear()
        creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._p_adb = subprocess.Popen(
            [
                "adb",
                "-s",
                self._serial,
                "exec-out",
                "screenrecord",
                "--output-format=h264",
                "--size",
                f"{self._width}x{self._height}",
                "--bit-rate",
                str(self._bitrate),
                "--time-limit",
                str(self._time_limit_s),
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        # Note: omit `-fflags nobuffer` (causes 0 frames on Lavf63 + High-profile Annex-B H.264).
        # `-threads 1` eliminates multi-thread frame buffering (cuts latency from ~2s to ~156ms).
        self._p_ff = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-flags",
                "low_delay",
                "-probesize",
                "16384",
                "-analyzeduration",
                "50000",
                "-threads",
                "1",
                "-f",
                "h264",
                "-i",
                "pipe:0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "pipe:1",
            ],
            stdin=self._p_adb.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        if self._p_adb.stdout is not None:
            self._p_adb.stdout.close()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        frame_bytes = self._width * self._height * 3
        ff = self._p_ff
        if ff is None or ff.stdout is None:
            return
        while not self._stop_evt.is_set():
            buf = ff.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((self._height, self._width, 3)).copy()
            with self._cond:
                self._latest = arr
                self._frame_seq += 1
                self._latest_ts = time.monotonic()
                self._cond.notify_all()

    def latest(self, wait_timeout_s: float = 2.0) -> tuple[np.ndarray | None, int]:
        """Return `(latest_bgr_frame, sequence_number)`, waiting up to `wait_timeout_s` for first frame."""
        deadline = time.monotonic() + max(0.0, wait_timeout_s)
        with self._cond:
            while self._latest is None and not self._stop_evt.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None, 0
                self._cond.wait(timeout=rem)
            return self._latest, self._frame_seq

    def wait_next_frame(self, after_seq: int, timeout_s: float = 0.35) -> tuple[np.ndarray | None, int]:
        """Wait with zero polling lag until a frame newer than `after_seq` arrives."""
        deadline = time.monotonic() + max(0.005, timeout_s)
        with self._cond:
            while (self._latest is None or self._frame_seq <= after_seq) and not self._stop_evt.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=rem)
            return self._latest, self._frame_seq

    def stop(self) -> None:
        """Stop stream capture and terminate helper processes cleanly."""
        self._stop_evt.set()
        with self._cond:
            self._cond.notify_all()
        for proc in (self._p_ff, self._p_adb):
            if proc is None:
                continue
            with suppress(OSError):
                proc.terminate()
            with suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=1.5)
            if proc.poll() is None:
                with suppress(OSError):
                    proc.kill()
        self._p_ff = None
        self._p_adb = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None


def _fast_swipe(
    ctrl: DeviceController,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    duration_ms: int = 30,
) -> bool:
    """Execute a low-latency match-3 swipe via MaaFramework post_swipe when available."""
    raw = getattr(ctrl, "_controller", None)
    if raw is not None and hasattr(raw, "post_swipe"):
        job = raw.post_swipe(int(x1), int(y1), int(x2), int(y2), int(duration_ms))
        if isinstance(getattr(job, "done", None), bool):
            deadline = time.monotonic() + MAA_INPUT_TIMEOUT_S
            while not job.done:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"MaaFramework post_swipe timed out after {MAA_INPUT_TIMEOUT_S:.1f}s"
                    )
                time.sleep(0.002)
            return bool(job.wait().succeeded)
        return bool(_wait_job(job, MAA_INPUT_TIMEOUT_S, "post_swipe").succeeded)
    return bool(ctrl.drag(int(x1), int(y1), int(x2), int(y2), duration_ms=duration_ms))


def _save_jpg(frame: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]
    scale = min(1.0, 540.0 / max(1, w))
    small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), small, [int(cv2.IMWRITE_JPEG_QUALITY), 82])


def _is_on_blitz_event_page(boxes: list[OcrBox]) -> bool:
    joined = " ".join(b.text.lower() for b in boxes)
    return (
        "backpack blitz" in joined
        and ("rewards" in joined or "leaderboard" in joined)
        and "game over" not in joined
        and "retry" not in joined
    )


def _is_on_blitz_game_over(boxes: list[OcrBox]) -> bool:
    joined = " ".join(b.text.lower() for b in boxes)
    return "game over" in joined or ("retry" in joined and "continue" in joined)


def _parse_hud_tickets_and_gems(boxes: list[OcrBox], fh: int, fw: int) -> tuple[int | None, int | None]:
    """Parse `(tickets, gems)` from the top Events/Blitz HUD bar (y <= 0.06*fh)."""
    # Layout on native 1752x2800 (and 9:20): [Tickets x~0.55..0.61] [Gems x~0.66..0.77] [Coins x~0.82..0.95].
    nums: list[tuple[float, int]] = []
    for b in boxes:
        xf = b.cx / fw
        yf = b.cy / fh
        if yf > 0.065 or xf < 0.35 or xf > 0.96:
            continue
        tok = b.text.strip().replace(",", "")
        if _INT_RE.match(tok):
            nums.append((xf, int(tok)))
    nums.sort(key=lambda pair: pair[0])
    if len(nums) >= 3:
        # Three top-right counters: [tickets, gems, coins]
        return nums[0][1], nums[1][1]
    if len(nums) == 2:
        # HOME screen has [gems, coins] without tickets
        return None, nums[0][1]
    return None, None


def _parse_blitz_cumulative_score(boxes: list[OcrBox], fh: int, fw: int) -> int | None:
    """Parse the yellow cumulative score badge on the Backpack Blitz Rewards track."""
    # Yellow score tag sits immediately right of the vertical progress bar (x in [0.43, 0.56], y in [0.27, 0.84]).
    # Milestone labels sit strictly to the LEFT of the bar (x in [0.24, 0.38]).
    cands: list[int] = []
    for b in boxes:
        xf = b.cx / fw
        yf = b.cy / fh
        if not (0.43 <= xf <= 0.58 and 0.27 <= yf <= 0.84):
            continue
        tok = b.text.strip().replace(",", "")
        if _INT_RE.match(tok):
            val = int(tok)
            if val <= 50_000_000:
                cands.append(val)
    return max(cands) if cands else None


def _parse_game_over_score(boxes: list[OcrBox], fh: int, fw: int) -> int | None:
    """Parse the run score displayed under 'Score' on the Backpack Blitz Game Over overlay."""
    cands: list[tuple[float, int]] = []
    for b in boxes:
        xf = b.cx / fw
        yf = b.cy / fh
        if not (0.38 <= xf <= 0.68 and 0.32 <= yf <= 0.44):
            continue
        tok = b.text.strip().replace(",", "")
        if _INT_RE.match(tok):
            cands.append((abs(yf - 0.37), int(tok)))
    if not cands:
        return None
    cands.sort(key=lambda pair: pair[0])
    return cands[0][1]


def _dismiss_blitz_end_safely(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    *,
    delay_s: float = 0.65,
    max_taps: int = 8,
) -> np.ndarray:
    """Dismiss Backpack Blitz Game Over or reward-chest modals back to the Blitz Rewards page.

    IRONCLAD ZERO-GEM GUARD: NEVER taps the bottom-right `Continue 40` Gem button (`x > 0.54 * fw`).
    """
    cur = frame
    for _ in range(max_taps):
        fh, fw = int(cur.shape[0]), int(cur.shape[1])
        boxes = detect_boxes(cur)
        if _is_on_blitz_event_page(boxes):
            break
        joined = " ".join(b.text.lower() for b in boxes)

        # 1. Game Over overlay: ALWAYS tap bottom-left Back arrow (NEVER 'Continue 40' on bottom-right!).
        if _is_on_blitz_game_over(boxes):
            ctrl.click(int(fw * 0.062), int(fh * 0.934))
            time.sleep(delay_s + 0.4)
            cur = ctrl.screencap()
            continue

        # 2. If a gem-confirmation modal ('Cancel') ever appeared, ALWAYS tap Cancel!
        cancel_b = next((b for b in boxes if b.text.strip().lower() == "cancel"), None)
        if cancel_b is not None:
            ctrl.click(int(cancel_b.cx), int(cancel_b.cy))
            time.sleep(delay_s)
            cur = ctrl.screencap()
            continue

        # 3. Safe reward/chest reveal modals ('Tap to continue', 'Collect', 'Claim', 'OK', 'Open').
        safe_btn = next(
            (
                b
                for b in boxes
                if any(
                    k in b.text.lower()
                    for k in ("tap to continue", "tap anywhere", "collect", "claim", "ok", "open")
                )
                and not _CURRENCY_RE.search(b.text)
                and not re.search(r"\bcontinue\s+\d+", b.text, re.IGNORECASE)
                and not _is_gem_priced_button(cur, b)
            ),
            None,
        )
        if safe_btn is not None:
            ctrl.click(int(safe_btn.cx), int(safe_btn.cy))
        elif "event tickets" in joined:
            close_x = next((b for b in boxes if b.text.strip().lower() == "x"), None)
            if close_x is not None:
                ctrl.click(int(close_x.cx), int(close_x.cy))
            else:
                ctrl.click(int(fw * 0.062), int(fh * 0.934))
        else:
            # Safe non-destructive tap: bottom-left Back arrow (far from Continue 40 Gems!).
            ctrl.click(int(fw * 0.062), int(fh * 0.934))
        time.sleep(delay_s)
        cur = ctrl.screencap()
    return cur


def _claim_all_blitz_rewards(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    *,
    target_score: int = _DEFAULT_TARGET_SCORE,
    known_cumulative_score: int = 0,
    save_dir: Path | None = None,
) -> tuple[np.ndarray, int, int | None, bool]:
    """Scroll Backpack Blitz Rewards track top-to-bottom, claim unlocked rewards, and check Milestone 15 chest."""
    cur = frame
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    claim_taps = 0
    cum_score: int | None = known_cumulative_score if known_cumulative_score > 0 else None

    # Ensure Rewards tab is active (left tab at y~0.87).
    boxes = detect_boxes(cur)
    rew_tab = next(
        (b for b in boxes if b.text.strip().lower() == "rewards" and 0.80 <= (b.cy / fh) <= 0.91),
        None,
    )
    if rew_tab is not None:
        ctrl.click(int(rew_tab.cx), int(rew_tab.cy))
        time.sleep(0.45)
        cur = ctrl.screencap()

    # Scroll to top (tap up-arrow at (0.953, 0.175) if present, plus 3 downward swipes).
    for _ in range(3):
        ctrl.drag(int(fw * 0.50), int(fh * 0.36), int(fw * 0.50), int(fh * 0.78), duration_ms=180)
        time.sleep(0.25)
    cur = ctrl.screencap()
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    boxes = detect_boxes(cur)
    sc0 = _parse_blitz_cumulative_score(boxes, fh, fw)
    if sc0 is not None:
        cum_score = max(cum_score or 0, sc0)

    # Reward tiles sit at x ~ 0.685 on 1752x2800 (and ~0.74 on 9:20); detect column dynamically.
    tile_x_frac = 0.685 if (fw / max(1, fh)) >= 0.55 else 0.745
    milestone_15_visible = False
    milestone_15_claimed = False

    for page_i in range(6):
        fh, fw = int(cur.shape[0]), int(cur.shape[1])
        boxes = detect_boxes(cur)
        sc_p = _parse_blitz_cumulative_score(boxes, fh, fw)
        if sc_p is not None:
            cum_score = max(cum_score or 0, sc_p)

        # First tap any explicit green 'Claim' OCR labels on the right reward column.
        for _ in range(6):
            boxes_c = detect_boxes(cur)
            c_btn = next(
                (
                    b
                    for b in boxes_c
                    if b.text.strip().lower() in ("claim", "claim!")
                    and abs((b.cx / fw) - tile_x_frac) <= 0.14
                    and 0.15 <= (b.cy / fh) <= 0.82
                    and not _CURRENCY_RE.search(b.text)
                ),
                None,
            )
            if c_btn is None:
                break
            prev = cur
            ctrl.click(int(c_btn.cx), int(c_btn.cy + fh * 0.02))
            time.sleep(0.65)
            cur = ctrl.screencap()
            cur = _dismiss_blitz_end_safely(ctrl, detect_boxes, cur)
            if _mean_frame_diff(prev, cur) >= 1.5:
                claim_taps += 1
            else:
                break

        # Also tap glowing/claimable unlocked reward tiles on the right column.
        for row_y in (0.37, 0.47, 0.57, 0.67, 0.76):
            rx0 = int(fw * (tile_x_frac - 0.08))
            rx1 = int(fw * (tile_x_frac + 0.08))
            ry0 = int(fh * (row_y - 0.042))
            ry1 = int(fh * (row_y + 0.042))
            patch = cur[ry0:ry1, rx0:rx1]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            ring_s = np.concatenate(
                [
                    hsv[:6, :, 1].ravel(),
                    hsv[-6:, :, 1].ravel(),
                    hsv[:, :6, 1].ravel(),
                    hsv[:, -6:, 1].ravel(),
                ]
            )
            ring_v = np.concatenate(
                [
                    hsv[:6, :, 2].ravel(),
                    hsv[-6:, :, 2].ravel(),
                    hsv[:, :6, 2].ravel(),
                    hsv[:, -6:, 2].ravel(),
                ]
            )
            glow = float(((ring_v >= 195) & (ring_s >= 105)).mean())
            if glow >= 0.22:
                prev = cur
                ctrl.click(int(fw * tile_x_frac), int(fh * row_y))
                time.sleep(0.70)
                cur = ctrl.screencap()
                cur = _dismiss_blitz_end_safely(ctrl, detect_boxes, cur)
                if _mean_frame_diff(prev, cur) >= 1.5:
                    claim_taps += 1

        boxes_after = detect_boxes(cur)
        joined_a = " ".join(b.text.lower().replace(",", "") for b in boxes_after)
        target_str = str(target_score)
        if target_str in joined_a:
            milestone_15_visible = True
            m15_box = next(
                (b for b in boxes_after if target_str in b.text.replace(",", "")), None
            )
            # If target score reached, explicitly tap the Milestone 15 Event Chest row!
            if m15_box is not None and (cum_score is not None and cum_score >= target_score):
                prev = cur
                ctrl.click(int(fw * tile_x_frac), int(m15_box.cy))
                time.sleep(0.90)
                cur = ctrl.screencap()
                # Chest opening takes several "Tap to continue" reveals; step through safely.
                for _ in range(10):
                    b_rev = detect_boxes(cur)
                    if _is_on_blitz_event_page(b_rev):
                        break
                    # Center-safe tap (never bottom-right gem buttons).
                    ctrl.click(int(fw * 0.50), int(fh * 0.55))
                    time.sleep(0.65)
                    cur = ctrl.screencap()
                cur = _dismiss_blitz_end_safely(ctrl, detect_boxes, cur)
                if _mean_frame_diff(prev, cur) >= 1.5:
                    claim_taps += 1
                milestone_15_claimed = True
            if save_dir is not None:
                _save_jpg(cur, save_dir / "blitz_rewards_bottom.jpg")
            break

        if page_i < 5:
            ctrl.drag(
                int(fw * 0.50), int(fh * 0.74), int(fw * 0.50), int(fh * 0.34), duration_ms=220
            )
            time.sleep(0.32)
            cur = ctrl.screencap()

    chest_earned = bool(
        (cum_score is not None and cum_score >= target_score)
        and (milestone_15_claimed or not milestone_15_visible)
    )
    return cur, claim_taps, cum_score, chest_earned


def play_single_blitz_run(
    ctrl: DeviceController,
    grabber: H264StreamGrabber,
    reader: BlitzBoardReader,
    ctrl_w: int,
    ctrl_h: int,
    *,
    run_idx: int = 1,
    max_duration_s: float = 80.0,
    swipe_duration_ms: int = 30,
    disjoint_batch: int = 3,
    cell_cooldown_s: float = 0.16,
    save_dir: Path | None = None,
    log_path: Path | None = None,
) -> tuple[int, int]:
    """Play one 60-second Backpack Blitz run at high speed using H.264 stream + Maatouch swipes.

    Uses per-cell motion masking and per-cell swipe cooldowns so the bot immediately plays
    settled regions of the board with zero artificial whole-board sleeps.
    Returns `(moves_sent, frames_read)`.
    """
    t0 = time.monotonic()
    deadline = t0 + max_duration_s
    moves_sent = 0
    frames_read = 0
    inactive_streak = 0
    last_seq = 0
    prev_frame: np.ndarray | None = None
    saved_snaps: set[int] = set()
    geom: BlitzBoardGeometry | None = None
    cell_cooldown_until: list[list[float]] = [[0.0] * 8 for _ in range(8)]
    prev_raw_grid: list[list[int]] | None = None
    special_counts: dict[str, int] = {"portal": 0, "bomb": 0, "rocket": 0, "combo": 0}

    # Poll immediately (no pre-sleep!) so Move #1 fires the instant the board renders.
    for _ in range(150):
        frame, seq = grabber.wait_next_frame(last_seq, timeout_s=0.04)
        if frame is not None:
            last_seq = seq
            br0 = reader.read_board(frame)
            if br0.board_active and br0.known_cells >= 40:
                geom = br0.geometry
                prev_frame = frame
                t0 = time.monotonic()
                deadline = t0 + max_duration_s
                break
        time.sleep(0.015)

    while time.monotonic() < deadline:
        frame, seq = grabber.wait_next_frame(last_seq, timeout_s=0.04)
        if frame is None:
            time.sleep(0.01)
            continue
        last_seq = seq
        frames_read += 1

        br = reader.read_board(frame, geom=geom, prev_frame=prev_frame)
        prev_frame = frame
        if geom is None and br.board_active:
            geom = br.geometry

        if not br.board_active:
            inactive_streak += 1
            if inactive_streak >= 10 and (time.monotonic() - t0) >= 10.0:
                break
            time.sleep(0.025)
            continue
        inactive_streak = 0

        # Save optional diagnostic snapshots on run 1 to verify special/color recognition live.
        elapsed = int(time.monotonic() - t0)
        if save_dir is not None and run_idx == 1 and elapsed in (15, 35, 50) and elapsed not in saved_snaps:
            saved_snaps.add(elapsed)
            _save_jpg(frame, save_dir / f"blitz_run1_t{elapsed}s.jpg")

        # Mask cells still on per-cell swipe cooldown, and require 2-frame confirmation for
        # Specials (Rocket/Bomb/Portal >= 8) so 1-frame falling-gem blurs never trigger fake specials.
        now = time.monotonic()
        grid = [row[:] for row in br.grid]
        available = 0
        for rr in range(8):
            for cc in range(8):
                val = grid[rr][cc]
                if (
                    (val >= 8 and (prev_raw_grid is None or prev_raw_grid[rr][cc] != val))
                    or cell_cooldown_until[rr][cc] > now
                ):
                    grid[rr][cc] = 0
                elif val != 0:
                    available += 1
        prev_raw_grid = br.grid

        if available < 16:
            time.sleep(0.015)
            continue

        # Keep full-speed cadence across the whole 60s run (batch=3, cd=0.16s produced 71k+ by t=14s).
        eff_batch = disjoint_batch
        eff_cd = cell_cooldown_s

        moves: list[BlitzMove]
        if eff_batch > 1:
            moves = choose_disjoint_blitz_moves(grid, max_moves=eff_batch)
        else:
            ranked = rank_blitz_moves(grid)
            moves = ranked[:1]

        if not moves:
            time.sleep(0.015)
            continue

        g = br.geometry
        for mv in moves:
            x1, y1 = g.cell_center_device(mv.r1, mv.c1, ctrl_w, ctrl_h)
            x2, y2 = g.cell_center_device(mv.r2, mv.c2, ctrl_w, ctrl_h)
            _fast_swipe(ctrl, x1, y1, x2, y2, duration_ms=swipe_duration_ms)
            moves_sent += 1
            if mv.is_special_combo:
                special_counts["combo"] += 1
            if mv.reason.startswith("portal"):
                special_counts["portal"] += 1
            elif mv.reason == "bomb":
                special_counts["bomb"] += 1
            elif mv.reason == "rocket":
                special_counts["rocket"] += 1
            cd_until = time.monotonic() + (eff_cd * (1.6 if mv.is_special_combo else 1.0))
            for cr, cc in ((mv.r1, mv.c1), (mv.r2, mv.c2)):
                cell_cooldown_until[cr][cc] = cd_until
                if cr > 0:
                    cell_cooldown_until[cr - 1][cc] = max(
                        cell_cooldown_until[cr - 1][cc], cd_until - 0.05
                    )

    if log_path is not None:
        with log_path.open("a", encoding="utf-8") as fh_l:
            fh_l.write(
                json.dumps(
                    {
                        "event": "blitz_play_finished",
                        "run": run_idx,
                        "moves_sent": moves_sent,
                        "frames_read": frames_read,
                        "special_moves": special_counts,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    }
                )
                + "\n"
            )
    return moves_sent, frames_read


def run_backpack_blitz_until_event_chest(
    ctrl: DeviceController,
    recognizer: BoardRecognizer,
    *,
    device_serial: str,
    target_score: int = _DEFAULT_TARGET_SCORE,
    target_single_score: int = 0,
    max_runs: int = 45,
    max_total_minutes: float = 90.0,
    disjoint_batch: int = 3,
    swipe_duration_ms: int = 30,
    save_dir: Path | None = None,
    log_path: Path | None = None,
) -> BackpackBlitzReport:
    """Navigate to Backpack Blitz and play high-speed runs until Event Chest or single-run target is hit."""
    t0 = time.monotonic()
    deadline = t0 + max_total_minutes * 60.0
    report = BackpackBlitzReport(target_score=target_score)
    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        report.stop_reason = "no_ocr"
        return report

    cur = ctrl.screencap()
    ctrl_h, ctrl_w = int(cur.shape[0]), int(cur.shape[1])
    reader = BlitzBoardReader()

    # 1. Navigate to the Backpack Blitz Event page if not already there.
    for _ in range(10):
        boxes = detect_boxes(cur)
        if _is_on_blitz_event_page(boxes):
            break
        if _is_on_blitz_game_over(boxes):
            cur = _dismiss_blitz_end_safely(ctrl, detect_boxes, cur)
            continue
        joined = " ".join(b.text.lower() for b in boxes)
        if "backpack blitz" in joined and ("events" in joined or "battle" in joined):
            bb_box = next((b for b in boxes if "backpack blitz" in b.text.lower()), None)
            if bb_box is not None:
                ctrl.click(int(bb_box.cx), int(bb_box.cy))
                time.sleep(1.5)
                cur = ctrl.screencap()
                continue
        if _is_on_home_screen(cur, boxes, recognizer) or "events" in joined:
            ev_box = next(
                (b for b in boxes if b.text.strip().lower() == "events" and (b.cy / ctrl_h) >= 0.90),
                None,
            )
            if ev_box is not None:
                ctrl.click(int(ev_box.cx), int(ev_box.cy))
            else:
                # Native 1752x2800 Events tab is center-anchored at x~0.790; 9:20 is ~0.90.
                ev_x = 0.790 if (ctrl_w / max(1, ctrl_h)) >= 0.55 else 0.90
                ctrl.click(int(ctrl_w * ev_x), int(ctrl_h * 0.953))
            time.sleep(1.5)
            cur = ctrl.screencap()
            continue
        cur = _dismiss_blitz_end_safely(ctrl, detect_boxes, cur, max_taps=2)

    boxes0 = detect_boxes(cur)
    tkt0, gem0 = _parse_hud_tickets_and_gems(boxes0, ctrl_h, ctrl_w)
    report.tickets_start = tkt0
    report.gem_baseline = gem0
    report.gem_final = gem0

    # 2. Main Event Chest loop: verify zero gem spend -> claim unlocked rewards -> check target -> play run!
    for run_idx in range(1, max_runs + 1):
        if time.monotonic() >= deadline:
            report.stop_reason = "time_limit"
            break

        boxes = detect_boxes(cur)
        if not _is_on_blitz_event_page(boxes):
            cur = _dismiss_blitz_end_safely(ctrl, detect_boxes, cur)
            boxes = detect_boxes(cur)
        if not _is_on_blitz_event_page(boxes):
            report.stop_reason = "not_on_blitz_event_page"
            break

        tkt_now, gem_now = _parse_hud_tickets_and_gems(boxes, ctrl_h, ctrl_w)
        if tkt_now is not None:
            report.tickets_end = tkt_now
        if gem_now is not None:
            if report.gem_baseline is None:
                report.gem_baseline = gem_now
            report.gem_final = gem_now
            if gem_now < report.gem_baseline:
                report.stop_reason = f"gem_guard_abort_{report.gem_baseline}_to_{gem_now}"
                break

        # Check cumulative score & claim rewards (skip reward scrolling in single-run leaderboard chase mode).
        sc_top = _parse_blitz_cumulative_score(boxes, ctrl_h, ctrl_w)
        if sc_top is not None:
            report.cumulative_score = max(report.cumulative_score, sc_top)
        need_claim_sweep = (target_single_score <= 0) and (
            run_idx == 1
            or report.cumulative_score >= target_score
            or (report.runs_completed > 0 and report.runs_completed % 3 == 0)
            or (
                report.runs_completed > 0
                and report.cumulative_score + max(report.best_run_score, 80_000) >= target_score
            )
        )
        if need_claim_sweep:
            cur, c_taps, cum_sc, chest_done = _claim_all_blitz_rewards(
                ctrl,
                detect_boxes,
                cur,
                target_score=target_score,
                known_cumulative_score=report.cumulative_score,
                save_dir=save_dir,
            )
            report.rewards_claimed_taps += c_taps
            if cum_sc is not None:
                report.cumulative_score = max(report.cumulative_score, cum_sc)
            if chest_done:
                report.event_chest_earned = True
                report.stop_reason = "event_chest_claimed"
                break

        # Find safe Free / Ticket Play button centered at bottom (`0.30 <= cx/fw <= 0.70`, `cy/fh >= 0.89`).
        boxes = detect_boxes(cur)
        play_btn = next(
            (
                b
                for b in boxes
                if re.match(r"^play(\s+free!?|\s+1)?$", b.text.strip(), re.IGNORECASE)
                and 0.30 <= (b.cx / ctrl_w) <= 0.70
                and (b.cy / ctrl_h) >= 0.89
                and not _CURRENCY_RE.search(b.text)
                and not (any(ch.isdigit() for ch in b.text) and _is_gem_priced_button(cur, b))
            ),
            None,
        )
        if play_btn is None:
            # Verify whether Play button is still green at bottom-center with 0 gems.
            report.stop_reason = "no_free_or_ticket_play_button"
            break

        cum_before_run = report.cumulative_score
        # Start low-latency 400x640 @ 800k H.264 stream (-threads 1) BEFORE tapping Play!
        grabber = H264StreamGrabber(serial=device_serial, width=400, height=640, bitrate=800_000)
        grabber.start()
        try:
            grabber.latest(wait_timeout_s=1.5)
            ctrl.click(int(play_btn.cx), int(play_btn.cy))

            # Quick check only when 0 tickets left (guard against 'Event Tickets' gem shop modal).
            if tkt_now == 0:
                time.sleep(0.8)
                chk_frame = ctrl.screencap()
                chk_boxes = detect_boxes(chk_frame)
                if any("event tickets" in b.text.lower() for b in chk_boxes):
                    cur = _dismiss_blitz_end_safely(ctrl, detect_boxes, chk_frame)
                    report.stop_reason = "out_of_event_tickets"
                    break

            moves_sent, frames_read = play_single_blitz_run(
                ctrl,
                grabber,
                reader,
                ctrl_w,
                ctrl_h,
                run_idx=run_idx,
                swipe_duration_ms=swipe_duration_ms,
                disjoint_batch=disjoint_batch,
                save_dir=save_dir,
                log_path=log_path,
            )
        finally:
            grabber.stop()

        # Settle Game Over screen, read run score, and exit safely via bottom-left Back arrow!
        time.sleep(1.2)
        cur = ctrl.screencap()
        go_boxes = detect_boxes(cur)
        go_sc = _parse_game_over_score(go_boxes, ctrl_h, ctrl_w) or 0
        if save_dir is not None and run_idx == 1:
            _save_jpg(cur, save_dir / "blitz_run1_gameover.jpg")
        cur = _dismiss_blitz_end_safely(ctrl, detect_boxes, cur)

        # Read updated cumulative score & gems right back on the Event page.
        post_boxes = detect_boxes(cur)
        tkt_post, gem_post = _parse_hud_tickets_and_gems(post_boxes, ctrl_h, ctrl_w)
        if tkt_post is not None:
            report.tickets_end = tkt_post
        if gem_post is not None:
            report.gem_final = gem_post
        sc_post = _parse_blitz_cumulative_score(post_boxes, ctrl_h, ctrl_w)
        cum_delta = 0
        if sc_post is not None:
            if cum_before_run > 0 and sc_post > cum_before_run:
                cum_delta = sc_post - cum_before_run
            report.cumulative_score = max(report.cumulative_score, sc_post)
        run_sc = max(go_sc, cum_delta)
        if sc_post is None and run_sc > 0:
            report.cumulative_score += run_sc

        report.runs_completed += 1
        report.total_moves += moves_sent
        report.run_scores.append(run_sc)
        report.best_run_score = max(report.best_run_score, run_sc)

        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as fh_l:
                fh_l.write(
                    json.dumps(
                        {
                            "event": "blitz_run_complete",
                            "run": run_idx,
                            "score": run_sc,
                            "go_score": go_sc,
                            "cum_delta": cum_delta,
                            "moves": moves_sent,
                            "frames": frames_read,
                            "cumulative_score": report.cumulative_score,
                            "best_run_score": report.best_run_score,
                            "target_score": target_score,
                            "target_single_score": target_single_score,
                            "gems": report.gem_final,
                            "tickets": report.tickets_end,
                        }
                    )
                    + "\n"
                )

        if (
            report.gem_baseline is not None
            and report.gem_final is not None
            and report.gem_final < report.gem_baseline
        ):
            report.stop_reason = f"gem_guard_abort_{report.gem_baseline}_to_{report.gem_final}"
            break

        if target_single_score > 0 and report.best_run_score >= target_single_score:
            report.stop_reason = f"target_single_score_achieved_{report.best_run_score}"
            break

        if target_single_score <= 0 and report.cumulative_score >= target_score:
            cur, c_taps, cum_sc, chest_done = _claim_all_blitz_rewards(
                ctrl,
                detect_boxes,
                cur,
                target_score=target_score,
                known_cumulative_score=report.cumulative_score,
                save_dir=save_dir,
            )
            report.rewards_claimed_taps += c_taps
            if cum_sc is not None:
                report.cumulative_score = max(report.cumulative_score, cum_sc)
            report.event_chest_earned = bool(chest_done or report.cumulative_score >= target_score)
            report.stop_reason = "event_chest_claimed"
            break

    # 3. Return cleanly to Home screen and verify final gem count.
    for _ in range(5):
        boxes = detect_boxes(cur)
        if _is_on_home_screen(cur, boxes, recognizer):
            report.returned_home = True
            _, gem_home = _parse_hud_tickets_and_gems(boxes, ctrl_h, ctrl_w)
            if gem_home is not None:
                report.gem_final = gem_home
            break
        battle_b = next(
            (b for b in boxes if b.text.strip().lower() == "battle" and (b.cy / ctrl_h) >= 0.90),
            None,
        )
        if battle_b is not None:
            ctrl.click(int(battle_b.cx), int(battle_b.cy))
        else:
            ctrl.click(int(ctrl_w * 0.062), int(ctrl_h * 0.934))
        time.sleep(0.9)
        cur = ctrl.screencap()

    report.elapsed_s = time.monotonic() - t0
    if not report.stop_reason:
        report.stop_reason = "max_runs_reached"
    return report
