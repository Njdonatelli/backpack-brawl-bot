"""Comprehensive Daily Revenue Engine for Backpack Brawl (zero real-money, zero gem spend).

Trained directly on 73 annotated Backpack Brawl 8.0.1 screenshots across:
- Chests (Free Chest 3h, Bronze/Silver/Gold Victory Chests `Open`/`Open x50`, Bonus Chest `Claim!`)
- Quests (Weekly & Daily reward chests, `Open xN`, + active quest parsing for ladder hero selection)
- Endless Riches (free `Free`/`Claim!` chain stopping strictly before the first `$X.XX` paywall)
- Yule Seasonal Event (free `Stocking` Claim + `Advent Calendar` glowing day tiles)
- Store (`Free Gift`: Free Gems x10 + Free Coins x1300; optional coin-only `Daily Deals` + Ad-Free 3/3 refresh)
- Wild Garden Minigame (`Harvest All`, `Sunshine Boost`, seed planting, `Visitors` `Give`, `Flower Market` free `Claim!`)
- Collection -> Relics Mining (uses earned Pickaxes via `x10`/`x25`/`MAX` multiplier, 4x3 stone grid, 250-stone bonus)
- Events (`Free` Event Ticket x1 every 3h + `Merge Madness` 2048 expectimax AI on `Play Free!`)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.controller import DeviceController
from backpack_brawl_bot.automation.notifications import push_event_result
from backpack_brawl_bot.automation.revenue_ledger import (
    DailyRevenueState,
    parse_active_quests,
    parse_cooldown_seconds,
    parse_daily_reset_remaining_seconds,
    parse_hud_currencies,
)
from backpack_brawl_bot.automation.rewards import (
    HOME_REWARD_PAGES,
    HomeRewardPage,
    _is_button_visually_disabled,
    _is_forbidden_text,
    _is_home_resumable_run,
    _is_on_home_screen,
    _mean_frame_diff,
    _play_area_bounds,
    _play_area_roi,
    _play_area_x,
    _play_area_x_frac,
    _play_area_xy,
    _return_to_home_screen,
    count_red_badge_pixels,
    find_safe_reward_claim_button,
)
from backpack_brawl_bot.solver.merge_madness_solver import (
    MergeMadnessBoardReader,
    choose_best_swipe,
)
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.recognizer import BoardRecognizer

# Verified emulator (1080x2400) Home coordinates with strict exclusion of paid offer at y~0.330.
# When HUD top bar sits lower (e.g. phone cutout y~0.068 vs emulator y~0.029), `_hud_y_offset()` adapts dynamically.
_EMULATOR_HUD_Y = 0.029

_HOME_COORDS_BASE: dict[str, tuple[float, float]] = {
    "chests": (0.090, 0.168),
    "quests": (0.910, 0.168),
    "season_pass": (0.500, 0.174),
    "wild_garden": (0.910, 0.247),
    # NOTE: (0.910, 0.330) is the RED-X paid portrait offer — NEVER TAP!
    "endless_riches": (0.910, 0.408),
    "yule_event": (0.910, 0.494),
    "store": (0.100, 0.953),
    "collection": (0.300, 0.953),
    "battle": (0.500, 0.953),
    "guilds": (0.700, 0.953),
    "events": (0.900, 0.953),
}

_HOME_BADGE_ROIS_BASE: dict[str, tuple[float, float, float, float]] = {
    "chests": (0.11, 0.125, 0.18, 0.160),
    "quests": (0.92, 0.125, 0.995, 0.160),
    "season_pass": (0.67, 0.145, 0.76, 0.180),
    "wild_garden": (0.92, 0.205, 0.995, 0.240),
    "endless_riches": (0.92, 0.365, 0.995, 0.405),
    "yule_event": (0.92, 0.450, 0.995, 0.492),
    "store": (0.12, 0.910, 0.195, 0.945),
    "collection": (0.31, 0.910, 0.395, 0.945),
    "guilds": (0.71, 0.910, 0.785, 0.945),
    "events": (0.91, 0.910, 0.985, 0.945),
}

_PRICE_INT_RE = re.compile(r"^\s*(\d{2,5})\s*$")
_CURRENCY_RE = re.compile(r"[$€£¥]|\busd\b|\beur\b|\bgbp\b|\bgems?\b", re.IGNORECASE)
_X_QTY_RE = re.compile(r"^[x×]\s*(\d+)$", re.IGNORECASE)
_MINE_BTN_RE = re.compile(r"^mine\s+(\d+)$", re.IGNORECASE)
_OPEN_CHEST_RE = re.compile(r"^open(?:\s*[x×]\s*(\d+))?$", re.IGNORECASE)
_BONUS_PROG_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_DAY_NUM_RE = re.compile(r"^\d{1,2}$")


_SURFACE_MIN_S = 14.0
_RETURN_HOME_RESERVE_S = 8.0

@dataclass
class DailyRevenueConfig:
    """Safety and budget controls for the Daily Revenue Engine."""

    allow_daily_deals_coins: bool = True
    min_coin_reserve: int = 20_000
    max_single_deal_coins: int = 6_500
    allow_relic_mining: bool = True
    min_pickaxes_to_mine: int = 10
    allow_wild_garden: bool = True
    allow_events_free_ticket: bool = True
    allow_merge_madness: bool = True
    max_merge_moves: int = 45
    max_sweep_s: float = 60.0
    settle_delay_s: float = 0.65
    ledger_path: Path = Path("runs/daily_revenue_state.json")


@dataclass
class DailyRevenueReport:
    """Outcome summary of one Daily Revenue sweep."""

    surfaces_run: list[str] = field(default_factory=list)
    claims_made: int = 0
    coins_delta: int = 0
    gems_delta: int = 0
    chests_opened: int = 0
    daily_deals_bought: int = 0
    garden_actions: int = 0
    relic_mines: int = 0
    event_tickets_claimed: int = 0
    merge_moves_played: int = 0
    active_quests_parsed: int = 0
    gestures: int = 0
    elapsed_s: float = 0.0
    returned_home: bool = True
    skipped_reason: str = ""
    trigger_reason: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "surfaces_run": list(self.surfaces_run),
            "claims_made": self.claims_made,
            "coins_delta": self.coins_delta,
            "gems_delta": self.gems_delta,
            "chests_opened": self.chests_opened,
            "daily_deals_bought": self.daily_deals_bought,
            "garden_actions": self.garden_actions,
            "relic_mines": self.relic_mines,
            "event_tickets_claimed": self.event_tickets_claimed,
            "merge_moves_played": self.merge_moves_played,
            "active_quests_parsed": self.active_quests_parsed,
            "gestures": self.gestures,
            "elapsed_s": round(self.elapsed_s, 2),
            "returned_home": self.returned_home,
            "skipped_reason": self.skipped_reason,
            "trigger_reason": self.trigger_reason,
            "actions": list(self.actions),
        }


def _hud_y_offset(boxes: list[OcrBox], frame_h: int, frame_w: int) -> float:
    """Compute top-bar vertical shift relative to emulator baseline (0.0 on emulator, ~+0.039 on notched phone)."""
    if not boxes or frame_h <= 0 or frame_w <= 0:
        return 0.0
    ys = [
        b.cy / frame_h
        for b in boxes
        if (b.cy / frame_h) <= 0.095
        and _play_area_x_frac(frame_w, frame_h, b.cx) >= 0.54
        and b.text.strip().replace(",", "").isdigit()
    ]
    if not ys:
        return 0.0
    measured = min(ys)
    delta = measured - _EMULATOR_HUD_Y
    return max(-0.015, min(0.055, delta))


def _home_xy(name: str, fw: int, fh: int, y_off: float) -> tuple[int, int]:
    xf, yf = _HOME_COORDS_BASE[name]
    # Bottom nav tabs (y > 0.85) are anchored to bottom edge and do NOT shift with top cutout.
    adj_y = yf if yf > 0.85 else max(0.05, min(0.95, yf + y_off))
    return _play_area_xy(fw, fh, xf, adj_y)


def _home_badge_present(frame: np.ndarray, name: str, y_off: float) -> bool:
    roi = _HOME_BADGE_ROIS_BASE.get(name)
    if roi is None or frame is None or frame.size == 0:
        return False
    x0, y0, x1, y1 = roi
    if y0 < 0.85:
        y0 = max(0.0, y0 + y_off)
        y1 = min(1.0, y1 + y_off)
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    _, play_w = _play_area_bounds(fw, fh)
    min_red = max(45, int(90 * (play_w * fh) / (540 * 1200)))
    return count_red_badge_pixels(frame, (x0, y0, x1, y1)) >= min_red


def _is_bright_green_button(frame: np.ndarray | None, box: OcrBox) -> bool:
    """Return True when the button behind `box` is an active saturated green button (not grey/red/brown)."""
    if frame is None or frame.size == 0:
        return True
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    _, play_w = _play_area_bounds(fw, fh)
    pad_x = max(14, int(play_w * 0.025))
    pad_y = max(10, int(fh * 0.010))
    crop = frame[
        max(0, box.y - pad_y) : min(fh, box.y + box.h + pad_y),
        max(0, box.x - pad_x) : min(fw, box.x + box.w + pad_x),
    ]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Green hue in OpenCV HSV is roughly [32, 88], with high saturation (>= 70) and value (>= 70).
    green_mask = (hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 65)
    return float(green_mask.mean()) >= 0.22


def _is_gem_priced_button(frame: np.ndarray | None, box: OcrBox) -> bool:
    """Return True when a blue/cyan/purple Gem icon sits immediately left of `box`."""
    if frame is None or frame.size == 0:
        return False
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    _, play_w = _play_area_bounds(fw, fh)
    x0 = max(0, box.x - int(play_w * 0.055))
    x1 = max(x0 + 1, min(fw, box.x + 4))
    y0 = max(0, box.y - 6)
    y1 = min(fh, box.y + box.h + 6)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gem_mask = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 155) & (hsv[:, :, 1] >= 85) & (hsv[:, :, 2] >= 85)
    return float(gem_mask.mean()) >= 0.04


def _extract_shortest_cooldown(boxes: list[OcrBox]) -> float | None:
    """Find the shortest non-zero cooldown timer visible on screen (e.g. '2h 59m')."""
    best: float | None = None
    for b in boxes:
        cd = parse_cooldown_seconds(b.text)
        if cd is not None and cd >= 60.0 and (best is None or cd < best):
            best = cd
    return best


def _tap_and_cap(ctrl: DeviceController, x: int, y: int, delay_s: float) -> np.ndarray:
    ctrl.click(x, y)
    if delay_s > 0:
        time.sleep(delay_s)
    return ctrl.screencap()


def _dismiss_reward_reveal(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    *,
    delay_s: float,
    max_taps: int = 5,
) -> tuple[np.ndarray, int]:
    """Tap through 'Your Rewards:' / 'Tap to continue' overlays cleanly."""
    gestures = 0
    cur = frame
    for _ in range(max_taps):
        fh, fw = int(cur.shape[0]), int(cur.shape[1])
        boxes = detect_boxes(cur)
        joined = " ".join(b.text.lower() for b in boxes)
        cont = next((b for b in boxes if "tap to continue" in b.text.lower() or "tap anywhere" in b.text.lower()), None)
        if cont is not None:
            cur = _tap_and_cap(ctrl, int(cont.cx), int(cont.cy), delay_s)
            gestures += 1
            continue
        if "your rewards" in joined or "you harvested" in joined or "relic cards" in joined:
            cur = _tap_and_cap(ctrl, *_play_area_xy(fw, fh, 0.50, 0.91), delay_s)
            gestures += 1
            continue
        break
    return cur, gestures


def find_safe_endless_riches_button(
    boxes: list[OcrBox],
    frame_h: int,
    frame_w: int,
    frame: np.ndarray | None = None,
) -> tuple[OcrBox, str] | None:
    """Find the active unlocked FREE / Claim! button in Endless Riches, hard-stopping on `$` paywalls.

    Verified against `Endless Rewards[1]-[6]`: the active next node is always the top-left slot
    (`x ~ 0.266, y ~ 0.440`) with a bright green `Free` or `Claim!` button. Locked rows have brown
    buttons and paid gates show `$0.29` / `$0.49`.
    """
    candidates: list[tuple[float, OcrBox, str]] = []
    for b in boxes:
        yf = b.cy / frame_h
        if not (0.35 <= yf <= 0.89):
            continue
        txt = b.text.strip()
        low = txt.lower()
        if _CURRENCY_RE.search(txt):
            continue
        if low not in ("free", "claim!", "claim"):
            continue
        # Must be visually active bright green (skips locked brown 'Free'/'Claim!' cells further down the chain!).
        if frame is not None and not _is_bright_green_button(frame, b):
            continue
        candidates.append((yf * 10.0 + _play_area_x_frac(frame_w, frame_h, b.cx), b, txt))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    _, best_box, best_txt = candidates[0]
    return best_box, best_txt


def find_safe_daily_deal_coin_buttons(
    boxes: list[OcrBox],
    frame_h: int,
    frame_w: int,
    *,
    frame: np.ndarray | None = None,
    max_coin_cost: int = 6_500,
) -> tuple[list[tuple[OcrBox, int]], OcrBox | None, bool]:
    """Identify safe coin-priced Daily Deals buttons + Ad-Free refresh button inside Store.

    Returns `(coin_deal_buttons, refresh_button_box, is_ad_free_activated)`.
    Strictly restricted to buttons strictly BELOW the `Daily Deals` banner and strictly ABOVE
    the `Free Gift` / `Chests` banners — NEVER touches `$` Limited Offers or Gem Chests!
    """
    joined = " ".join(b.text.lower() for b in boxes)
    is_ad_free = "ad-free" in joined or "ad free" in joined

    daily_y: float | None = None
    lower_bound_y: float = 0.88
    found_lower_banner = False
    refresh_box: OcrBox | None = None

    for b in boxes:
        low = b.text.strip().lower()
        yf = b.cy / frame_h
        if "daily deal" in low or "daily de" in low:
            daily_y = yf
        elif low in ("free gift", "chests", "gems") and (daily_y is None or yf > daily_y):
            lower_bound_y = min(lower_bound_y, yf)
            found_lower_banner = True

    if daily_y is None:
        return [], None, False

    if not found_lower_banner:
        lower_bound_y = min(lower_bound_y, daily_y + 0.34)

    # Look for Ad-Free refresh button ("3/3", "2/3", "1/3") on the right of the Daily Deals header.
    for b in boxes:
        yf = b.cy / frame_h
        xf = _play_area_x_frac(frame_w, frame_h, b.cx)
        if abs(yf - daily_y) <= 0.045 and xf >= 0.72:
            m = re.match(r"^([1-3])/3$", b.text.strip())
            if m:
                refresh_box = b
                break

    is_ad_free = refresh_box is not None

    deals: list[tuple[OcrBox, int]] = []
    for b in boxes:
        yf = b.cy / frame_h
        if not (daily_y + 0.05 < yf < lower_bound_y - 0.02):
            continue
        txt = b.text.strip()
        if _CURRENCY_RE.search(txt) or _is_forbidden_text(txt):
            continue
        m = _PRICE_INT_RE.match(txt)
        if not m:
            continue
        cost = int(m.group(1))
        if not (50 <= cost <= max_coin_cost):
            continue
        # Must sit on a bright green coin buy button (excludes blue card progress counts and Gem icons).
        if frame is not None and (not _is_bright_green_button(frame, b) or _is_gem_priced_button(frame, b)):
            continue
        deals.append((b, cost))

    deals.sort(key=lambda item: item[1])
    return deals, refresh_box, is_ad_free


def find_advent_glowing_tiles(
    frame: np.ndarray,
    boxes: list[OcrBox],
) -> list[tuple[OcrBox, int]]:
    """Detect claimable glowing white-bordered day tiles on the Yule Advent Calendar (`Yule[1]-[2]`)."""
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    _, play_w = _play_area_bounds(fw, fh)
    tile_half_w = int(play_w * 0.105)
    tile_half_h = int(fh * 0.048)
    ring_px = max(10, int(play_w * 0.016))
    ready: list[tuple[OcrBox, int]] = []
    for b in boxes:
        txt = b.text.strip()
        if not _DAY_NUM_RE.match(txt):
            continue
        day_n = int(txt)
        if not (1 <= day_n <= 24):
            continue
        yf = b.cy / fh
        if not (0.20 <= yf <= 0.82):
            continue
        x0 = max(0, int(b.cx) - tile_half_w)
        x1 = min(fw, int(b.cx) + tile_half_w)
        y0 = max(0, int(b.cy) - tile_half_h)
        y1 = min(fh, int(b.cy) + tile_half_h)
        patch = frame[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        # Claimable day tiles have a bright golden-white outer glow border (HSV V >= 220: ~24-32% vs 0% unlit).
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        ring_v = np.concatenate(
            [
                hsv[:ring_px, :, 2].ravel(),
                hsv[-ring_px:, :, 2].ravel(),
                hsv[:, :ring_px, 2].ravel(),
                hsv[:, -ring_px:, 2].ravel(),
            ]
        )
        bright_frac = float((ring_v >= 220).mean())
        if bright_frac >= 0.12:
            ready.append((b, day_n))
    ready.sort(key=lambda item: item[1])
    return ready


def _sweep_chests(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    report: DailyRevenueReport,
    ledger: DailyRevenueState,
    cfg: DailyRevenueConfig,
    deadline: float,
) -> np.ndarray:
    """Open Free Chest, Bronze/Silver/Gold Victory Chests (`Open`/`Open x50`), and Bonus Chest (`Claim!`)."""
    cur = frame
    opened = 0
    visited_tabs: set[int] = set()
    # Bottom chest shelf tabs (4 columns: Free, Bronze, Silver, Gold at y~0.83).
    shelf_xs = (0.173, 0.389, 0.608, 0.826)

    for _ in range(12):
        if time.monotonic() >= deadline:
            break
        fh, fw = int(cur.shape[0]), int(cur.shape[1])
        boxes = detect_boxes(cur)
        # 1. Bonus Chest Claim! when active (bright orange/gold, not grey disabled).
        bonus_claim = next(
            (
                b
                for b in boxes
                if b.text.strip().lower() in ("claim!", "claim")
                and 0.20 <= (b.cy / fh) <= 0.32
                and not _is_button_visually_disabled(cur, b)
            ),
            None,
        )
        if bonus_claim is not None:
            cur = _tap_and_cap(ctrl, int(bonus_claim.cx), int(bonus_claim.cy), cfg.settle_delay_s)
            report.gestures += 1
            report.claims_made += 1
            report.actions.append({"surface": "chests", "action": "bonus_chest_claim"})
            cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
            report.gestures += g
            continue

        # 2. Active green 'Open' or 'Open xN' button at center (y~0.62).
        open_btn = next(
            (
                b
                for b in boxes
                if _OPEN_CHEST_RE.match(b.text.strip())
                and 0.55 <= (b.cy / fh) <= 0.68
                and _is_bright_green_button(cur, b)
            ),
            None,
        )
        if open_btn is not None:
            m = _OPEN_CHEST_RE.match(open_btn.text.strip())
            qty = int(m.group(1)) if (m and m.group(1)) else 1
            cur = _tap_and_cap(ctrl, int(open_btn.cx), int(open_btn.cy), max(0.8, cfg.settle_delay_s))
            report.gestures += 1
            report.claims_made += 1
            report.chests_opened += qty
            opened += qty
            ledger.chests_opened_today += qty
            report.actions.append({"surface": "chests", "action": open_btn.text.strip(), "qty": qty})
            # Tap through multi-card reveal + Tap to continue.
            for _rev in range(6):
                rfh, rfw = int(cur.shape[0]), int(cur.shape[1])
                rboxes = detect_boxes(cur)
                rjoined = " ".join(rb.text.lower() for rb in rboxes)
                if "bonus chest" in rjoined and "your rewards" not in rjoined and "tap to continue" not in rjoined:
                    break
                cur = _tap_and_cap(ctrl, *_play_area_xy(rfw, rfh, 0.50, 0.91), cfg.settle_delay_s)
                report.gestures += 1
            continue

        # 3. Switch to any shelf tab showing 'Free' or 'xN' (N > 0) not yet opened.
        next_tab_idx: int | None = None
        for idx, sx in enumerate(shelf_xs):
            if idx in visited_tabs:
                continue
            tab_box = next(
                (
                    b
                    for b in boxes
                    if 0.78 <= (b.cy / fh) <= 0.88
                    and abs(_play_area_x_frac(fw, fh, b.cx) - sx) <= 0.08
                ),
                None,
            )
            if tab_box is None:
                continue
            t = tab_box.text.strip().lower()
            m_q = _X_QTY_RE.match(t)
            if t == "free" or (m_q and int(m_q.group(1)) > 0):
                next_tab_idx = idx
                break
        if next_tab_idx is None:
            break
        visited_tabs.add(next_tab_idx)
        cur = _tap_and_cap(ctrl, *_play_area_xy(fw, fh, shelf_xs[next_tab_idx], 0.81), cfg.settle_delay_s)
        report.gestures += 1

    boxes_end = detect_boxes(cur)
    cd = _extract_shortest_cooldown(boxes_end)
    ledger.record_surface_run("chests", claims=opened, cooldown_s=cd, default_cooldown_s=1800.0)
    return cur


def _sweep_quests(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    report: DailyRevenueReport,
    ledger: DailyRevenueState,
    cfg: DailyRevenueConfig,
    deadline: float,
) -> np.ndarray:
    """Claim Weekly & Daily quest reward chests and parse active quests for ladder scheduling."""
    cur = frame
    claims = 0

    # Parse active quests immediately for ladder hero scheduling.
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    boxes0 = detect_boxes(cur)
    parsed = parse_active_quests(boxes0, fh, fw)
    if parsed:
        ledger.active_quests = parsed
        report.active_quests_parsed = len(parsed)

    # Weekly chests sit around y~0.30, Daily rewards around y~0.46 across 5 columns:
    cols = (0.250, 0.404, 0.558, 0.713, 0.867)
    rows = (0.300, 0.465)

    for ry in rows:
        for cx in cols:
            if time.monotonic() >= deadline:
                break
            fh, fw = int(cur.shape[0]), int(cur.shape[1])
            _, play_w = _play_area_bounds(fw, fh)
            # Check red '!' badge in top-right quadrant of this reward box.
            badge_roi = (cx + 0.01, ry - 0.045, min(0.99, cx + 0.08), ry + 0.005)
            min_red = max(35, int(70 * (play_w * fh) / (540 * 1200)))
            if count_red_badge_pixels(cur, badge_roi) < min_red:
                continue
            cur = _tap_and_cap(ctrl, *_play_area_xy(fw, fh, cx, ry), cfg.settle_delay_s)
            report.gestures += 1
            claims += 1
            report.claims_made += 1
            report.actions.append({"surface": "quests", "action": "claim_milestone", "x": round(cx, 2), "y": round(ry, 2)})

            # Handle 'Open xN' button (`Quests[2]`) and 'Tap to continue' (`Quests[3]`).
            for _ in range(4):
                qboxes = detect_boxes(cur)
                open_m = next((b for b in qboxes if _OPEN_CHEST_RE.match(b.text.strip())), None)
                if open_m is not None:
                    cur = _tap_and_cap(ctrl, int(open_m.cx), int(open_m.cy), max(0.8, cfg.settle_delay_s))
                    report.gestures += 1
                    cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
                    report.gestures += g
                    break
                cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s, max_taps=2)
                report.gestures += g
                if g == 0:
                    break

    cd = _extract_shortest_cooldown(detect_boxes(cur))
    ledger.record_surface_run("quests", claims=claims, cooldown_s=cd, default_cooldown_s=1800.0)
    return cur


def _sweep_endless_riches(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    report: DailyRevenueReport,
    ledger: DailyRevenueState,
    cfg: DailyRevenueConfig,
    deadline: float,
) -> np.ndarray:
    """Claim all free nodes in Endless Riches (`Free`/`Claim!`), stopping strictly before `$X.XX`."""
    cur = frame
    claims = 0
    for _ in range(10):
        if time.monotonic() >= deadline:
            break
        fh, fw = int(cur.shape[0]), int(cur.shape[1])
        boxes = detect_boxes(cur)
        btn = find_safe_endless_riches_button(boxes, fh, fw, frame=cur)
        if btn is None:
            break
        box, lbl = btn
        prev = cur
        cur = _tap_and_cap(ctrl, int(box.cx), int(box.cy), max(0.75, cfg.settle_delay_s))
        report.gestures += 1
        if cfg.settle_delay_s > 0 and _mean_frame_diff(prev, cur) < 1.5:
            break
        claims += 1
        report.claims_made += 1
        report.actions.append({"surface": "endless_riches", "action": lbl})
        cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
        report.gestures += g

    cd = _extract_shortest_cooldown(detect_boxes(cur))
    ledger.record_surface_run("endless_riches", claims=claims, cooldown_s=cd, default_cooldown_s=14400.0)
    return cur


def _sweep_yule_event(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    report: DailyRevenueReport,
    ledger: DailyRevenueState,
    cfg: DailyRevenueConfig,
    deadline: float,
    *,
    seasonal_chest_only: bool = False,
) -> np.ndarray:
    """Claim free Seasonal Chest (Stocking in Yule Market) + glowing Advent Calendar tiles."""
    cur = frame
    claims = 0
    chest_claims = 0
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    boxes = detect_boxes(cur)

    # 1. Free Seasonal Chest / Stocking ('Claim!' button in Yule Market, strictly non-numeric/non-currency).
    free_btn = find_safe_reward_claim_button(boxes, fh, fw, strict_free_only=True, frame=cur)
    if free_btn is not None:
        cur = _tap_and_cap(ctrl, int(free_btn[0].cx), int(free_btn[0].cy), cfg.settle_delay_s)
        report.gestures += 1
        claims += 1
        chest_claims += 1
        report.claims_made += 1
        report.actions.append({"surface": "yule_event", "action": f"yule_market:{free_btn[1]}"})
        cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
        report.gestures += g

    ledger.record_surface_run("seasonal_chest", claims=chest_claims, default_cooldown_s=14400.0)
    if seasonal_chest_only:
        return cur

    # 2. Switch to Advent Calendar tab (bottom-right tab y~0.90).
    boxes = detect_boxes(cur)
    adv_tab = next((b for b in boxes if "advent" in b.text.lower()), None)
    if adv_tab is not None and time.monotonic() < deadline:
        cur = _tap_and_cap(ctrl, int(adv_tab.cx), int(adv_tab.cy), cfg.settle_delay_s)
        report.gestures += 1
        for _ in range(4):
            if time.monotonic() >= deadline:
                break
            adv_boxes = detect_boxes(cur)
            ready_tiles = find_advent_glowing_tiles(cur, adv_boxes)
            if not ready_tiles:
                break
            tile_box, day_num = ready_tiles[0]
            prev = cur
            cur = _tap_and_cap(ctrl, int(tile_box.cx), int(tile_box.cy), cfg.settle_delay_s)
            report.gestures += 1
            if cfg.settle_delay_s > 0 and _mean_frame_diff(prev, cur) < 1.5:
                break
            claims += 1
            report.claims_made += 1
            report.actions.append({"surface": "yule_event", "action": f"advent_day_{day_num}"})
            cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
            report.gestures += g

    cd = _extract_shortest_cooldown(detect_boxes(cur))
    ledger.record_surface_run("yule_event", claims=claims, cooldown_s=cd, default_cooldown_s=10800.0)
    return cur


def _sweep_store_daily(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    report: DailyRevenueReport,
    ledger: DailyRevenueState,
    cfg: DailyRevenueConfig,
    deadline: float,
    *,
    free_gifts_only: bool = False,
) -> np.ndarray:
    """Claim Store Free Gift (10 Gems + 1300 Coins) and optional coin-only Daily Deals + Ad-Free refresh."""
    cur = frame
    claims = 0
    deals_bought = 0

    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    boxes0 = detect_boxes(cur)
    hud = parse_hud_currencies(boxes0, fh, fw)
    coins_now = hud.coins if hud.coins is not None else 0
    is_ad_free = "ad-free" in " ".join(b.text.lower() for b in boxes0)

    # 1. Scroll down once to expose Daily Deals + Free Gift cleanly.
    for scroll_i in range(2):
        if time.monotonic() >= deadline:
            break
        fh, fw = int(cur.shape[0]), int(cur.shape[1])
        boxes = detect_boxes(cur)
        # Claim Free Gems / Free Coins ('Claim!' strictly below 'Free Gift' header).
        fg_hdr = next((b for b in boxes if "free gift" in b.text.lower()), None)
        if fg_hdr is not None:
            for _ in range(3):
                fh, fw = int(cur.shape[0]), int(cur.shape[1])
                boxes = detect_boxes(cur)
                fg_hdr = next((b for b in boxes if "free gift" in b.text.lower()), None)
                if fg_hdr is None:
                    break
                claim_b = next(
                    (
                        b
                        for b in boxes
                        if b.text.strip().lower() in ("claim!", "claim", "free")
                        and fg_hdr.cy < b.cy < fg_hdr.cy + int(fh * 0.25)
                        and _is_bright_green_button(cur, b)
                    ),
                    None,
                )
                if claim_b is None:
                    break
                prev = cur
                cur = _tap_and_cap(ctrl, int(claim_b.cx), int(claim_b.cy), cfg.settle_delay_s)
                report.gestures += 1
                if cfg.settle_delay_s > 0 and _mean_frame_diff(prev, cur) < 1.5:
                    break
                claims += 1
                report.claims_made += 1
                report.actions.append({"surface": "store", "action": f"free_gift:{claim_b.text.strip()}"})
                cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
                report.gestures += g

        # Buy coin-priced Daily Deals when coins >= reserve, plus Ad-Free 3/3 refresh!
        if not free_gifts_only and cfg.allow_daily_deals_coins and coins_now >= cfg.min_coin_reserve:
            for _refresh_round in range(4):
                if time.monotonic() >= deadline or coins_now < cfg.min_coin_reserve:
                    break
                fh, fw = int(cur.shape[0]), int(cur.shape[1])
                boxes = detect_boxes(cur)
                deal_btns, refresh_btn, seen_af = find_safe_daily_deal_coin_buttons(
                    boxes, fh, fw, frame=cur, max_coin_cost=cfg.max_single_deal_coins
                )
                is_ad_free = is_ad_free or seen_af
                for d_box, d_cost in deal_btns:
                    if time.monotonic() >= deadline or (coins_now - d_cost) < cfg.min_coin_reserve:
                        break
                    cur = _tap_and_cap(ctrl, int(d_box.cx), int(d_box.cy), cfg.settle_delay_s)
                    report.gestures += 1
                    deals_bought += 1
                    coins_now -= d_cost
                    report.daily_deals_bought += 1
                    ledger.daily_deals_bought_today += 1
                    report.actions.append({"surface": "store", "action": "daily_deal_coin", "cost": d_cost})
                    cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
                    report.gestures += g
                if is_ad_free and refresh_btn is not None:
                    cur = _tap_and_cap(ctrl, int(refresh_btn.cx), int(refresh_btn.cy), cfg.settle_delay_s)
                    report.gestures += 1
                    report.actions.append({"surface": "store", "action": f"ad_free_refresh:{refresh_btn.text}"})
                else:
                    break

        if scroll_i == 0 and fg_hdr is None:
            # Swipe up to bring Free Gift into view (`Limited Offers[2]`).
            drag_x = _play_area_x(fw, fh, 0.50)
            ctrl.drag(drag_x, int(fh * 0.72), drag_x, int(fh * 0.30), duration_ms=350)
            report.gestures += 1
            if cfg.settle_delay_s > 0:
                time.sleep(cfg.settle_delay_s)
            cur = ctrl.screencap()

    cd = _extract_shortest_cooldown(detect_boxes(cur))
    ledger.record_surface_run("store_free_gifts", claims=claims, default_cooldown_s=3600.0)
    if not free_gifts_only:
        ledger.record_surface_run("store", claims=claims + deals_bought, cooldown_s=cd, default_cooldown_s=10800.0)
    return cur


def _sweep_wild_garden(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    report: DailyRevenueReport,
    ledger: DailyRevenueState,
    cfg: DailyRevenueConfig,
    deadline: float,
) -> np.ndarray:
    """Harvest ready plants, plant empty plots, fulfill Visitors orders, claim free Flower Market seeds."""
    cur = frame
    actions_done = 0

    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    boxes = detect_boxes(cur)

    # 1. Harvest All if top-center yellow button is visible (`Garden[18]`).
    harv_btn = next((b for b in boxes if "harvest all" in b.text.lower()), None)
    if harv_btn is not None:
        cur = _tap_and_cap(ctrl, int(harv_btn.cx), int(harv_btn.cy), cfg.settle_delay_s)
        report.gestures += 1
        actions_done += 1
        report.garden_actions += 1
        ledger.garden_harvests_today += 1
        report.actions.append({"surface": "wild_garden", "action": "harvest_all"})
        cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
        report.gestures += g

    # 2. Plant any empty '+' plots (`Garden[1]-[2]`).
    boxes = detect_boxes(cur)
    empty_plots = [
        b
        for b in boxes
        if b.text.strip() in ("+", "十", "++") and 0.18 <= (b.cy / fh) <= 0.58
    ]
    for plot_b in empty_plots[:4]:
        if time.monotonic() >= deadline:
            break
        cur = _tap_and_cap(ctrl, int(plot_b.cx), int(plot_b.cy), cfg.settle_delay_s)
        report.gestures += 1
        sboxes = detect_boxes(cur)
        # Pick any in-stock seed (`xN` with N > 0 in drawer y in [0.64, 0.90]).
        seed_qty = next(
            (
                b
                for b in sboxes
                if 0.65 <= (b.cy / fh) <= 0.90
                and _X_QTY_RE.match(b.text.strip())
                and int(_X_QTY_RE.match(b.text.strip()).group(1)) > 0  # type: ignore[union-attr]
            ),
            None,
        )
        if seed_qty is None:
            break
        cur = _tap_and_cap(ctrl, int(seed_qty.cx), int(seed_qty.cy) - int(fh * 0.025), cfg.settle_delay_s)
        report.gestures += 1
        actions_done += 1
        report.garden_actions += 1
        report.actions.append({"surface": "wild_garden", "action": f"plant_seed:{seed_qty.text}"})

    # 3. Visitors tab (`Garden[8]`): fulfill any green 'Give' requests!
    boxes = detect_boxes(cur)
    vis_tab = next((b for b in boxes if b.text.strip().lower() == "visitors"), None)
    if vis_tab is not None and time.monotonic() < deadline:
        cur = _tap_and_cap(ctrl, int(vis_tab.cx), int(vis_tab.cy), cfg.settle_delay_s)
        report.gestures += 1
        for _ in range(5):
            if time.monotonic() >= deadline:
                break
            vboxes = detect_boxes(cur)
            give_btn = next(
                (
                    b
                    for b in vboxes
                    if b.text.strip().lower() == "give"
                    and _is_bright_green_button(cur, b)
                ),
                None,
            )
            if give_btn is None:
                break
            prev = cur
            cur = _tap_and_cap(ctrl, int(give_btn.cx), int(give_btn.cy), cfg.settle_delay_s)
            report.gestures += 1
            if cfg.settle_delay_s > 0 and _mean_frame_diff(prev, cur) < 1.5:
                break
            actions_done += 1
            report.garden_actions += 1
            report.claims_made += 1
            report.actions.append({"surface": "wild_garden", "action": "visitor_give"})

    # 4. Flower Market (`Garden[9]-[10]`): bottom-right shop booth -> claim free 'Claim!' seeds only!
    if time.monotonic() < deadline:
        cur = _tap_and_cap(ctrl, *_play_area_xy(fw, fh, 0.94, 0.96), cfg.settle_delay_s)
        report.gestures += 1
        for _ in range(3):
            if time.monotonic() >= deadline:
                break
            mboxes = detect_boxes(cur)
            free_seed = find_safe_reward_claim_button(mboxes, fh, fw, strict_free_only=True, frame=cur)
            if free_seed is None:
                break
            prev = cur
            cur = _tap_and_cap(ctrl, int(free_seed[0].cx), int(free_seed[0].cy), cfg.settle_delay_s)
            report.gestures += 1
            if cfg.settle_delay_s > 0 and _mean_frame_diff(prev, cur) < 1.5:
                break
            actions_done += 1
            report.garden_actions += 1
            report.claims_made += 1
            report.actions.append({"surface": "wild_garden", "action": f"flower_market:{free_seed[1]}"})

    ledger.record_surface_run("wild_garden", claims=actions_done, default_cooldown_s=3600.0)
    return cur


def _sweep_relic_mining(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    report: DailyRevenueReport,
    ledger: DailyRevenueState,
    cfg: DailyRevenueConfig,
    deadline: float,
) -> np.ndarray:
    """Mine earned Pickaxes in Collection -> Relics -> Relic Mining (`Relics[1]-[13]`)."""
    cur = frame
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    boxes = detect_boxes(cur)

    # 1. Switch to Relics sub-tab (bottom right of Collection y~0.89).
    relics_tab = next((b for b in boxes if b.text.strip().lower() == "relics" and (b.cy / fh) >= 0.80), None)
    if relics_tab is not None:
        cur = _tap_and_cap(ctrl, int(relics_tab.cx), int(relics_tab.cy), cfg.settle_delay_s)
        report.gestures += 1
        boxes = detect_boxes(cur)

    hud = parse_hud_currencies(boxes, fh, fw)
    pickaxes = hud.secondary_qty or 0
    if pickaxes < cfg.min_pickaxes_to_mine:
        ledger.record_surface_run("relic_mining", claims=0, default_cooldown_s=3600.0, status=f"pickaxes={pickaxes}")
        return cur

    # 2. Tap Pickaxe mining button top-right of Relics header (x~0.91, y~0.13 on phone / ~0.095 on emulator).
    relics_hdr = next((b for b in boxes if b.text.strip().lower() == "relics" and (b.cy / fh) <= 0.20), None)
    pick_y = int(relics_hdr.cy) if relics_hdr is not None else int(fh * 0.12)
    cur = _tap_and_cap(ctrl, _play_area_x(fw, fh, 0.91), pick_y, cfg.settle_delay_s)
    report.gestures += 1

    # 3. Cycle multiplier (`x1` -> `x10` -> `x25` -> `MAX`) when pickaxes >= 10, then tap `Mine N`.
    for _mine_round in range(2):
        if time.monotonic() >= deadline:
            break
        mboxes = detect_boxes(cur)
        if pickaxes >= 10:
            mult_btn = next((b for b in mboxes if b.text.strip().lower() in ("x1", "x10", "x25")), None)
            if mult_btn is not None and mult_btn.text.strip().lower() == "x1":
                cur = _tap_and_cap(ctrl, int(mult_btn.cx), int(mult_btn.cy), cfg.settle_delay_s)
                report.gestures += 1
                mboxes = detect_boxes(cur)
        mine_btn = next((b for b in mboxes if _MINE_BTN_RE.match(b.text.strip())), None)
        if mine_btn is None:
            break
        m_cnt = int(_MINE_BTN_RE.match(mine_btn.text.strip()).group(1))  # type: ignore[union-attr]
        cur = _tap_and_cap(ctrl, int(mine_btn.cx), int(mine_btn.cy), cfg.settle_delay_s)
        report.gestures += 1
        report.relic_mines += 1
        report.claims_made += 1
        ledger.pickaxes_spent_today += m_cnt
        report.actions.append({"surface": "relic_mining", "action": f"mine_{m_cnt}"})

        # Tap stones across the 4x3 grid until 3 matching relics trigger 'Tap to continue'.
        stone_xs = (0.23, 0.41, 0.59, 0.77)
        stone_ys = (0.46, 0.55, 0.64)
        for sy in stone_ys:
            for sx in stone_xs:
                if time.monotonic() >= deadline:
                    break
                cur = _tap_and_cap(ctrl, *_play_area_xy(fw, fh, sx, sy), max(0.35, cfg.settle_delay_s * 0.6))
                report.gestures += 1
                sboxes = detect_boxes(cur)
                if any("tap to continue" in b.text.lower() or "relic cards" in b.text.lower() for b in sboxes):
                    cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
                    report.gestures += g
                    break
            else:
                continue
            break

        # Check 'Stones mined bonus' chest (`>= 250/250`).
        bboxes = detect_boxes(cur)
        prog_b = next((b for b in bboxes if _BONUS_PROG_RE.match(b.text.strip()) and (b.cy / fh) >= 0.80), None)
        if prog_b is not None:
            pm = _BONUS_PROG_RE.match(prog_b.text.strip())
            if pm and int(pm.group(1)) >= int(pm.group(2)):
                cur = _tap_and_cap(ctrl, _play_area_x(fw, fh, 0.80), int(prog_b.cy), cfg.settle_delay_s)
                report.gestures += 1
                cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
                report.gestures += g
                report.actions.append({"surface": "relic_mining", "action": "stones_bonus_chest"})
        break

    # Close Relic Mining modal via X (`(0.897, 0.20)`).
    close_x = next((b for b in detect_boxes(cur) if b.text.strip().lower() == "x" and (b.cy / fh) <= 0.25), None)
    if close_x is not None:
        cur = _tap_and_cap(ctrl, int(close_x.cx), int(close_x.cy), cfg.settle_delay_s)
        report.gestures += 1

    ledger.record_surface_run("relic_mining", claims=report.relic_mines, default_cooldown_s=3600.0)
    return cur


def _sweep_events(
    ctrl: DeviceController,
    detect_boxes: Any,
    frame: np.ndarray,
    report: DailyRevenueReport,
    ledger: DailyRevenueState,
    cfg: DailyRevenueConfig,
    deadline: float,
    *,
    ticket_only: bool = False,
) -> np.ndarray:
    """Claim Free Event Ticket (3h) and play free Merge Madness 2048 runs (`Events[1]-[7]`)."""
    cur = frame
    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    boxes = detect_boxes(cur)

    # Open Merge Madness (preferred zero-RNG 2048 puzzle) or the first visible event card.
    mm_box = next((b for b in boxes if "merge madness" in b.text.lower()), None)
    target_ev = mm_box or next(
        (b for b in boxes if any(k in b.text.lower() for k in ("spore wars", "miser", "enduring"))),
        None,
    )
    if target_ev is None:
        ledger.record_surface_run("events", claims=0, default_cooldown_s=3600.0)
        return cur

    cur = _tap_and_cap(ctrl, int(target_ev.cx), int(target_ev.cy), cfg.settle_delay_s)
    report.gestures += 1
    # Dismiss intro splash ('Tap to continue').
    cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s, max_taps=2)
    report.gestures += g

    # 1. Claim Free Event Ticket x1 (`Events[4]-[5]`): tap Ticket '+' HUD (x~0.49, y~top HUD).
    if cfg.allow_events_free_ticket and time.monotonic() < deadline:
        eboxes = detect_boxes(cur)
        y_off = _hud_y_offset(eboxes, fh, fw)
        cur = _tap_and_cap(ctrl, *_play_area_xy(fw, fh, 0.495, _EMULATOR_HUD_Y + y_off), cfg.settle_delay_s)
        report.gestures += 1
        tboxes = detect_boxes(cur)
        if any("event tickets" in b.text.lower() for b in tboxes):
            # Free ticket Claim! is strictly in the left column (play-area x <= 0.35), NEVER 80/300 gems!
            free_tkt = next(
                (
                    b
                    for b in tboxes
                    if b.text.strip().lower() in ("claim!", "claim", "free")
                    and _play_area_x_frac(fw, fh, b.cx) <= 0.35
                    and _is_bright_green_button(cur, b)
                ),
                None,
            )
            if free_tkt is not None:
                cur = _tap_and_cap(ctrl, int(free_tkt.cx), int(free_tkt.cy), cfg.settle_delay_s)
                report.gestures += 1
                report.event_tickets_claimed += 1
                report.claims_made += 1
                report.actions.append({"surface": "events", "action": "free_event_ticket"})
            # Close Event Tickets modal via X.
            tx = next((b for b in detect_boxes(cur) if b.text.strip().lower() == "x" and 0.34 <= (b.cy / fh) <= 0.44), None)
            if tx is not None:
                cur = _tap_and_cap(ctrl, int(tx.cx), int(tx.cy), cfg.settle_delay_s)
                report.gestures += 1

    # 2. If inside Merge Madness (either 'Play Free!' or already on an active 'Moves:' board), run Expectimax 2048!
    if not ticket_only and cfg.allow_merge_madness and mm_box is not None and time.monotonic() < deadline - 8.0:
        mboxes = detect_boxes(cur)
        already_on_board = any("moves:" in b.text.lower() for b in mboxes) and not any(
            b.text.strip().lower() in ("battle", "guilds", "rewards") for b in mboxes
        )
        play_free = next((b for b in mboxes if "play free" in b.text.lower()), None)
        if not already_on_board and play_free is not None:
            cur = _tap_and_cap(ctrl, int(play_free.cx), int(play_free.cy), cfg.settle_delay_s)
            report.gestures += 1
            already_on_board = True
        if already_on_board:
            mm_px0, _, mm_px1, _ = _play_area_roi(fw, fh, (0.068, 0.305, 0.932, 0.692))
            reader = MergeMadnessBoardReader(
                board_roi=(mm_px0 / fw, 0.305, mm_px1 / fw, 0.692),
                templates_dir=Path("data/mm_tier_templates"),
            )
            swipe_vecs = {
                "up": (0.50, 0.62, 0.50, 0.38),
                "down": (0.50, 0.38, 0.50, 0.62),
                "left": (0.72, 0.50, 0.28, 0.50),
                "right": (0.28, 0.50, 0.72, 0.50),
            }
            moves_done = 0
            for _ in range(cfg.max_merge_moves):
                if time.monotonic() >= deadline - 5.0:
                    break
                cur_boxes = detect_boxes(cur)
                cur_joined = " ".join(b.text.lower() for b in cur_boxes)
                if any(k in cur_joined for k in ("empty tiles", "well played", "retry")):
                    break
                board = reader.read_board(cur)
                direction = choose_best_swipe(board, depth=3)
                if direction is None:
                    break
                x1f, y1f, x2f, y2f = swipe_vecs[direction]
                sx1, sy1 = _play_area_xy(fw, fh, x1f, y1f)
                sx2, sy2 = _play_area_xy(fw, fh, x2f, y2f)
                ctrl.drag(sx1, sy1, sx2, sy2, duration_ms=160)
                report.gestures += 1
                moves_done += 1
                if hasattr(reader, "update_after_swipe"):
                    reader.update_after_swipe(direction)
                if cfg.settle_delay_s > 0:
                    time.sleep(0.28)
                cur = ctrl.screencap()
            report.merge_moves_played += moves_done
            ledger.event_runs_today += 1
            report.actions.append({"surface": "events", "action": "merge_madness_play", "moves": moves_done})

    # Exit event sub-pages back to the top Events tab via bottom-left Back arrow `(0.075, 0.940)`.
    for _ in range(3):
        eb = detect_boxes(cur)
        if any(b.text.strip().lower() == "battle" and (b.cy / fh) >= 0.92 for b in eb):
            break
        cur = _tap_and_cap(ctrl, *_play_area_xy(fw, fh, 0.075, 0.940), cfg.settle_delay_s)
        report.gestures += 1

    cd = _extract_shortest_cooldown(detect_boxes(cur))
    ledger.record_surface_run(
        "free_event_ticket",
        claims=report.event_tickets_claimed,
        default_cooldown_s=10800.0,
    )
    if not ticket_only:
        ledger.record_surface_run(
            "events",
            claims=report.event_tickets_claimed + (1 if report.merge_moves_played > 0 else 0),
            cooldown_s=cd,
            default_cooldown_s=10800.0,
        )
    return cur


_SURFACE_EXPECTED_KEYWORDS: dict[str, tuple[str, ...]] = {
    "chests": ("chest", "open"),
    "quests": ("quest",),
    "endless_riches": ("endless", "riches"),
    "yule_event": ("yule", "advent", "day"),
    "wild_garden": ("garden", "harvest", "plant"),
}


def _is_unexpected_paid_offer_screen(boxes: list[OcrBox], expected_surface: str) -> bool:
    """Return True when a Home tap landed on an IAP/paid offer instead of the expected modal."""
    expected = _SURFACE_EXPECTED_KEYWORDS.get(expected_surface)
    if not expected:
        return False
    joined = " ".join(b.text.lower() for b in boxes)
    if any(k in joined for k in expected):
        return False
    has_paid = bool(_CURRENCY_RE.search(joined)) or any(
        k in joined for k in ("limited offer", "special offer", "bundle")
    )
    return has_paid


def collect_daily_revenue(
    ctrl: DeviceController,
    recognizer: BoardRecognizer,
    home_frame: np.ndarray,
    *,
    config: DailyRevenueConfig | None = None,
    force_all: bool = False,
    allow_during_continue: bool = False,
    thought_feed: Any = None,
) -> tuple[DailyRevenueReport, np.ndarray, DailyRevenueState]:
    """Orchestrate a complete zero-real-money Daily Revenue sweep across all due/badged Home surfaces."""
    cfg = config or DailyRevenueConfig()
    t0 = time.monotonic()
    # Measure live screencap latency once so headless SwiftShader (~3.5-5s/screencap)
    # scales total & per-surface sweep budgets instead of timing out mid-modal.
    dr_scale = 1.0
    cur = home_frame
    if cfg.settle_delay_s > 0:
        _t_sc = time.monotonic()
        _probe = ctrl.screencap()
        _sc_dur = time.monotonic() - _t_sc
        if _probe is not None:
            cur = _probe
        dr_scale = min(2.2, max(1.0, _sc_dur / 1.2))
    # max_sweep_s is a hard cap (Nick, 2026-12-10: 60 s). Slow screencaps scale per-surface
    # margins below, never the total, so a sweep can no longer run 3 minutes.
    deadline = t0 + cfg.max_sweep_s
    report = DailyRevenueReport()
    ledger = DailyRevenueState.load(cfg.ledger_path)
    ledger.roll_day_if_needed()

    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        report.skipped_reason = "no_ocr"
        return report, cur, ledger

    fh, fw = int(cur.shape[0]), int(cur.shape[1])
    init_boxes = detect_boxes(cur)
    if not allow_during_continue and _is_home_resumable_run(init_boxes):
        report.skipped_reason = "active_match_continue"
        return report, cur, ledger
    if not _is_on_home_screen(cur, init_boxes, recognizer) and not _is_home_resumable_run(init_boxes):
        report.skipped_reason = "not_on_home"
        return report, cur, ledger

    hud_start = parse_hud_currencies(init_boxes, fh, fw)
    y_off = _hud_y_offset(init_boxes, fh, fw)
    reset_remaining_s = parse_daily_reset_remaining_seconds(init_boxes, fh)
    full_reason, timer_gifts = ledger.evaluate_collection_triggers(reset_remaining_s=reset_remaining_s)
    effective_force_all = force_all or (full_reason is not None)
    if full_reason is not None:
        report.trigger_reason = full_reason
    elif force_all:
        report.trigger_reason = "force_all"
    elif timer_gifts:
        report.trigger_reason = f"timers:{','.join(timer_gifts)}"
    else:
        report.trigger_reason = "scheduled"

    # Ordered highest-revenue-per-second first!
    surface_plan: list[tuple[str, float, str, bool]] = [
        ("chests", 1800.0, "modal", True),
        ("endless_riches", 14400.0, "modal", True),
        ("quests", 1800.0, "modal", True),
        ("yule_event", 14400.0, "modal", True),
        ("store", 10800.0, "tab", True),
        ("wild_garden", 3600.0, "modal", cfg.allow_wild_garden),
        ("collection", 3600.0, "tab", cfg.allow_relic_mining),
        ("events", 10800.0, "tab", cfg.allow_events_free_ticket or cfg.allow_merge_madness),
        ("season_pass", 7200.0, "modal", True),
        ("guilds", 7200.0, "tab", True),
    ]

    timer_surface_map = {
        "store": "store_free_gifts",
        "yule_event": "seasonal_chest",
        "events": "free_event_ticket",
    }
    due_surfaces: list[tuple[str, str, bool]] = []
    for name, def_cd, nav_kind, enabled in surface_plan:
        if not enabled:
            continue
        badged = _home_badge_present(cur, name, y_off)
        regular_due = (
            effective_force_all
            or badged
            or ledger.is_surface_due(name, default_cooldown_s=def_cd, has_red_badge=badged)
        )
        timer_key = timer_surface_map.get(name)
        timer_due = timer_key in timer_gifts if timer_key is not None else False
        if regular_due or timer_due:
            due_surfaces.append((name, nav_kind, timer_due and not regular_due))

    if not due_surfaces:
        report.skipped_reason = "nothing_due"
        report.elapsed_s = time.monotonic() - t0
        return report, cur, ledger

    if thought_feed is not None:
        thought_feed.emit(
            "REVENUE",
            f"Daily revenue sweep ({report.trigger_reason}): {', '.join(s for s, _, _ in due_surfaces)}",
        )

    for surface, nav_kind, targeted_only in due_surfaces:
        # A surface visit costs a tap, an OCR pass and the walk back home (about 10 s on the
        # tablet), so do not open one that cannot finish inside the cap.
        if time.monotonic() >= deadline - _SURFACE_MIN_S * dr_scale:
            break
        fh, fw = int(cur.shape[0]), int(cur.shape[1])
        tx, ty = _home_xy(surface, fw, fh, y_off)
        cur = _tap_and_cap(ctrl, tx, ty, max(0.60, cfg.settle_delay_s))
        report.gestures += 1
        report.surfaces_run.append(surface)

        surf_deadline = min(deadline - _RETURN_HOME_RESERVE_S * dr_scale, time.monotonic() + 22.0 * dr_scale)
        post_tap_boxes = detect_boxes(cur)
        if _is_unexpected_paid_offer_screen(post_tap_boxes, surface):
            report.actions.append({"surface": surface, "action": "aborted_unexpected_paid_screen"})
            returned, cur, exit_g = _return_to_home_screen(
                ctrl,
                detect_boxes,
                cur,
                nav_kind=nav_kind,
                settle_delay_s=cfg.settle_delay_s,
                recognizer=recognizer,
            )
            report.gestures += exit_g
            report.returned_home = returned
            if not returned:
                break
            continue
        if surface == "chests":
            cur = _sweep_chests(ctrl, detect_boxes, cur, report, ledger, cfg, surf_deadline)
        elif surface == "quests":
            cur = _sweep_quests(ctrl, detect_boxes, cur, report, ledger, cfg, surf_deadline)
        elif surface == "endless_riches":
            cur = _sweep_endless_riches(ctrl, detect_boxes, cur, report, ledger, cfg, surf_deadline)
        elif surface == "yule_event":
            cur = _sweep_yule_event(
                ctrl, detect_boxes, cur, report, ledger, cfg, surf_deadline, seasonal_chest_only=targeted_only
            )
        elif surface == "store":
            cur = _sweep_store_daily(
                ctrl, detect_boxes, cur, report, ledger, cfg, surf_deadline, free_gifts_only=targeted_only
            )
        elif surface == "wild_garden":
            cur = _sweep_wild_garden(ctrl, detect_boxes, cur, report, ledger, cfg, surf_deadline)
        elif surface == "collection":
            cur = _sweep_relic_mining(ctrl, detect_boxes, cur, report, ledger, cfg, surf_deadline)
        elif surface == "events":
            cur = _sweep_events(
                ctrl, detect_boxes, cur, report, ledger, cfg, surf_deadline, ticket_only=targeted_only
            )
        else:
            # Season pass / Guilds: generic zero-spend Claim sweep.
            s_claims = 0
            for _ in range(5):
                if time.monotonic() >= surf_deadline:
                    break
                sfh, sfw = int(cur.shape[0]), int(cur.shape[1])
                sboxes = detect_boxes(cur)
                m = find_safe_reward_claim_button(sboxes, sfh, sfw, strict_free_only=True, frame=cur)
                if m is None:
                    break
                prev = cur
                cur = _tap_and_cap(ctrl, int(m[0].cx), int(m[0].cy), cfg.settle_delay_s)
                report.gestures += 1
                if cfg.settle_delay_s > 0 and _mean_frame_diff(prev, cur) < 1.5:
                    break
                s_claims += 1
                report.claims_made += 1
                report.actions.append({"surface": surface, "action": m[1]})
                cur, g = _dismiss_reward_reveal(ctrl, detect_boxes, cur, delay_s=cfg.settle_delay_s)
                report.gestures += g
            ledger.record_surface_run(surface, claims=s_claims, default_cooldown_s=7200.0)

        returned, cur, exit_g = _return_to_home_screen(
            ctrl,
            detect_boxes,
            cur,
            nav_kind=nav_kind,
            settle_delay_s=cfg.settle_delay_s,
            recognizer=recognizer,
        )
        report.gestures += exit_g
        report.returned_home = returned
        if not returned:
            break

    fh_end, fw_end = int(cur.shape[0]), int(cur.shape[1])
    hud_end = parse_hud_currencies(detect_boxes(cur), fh_end, fw_end)
    if hud_start.coins is not None and hud_end.coins is not None:
        report.coins_delta = hud_end.coins - hud_start.coins
        if report.coins_delta > 0:
            ledger.coins_earned_today += report.coins_delta
    if hud_start.gems is not None and hud_end.gems is not None:
        report.gems_delta = hud_end.gems - hud_start.gems
        if report.gems_delta > 0:
            ledger.gems_earned_today += report.gems_delta
    ledger.last_hud = {
        "level": hud_end.account_level,
        "gems": hud_end.gems,
        "coins": hud_end.coins,
    }
    if effective_force_all and report.surfaces_run and report.returned_home:
        ledger.record_full_sweep()
    ledger.save(cfg.ledger_path)

    report.elapsed_s = time.monotonic() - t0
    summary_parts: list[str] = []
    if report.claims_made:
        summary_parts.append(f"{report.claims_made} claims")
    if report.garden_actions:
        summary_parts.append(f"Garden {report.garden_actions} acts")
    if report.merge_moves_played:
        summary_parts.append(f"Merge Madness {report.merge_moves_played} moves")
    if report.relic_mines:
        summary_parts.append(f"Relic mines {report.relic_mines}")
    if report.event_tickets_claimed:
        summary_parts.append(f"Event tickets +{report.event_tickets_claimed}")
    if report.chests_opened:
        summary_parts.append(f"Chests {report.chests_opened}")
    if report.coins_delta or report.gems_delta:
        summary_parts.append(f"{report.coins_delta:+d} coins, {report.gems_delta:+d} gems")

    event_surfaces = {"wild_garden", "yule_event", "endless_riches", "events", "collection"}
    did_minigame_or_event = bool(
        set(report.surfaces_run) & event_surfaces
        or report.garden_actions
        or report.merge_moves_played
        or report.relic_mines
        or report.event_tickets_claimed
    )
    if did_minigame_or_event and summary_parts:
        tag = "MINIGAME" if (report.garden_actions or report.merge_moves_played or report.relic_mines) else "EVENT"
        push_event_result(
            f"Events & Minigames ({', '.join(report.surfaces_run[:4])})",
            " | ".join(summary_parts) + f" ({report.elapsed_s:.0f}s)",
            tag=tag,
            meta=report.to_dict(),
            thought_feed=thought_feed,
            send_sms=(cfg.settle_delay_s > 0),
        )
    elif thought_feed is not None:
        thought_feed.emit(
            "REVENUE",
            (
                f"Daily revenue done: {report.claims_made} claims "
                f"({report.coins_delta:+d} coins, {report.gems_delta:+d} gems, "
                f"{report.chests_opened} chests, {report.daily_deals_bought} deals) in {report.elapsed_s:.1f}s"
            ),
            meta=report.to_dict(),
        )
    return report, cur, ledger


__all__ = [
    "HOME_REWARD_PAGES",
    "DailyRevenueConfig",
    "DailyRevenueReport",
    "HomeRewardPage",
    "collect_daily_revenue",
    "find_advent_glowing_tiles",
    "find_safe_daily_deal_coin_buttons",
    "find_safe_endless_riches_button",
]
