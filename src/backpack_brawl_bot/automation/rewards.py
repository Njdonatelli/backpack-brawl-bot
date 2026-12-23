"""Safe Home-screen free & earned rewards collector (chests, gems, coins, quests, pass, store)."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from backpack_brawl_bot.automation.controller import DeviceController
from backpack_brawl_bot.models import ScreenState
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.recognizer import BoardRecognizer


@dataclass(frozen=True)
class HomeRewardPage:
    """Normalized Home-screen entry point for a free/earned reward surface."""

    name: str
    tap_frac: tuple[float, float]
    badge_roi: tuple[float, float, float, float]  # (x0, y0, x1, y1) normalized
    nav_kind: str = "modal"  # "modal" or "tab"
    strict_free_only: bool = False


# Verified against Backpack Brawl 8.0.x Home screen layout (proportional for 540x1200 / 720x1600 / 1080x2400).
# Deliberately excludes right-column timed paid offers (y > 0.29), Collection item upgrades, and top HUD '+'.
HOME_REWARD_PAGES: tuple[HomeRewardPage, ...] = (
    HomeRewardPage(
        name="chests",
        tap_frac=(0.09, 0.168),
        badge_roi=(0.11, 0.125, 0.18, 0.160),
        nav_kind="modal",
    ),
    HomeRewardPage(
        name="trophy_scroll",
        tap_frac=(0.09, 0.247),
        badge_roi=(0.11, 0.205, 0.18, 0.240),
        nav_kind="modal",
    ),
    HomeRewardPage(
        name="season_pass",
        tap_frac=(0.50, 0.174),
        badge_roi=(0.67, 0.145, 0.76, 0.180),
        nav_kind="modal",
    ),
    HomeRewardPage(
        name="quests",
        tap_frac=(0.91, 0.168),
        badge_roi=(0.92, 0.125, 0.995, 0.160),
        nav_kind="modal",
    ),
    HomeRewardPage(
        name="milestone_tree",
        tap_frac=(0.91, 0.247),
        badge_roi=(0.92, 0.205, 0.995, 0.240),
        nav_kind="modal",
    ),
    HomeRewardPage(
        name="store_free",
        tap_frac=(0.10, 0.953),
        badge_roi=(0.12, 0.910, 0.195, 0.945),
        nav_kind="tab",
        strict_free_only=True,
    ),
    HomeRewardPage(
        name="guilds",
        tap_frac=(0.70, 0.953),
        badge_roi=(0.71, 0.910, 0.785, 0.945),
        nav_kind="tab",
    ),
    HomeRewardPage(
        name="events",
        tap_frac=(0.90, 0.953),
        badge_roi=(0.91, 0.910, 0.985, 0.945),
        nav_kind="tab",
    ),
)

_BATTLE_TAB_FRAC = (0.50, 0.953)
_MODAL_BACK_BOTTOM_LEFT_FRAC = (0.088, 0.960)
_MODAL_BACK_FRAC = (0.083, 0.047)
_MODAL_CLOSE_RIGHT_FRAC = (0.915, 0.055)
_MODAL_CARD_CLOSE_FRAC = (0.905, 0.145)

_CHEST_COUNT_RE = re.compile(r"^\s*[x×]\s*(\d+)\s*$", re.IGNORECASE)
_OPEN_MULTI_CHEST_RE = re.compile(r"^\s*open(?:\s*[x×]\s*\d+)?\s*$", re.IGNORECASE)

_CURRENCY_RE = re.compile(r"[$€£¥]|\busd\b|\beur\b|\bgbp\b", re.IGNORECASE)
_PRICE_NUMBER_RE = re.compile(r"^\s*\d+(?:[.,]\d+)?\s*$")
_ANY_DIGIT_RE = re.compile(r"\d")

# Words that must NEVER appear on or directly beside a tapped reward button.
_FORBIDDEN_WORDS = (
    "buy",
    "purchase",
    "pass",
    "premium",
    "vip",
    "bundle",
    "offer",
    "pack",
    "subscribe",
    "watch",
    "video",
    "reroll",
    "refresh",
    "speed up",
    "instant",
    "skip",
    "upgrade",
    "unlock now",
    "activate",
    "donate",
    "leave",
    "kick",
    "delete",
    "reset",
    "gems",
    "coins",
    "shop now",
)

# Reveal / chest-opening continuation phrases (always safe once inside a reward reveal overlay).
_REVEAL_PHRASES = (
    "tap to open",
    "tap to continue",
    "tap anywhere",
)

# Explicit zero-cost claim keywords.
_STRICT_FREE_PHRASES = (
    "claim all",
    "collect all",
    "claim free",
    "claim",
    "collect",
    "free",
)

_EARNED_CLAIM_PHRASES = (
    "claim all",
    "collect all",
    "claim free",
    "claim",
    "collect",
    "open",
    "free",
)


@dataclass
class RewardSweepResult:
    """Summary of one Home-screen free/earned rewards sweep."""

    pages_checked: list[str] = field(default_factory=list)
    claims_made: int = 0
    claimed_actions: list[dict[str, Any]] = field(default_factory=list)
    gestures: int = 0
    elapsed_s: float = 0.0
    returned_home: bool = True
    skipped_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize sweep summary for JSONL logs."""
        return {
            "pages_checked": list(self.pages_checked),
            "claims_made": self.claims_made,
            "claimed_actions": list(self.claimed_actions),
            "gestures": self.gestures,
            "elapsed_s": round(self.elapsed_s, 2),
            "returned_home": self.returned_home,
            "skipped_reason": self.skipped_reason,
        }


def _play_area_bounds(frame_w: int, frame_h: int) -> tuple[int, int]:
    """Return `(play_x, play_w)` for the height-locked 9:20 UI centered inside `frame_w x frame_h`.

    On 9:20 displays (`1080x2400`, `720x1600`, `540x1200`), `play_x == 0` and `play_w == frame_w`.
    On 16:10 tablets (`1752x2800`), `play_w == 1260` and `play_x == 246`, excluding wood borders.
    """
    if frame_w <= 0:
        return 0, 1
    if frame_h <= 0:
        return 0, frame_w
    play_w = min(frame_w, max(1, round(frame_h * 0.45)))
    play_x = max(0, (frame_w - play_w) // 2)
    return play_x, play_w


def _play_area_x(frame_w: int, frame_h: int, x_frac: float) -> int:
    """Map a 9:20 normalized X fraction into pixel X inside the centered play area."""
    play_x, play_w = _play_area_bounds(frame_w, frame_h)
    return max(0, min(frame_w - 1, play_x + int(play_w * x_frac)))


def _play_area_xy(frame_w: int, frame_h: int, x_frac: float, y_frac: float) -> tuple[int, int]:
    """Map 9:20 normalized `(x_frac, y_frac)` into pixel `(x, y)` inside the centered play area."""
    px = _play_area_x(frame_w, frame_h, x_frac)
    py = max(0, min(frame_h - 1, int(frame_h * y_frac)))
    return px, py


def _play_area_x_frac(frame_w: int, frame_h: int, px: float) -> float:
    """Convert a pixel X coordinate into a 9:20 play-area normalized X fraction."""
    play_x, play_w = _play_area_bounds(frame_w, frame_h)
    return (px - play_x) / float(play_w)


def _play_area_roi(
    frame_w: int,
    frame_h: int,
    roi_frac: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """Map a 9:20 normalized ROI `(x0, y0, x1, y1)` into pixel bounds `(px0, py0, px1, py1)`."""
    play_x, play_w = _play_area_bounds(frame_w, frame_h)
    x0 = max(0, min(frame_w - 1, play_x + int(play_w * roi_frac[0])))
    y0 = max(0, min(frame_h - 1, int(frame_h * roi_frac[1])))
    x1 = max(x0 + 1, min(frame_w, play_x + int(play_w * roi_frac[2])))
    y1 = max(y0 + 1, min(frame_h, int(frame_h * roi_frac[3])))
    return x0, y0, x1, y1


def count_red_badge_pixels(
    frame: np.ndarray,
    roi_frac: tuple[float, float, float, float],
) -> int:
    """Count bright saturated red pixels inside a 9:20 play-area normalized badge ROI."""
    if frame is None or frame.size == 0:
        return 0
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    x0, y0, x1, y1 = _play_area_roi(fw, fh, roi_frac)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 140)
    return int(mask.sum())


def detect_home_reward_badges(
    frame: np.ndarray,
    pages: tuple[HomeRewardPage, ...] = HOME_REWARD_PAGES,
) -> list[HomeRewardPage]:
    """Return Home reward pages that currently show a red '!' notification badge."""
    if frame is None or frame.size == 0:
        return []
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    _, play_w = _play_area_bounds(fw, fh)
    # Scales cleanly by rendered play area: 540x1200 (90), 720x1600 (160), 1080x2400 (360), 1752x2800 (490).
    min_red_px = max(45, int(90 * (play_w * fh) / (540 * 1200)))
    return [p for p in pages if count_red_badge_pixels(frame, p.badge_roi) >= min_red_px]


def _is_forbidden_text(text: str) -> bool:
    """Return True if text indicates real-money spend, gem spend, ads, or destructive actions."""
    low = text.strip().lower()
    if not low:
        return False
    if _CURRENCY_RE.search(low):
        return True
    if low == "ad" or re.search(r"\bads?\b", low):
        return True
    return any(fw in low for fw in _FORBIDDEN_WORDS)


def _has_nearby_cost_or_ad(box: OcrBox, all_boxes: list[OcrBox], frame_h: int, frame_w: int) -> bool:
    """Check sibling OCR boxes around a button for prices, gem costs, or ad labels."""
    _, play_w = _play_area_bounds(frame_w, frame_h)
    dx_price = max(55, int(play_w * 0.12))
    dy_price = max(24, int(frame_h * 0.032))
    dx_word = max(70, int(play_w * 0.16))
    dy_word = max(32, int(frame_h * 0.042))
    for other in all_boxes:
        if other is box:
            continue
        dx = abs(other.cx - box.cx)
        dy = abs(other.cy - box.cy)
        if dx <= dx_word and dy <= dy_word and _is_forbidden_text(other.text):
            return True
        if dx <= dx_price and dy <= dy_price:
            ot = other.text.strip()
            # Standalone numeric cost badge (e.g. '50', '250', '4.99') on the same button.
            if _PRICE_NUMBER_RE.match(ot) or _CURRENCY_RE.search(ot):
                return True
    return False


def _is_button_visually_disabled(frame: np.ndarray | None, box: OcrBox) -> bool:
    """Return True if the button behind `box` is desaturated grey (disabled, e.g. 'Claim!' at 19/100)."""
    if frame is None or frame.size == 0:
        return False
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    _, play_w = _play_area_bounds(fw, fh)
    pad_x = max(16, int(play_w * 0.03))
    pad_y = max(12, int(fh * 0.012))
    x0 = max(0, box.x - pad_x)
    y0 = max(0, box.y - pad_y)
    x1 = min(fw, box.x + box.w + pad_x)
    y1 = min(fh, box.y + box.h + pad_y)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Active green/gold/orange claim buttons have high saturation (>= 70); grey disabled buttons < 30.
    return float(hsv[:, :, 1].mean()) < 42.0


def find_safe_reward_claim_button(
    boxes: list[OcrBox],
    frame_h: int,
    frame_w: int,
    *,
    strict_free_only: bool = False,
    skip_coords: list[tuple[int, int]] | None = None,
    frame: np.ndarray | None = None,
) -> tuple[OcrBox, str] | None:
    """Locate the highest-priority zero-cost Claim/Open/Free/Continue button, or None.

    Enforces strict zero-spend guards: never taps real-money ($), gem/coin costs, ads,
    disabled grey buttons, top currency HUD (+), or bottom navigation tabs.
    """
    if not boxes:
        return None

    _, play_w = _play_area_bounds(frame_w, frame_h)
    y_min = int(frame_h * 0.085)
    y_max = int(frame_h * 0.895)
    skip_tol = max(24, int(play_w * 0.04))

    def _is_skipped(box: OcrBox) -> bool:
        if not skip_coords:
            return False
        return any(
            abs(int(box.cx) - sx) <= skip_tol and abs(int(box.cy) - sy) <= skip_tol
            for sx, sy in skip_coords
        )

    # 1. Reward reveal / chest opening overlays ("Tap to open", "Tap to continue")
    for phrase in _REVEAL_PHRASES:
        for b in boxes:
            if not (y_min <= b.cy <= y_max) or _is_skipped(b):
                continue
            low = b.text.strip().lower()
            if phrase in low and not _is_forbidden_text(low):
                return b, phrase

    # 2. Explicit Claim / Collect / Free (/ Open on earned pages) buttons
    phrases = _STRICT_FREE_PHRASES if strict_free_only else _EARNED_CLAIM_PHRASES
    for phrase in phrases:
        pat = re.compile(rf"\b{re.escape(phrase)}\b")
        for b in boxes:
            if not (y_min <= b.cy <= y_max) or _is_skipped(b):
                continue
            txt = b.text.strip()
            low = txt.lower()
            if len(txt) > 18:
                continue
            # Never tap buttons containing digits (e.g. "Open 50", "Free in 3h", "Claim 1/5"),
            # EXCEPT explicit multi-chest earned buttons like "Open x50" / "Open x3" on non-store pages.
            is_open_multi = (not strict_free_only) and bool(_OPEN_MULTI_CHEST_RE.match(txt))
            if _ANY_DIGIT_RE.search(txt) and not is_open_multi:
                continue
            if _is_forbidden_text(low):
                continue
            if not pat.search(low):
                continue
            if _has_nearby_cost_or_ad(b, boxes, frame_h, frame_w):
                continue
            if _is_button_visually_disabled(frame, b):
                continue
            return b, txt

    # 3. Standalone "Continue" / "Ok" only on a reward modal (when "play" is NOT on screen)
    joined = " ".join(b.text.lower() for b in boxes)
    if "play" not in joined and any(k in joined for k in ("reward", "chest", "unlocked", "received", "claimed")):
        for kw in ("continue", "ok"):
            for b in boxes:
                if not (y_min <= b.cy <= y_max) or _is_skipped(b):
                    continue
                low = b.text.strip().lower()
                if low == kw and not _has_nearby_cost_or_ad(b, boxes, frame_h, frame_w):
                    return b, b.text.strip()

    return None


def _find_unopened_chest_tab(
    boxes: list[OcrBox],
    frame_h: int,
    skip_coords: list[tuple[int, int]] | None = None,
    frame_w: int = 720,
) -> tuple[OcrBox, str] | None:
    """On the Chests screen, locate an earned chest tab showing 'xN' (N > 0) in the bottom shelf."""
    _, play_w = _play_area_bounds(frame_w, frame_h)
    y_min = int(frame_h * 0.76)
    y_max = int(frame_h * 0.87)
    skip_tol = max(24, int(play_w * 0.04))
    best: tuple[int, OcrBox, str] | None = None
    for b in boxes:
        if not (y_min <= b.cy <= y_max):
            continue
        if skip_coords and any(
            abs(int(b.cx) - sx) <= skip_tol and abs(int(b.cy) - sy) <= skip_tol
            for sx, sy in skip_coords
        ):
            continue
        m = _CHEST_COUNT_RE.match(b.text.strip())
        if m:
            cnt = int(m.group(1))
            if cnt > 0 and (best is None or cnt > best[0]):
                best = (cnt, b, b.text.strip())
    return (best[1], best[2]) if best is not None else None


def _is_on_home_screen(
    frame: np.ndarray,
    boxes: list[OcrBox],
    recognizer: BoardRecognizer | None = None,
) -> bool:
    """Return True when back on the main Home Battle screen via OCR or template match."""
    if _is_on_home_play_screen(boxes):
        return True
    joined = " ".join(b.text.lower() for b in boxes)
    if _is_home_resumable_run(boxes) and "daily boost" in joined and "battle" in joined:
        return True
    if recognizer is not None and hasattr(recognizer, "classify_screen"):
        try:
            scr, conf = recognizer.classify_screen(frame)
            if scr == ScreenState.HOME and float(conf) >= 0.85:
                return True
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return False
    return False


def _mean_frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Return mean absolute BGR pixel delta between two equal-shaped frames."""
    if a is None or b is None or a.shape != b.shape or a.size == 0:
        return 999.0
    return float(cv2.absdiff(a, b).mean())


def _is_on_home_play_screen(boxes: list[OcrBox]) -> bool:
    """Return True when the main Home Battle screen ('Play' button visible) is active."""
    if not boxes:
        return False
    joined = " ".join(b.text.lower() for b in boxes)
    has_play = any(
        len(b.text.strip()) <= 12 and re.search(r"\bplay\b", b.text.lower()) for b in boxes
    )
    return has_play and "fight!" not in joined and "gold" not in joined


def _is_home_resumable_run(boxes: list[OcrBox]) -> bool:
    """Return True if Home shows 'Continue' (active in-progress Ranked match)."""
    return any(
        len(b.text.strip()) <= 14 and re.search(r"\bcontinue\b", b.text.lower()) for b in boxes
    )


def _return_to_home_screen(
    ctrl: DeviceController,
    detect_boxes: Callable[[np.ndarray], list[OcrBox]],
    frame: np.ndarray,
    *,
    nav_kind: str,
    settle_delay_s: float,
    recognizer: BoardRecognizer | None = None,
) -> tuple[bool, np.ndarray, int]:
    """Safely navigate back from a reward modal/tab to the main Home ('Play') screen."""
    gestures = 0
    cur_frame = frame
    fh, fw = int(cur_frame.shape[0]), int(cur_frame.shape[1])

    for attempt in range(5):
        boxes = detect_boxes(cur_frame)
        if _is_on_home_screen(cur_frame, boxes, recognizer):
            return True, cur_frame, gestures

        # Dismiss any lingering reward-reveal popup first.
        reveal = find_safe_reward_claim_button(boxes, fh, fw, strict_free_only=True, frame=cur_frame)
        if reveal is not None and any(p in reveal[1].lower() for p in _REVEAL_PHRASES + ("continue", "ok")):
            ctrl.click(int(reveal[0].cx), int(reveal[0].cy))
            gestures += 1
        elif nav_kind == "tab" or attempt >= 4:
            ctrl.click(*_play_area_xy(fw, fh, *_BATTLE_TAB_FRAC))
            gestures += 1
        elif attempt in (0, 1) and any(
            k in " ".join(b.text.lower() for b in boxes)
            for k in ("garden", "wildlife", "visitors", "flower market", "yule", "advent")
        ):
            # Wild Garden / Flower Market / Yule use a bottom-left Back/Home button at (0.088, 0.960)
            # (2 taps needed from Flower Market -> Wild Garden -> Home).
            ctrl.click(*_play_area_xy(fw, fh, *_MODAL_BACK_BOTTOM_LEFT_FRAC))
            gestures += 1
        elif attempt == 0:
            # Prefer explicit Close / Back OCR button if present, else Backpack Brawl's bottom-left Back arrow.
            close_btn = next(
                (
                    b
                    for b in boxes
                    if b.text.strip().lower() in ("close", "back", "x")
                    and not _is_forbidden_text(b.text)
                ),
                None,
            )
            if close_btn is not None:
                ctrl.click(int(close_btn.cx), int(close_btn.cy))
            else:
                ctrl.click(*_play_area_xy(fw, fh, *_MODAL_BACK_BOTTOM_LEFT_FRAC))
            gestures += 1
        elif attempt == 1:
            ctrl.click(*_play_area_xy(fw, fh, *_MODAL_BACK_FRAC))
            gestures += 1
        elif attempt == 2:
            ctrl.click(*_play_area_xy(fw, fh, *_MODAL_CARD_CLOSE_FRAC))
            gestures += 1
        else:
            ctrl.click(*_play_area_xy(fw, fh, *_MODAL_CLOSE_RIGHT_FRAC))
            gestures += 1

        if settle_delay_s > 0:
            time.sleep(settle_delay_s)
        cur_frame = ctrl.screencap()
        fh, fw = int(cur_frame.shape[0]), int(cur_frame.shape[1])

    boxes = detect_boxes(cur_frame)
    return _is_on_home_screen(cur_frame, boxes, recognizer), cur_frame, gestures


def collect_home_rewards(
    ctrl: DeviceController,
    recognizer: BoardRecognizer,
    home_frame: np.ndarray,
    *,
    settle_delay_s: float = 0.65,
    max_sweep_s: float = 60.0,
    max_taps_per_page: int = 10,
    pages: tuple[HomeRewardPage, ...] = HOME_REWARD_PAGES,
    only_badged: bool = True,
    thought_feed: Any = None,
) -> tuple[RewardSweepResult, np.ndarray]:
    """Sweep red-badged Home-screen pages to claim free & earned rewards safely.

    Never spends real money, Gems, or Coins, and always returns to the Home Battle screen.
    """
    t0 = time.monotonic()
    deadline = t0 + max_sweep_s
    result = RewardSweepResult()
    cur_frame = home_frame

    detect_boxes = getattr(recognizer.ocr_fn, "detect_boxes", None)
    if detect_boxes is None:
        result.skipped_reason = "no_ocr"
        return result, cur_frame

    init_boxes = detect_boxes(cur_frame)
    if _is_home_resumable_run(init_boxes):
        result.skipped_reason = "active_match_continue"
        return result, cur_frame
    if not _is_on_home_screen(cur_frame, init_boxes, recognizer):
        result.skipped_reason = "not_on_home_play"
        return result, cur_frame

    target_pages = detect_home_reward_badges(cur_frame, pages) if only_badged else list(pages)
    if not target_pages:
        result.skipped_reason = "no_red_badges"
        result.elapsed_s = time.monotonic() - t0
        return result, cur_frame

    if thought_feed is not None:
        thought_feed.emit(
            "REWARD",
            f"Sweeping {len(target_pages)} badged Home page(s): {', '.join(p.name for p in target_pages)}",
        )

    for page in target_pages:
        if time.monotonic() >= deadline - 4.0:
            break
        fh, fw = int(cur_frame.shape[0]), int(cur_frame.shape[1])
        px, py = _play_area_xy(fw, fh, page.tap_frac[0], page.tap_frac[1])
        ctrl.click(px, py)
        result.gestures += 1
        result.pages_checked.append(page.name)
        if settle_delay_s > 0:
            time.sleep(max(0.55, settle_delay_s))
        cur_frame = ctrl.screencap()

        blocked_coords: list[tuple[int, int]] = []
        last_tap_xy: tuple[int, int] | None = None
        same_xy_repeats = 0

        for _step in range(max_taps_per_page):
            if time.monotonic() >= deadline - 3.0:
                break
            fh, fw = int(cur_frame.shape[0]), int(cur_frame.shape[1])
            boxes = detect_boxes(cur_frame)
            if _is_on_home_screen(cur_frame, boxes, recognizer):
                break
            match = find_safe_reward_claim_button(
                boxes,
                fh,
                fw,
                strict_free_only=page.strict_free_only,
                skip_coords=blocked_coords,
                frame=cur_frame if settle_delay_s > 0 else None,
            )
            if match is None and page.name == "chests":
                # Switch to any earned unopened chest shelf tab (e.g. 'x77', 'x9') if current tab is empty.
                chest_tab = _find_unopened_chest_tab(boxes, fh, skip_coords=blocked_coords, frame_w=fw)
                if chest_tab is not None:
                    tab_box, _tab_lbl = chest_tab
                    tab_xy = (int(tab_box.cx), int(tab_box.cy) - int(fh * 0.03))
                    ctrl.click(*tab_xy)
                    result.gestures += 1
                    blocked_coords.append((int(tab_box.cx), int(tab_box.cy)))
                    if settle_delay_s > 0:
                        time.sleep(max(0.45, settle_delay_s))
                    cur_frame = ctrl.screencap()
                    continue
            if match is None:
                break
            btn_box, btn_label = match
            tap_xy = (int(btn_box.cx), int(btn_box.cy))
            prev_frame = cur_frame
            ctrl.click(*tap_xy)
            result.gestures += 1
            if settle_delay_s > 0:
                time.sleep(max(0.55, settle_delay_s))
            cur_frame = ctrl.screencap()

            # Dead-tap guard: if tapping a button produced zero visual change on live frames
            # (or repeated the exact same coordinate twice), skip that coordinate instead of looping.
            frame_diff = _mean_frame_diff(prev_frame, cur_frame) if settle_delay_s > 0 else 999.0
            if last_tap_xy is not None and abs(tap_xy[0] - last_tap_xy[0]) <= 25 and abs(tap_xy[1] - last_tap_xy[1]) <= 25:
                same_xy_repeats += 1
            else:
                same_xy_repeats = 0
                last_tap_xy = tap_xy

            if (settle_delay_s > 0 and frame_diff < 1.8) or same_xy_repeats >= 2:
                blocked_coords.append(tap_xy)
                continue

            result.claims_made += 1
            action_rec = {
                "page": page.name,
                "button": btn_label,
                "x": tap_xy[0],
                "y": tap_xy[1],
            }
            result.claimed_actions.append(action_rec)
            if thought_feed is not None:
                thought_feed.emit("REWARD", f"Claimed on {page.name}: '{btn_label}'", meta=action_rec)

            # Opening a chest triggers a multi-tap card-reveal animation without OCR text until finished.
            # Tap center-lower screen until the 'Chests' shelf (or Home 'Play') reappears cleanly.
            if page.name == "chests" and btn_label.strip().lower() == "open":
                for _rev in range(6):
                    if time.monotonic() >= deadline - 3.0:
                        break
                    rev_boxes = detect_boxes(cur_frame)
                    rev_texts = [b.text for b in rev_boxes]
                    if settle_delay_s > 0 and rev_texts:
                        try:
                            from backpack_brawl_bot.models.collection_registry import (
                                get_collection_registry,
                            )

                            reg_hits = get_collection_registry().register_unlocks_from_ocr_texts(
                                rev_texts,
                                source="chest_reveal",
                            )
                            if reg_hits and thought_feed is not None:
                                names = ", ".join(r.item_name for r in reg_hits)
                                thought_feed.emit(
                                    "DB",
                                    f"Registered {len(reg_hits)} newly unlocked item(s) from chest: {names}",
                                    meta={"unlocked_ids": [r.item_id for r in reg_hits]},
                                )
                        except Exception as exc:  # noqa: BLE001
                            if thought_feed is not None:
                                thought_feed.emit("DB", f"Chest unlock registration skipped: {exc}", level="muted")
                    rev_joined = " ".join(t.lower() for t in rev_texts)
                    if "chests" in rev_joined or _is_on_home_screen(cur_frame, rev_boxes, recognizer):
                        break
                    ctrl.click(*_play_area_xy(fw, fh, 0.50, 0.72))
                    result.gestures += 1
                    if settle_delay_s > 0:
                        time.sleep(max(0.55, settle_delay_s))
                    cur_frame = ctrl.screencap()

        returned, cur_frame, exit_g = _return_to_home_screen(
            ctrl,
            detect_boxes,
            cur_frame,
            nav_kind=page.nav_kind,
            settle_delay_s=settle_delay_s,
            recognizer=recognizer,
        )
        result.gestures += exit_g
        result.returned_home = returned
        if not returned:
            break

    if settle_delay_s > 0:
        try:
            from backpack_brawl_bot.models.collection_registry import get_collection_registry

            reg = get_collection_registry()
            if reg.has_pending_recalculation:
                rep = reg.recalculate_if_needed()
                if rep is not None and thought_feed is not None:
                    thought_feed.emit(
                        "DB",
                        f"Recalculated catalog & synergies after chest unlocks ({rep.unlocked_relics_count} relics, {rep.unlocked_items_count} items, {rep.graph_edges} edges)",
                        meta={"unlocks": list(rep.registered_unlocks), "elapsed_ms": rep.elapsed_ms},
                    )
        except Exception as exc:  # noqa: BLE001
            if thought_feed is not None:
                thought_feed.emit("DB", f"Post-reward synergy recalculation skipped: {exc}", level="muted")

    result.elapsed_s = time.monotonic() - t0
    if thought_feed is not None:
        thought_feed.emit(
            "REWARD",
            f"Home rewards sweep done: claims={result.claims_made} across {len(result.pages_checked)} page(s) ({result.elapsed_s:.1f}s)",
            meta=result.to_dict(),
        )
    return result, cur_frame
