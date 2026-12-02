"""Unit tests for Home-screen free & earned rewards collection (zero-spend safety)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np

from backpack_brawl_bot.automation.rewards import (
    HOME_REWARD_PAGES,
    collect_home_rewards,
    count_red_badge_pixels,
    detect_home_reward_badges,
    find_safe_reward_claim_button,
)
from backpack_brawl_bot.vision.ocr import OcrBox


def _make_home_frame_with_badges(badged_names: set[str], h: int = 1600, w: int = 720) -> np.ndarray:
    """Create a synthetic dark Home frame with saturated red '!' badges on specified pages."""
    frame = np.full((h, w, 3), (35, 30, 28), dtype=np.uint8)
    for p in HOME_REWARD_PAGES:
        if p.name in badged_names:
            x0, y0, x1, y1 = p.badge_roi
            cx = int(w * (x0 + x1) * 0.5)
            cy = int(h * (y0 + y1) * 0.5)
            cv2.circle(frame, (cx, cy), max(10, int(w * 0.018)), (25, 25, 235), -1)
    return frame


def test_detect_home_reward_badges_only_returns_red_badged_pages() -> None:
    frame = _make_home_frame_with_badges({"chests", "season_pass", "store_free", "guilds"})
    found = [p.name for p in detect_home_reward_badges(frame)]
    assert found == ["chests", "season_pass", "store_free", "guilds"]

    empty_frame = _make_home_frame_with_badges(set())
    assert detect_home_reward_badges(empty_frame) == []
    assert count_red_badge_pixels(empty_frame, HOME_REWARD_PAGES[0].badge_roi) == 0


def test_safe_reward_claim_guard_accepts_free_earned_and_rejects_spend_and_ads() -> None:
    h, w = 1600, 720

    # Accepts clean earned Claim / Claim All / Free / Open / Tap to continue
    for txt in ("Claim All", "Claim", "Collect", "Free", "Open", "Tap to continue"):
        box = OcrBox(text=txt, score=0.95, x=260, y=760, w=200, h=60)
        res = find_safe_reward_claim_button([box], h, w, strict_free_only=False)
        assert res is not None and res[0] is box, f"Expected safe match for {txt!r}"

    # Strict Store mode: accepts "Free" and "Claim", rejects "Open" (could be a paid chest)
    open_box = OcrBox(text="Open", score=0.95, x=260, y=760, w=120, h=50)
    assert find_safe_reward_claim_button([open_box], h, w, strict_free_only=True) is None
    free_box = OcrBox(text="Free", score=0.95, x=260, y=760, w=120, h=50)
    assert find_safe_reward_claim_button([free_box], h, w, strict_free_only=True) is not None

    # Rejects real-money prices, gem-cost siblings, ads, buy pass, upgrades, and digit buttons
    unsafe_cases = [
        [OcrBox(text="$4.99", score=0.95, x=260, y=760, w=140, h=50)],
        [OcrBox(text="Claim $1.99", score=0.95, x=260, y=760, w=180, h=50)],
        [OcrBox(text="Open 50", score=0.95, x=260, y=760, w=160, h=50)],
        [OcrBox(text="Free in 3h", score=0.95, x=260, y=760, w=160, h=50)],
        [OcrBox(text="Watch Ad", score=0.95, x=260, y=760, w=160, h=50)],
        [OcrBox(text="Buy Pass", score=0.95, x=260, y=760, w=160, h=50)],
        # Sibling gem-price number sitting right beside an "Open" button
        [
            OcrBox(text="Open", score=0.95, x=260, y=760, w=100, h=45),
            OcrBox(text="250", score=0.95, x=320, y=765, w=50, h=35),
        ],
        # Sibling "Ad" label sitting right beside a "Free" button
        [
            OcrBox(text="Free", score=0.95, x=260, y=760, w=100, h=45),
            OcrBox(text="Ad", score=0.95, x=330, y=760, w=40, h=35),
        ],
        # Top HUD currency bar (+) and bottom nav bar excluded by Y bounds
        [OcrBox(text="Free", score=0.95, x=260, y=40, w=100, h=40)],
        [OcrBox(text="Claim", score=0.95, x=260, y=1500, w=100, h=40)],
    ]
    for case in unsafe_cases:
        assert find_safe_reward_claim_button(case, h, w, strict_free_only=False) is None, (
            f"Should have rejected unsafe boxes: {[b.text for b in case]}"
        )


def test_collect_home_rewards_sweeps_badged_page_claims_and_returns_home() -> None:
    home_frame = _make_home_frame_with_badges({"chests", "store_free"})
    blank = np.zeros((1600, 720, 3), dtype=np.uint8)

    # Sequence of OCR responses:
    # 0: initial Home check ('Play')
    # 1: chests modal -> 'Claim' button
    # 2: chest reveal -> 'Tap to continue'
    # 3: chests modal empty -> exits via Back -> 4: Home ('Play')
    # 5: store_free tab -> 'Free' button
    # 6: store_free tab done -> exits via Battle tab -> 7: Home ('Play')
    ocr_seq = [
        [OcrBox(text="Play", score=0.99, x=260, y=1020, w=200, h=80)],
        [OcrBox(text="Claim", score=0.97, x=280, y=800, w=160, h=60)],
        [OcrBox(text="Tap to continue", score=0.97, x=220, y=1260, w=280, h=60)],
        [OcrBox(text="Chests", score=0.95, x=280, y=160, w=160, h=50)],
        [OcrBox(text="Chests", score=0.95, x=280, y=160, w=160, h=50)],
        [OcrBox(text="Play", score=0.99, x=260, y=1020, w=200, h=80)],
        [
            OcrBox(text="Free", score=0.98, x=120, y=540, w=120, h=50),
            OcrBox(text="$4.99", score=0.98, x=480, y=540, w=120, h=50),
        ],
        [OcrBox(text="$4.99", score=0.98, x=480, y=540, w=120, h=50)],
        [OcrBox(text="$4.99", score=0.98, x=480, y=540, w=120, h=50)],
        [OcrBox(text="Play", score=0.99, x=260, y=1020, w=200, h=80)],
    ]
    idx = {"i": 0}

    def _fake_ocr(_img: np.ndarray) -> list[OcrBox]:
        out = ocr_seq[min(idx["i"], len(ocr_seq) - 1)]
        idx["i"] += 1
        return out

    ctrl = MagicMock()
    ctrl.screencap.return_value = blank
    rec = MagicMock()
    rec.ocr_fn.detect_boxes.side_effect = _fake_ocr

    res, _ = collect_home_rewards(ctrl, rec, home_frame, settle_delay_s=0.0)
    assert res.pages_checked == ["chests", "store_free"]
    assert res.claims_made == 3
    assert [a["button"] for a in res.claimed_actions] == ["Claim", "tap to continue", "Free"]
    assert res.returned_home is True
    assert res.skipped_reason == ""


def test_collect_home_rewards_skips_when_mid_match_continue_is_shown() -> None:
    home_frame = _make_home_frame_with_badges({"chests"})
    ctrl = MagicMock()
    rec = MagicMock()
    rec.ocr_fn.detect_boxes.return_value = [
        OcrBox(text="Continue", score=0.99, x=260, y=1020, w=200, h=80),
    ]
    res, _ = collect_home_rewards(ctrl, rec, home_frame, settle_delay_s=0.0)
    assert res.skipped_reason == "active_match_continue"
    assert res.claims_made == 0
    ctrl.click.assert_not_called()


def test_real_preview_home_image_badges_if_present() -> None:
    sample = Path(
        r"C:\Users\nicol\.gemini\antigravity\brain\6c25336f-0752-4d5f-872a-6a4d3e592605\preview_home.jpg"
    )
    if not sample.exists():
        return
    img = cv2.imread(str(sample))
    assert img is not None
    names = [p.name for p in detect_home_reward_badges(img)]
    assert "chests" in names
    assert "trophy_scroll" in names
    assert "season_pass" in names
    assert "store_free" in names
    assert "guilds" in names
    assert "quests" not in names
    assert "events" not in names


def test_dead_tap_guard_skips_unresponsive_claim_and_advances_to_next_page() -> None:
    from backpack_brawl_bot.models import ScreenState

    home_frame = _make_home_frame_with_badges({"chests", "store_free"})
    same_modal = np.full((1600, 720, 3), (60, 180, 60), dtype=np.uint8)
    store_frame = np.full((1600, 720, 3), (90, 200, 90), dtype=np.uint8)
    store_after = np.full((1600, 720, 3), (130, 130, 130), dtype=np.uint8)

    # On chests, 'Claim!' at (558, 371) never changes the frame -> dead-tap guard skips it
    # after 1 tap instead of looping 8x, then exits via classify_screen==HOME and moves to store_free!
    frames = [same_modal, same_modal, home_frame, store_frame, store_after, home_frame]
    f_idx = {"i": 0}

    def _cap() -> np.ndarray:
        out = frames[min(f_idx["i"], len(frames) - 1)]
        f_idx["i"] += 1
        return out

    ocr_map = {
        60: [OcrBox(text="Claim!", score=0.95, x=520, y=350, w=76, h=42)],
        90: [OcrBox(text="Free", score=0.95, x=140, y=540, w=100, h=48)],
        130: [OcrBox(text="$4.99", score=0.95, x=480, y=540, w=110, h=48)],
    }

    def _ocr(img: np.ndarray) -> list[OcrBox]:
        val = int(img[0, 0, 0])
        if val == 35:
            return [OcrBox(text="Play", score=0.99, x=260, y=1020, w=200, h=80)]
        return ocr_map.get(val, [])

    ctrl = MagicMock()
    ctrl.screencap.side_effect = _cap
    rec = MagicMock()
    rec.ocr_fn.detect_boxes.side_effect = _ocr
    rec.classify_screen.side_effect = lambda img: (
        (ScreenState.HOME, 0.96) if int(img[0, 0, 0]) == 35 else (ScreenState.UNKNOWN, 0.4)
    )

    res, _ = collect_home_rewards(ctrl, rec, home_frame, settle_delay_s=0.001)
    assert res.pages_checked == ["chests", "store_free"]
    assert res.claims_made == 1
    assert res.claimed_actions[0]["page"] == "store_free"
    assert res.returned_home is True


def test_real_chests_screen_skips_grey_claim_and_selects_green_open() -> None:
    sample = Path(
        r"C:\Users\nicol\.gemini\antigravity\brain\5b59c14d-b8cd-45f1-a278-d7b24e32d8b0\scratch\current_screen.jpg"
    )
    if not sample.exists():
        return
    img = cv2.imread(str(sample))
    assert img is not None
    h, w = img.shape[:2]
    boxes = [
        OcrBox(text="Chests", score=0.98, x=300, y=160, w=120, h=48),
        OcrBox(text="19/100", score=0.98, x=200, y=358, w=90, h=36),
        OcrBox(text="Claim!", score=0.98, x=512, y=350, w=92, h=42),
        OcrBox(text="Open", score=0.98, x=315, y=940, w=90, h=40),
        OcrBox(text="Free", score=0.98, x=83, y=1305, w=60, h=36),
        OcrBox(text="x77", score=0.98, x=250, y=1305, w=54, h=36),
    ]
    res = find_safe_reward_claim_button(boxes, h, w, strict_free_only=False, frame=img)
    assert res is not None
    assert res[1] == "Open"
    assert abs(res[0].cx - 360) <= 10 and abs(res[0].cy - 960) <= 10


def test_chests_open_taps_through_card_reveal_animation_and_returns_home() -> None:
    from backpack_brawl_bot.models import ScreenState

    home_frame = _make_home_frame_with_badges({"chests", "store_free"})
    chests_open = np.full((1600, 720, 3), (60, 190, 60), dtype=np.uint8)
    reveal_1 = np.full((1600, 720, 3), (20, 20, 40), dtype=np.uint8)
    reveal_2 = np.full((1600, 720, 3), (30, 30, 50), dtype=np.uint8)
    chests_done = np.full((1600, 720, 3), (80, 80, 80), dtype=np.uint8)
    store_frame = np.full((1600, 720, 3), (70, 200, 70), dtype=np.uint8)
    store_done = np.full((1600, 720, 3), (120, 120, 120), dtype=np.uint8)

    # Sequence: enter chests -> tap Open -> 2 reveal frames (no 'Chests' text) -> back on Chests (done)
    # -> bottom-left Back exits to Home -> enters store_free -> taps Free -> exits to Home.
    frames = [
        chests_open,
        reveal_1,
        reveal_2,
        chests_done,
        home_frame,
        store_frame,
        store_done,
        home_frame,
    ]
    idx = {"i": 0}

    def _cap() -> np.ndarray:
        out = frames[min(idx["i"], len(frames) - 1)]
        idx["i"] += 1
        return out

    def _ocr(img: np.ndarray) -> list[OcrBox]:
        b0 = int(img[0, 0, 0])
        if b0 == 35:
            return [OcrBox(text="Play", score=0.99, x=260, y=1020, w=200, h=80)]
        if b0 == 60:
            return [
                OcrBox(text="Chests", score=0.99, x=300, y=160, w=120, h=48),
                OcrBox(text="Open", score=0.99, x=315, y=940, w=90, h=40),
            ]
        if b0 in (20, 30):
            return [OcrBox(text="+244", score=0.95, x=300, y=600, w=120, h=48)]
        if b0 == 80:
            return [
                OcrBox(text="Chests", score=0.99, x=300, y=160, w=120, h=48),
                OcrBox(text="2h 59m", score=0.98, x=300, y=940, w=120, h=40),
            ]
        if b0 == 70:
            return [OcrBox(text="Free", score=0.99, x=140, y=540, w=100, h=48)]
        return [OcrBox(text="$4.99", score=0.98, x=480, y=540, w=110, h=48)]

    ctrl = MagicMock()
    ctrl.screencap.side_effect = _cap
    rec = MagicMock()
    rec.ocr_fn.detect_boxes.side_effect = _ocr
    rec.classify_screen.side_effect = lambda img: (
        (ScreenState.HOME, 0.96) if int(img[0, 0, 0]) == 35 else (ScreenState.UNKNOWN, 0.4)
    )

    res, _ = collect_home_rewards(ctrl, rec, home_frame, settle_delay_s=0.001)
    assert res.pages_checked == ["chests", "store_free"]
    assert res.claims_made == 2
    assert [a["button"] for a in res.claimed_actions] == ["Open", "Free"]
    assert res.returned_home is True
