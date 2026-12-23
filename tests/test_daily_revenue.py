"""Unit and real-training-image tests for Daily Revenue Engine, Ledger, 2048 Solver, and Ladder Scheduler."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np

from backpack_brawl_bot.automation.daily_revenue import (
    DailyRevenueConfig,
    DailyRevenueReport,
    collect_daily_revenue,
    find_advent_glowing_tiles,
    find_safe_daily_deal_coin_buttons,
    find_safe_endless_riches_button,
)
from backpack_brawl_bot.automation.revenue_ledger import (
    ActiveQuest,
    DailyRevenueState,
    parse_active_quests,
    parse_cooldown_seconds,
    parse_hud_currencies,
)
from backpack_brawl_bot.automation.rewards import find_safe_reward_claim_button
from backpack_brawl_bot.solver.ladder_scheduler import recommend_ladder_hero
from backpack_brawl_bot.solver.merge_madness_solver import (
    MergeMadnessBoardReader,
    apply_move,
    choose_best_swipe,
)
from backpack_brawl_bot.vision.ocr import OcrBox

TRAIN_DIR = Path(r"C:\Users\nicol\GitHub\backpack-brawl-bot\data\training_rewards")


def test_parse_cooldown_and_hud_currencies() -> None:
    assert parse_cooldown_seconds("2h 59m") == 2 * 3600 + 59 * 60
    assert parse_cooldown_seconds("4d 4h") == 4 * 86400 + 4 * 3600
    assert parse_cooldown_seconds("53m 24s") == 53 * 60 + 24
    assert parse_cooldown_seconds("0s") == 0.0
    assert parse_cooldown_seconds("No timer") is None

    boxes = [
        OcrBox(text="56", score=0.99, x=40, y=180, w=50, h=40),
        OcrBox(text="105", score=0.99, x=580, y=180, w=70, h=40),
        OcrBox(text="912", score=0.99, x=850, y=180, w=80, h=40),
        OcrBox(text="120248", score=0.99, x=1140, y=180, w=140, h=40),
    ]
    hud = parse_hud_currencies(boxes, frame_h=3120, frame_w=1440)
    assert hud.account_level == 56
    assert hud.secondary_qty == 105
    assert hud.gems == 912
    assert hud.coins == 120248


def test_parse_active_quests_and_ladder_hero_recommendation() -> None:
    boxes = [
        OcrBox(text="Just a drop will do", score=0.98, x=180, y=1820, w=320, h=40),
        OcrBox(text="Deal 750 with Poison", score=0.98, x=220, y=1920, w=400, h=45),
        OcrBox(text="200", score=0.98, x=120, y=2000, w=80, h=40),
        OcrBox(text="10/750", score=0.98, x=300, y=2000, w=140, h=40),
        OcrBox(text="Cleanse 600", score=0.98, x=240, y=2580, w=300, h=45),
        OcrBox(text="600", score=0.98, x=120, y=2670, w=80, h=40),
        OcrBox(text="216/600", score=0.98, x=300, y=2670, w=140, h=40),
    ]
    quests = parse_active_quests(boxes, frame_h=3120, frame_w=1440)
    assert len(quests) == 2
    assert quests[0].progress == 10 and quests[0].target == 750 and quests[0].xp_reward == 200
    assert quests[1].progress == 216 and quests[1].target == 600 and quests[1].xp_reward == 600

    owned = [
        {"name": "Ronan", "owned": True, "rating": 320, "level": 14},
        {"name": "Sage", "owned": True, "rating": 180, "level": 10},
        {"name": "Enoch", "owned": True, "rating": 251, "level": 9},
    ]
    recs = recommend_ladder_hero(owned, quests, preferred_hero="ronan")
    assert recs[0].hero == "ronan"
    assert len(recs[0].matched_quests) == 1  # Matches Cleanse 600

    # Pure Poison quest favors Enoch/Sage strongly when Ronan isn't preferred
    poison_only = [ActiveQuest(title="Poison", objective="Deal 750 with Poison", progress=0, target=750, xp_reward=600)]
    recs_p = recommend_ladder_hero(owned, poison_only, preferred_hero=None)
    assert recs_p[0].hero in ("enoch", "sage", "ronan")
    assert any(r.hero == "enoch" and len(r.matched_quests) == 1 for r in recs_p)


def test_open_multi_chest_allowed_but_gem_cost_open_rejected() -> None:
    h, w = 3120, 1440
    open50 = OcrBox(text="Open x50", score=0.99, x=600, y=1890, w=240, h=70)
    res = find_safe_reward_claim_button([open50], h, w, strict_free_only=False)
    assert res is not None and res[1] == "Open x50"

    # Strict store mode still rejects Open x50
    assert find_safe_reward_claim_button([open50], h, w, strict_free_only=True) is None

    # Paid gem chest "Open 50" (no 'x') MUST still be rejected!
    paid50 = OcrBox(text="Open 50", score=0.99, x=600, y=1890, w=240, h=70)
    assert find_safe_reward_claim_button([paid50], h, w, strict_free_only=False) is None


def test_real_endless_riches_stops_at_dollar_paywall() -> None:
    img1_p = TRAIN_DIR / "Endless Rewards" / "Screenshot_20261202_210747_Backpack Brawl.png"
    img5_p = TRAIN_DIR / "Endless Rewards" / "Screenshot_20261202_210814_Backpack Brawl.png"
    if not img1_p.exists() or not img5_p.exists():
        return
    img1 = cv2.imread(str(img1_p))
    assert img1 is not None
    h, w = img1.shape[:2]
    # Node 1 top-left is bright green 'Free'; top-right is locked brown 'Claim!'
    boxes1 = [
        OcrBox(text="Free", score=0.99, x=int(w * 0.21), y=int(h * 0.425), w=int(w * 0.12), h=int(h * 0.03)),
        OcrBox(text="Claim!", score=0.99, x=int(w * 0.67), y=int(h * 0.425), w=int(w * 0.13), h=int(h * 0.03)),
    ]
    res1 = find_safe_endless_riches_button(boxes1, h, w, frame=img1)
    assert res1 is not None and res1[1] == "Free"

    # When only `$0.29` is active on top-left and lower nodes are locked brown, returns None!
    img5 = cv2.imread(str(img5_p))
    assert img5 is not None
    boxes_paid = [
        OcrBox(text="$0.29", score=0.99, x=int(w * 0.67), y=int(h * 0.425), w=int(w * 0.13), h=int(h * 0.03)),
        OcrBox(text="Claim!", score=0.99, x=int(w * 0.21), y=int(h * 0.640), w=int(w * 0.12), h=int(h * 0.03)),
        OcrBox(text="Free", score=0.99, x=int(w * 0.67), y=int(h * 0.640), w=int(w * 0.13), h=int(h * 0.03)),
    ]
    assert find_safe_endless_riches_button(boxes_paid, h, w, frame=img5) is None


def test_real_store_daily_deals_never_matches_dollars_or_gem_chests() -> None:
    img_p = TRAIN_DIR / "Limited Offers" / "Screenshot_20261202_204858_Backpack Brawl.png"
    if not img_p.exists():
        return
    img = cv2.imread(str(img_p))
    assert img is not None
    h, w = img.shape[:2]
    boxes = [
        OcrBox(text="Ad-Free", score=0.99, x=int(w * 0.48), y=int(h * 0.13), w=140, h=40),
        OcrBox(text="$1.79", score=0.99, x=int(w * 0.15), y=int(h * 0.43), w=120, h=50),
        OcrBox(text="$8.99", score=0.99, x=int(w * 0.45), y=int(h * 0.43), w=120, h=50),
        OcrBox(text="Daily Deals", score=0.99, x=int(w * 0.40), y=int(h * 0.50), w=280, h=50),
        OcrBox(text="3/3", score=0.99, x=int(w * 0.78), y=int(h * 0.51), w=90, h=45),
        OcrBox(text="150", score=0.99, x=int(w * 0.14), y=int(h * 0.73), w=110, h=45),
        OcrBox(text="450", score=0.99, x=int(w * 0.44), y=int(h * 0.73), w=110, h=45),
        OcrBox(text="Free Gift", score=0.99, x=int(w * 0.40), y=int(h * 0.86), w=220, h=45),
        OcrBox(text="250", score=0.99, x=int(w * 0.14), y=int(h * 0.90), w=110, h=45),
    ]
    deals, refresh, ad_free = find_safe_daily_deal_coin_buttons(boxes, h, w, frame=img)
    assert ad_free is True
    assert refresh is not None and refresh.text == "3/3"
    costs = [c for _, c in deals]
    assert 150 in costs and 450 in costs
    assert 250 not in costs  # Below Free Gift (Gem Chest) MUST be excluded!


def test_real_yule_advent_calendar_detects_glowing_days_only() -> None:
    img1_p = TRAIN_DIR / "Yule Seasonal Event" / "Screenshot_20261202_210401_Backpack Brawl.png"
    img2_p = TRAIN_DIR / "Yule Seasonal Event" / "Screenshot_20261202_210407_Backpack Brawl.png"
    if not img1_p.exists() or not img2_p.exists():
        return
    img1 = cv2.imread(str(img1_p))
    img2 = cv2.imread(str(img2_p))
    assert img1 is not None and img2 is not None
    h1, w1 = img1.shape[:2]
    boxes1 = [
        OcrBox(text="1", score=0.99, x=int(w1 * 0.14), y=int(h1 * 0.245), w=60, h=60),
        OcrBox(text="21", score=0.99, x=int(w1 * 0.36), y=int(h1 * 0.245), w=60, h=60),
        OcrBox(text="2", score=0.99, x=int(w1 * 0.81), y=int(h1 * 0.560), w=60, h=60),
        OcrBox(text="15", score=0.99, x=int(w1 * 0.59), y=int(h1 * 0.560), w=60, h=60),
    ]
    ready1 = [d for _, d in find_advent_glowing_tiles(img1, boxes1)]
    assert ready1 == [1, 2]

    # After claiming Days 1 & 2, unlit tiles (21, 15) must NOT trigger!
    h2, w2 = img2.shape[:2]
    boxes2 = [
        OcrBox(text="21", score=0.99, x=int(w2 * 0.36), y=int(h2 * 0.240), w=60, h=60),
        OcrBox(text="15", score=0.99, x=int(w2 * 0.59), y=int(h2 * 0.550), w=60, h=60),
    ]
    assert find_advent_glowing_tiles(img2, boxes2) == []


def test_merge_madness_expectimax_2048_solver_and_real_board_reader() -> None:
    import random

    rng = random.Random(42)
    board = [[0] * 4 for _ in range(4)]
    board[0][0] = 1
    board[1][2] = 1
    total_score = 0
    for _ in range(90):
        d = choose_best_swipe(board, depth=3)
        if d is None:
            break
        board, sc, changed = apply_move(board, d)
        assert changed
        total_score += sc
        empties = [(r, c) for r in range(4) for c in range(4) if board[r][c] == 0]
        if empties:
            r, c = rng.choice(empties)
            board[r][c] = 1 if rng.random() < 0.9 else 2
    assert total_score >= 400
    assert max(max(row) for row in board) >= 5  # Reached at least Tier 5 tile cleanly

    ev6_p = TRAIN_DIR / "Events" / "Screenshot_20261202_211253_Backpack Brawl.png"
    ev7_p = TRAIN_DIR / "Events" / "Screenshot_20261202_211255_Backpack Brawl.png"
    if ev6_p.exists() and ev7_p.exists():
        reader = MergeMadnessBoardReader()
        b6 = reader.read_board(cv2.imread(str(ev6_p)))
        b7 = reader.read_board(cv2.imread(str(ev7_p)))
        # Initial Merge Madness board has exactly 2 identical Tier-1 flowers; after 1 move it has 2 tiles (1 merged Tier-2 + 1 Tier-1).
        nonzeros6 = [v for row in b6 for v in row if v > 0]
        nonzeros7 = [v for row in b7 for v in row if v > 0]
        assert len(nonzeros6) == 2 and nonzeros6[0] == nonzeros6[1]
        assert len(nonzeros7) == 2


def test_daily_revenue_ledger_persistence_and_orchestrator_cooldowns(tmp_path: Path) -> None:
    import time

    ledger_p = tmp_path / "daily_revenue_state.json"
    now = time.time()
    st = DailyRevenueState()
    st.record_surface_run("chests", claims=2, coins_delta=86602, cooldown_s=10800.0, now_ts=now)
    st.save(ledger_p)

    loaded = DailyRevenueState.load(ledger_p)
    assert loaded.coins_earned_today == 86602
    assert loaded.is_surface_due("chests", default_cooldown_s=1800.0, now_ts=now + 1000.0) is False
    assert loaded.is_surface_due("chests", default_cooldown_s=1800.0, now_ts=now + 11000.0) is True
    assert loaded.is_surface_due("chests", default_cooldown_s=1800.0, has_red_badge=True, now_ts=now + 200.0) is True

    # Orchestrator skips cleanly when mid-match 'Continue' is shown (unless allow_during_continue=True)
    home = np.full((1600, 720, 3), (30, 30, 30), dtype=np.uint8)
    ctrl = MagicMock()
    rec = MagicMock()
    rec.ocr_fn.detect_boxes.return_value = [OcrBox(text="Continue", score=0.99, x=260, y=1020, w=200, h=80)]
    rep, _, _ = collect_daily_revenue(
        ctrl,
        rec,
        home,
        config=DailyRevenueConfig(settle_delay_s=0.0, ledger_path=ledger_p),
    )
    assert rep.skipped_reason == "active_match_continue"
    ctrl.click.assert_not_called()


def test_daily_reward_rules_60_trophies_5_ladders_pre_reset_and_gift_timers(tmp_path: Path) -> None:
    """Verify all 4 reward-collection rules: >=60 trophies, <1h reset + >=1 ladder, 5 ladders, and 1h/4h/3h gifts."""
    from datetime import UTC, datetime

    from backpack_brawl_bot.automation.revenue_ledger import (
        parse_daily_reset_remaining_seconds,
        seconds_until_utc_midnight,
    )

    today_utc = datetime.now(UTC).date()
    today_key = today_utc.strftime("%Y-%m-%d")
    # Fixed time-of-day on today's UTC date: 18:00:00 UTC (6 hours before UTC midnight).
    base_ts = datetime(today_utc.year, today_utc.month, today_utc.day, 18, 0, 0, tzinfo=UTC).timestamp()
    st = DailyRevenueState(day_key=today_key)
    # Seed all 3 timed gifts as recently collected so full-sweep rules are tested in isolation.
    for key in ("store_free_gifts", "seasonal_chest", "free_event_ticket"):
        st.record_surface_run(key, claims=1, default_cooldown_s=3600.0, now_ts=base_ts)

    # 1. Main rule: >= 60 trophies earned today -> full sweep ('trophies_60'), then pauses until next +60.
    for _ in range(3):
        st.record_ranked_ladder(15, now_ts=base_ts + 60)  # 45 trophies, 3 ladders
    full_r, timers = st.evaluate_collection_triggers(now_ts=base_ts + 120)
    assert full_r is None and timers == []

    st.record_ranked_ladder(15, now_ts=base_ts + 180)  # 60 trophies, 4 ladders -> triggers!
    full_r, _ = st.evaluate_collection_triggers(now_ts=base_ts + 200)
    assert full_r == "trophies_60"

    st.record_full_sweep(now_ts=base_ts + 210)
    full_r, _ = st.evaluate_collection_triggers(now_ts=base_ts + 220)
    assert full_r is None
    st.record_ranked_ladder(59, now_ts=base_ts + 230)  # 119 total (+59 since last) -> not yet
    assert st.evaluate_collection_triggers(now_ts=base_ts + 240)[0] is None
    st.record_ranked_ladder(1, now_ts=base_ts + 250)  # 120 total (+60 since last) -> triggers again!
    assert st.evaluate_collection_triggers(now_ts=base_ts + 260)[0] == "trophies_60"
    st.record_full_sweep(now_ts=base_ts + 270)

    # 2. Addendum 2: 5 ranked ladders completed -> full sweep ('ladders_5'), even if < 60 trophies.
    for _ in range(4):
        st.record_ranked_ladder(5, now_ts=base_ts + 300)
    assert st.evaluate_collection_triggers(now_ts=base_ts + 310)[0] is None
    st.record_ranked_ladder(5, now_ts=base_ts + 320)  # 5th ladder -> triggers!
    assert st.evaluate_collection_triggers(now_ts=base_ts + 330)[0] == "ladders_5"
    st.record_full_sweep(now_ts=base_ts + 340)
    assert st.ladders_since_last_full_sweep == 0

    # 3. Addendum 1: < 1h until daily reset AND >= 1 ranked ladder since last full sweep -> 'pre_reset_1h'.
    pre_reset_ts = datetime(today_utc.year, today_utc.month, today_utc.day, 23, 15, 0, tzinfo=UTC).timestamp()  # 45m left
    assert seconds_until_utc_midnight(pre_reset_ts) == 2700.0
    # 0 ladders since last full sweep -> MUST NOT trigger.
    assert st.evaluate_collection_triggers(now_ts=pre_reset_ts)[0] is None
    # 1 ladder completed -> triggers!
    st.record_ranked_ladder(8, now_ts=pre_reset_ts + 10)
    assert st.evaluate_collection_triggers(now_ts=pre_reset_ts + 20)[0] == "pre_reset_1h"
    # Live Home OCR 'Resets in 42m 10s' overrides fallback; 'Resets in 0s' does NOT false-trigger!
    boxes_42m = [OcrBox(text="Resets in 42m 10s", score=0.99, x=240, y=1350, w=260, h=40)]
    boxes_0s = [OcrBox(text="Resets in 0s", score=0.99, x=240, y=1350, w=200, h=40)]
    assert parse_daily_reset_remaining_seconds(boxes_42m, 2400) == 42 * 60 + 10
    assert st.evaluate_collection_triggers(reset_remaining_s=2530.0, now_ts=base_ts + 400)[0] == "pre_reset_1h"
    assert st.evaluate_collection_triggers(reset_remaining_s=0.0, now_ts=base_ts + 400)[0] is None
    assert parse_daily_reset_remaining_seconds(boxes_0s, 2400) == 0.0

    # 4. Addendum 3: Store Free Gifts (1h), Free Event Ticket (3h), Free Seasonal Chest (4h).
    st_t = DailyRevenueState(day_key=today_key)
    for key in ("store_free_gifts", "seasonal_chest", "free_event_ticket"):
        st_t.record_surface_run(key, claims=1, default_cooldown_s=3600.0, now_ts=base_ts)
    assert st_t.evaluate_collection_triggers(now_ts=base_ts + 3599.0)[1] == []
    assert st_t.evaluate_collection_triggers(now_ts=base_ts + 3600.0)[1] == ["store_free_gifts"]
    assert st_t.evaluate_collection_triggers(now_ts=base_ts + 10800.0)[1] == [
        "store_free_gifts",
        "free_event_ticket",
    ]
    assert st_t.evaluate_collection_triggers(now_ts=base_ts + 14400.0)[1] == [
        "store_free_gifts",
        "seasonal_chest",
        "free_event_ticket",
    ]

    # Persistence round-trip preserves trophy & ladder counters.
    p = tmp_path / "daily_revenue_state.json"
    st.save(p)
    loaded = DailyRevenueState.load(p)
    assert loaded.trophies_earned_today == st.trophies_earned_today
    assert loaded.trophies_at_last_full_sweep == st.trophies_at_last_full_sweep
    assert loaded.ladders_since_last_full_sweep == st.ladders_since_last_full_sweep


def test_collect_daily_revenue_runs_full_sweep_on_60_trophies_and_resets_counters(tmp_path: Path) -> None:
    """End-to-end check: hitting 60 trophies triggers force_all sweep and updates ledger milestones."""
    ledger_p = tmp_path / "daily_revenue_state.json"
    st = DailyRevenueState()
    st.record_ranked_ladder(60)
    st.save(ledger_p)

    home = np.full((1600, 720, 3), (30, 30, 30), dtype=np.uint8)
    ctrl = MagicMock()
    ctrl.screencap.return_value = home
    rec = MagicMock()
    rec.ocr_fn.detect_boxes.return_value = [OcrBox(text="Play", score=0.99, x=260, y=1020, w=200, h=80)]

    rep, _, updated = collect_daily_revenue(
        ctrl,
        rec,
        home,
        config=DailyRevenueConfig(settle_delay_s=0.0, ledger_path=ledger_p),
    )
    assert rep.trigger_reason == "trophies_60"
    assert len(rep.surfaces_run) == 10
    assert updated.trophies_at_last_full_sweep == 60
    assert updated.ladders_since_last_full_sweep == 0


def test_play_area_geometry_1080x2400_unchanged_and_1752x2800_inside_play_area() -> None:
    """Verify height-locked 9:20 viewport mapping preserves 1080x2400 identically and keeps 1752x2800 off wood borders."""
    from backpack_brawl_bot.automation.daily_revenue import (
        _HOME_BADGE_ROIS_BASE,
        _HOME_COORDS_BASE,
        _home_xy,
    )
    from backpack_brawl_bot.automation.rewards import (
        _BATTLE_TAB_FRAC,
        _MODAL_BACK_BOTTOM_LEFT_FRAC,
        _MODAL_BACK_FRAC,
        _MODAL_CARD_CLOSE_FRAC,
        _MODAL_CLOSE_RIGHT_FRAC,
        HOME_REWARD_PAGES,
        _play_area_bounds,
        _play_area_roi,
        _play_area_x,
        _play_area_xy,
    )

    # 9:20 emulator (1080x2400) and 720x1600 must remain bit-for-bit identical to raw fw * x_frac.
    assert _play_area_bounds(1080, 2400) == (0, 1080)
    assert _play_area_bounds(720, 1600) == (0, 720)
    for name, (xf, yf) in _HOME_COORDS_BASE.items():
        assert _home_xy(name, 1080, 2400, 0.0) == (int(1080 * xf), int(2400 * yf))
    for page in HOME_REWARD_PAGES:
        assert _play_area_xy(1080, 2400, *page.tap_frac) == (
            int(1080 * page.tap_frac[0]),
            int(2400 * page.tap_frac[1]),
        )
        assert _play_area_roi(1080, 2400, page.badge_roi) == (
            int(1080 * page.badge_roi[0]),
            int(2400 * page.badge_roi[1]),
            int(1080 * page.badge_roi[2]),
            int(2400 * page.badge_roi[3]),
        )

    # 16:10 Tab S8+ (1752x2800): centered 9:20 play area is x=246..1506 (play_w=1260), strictly inside 230..1522.
    assert _play_area_bounds(1752, 2800) == (246, 1260)
    for name in _HOME_COORDS_BASE:
        px, _py = _home_xy(name, 1752, 2800, 0.0)
        assert 230 <= px <= 1522, f"daily_revenue Home coord {name!r} landed on wood border: x={px}"
    for name, roi in _HOME_BADGE_ROIS_BASE.items():
        x0, _y0, x1, _y1 = _play_area_roi(1752, 2800, roi)
        assert 230 <= x0 < x1 <= 1522, f"daily_revenue badge ROI {name!r} landed on wood border: [{x0}, {x1}]"
    for page in HOME_REWARD_PAGES:
        px, _py = _play_area_xy(1752, 2800, *page.tap_frac)
        assert 230 <= px <= 1522, f"rewards Home page {page.name!r} landed on wood border: x={px}"
        x0, _y0, x1, _y1 = _play_area_roi(1752, 2800, page.badge_roi)
        assert 230 <= x0 < x1 <= 1522, f"rewards badge ROI {page.name!r} landed on wood border: [{x0}, {x1}]"

    # Spot-check measured live 1752x2800 Home icon anchors (Chests ~0.198, right icons ~0.803, Store ~0.211, Events ~0.789).
    assert abs(_home_xy("chests", 1752, 2800, 0.0)[0] / 1752 - 0.198) <= 0.015
    assert abs(_home_xy("quests", 1752, 2800, 0.0)[0] / 1752 - 0.803) <= 0.015
    assert abs(_home_xy("store", 1752, 2800, 0.0)[0] / 1752 - 0.211) <= 0.010
    assert abs(_home_xy("events", 1752, 2800, 0.0)[0] / 1752 - 0.789) <= 0.010

    # Auxiliary modal/sub-screen taps (Back, Close, Flower Market, Relic pickaxe, Chests tabs, Quests columns).
    aux_x_fracs = (
        _BATTLE_TAB_FRAC[0],
        _MODAL_BACK_BOTTOM_LEFT_FRAC[0],
        _MODAL_BACK_FRAC[0],
        _MODAL_CLOSE_RIGHT_FRAC[0],
        _MODAL_CARD_CLOSE_FRAC[0],
        0.075,  # Events bottom-left Back arrow
        0.94,  # Wild Garden Flower Market booth
        0.91,  # Relic Mining pickaxe button
        0.173,  # Chests leftmost shelf tab
        0.826,  # Chests rightmost shelf tab
        0.250,  # Quests col 1
        0.867,  # Quests col 5
    )
    for xf in aux_x_fracs:
        px = _play_area_x(1752, 2800, xf)
        assert 230 <= px <= 1522, f"Auxiliary x_frac={xf} landed on wood border: x={px}"


def test_1752x2800_badge_detection_uses_play_area_and_ignores_wood_borders() -> None:
    """On 1752x2800, red pixels on outer wood borders must not trigger badges, while play-area badges must."""
    from backpack_brawl_bot.automation.daily_revenue import _home_badge_present
    from backpack_brawl_bot.automation.rewards import (
        HOME_REWARD_PAGES,
        _play_area_roi,
        detect_home_reward_badges,
    )

    # 1. Paint red blobs strictly on the outer wood borders where old raw fw* ROIs looked (x~1680, x~100).
    wood_only = np.full((2800, 1752, 3), (35, 30, 28), dtype=np.uint8)
    cv2.circle(wood_only, (1680, int(2800 * 0.142)), 26, (20, 20, 240), -1)  # Old raw quests badge
    cv2.circle(wood_only, (1680, int(2800 * 0.927)), 26, (20, 20, 240), -1)  # Old raw events badge
    cv2.circle(wood_only, (120, int(2800 * 0.142)), 26, (20, 20, 240), -1)  # Left wood border
    assert detect_home_reward_badges(wood_only) == []
    for surface in ("chests", "quests", "store", "events"):
        assert _home_badge_present(wood_only, surface, 0.0) is False

    # 2. Paint red badges inside the centered 1752x2800 play-area ROIs -> both modules detect them.
    frame = np.full((2800, 1752, 3), (35, 30, 28), dtype=np.uint8)
    wanted = {"chests", "quests", "store_free", "events"}
    for page in HOME_REWARD_PAGES:
        if page.name in wanted:
            x0, y0, x1, y1 = _play_area_roi(1752, 2800, page.badge_roi)
            cv2.circle(frame, ((x0 + x1) // 2, (y0 + y1) // 2), 24, (20, 20, 240), -1)
    found = {p.name for p in detect_home_reward_badges(frame)}
    assert found == wanted
    for surface in ("chests", "quests", "store", "events"):
        assert _home_badge_present(frame, surface, 0.0) is True


def test_1752x2800_sweeps_and_event_ticket_guard_stay_inside_play_area(tmp_path: Path) -> None:
    """End-to-end 1752x2800 check: Home sweeps, modal returns, and Free Ticket left-column filter stay in play area."""
    from backpack_brawl_bot.automation.daily_revenue import _sweep_events
    from backpack_brawl_bot.automation.rewards import (
        HOME_REWARD_PAGES,
        _play_area_roi,
        _play_area_x,
        _return_to_home_screen,
        collect_home_rewards,
    )

    # 1. collect_daily_revenue on 1752x2800: every click lands in x=230..1522.
    ledger_p = tmp_path / "daily_revenue_state.json"
    st = DailyRevenueState()
    st.record_ranked_ladder(60)
    st.save(ledger_p)
    home = np.full((2800, 1752, 3), (30, 30, 30), dtype=np.uint8)
    ctrl = MagicMock()
    ctrl.screencap.return_value = home
    rec = MagicMock()
    rec.ocr_fn.detect_boxes.return_value = [OcrBox(text="Play", score=0.99, x=760, y=1800, w=220, h=100)]

    rep, _, _ = collect_daily_revenue(
        ctrl,
        rec,
        home,
        config=DailyRevenueConfig(settle_delay_s=0.0, ledger_path=ledger_p),
    )
    assert len(rep.surfaces_run) == 10
    assert ctrl.click.call_count >= 10
    for call in ctrl.click.call_args_list:
        tx, _ty = call.args
        assert 230 <= tx <= 1522, f"collect_daily_revenue tapped wood border on 1752x2800: x={tx}"

    # 2. collect_home_rewards + _return_to_home_screen fallback taps on 1752x2800: every click lands in x=230..1522.
    badged_home = home.copy()
    for page in HOME_REWARD_PAGES:
        if page.name in ("chests", "quests"):
            x0, y0, x1, y1 = _play_area_roi(1752, 2800, page.badge_roi)
            cv2.circle(badged_home, ((x0 + x1) // 2, (y0 + y1) // 2), 24, (20, 20, 240), -1)
    ctrl_r = MagicMock()
    ctrl_r.screencap.return_value = home
    rec_r = MagicMock()
    rec_r.ocr_fn.detect_boxes.return_value = [OcrBox(text="Play", score=0.99, x=760, y=1800, w=220, h=100)]
    res_r, _ = collect_home_rewards(ctrl_r, rec_r, badged_home, settle_delay_s=0.0)
    assert res_r.pages_checked == ["chests", "quests"]
    for call in ctrl_r.click.call_args_list:
        tx, _ty = call.args
        assert 230 <= tx <= 1522, f"collect_home_rewards tapped wood border on 1752x2800: x={tx}"

    ctrl_back = MagicMock()
    ctrl_back.screencap.return_value = home
    _return_to_home_screen(
        ctrl_back,
        lambda _img: [OcrBox(text="Chests", score=0.99, x=760, y=420, w=200, h=60)],
        home,
        nav_kind="modal",
        settle_delay_s=0.0,
    )
    assert ctrl_back.click.call_count == 5
    for call in ctrl_back.click.call_args_list:
        tx, _ty = call.args
        assert 230 <= tx <= 1522, f"_return_to_home_screen tapped wood border on 1752x2800: x={tx}"

    # 3. Free Event Ticket left-column filter on 1752x2800:
    # A free Claim! at play-area x=0.30 sits at full-frame x=624 (0.356 > 0.35 raw!) -> MUST be accepted;
    # an 80-gem Claim/Buy in middle column at play-area x=0.50 (x=876) -> MUST still be rejected!
    green_frame = np.full((2800, 1752, 3), (40, 190, 40), dtype=np.uint8)
    free_x = _play_area_x(1752, 2800, 0.30)  # 624 px (0.356 of 1752)
    gem_x = _play_area_x(1752, 2800, 0.50)  # 876 px (middle paid column)
    assert free_x / 1752 > 0.35
    ev_ocr_seq = [
        [OcrBox(text="Spore Wars", score=0.99, x=760, y=900, w=240, h=70)],
        [OcrBox(text="Spore Wars", score=0.99, x=760, y=300, w=240, h=70)],
        [OcrBox(text="Spore Wars", score=0.99, x=760, y=300, w=240, h=70)],
        [
            OcrBox(text="Event Tickets", score=0.99, x=720, y=1050, w=300, h=60),
            OcrBox(text="Claim!", score=0.99, x=free_x - 60, y=1450, w=120, h=60),
            OcrBox(text="Claim!", score=0.99, x=gem_x - 60, y=1450, w=120, h=60),
        ],
        [OcrBox(text="Event Tickets", score=0.99, x=720, y=1050, w=300, h=60)],
        [OcrBox(text="Battle", score=0.99, x=800, y=2660, w=160, h=60)],
        [],
    ]
    idx = {"i": 0}

    def _ev_ocr(_img: np.ndarray) -> list[OcrBox]:
        out = ev_ocr_seq[min(idx["i"], len(ev_ocr_seq) - 1)]
        idx["i"] += 1
        return out

    ctrl_ev = MagicMock()
    ctrl_ev.screencap.return_value = green_frame
    ev_report = DailyRevenueReport()
    _sweep_events(
        ctrl_ev,
        _ev_ocr,
        green_frame,
        ev_report,
        DailyRevenueState(),
        DailyRevenueConfig(settle_delay_s=0.0, allow_merge_madness=False),
        deadline=9e9,
        ticket_only=True,
    )
    assert ev_report.event_tickets_claimed == 1
    # Verify the tapped Free Ticket coordinate was the left-column free button, never the middle gem column.
    tapped_xs = [c.args[0] for c in ctrl_ev.click.call_args_list]
    assert free_x in tapped_xs
    assert gem_x not in tapped_xs
    for tx in tapped_xs:
        assert 230 <= tx <= 1522, f"_sweep_events tapped wood border on 1752x2800: x={tx}"
