"""Unit and real-training-image tests for Daily Revenue Engine, Ledger, 2048 Solver, and Ladder Scheduler."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np

from backpack_brawl_bot.automation.daily_revenue import (
    DailyRevenueConfig,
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
