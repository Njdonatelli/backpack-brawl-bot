"""Regression tests for:
1. Exact hypergeometric Relic reroll EV (`relic_reroll_ev`) + fail-closed 6g coin-badge verification.
2. Post-loss Eye peek & Opponent Fight Statistics capture disabled by default (opt-in env vars).
3. DINOv2 matching on the Relic/Unique modal eliminating inspect taps when visually confident.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.runner import BotRunner
from backpack_brawl_bot.automation.shop_ops import (
    _detect_and_verify_relic_reroll_button,
    _verify_relic_reroll_button,
)
from backpack_brawl_bot.models import GameState, GridState, ScreenState, load_full_catalog
from backpack_brawl_bot.solver.hero_strategy import (
    build_relic_unique_score_text,
    get_hero_relic_pool_scores,
    relic_reroll_ev,
    score_hero_relic_or_unique,
)
from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker
from backpack_brawl_bot.vision.battle_log import capture_and_assess_battle_log
from backpack_brawl_bot.vision.calibration import load_calibration
from backpack_brawl_bot.vision.dinov2_item_matcher import Dinov2ItemMatcher
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.recognizer import BoardRecognizer
from backpack_brawl_bot.vision.templates import TemplateLibrary


def _make_active_6g_reroll_frame(
    *,
    fh: int = 1600,
    fw: int = 720,
    btn_x: int = 240,
    btn_y: int = 680,
    btn_w: int = 220,
    btn_h: int = 60,
    with_gold_coin: bool = True,
    with_gem_icon: bool = False,
    grey_button: bool = False,
) -> np.ndarray:
    """Build a synthetic matte-brown modal frame with a styled Reroll button."""
    frame = np.full((fh, fw, 3), (48, 52, 65), dtype=np.uint8)
    btn_bgr = (120, 120, 120) if grey_button else (55, 165, 65)  # grey vs active green
    frame[btn_y : btn_y + btn_h, btn_x : btn_x + btn_w] = btn_bgr
    if with_gold_coin:
        # Warm gold-yellow coin circle (BGR ~ (25, 215, 245) -> HSV H~26, S~230, V~245).
        cv2.circle(frame, (btn_x + btn_w - 64, btn_y + btn_h // 2), 16, (25, 215, 245), -1)
    if with_gem_icon:
        # Bright blue/purple gem diamond (BGR ~ (240, 130, 60) -> HSV H~108, S~191, V~240).
        cv2.circle(frame, (btn_x + btn_w - 64, btn_y + btn_h // 2), 16, (240, 130, 60), -1)
    return frame


# ---------------------------------------------------------------------------
# 1. Exact hypergeometric relic_reroll_ev()
# ---------------------------------------------------------------------------


def test_relic_reroll_ev_exact_hypergeometric_math_matches_brute_force() -> None:
    """`relic_reroll_ev` must match brute-force subset enumeration including ties and boundaries."""
    pools = [
        ([1.0, 2.0, 3.0, 4.0, 5.0], 2, 3.0),
        ([-5.0, 0.0, 5.0, 5.0, 10.0, 12.0, 15.0], 4, 5.0),
        ([6.0, 6.0, 6.0, 6.0, 6.0], 4, 6.0),
        ([10.0, 12.0, 14.0, 16.0], 4, 2.0),
        ([2.0, 8.0, 14.0], 1, 5.0),
    ]
    for pool, k, cur in pools:
        combos = list(itertools.combinations(pool, k))
        exact_p = sum(1 for c in combos if max(c) > cur) / len(combos)
        exact_emax = sum(max(c) for c in combos) / len(combos)
        ev = relic_reroll_ev(
            "ronan",
            cur,
            pool_scores=pool,
            draw_size=k,
            reroll_cost_gold=0,
        )
        assert ev.pool_size == len(pool)
        assert ev.draw_size == k
        assert abs(ev.p_better - round(exact_p, 4)) <= 1e-4
        assert abs(ev.expected_max - round(exact_emax, 2)) <= 0.01
        assert abs(ev.expected_gain - round(exact_emax - cur, 2)) <= 0.01

    # Empty / degenerate pool fails closed.
    ev_empty = relic_reroll_ev("ronan", 0.0, pool_scores=[], draw_size=4, reroll_cost_gold=6, gold_available=20)
    assert ev_empty.pool_size == 0
    assert ev_empty.p_better == 0.0
    assert ev_empty.should_reroll is False

    # draw_size larger than pool clamps cleanly to pool size.
    ev_clamp = relic_reroll_ev("ronan", 1.0, pool_scores=[5.0, 10.0], draw_size=4, reroll_cost_gold=0)
    assert ev_clamp.draw_size == 2
    assert ev_clamp.p_better == 1.0
    assert ev_clamp.expected_max == 10.0


def test_relic_reroll_ev_excludes_offered_relics_and_gates_gold() -> None:
    """Real hero pool excludes already-offered Relics and fails closed on missing/insufficient gold."""
    full_pool = get_hero_relic_pool_scores("ronan")
    assert len(full_pool) >= 30

    offered = ["Sniper's Monocle", "Spinegrowth Signet", "gambler_s_dice", "Cursed Idol"]
    ev_bad = relic_reroll_ev(
        "ronan",
        current_best_score=-2.0,
        offered_relic_ids=offered,
        reroll_cost_gold=6,
        gold_available=14,
    )
    assert ev_bad.pool_size == len(full_pool) - 4
    assert ev_bad.p_better >= 0.90
    assert ev_bad.net_ev > 0.0
    assert ev_bad.should_reroll is True

    # Fail closed when gold is unknown or below cost + reserve (6 + 4 = 10).
    assert (
        relic_reroll_ev(
            "ronan", -2.0, offered_relic_ids=offered, reroll_cost_gold=6, gold_available=None
        ).should_reroll
        is False
    )
    assert (
        relic_reroll_ev(
            "ronan", -2.0, offered_relic_ids=offered, reroll_cost_gold=6, gold_available=9
        ).should_reroll
        is False
    )

    # Already holding a top-tier Relic -> negative expected gain -> do NOT reroll!
    ev_strong = relic_reroll_ev(
        "ronan",
        current_best_score=18.0,
        offered_relic_ids=offered,
        reroll_cost_gold=6,
        gold_available=25,
    )
    assert ev_strong.expected_gain < 0.0
    assert ev_strong.should_reroll is False


# ---------------------------------------------------------------------------
# 2. Fail-closed 6g coin-badge verification (zero-gem safe)
# ---------------------------------------------------------------------------


def test_verify_relic_reroll_button_zero_gem_guards() -> None:
    """Paid Relic reroll requires exact `6` + live gold coin blob and hard-blocks gems/blank/grey."""
    btn_sep = OcrBox(text="Reroll", score=0.98, x=260, y=694, w=110, h=32)
    six_box = OcrBox(text="6", score=0.97, x=415, y=694, w=24, h=32)
    btn_combined = OcrBox(text="Reroll 6", score=0.98, x=260, y=694, w=180, h=32)

    gold_frame = _make_active_6g_reroll_frame(with_gold_coin=True)
    ok_sep, cost_sep, rsn_sep = _verify_relic_reroll_button(gold_frame, [btn_sep, six_box], btn_sep)
    assert ok_sep is True and cost_sep == 6 and rsn_sep == "verified_6g_coin_badge"

    ok_comb, cost_comb, _ = _verify_relic_reroll_button(gold_frame, [btn_combined], btn_combined)
    assert ok_comb is True and cost_comb == 6

    # Hard-veto blue/purple Gem icon even with exact "6" text!
    gem_frame = _make_active_6g_reroll_frame(with_gold_coin=False, with_gem_icon=True)
    ok_gem, cost_gem, rsn_gem = _verify_relic_reroll_button(gem_frame, [btn_sep, six_box], btn_sep)
    assert ok_gem is False and cost_gem == 0 and "gem" in rsn_gem

    # Hard-veto Gem icon EVEN IF gold pixels are also painted elsewhere on the button.
    both_frame = _make_active_6g_reroll_frame(with_gold_coin=True, with_gem_icon=False)
    cv2.circle(both_frame, (265, 710), 14, (240, 130, 60), -1)
    ok_both, _, rsn_both = _verify_relic_reroll_button(both_frame, [btn_sep, six_box], btn_sep)
    assert ok_both is False and "gem" in rsn_both

    # Fail closed on blank frame, None frame, no coin icon, or greyed-out button.
    blank = np.zeros((1600, 720, 3), dtype=np.uint8)
    assert _verify_relic_reroll_button(blank, [btn_sep, six_box], btn_sep)[0] is False
    assert _verify_relic_reroll_button(None, [btn_sep, six_box], btn_sep)[0] is False
    no_coin = _make_active_6g_reroll_frame(with_gold_coin=False)
    assert _verify_relic_reroll_button(no_coin, [btn_sep, six_box], btn_sep)[0] is False
    grey = _make_active_6g_reroll_frame(with_gold_coin=True, grey_button=True)
    # Remove saturated gold tint so button is truly greyed out (disabled).
    grey_desat = cv2.cvtColor(cv2.cvtColor(grey, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert _verify_relic_reroll_button(grey_desat, [btn_sep, six_box], btn_sep)[0] is False

    # Reject non-6 prices and forbidden currency/ad labels.
    ten_box = OcrBox(text="10", score=0.98, x=415, y=694, w=34, h=32)
    assert _verify_relic_reroll_button(gold_frame, [btn_sep, ten_box], btn_sep)[0] is False
    usd_box = OcrBox(text="$0.99", score=0.98, x=415, y=694, w=60, h=32)
    assert _verify_relic_reroll_button(gold_frame, [btn_sep, usd_box], btn_sep)[0] is False
    ad_box = OcrBox(text="Watch Ad", score=0.98, x=390, y=694, w=90, h=32)
    assert _verify_relic_reroll_button(gold_frame, [btn_sep, ad_box], btn_sep)[0] is False

    # Explicit word-boundary "Free Reroll" passes (cost=0), split "Reroll"+"Free" passes,
    # "Free Reroll" + competing numeric price ("10") rejected, and "Freeze Reroll" rejected.
    free_btn = OcrBox(text="Free Reroll", score=0.98, x=260, y=694, w=180, h=32)
    ok_free, cost_free, _ = _verify_relic_reroll_button(no_coin, [free_btn], free_btn)
    assert ok_free is True and cost_free == 0
    assert _verify_relic_reroll_button(gem_frame, [free_btn], free_btn)[0] is False
    free_sep = OcrBox(text="Free", score=0.98, x=385, y=694, w=70, h=32)
    ok_fsep, cost_fsep, _ = _verify_relic_reroll_button(no_coin, [btn_sep, free_sep], btn_sep)
    assert ok_fsep is True and cost_fsep == 0
    assert _verify_relic_reroll_button(no_coin, [free_btn, ten_box], free_btn)[0] is False
    freeze_btn = OcrBox(text="Freeze Reroll", score=0.98, x=260, y=694, w=180, h=32)
    assert _verify_relic_reroll_button(no_coin, [freeze_btn], freeze_btn)[0] is False


def test_detect_and_verify_live_icon_6g_relic_reroll_and_zero_gem_veto() -> None:
    """Top-right textless golden 6g Relic reroll icon button is verified cleanly and vetoes gems."""
    cal = load_calibration()
    fh, fw = 1200, 540
    # Synthetic matte-brown Relic card with top-right golden square recycle button + gold "6" coin.
    frame = np.full((fh, fw, 3), (48, 52, 65), dtype=np.uint8)
    # Golden square button at x=[465..528], y=[218..280]
    frame[218:280, 465:528] = (25, 195, 245)  # HSV H~22, S~229, V~245
    # White circular recycle arrows inside the golden button
    cv2.circle(frame, (496, 248), 16, (250, 250, 250), 4)
    # Gold coin badge at bottom-right corner (518, 274)
    cv2.circle(frame, (518, 274), 14, (40, 190, 235), -1)

    header = OcrBox(text="Choose a Relic", score=0.99, x=89, y=216, w=163, h=27)
    six_local = OcrBox(text="6", score=0.99, x=509, y=263, w=19, h=21)

    def _roi_ocr_six(_img: np.ndarray, offset_xy: tuple[int, int] = (0, 0)) -> list[OcrBox]:
        del offset_xy
        return [six_local]

    ok, cost, reason, xy = _detect_and_verify_relic_reroll_button(
        frame, [header], _roi_ocr_six, cal=cal
    )
    assert ok is True and cost == 6 and reason == "verified_6g_icon_badge"
    assert xy is not None and 465 <= xy[0] <= 532 and 218 <= xy[1] <= 286

    # Painting a blue/purple Gem icon onto the coin badge MUST hard-veto!
    gem_icon_frame = frame.copy()
    cv2.circle(gem_icon_frame, (518, 274), 14, (240, 130, 60), -1)
    ok_g, cost_g, rsn_g, xy_g = _detect_and_verify_relic_reroll_button(
        gem_icon_frame, [header], _roi_ocr_six, cal=cal
    )
    assert ok_g is False and cost_g == 0 and "gem" in rsn_g and xy_g is None

    # Non-6 digit ("10") or greyed-out disabled button MUST fail closed!
    def _roi_ocr_ten(_img: np.ndarray, offset_xy: tuple[int, int] = (0, 0)) -> list[OcrBox]:
        del offset_xy
        return [OcrBox(text="10", score=0.99, x=505, y=263, w=24, h=21)]

    assert _detect_and_verify_relic_reroll_button(frame, [header], _roi_ocr_ten, cal=cal)[0] is False
    grey = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert _detect_and_verify_relic_reroll_button(grey, [header], _roi_ocr_six, cal=cal)[0] is False

    # Multiple "reroll" boxes in top_boxes: a description above the real button must not shadow it!
    gold_text_frame = _make_active_6g_reroll_frame(with_gold_coin=True)
    desc_box = OcrBox(text="Gain luck on reroll", score=0.95, x=120, y=360, w=240, h=28)
    real_btn = OcrBox(text="Reroll", score=0.98, x=260, y=694, w=110, h=32)
    real_six = OcrBox(text="6", score=0.98, x=415, y=694, w=24, h=32)
    ok_m, cost_m, _, xy_m = _detect_and_verify_relic_reroll_button(
        gold_text_frame, [desc_box, real_btn, real_six], lambda _i, **_k: [], cal=cal
    )
    assert ok_m is True and cost_m == 6 and xy_m == (int(real_btn.cx), int(real_btn.cy))


def test_detect_and_verify_real_live_relic_modal_screenshot_if_present() -> None:
    """Regression against real live Relic modal capture: detects the 6g icon button cleanly."""
    sample = Path("runs/campaign_buzz_a1_20261207_043324/buzz_m1_mid_shop.jpg")
    if not sample.exists():
        pytest.skip("Optional local campaign screenshot not present")
    from backpack_brawl_bot.vision.ocr import build_default_ocr

    img = cv2.imread(str(sample))
    assert img is not None
    ocr = build_default_ocr()
    fh = int(img.shape[0])
    top_boxes = ocr.detect_boxes(img[: int(fh * 0.55), :])
    ok, cost, reason, xy = _detect_and_verify_relic_reroll_button(
        img, top_boxes, ocr.detect_boxes, cal=load_calibration()
    )
    assert ok is True and cost == 6 and reason == "verified_6g_icon_badge"
    assert xy is not None and 460 <= xy[0] <= 535 and 215 <= xy[1] <= 290


def test_handle_preturn_relic_executes_verified_6g_reroll_once_and_picks_better_set() -> None:
    """With 4 bad Relics + verified 6g coin Reroll + enough gold, bot rerolls once and picks from set 2."""
    cal = load_calibration()
    catalog = load_full_catalog()
    gold_frame = _make_active_6g_reroll_frame(with_gold_coin=True)
    # Paint 4 bright sprite markers so _detect_reward_modal_slots_x stays deterministic via static defaults.
    reroll_btn = OcrBox(text="Reroll", score=0.98, x=260, y=694, w=110, h=32)
    six_box = OcrBox(text="6", score=0.97, x=415, y=694, w=24, h=32)
    header_with_rr = [
        OcrBox(text="Choose a Relic", score=0.99, x=180, y=320, w=260, h=40),
        reroll_btn,
        six_box,
    ]
    ocr_plan = [
        header_with_rr,  # initial top header scan
        header_with_rr,  # fresh reroll scan (after DINOv2 identifies all 4 weak relics with 0 taps!)
        [OcrBox(text="Choose a Relic", score=0.99, x=180, y=320, w=260, h=40)],  # post-reroll header
        [OcrBox(text="Shop", score=0.99, x=300, y=120, w=100, h=30)],  # post-drag confirmation
    ]

    class _SeqOcr:
        def __init__(self) -> None:
            self.idx = 0

        def __call__(self, _img: np.ndarray) -> str:
            return ""

        def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
            res = ocr_plan[min(self.idx, len(ocr_plan) - 1)]
            self.idx += 1
            return res

    class _StubModalDino:
        def __init__(self) -> None:
            self.calls = 0

        def identify_reward_modal_slots(
            self, frame: np.ndarray, slot_xs: Any, **kwargs: Any
        ) -> dict[float, tuple[str, float]]:
            del frame, kwargs
            self.calls += 1
            xs = list(slot_xs)
            if self.calls == 1:
                # Set 1: 4 terrible/trap Relics for Ronan!
                ids = ["cursed_idol", "arcane_crystal", "plaguebringer_s_pendant", "eternal_heart"]
            else:
                # Set 2: Spinegrowth Signet at slot #2!
                ids = ["cursed_idol", "spinegrowth_signet", "blood_moon_berry", "fortress_ring"]
            return {float(xf): (iid, 0.92) for xf, iid in zip(xs, ids, strict=False)}

    ctrl = DryRunController(frames=[gold_frame] * 8, resolution=(720, 1600))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_SeqOcr())
    tracker = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    act = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.0,
        hero="ronan",
        tracker=tracker,
    )
    act._settle_delay_s = 0.01
    act._dinov2_matcher = _StubModalDino()  # type: ignore[assignment]
    act._sleep = lambda _s: None  # type: ignore[method-assign]

    state = GameState(
        screen=ScreenState.SHOP,
        round_num=4,
        gold=15,
        grid=GridState(rows=6, cols=9, unlocked_mask=[[True] * 9 for _ in range(6)]),
    )
    ops: list[dict[str, Any]] = []
    _fr, new_state, _wb = act._handle_preturn_relic_or_boon(
        gold_frame, state, cal.scale_to(1600, 720), 1, ops, lambda _r, _f: state
    )
    del _fr, _wb

    reroll_ops = [op for op in ops if op.get("kind") == "reroll_relic"]
    assert len(reroll_ops) == 1
    assert reroll_ops[0]["cost_gold"] == 6
    assert reroll_ops[0]["p_better"] >= 0.90
    assert reroll_ops[0]["net_ev"] > 0.0
    # Exactly 1 click (the 6g Reroll button!) and ZERO tooltip inspect clicks!
    clicks = [g for g in ctrl.gesture_log if g["op"] == "click"]
    assert len(clicks) == 1
    assert abs(clicks[0]["x"] - int(reroll_btn.cx)) <= 2
    assert abs(clicks[0]["y"] - int(reroll_btn.cy)) <= 2
    # Must pick Spinegrowth Signet from Set 2!
    choose_ops = [op for op in ops if op.get("kind") == "choose_relic"]
    assert len(choose_ops) == 1
    assert choose_ops[0]["relic_name"] == "Spinegrowth Signet"
    assert new_state.gold == 15  # refreshed by recognize_fn stub after modal closed


# ---------------------------------------------------------------------------
# 3. Post-loss Eye & Opponent capture disabled by default
# ---------------------------------------------------------------------------


def test_runner_disables_post_loss_eye_and_opponent_capture_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runner must disable Eye peek (settle_s=0, peek_board=False) & Opponent capture by default, with env opt-in."""
    monkeypatch.delenv("BBB_END_BOARD_EYE", raising=False)
    monkeypatch.delenv("BBB_CAPTURE_OPPONENT", raising=False)

    cal = load_calibration()
    catalog = load_full_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    loss_boxes = [
        OcrBox(text="Defeat!", score=0.99, x=260, y=280, w=200, h=48),
        OcrBox(text="Next fight", score=0.99, x=250, y=1350, w=220, h=48),
    ]

    class _LossOcr:
        def __call__(self, _img: np.ndarray) -> str:
            return "Defeat! Next fight"

        def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
            return list(loss_boxes)

    class _LossRec(BoardRecognizer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.calls = 0

        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            self.calls += 1
            return (ScreenState.POST_BATTLE, 0.96) if self.calls == 1 else (ScreenState.UNKNOWN, 0.2)

    end_board_calls: list[dict[str, Any]] = []
    battle_log_calls: list[dict[str, Any]] = []

    def _spy_end_board(*args: Any, **kwargs: Any) -> tuple[np.ndarray, int, list[str]]:
        del args
        end_board_calls.append(dict(kwargs))
        return frame, 0, []

    def _spy_battle_log(*args: Any, **kwargs: Any) -> tuple[Any, int]:
        del args
        battle_log_calls.append(dict(kwargs))
        return None, 0

    monkeypatch.setattr("backpack_brawl_bot.automation.runner.capture_settled_end_board", _spy_end_board)
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.capture_and_assess_battle_log", _spy_battle_log)
    monkeypatch.setattr("backpack_brawl_bot.automation.runner.time.sleep", lambda _s: None)

    # 1. Default env: Eye peek & Opponent capture MUST both be disabled.
    runner1 = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=_LossRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_LossOcr()),
        runs_dir=tmp_path,
    )
    runner1.run_live(
        controller=DryRunController(frames=[frame] * 4, resolution=(720, 1600)),
        hero="ronan",
        max_matches=1,
        max_turns=2,
        max_idle_polls=1,
        poll_delay_s=0.01,
        collect_rewards=False,
        save_previews_dir=tmp_path / "previews1",
    )
    assert len(end_board_calls) == 1
    assert end_board_calls[0]["peek_board"] is False
    assert end_board_calls[0]["settle_s"] == 0.0
    assert len(battle_log_calls) == 1
    assert battle_log_calls[0]["capture_opponent"] is False
    assert battle_log_calls[0]["save_opponent"] is False

    # 2. Explicit opt-in via env vars restores both cleanly.
    end_board_calls.clear()
    battle_log_calls.clear()
    monkeypatch.setenv("BBB_END_BOARD_EYE", "1")
    monkeypatch.setenv("BBB_CAPTURE_OPPONENT", "1")
    runner2 = BotRunner(
        catalog=catalog,
        calibration=cal,
        recognizer=_LossRec(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_LossOcr()),
        runs_dir=tmp_path,
    )
    runner2.run_live(
        controller=DryRunController(frames=[frame] * 4, resolution=(720, 1600)),
        hero="ronan",
        max_matches=1,
        max_turns=2,
        max_idle_polls=1,
        poll_delay_s=0.01,
        collect_rewards=False,
        save_previews_dir=tmp_path / "previews2",
    )
    assert len(end_board_calls) == 1
    assert end_board_calls[0]["peek_board"] is True
    assert end_board_calls[0]["settle_s"] == 2.5
    assert len(battle_log_calls) == 1
    assert battle_log_calls[0]["capture_opponent"] is True
    assert battle_log_calls[0]["save_opponent"] is True


def test_capture_and_assess_battle_log_skips_opponent_tab_when_disabled() -> None:
    """capture_and_assess_battle_log(..., capture_opponent=False) uses 2 clicks (open + back) and opponent=None."""
    cal = load_calibration()
    catalog = load_full_catalog()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)
    player_boxes = [
        OcrBox(text="Fight statistics", score=0.99, x=220, y=50, w=260, h=40),
        OcrBox(text="Damage dealt: 161", score=0.99, x=140, y=320, w=200, h=28),
        OcrBox(text="Out of stamina: 5", score=0.99, x=140, y=420, w=200, h=28),
    ]

    class _PlayerOcr:
        def __call__(self, _img: np.ndarray) -> str:
            return ""

        def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
            return list(player_boxes)

    ctrl = DryRunController(frames=[frame, frame], resolution=(720, 1600))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_PlayerOcr())
    assessment, gestures = capture_and_assess_battle_log(
        ctrl, rec, frame, cal, outcome="LOSS", capture_opponent=False, settle_delay_s=0.0
    )
    assert assessment is not None
    assert assessment.opponent is None
    assert assessment.player.damage_dealt == 161
    assert assessment.primary_bottleneck == "stamina_starvation"
    assert gestures == 2


# ---------------------------------------------------------------------------
# 4. DINOv2 matching on Relic/Unique modal
# ---------------------------------------------------------------------------


def test_identify_reward_modal_slots_filters_rarity_hero_and_deduplicates() -> None:
    """identify_reward_modal_slots restricts to rot=0 Relics (cross-hero) or hero Uniques and deduplicates."""
    catalog = load_full_catalog()
    matcher = Dinov2ItemMatcher.__new__(Dinov2ItemMatcher)
    matcher._catalog = catalog
    # Gallery: 1) arctic_core (tink relic rot=0), 2) spinegrowth_signet (shared relic rot=0),
    #          3) arctic_core rot=90 (ignored!), 4) knight_s_blessing (ronan unique rot=0),
    #          5) dark_iron_anvil (dorf unique rot=0), 6) banana (common, ignored!).
    matcher._entries = [
        {"item_id": "arctic_core", "rotation": 0, "hero": "tink"},
        {"item_id": "spinegrowth_signet", "rotation": 0, "hero": "shared"},
        {"item_id": "arctic_core", "rotation": 90, "hero": "tink"},
        {"item_id": "knight_s_blessing", "rotation": 0, "hero": "ronan"},
        {"item_id": "dark_iron_anvil", "rotation": 0, "hero": "dorf"},
        {"item_id": "banana", "rotation": 0, "hero": "shared"},
    ]
    matcher._entry_item_ids = [str(e["item_id"]) for e in matcher._entries]
    matcher._entry_rots = [int(e["rotation"]) for e in matcher._entries]
    matcher._entry_heroes = np.array([str(e["hero"]) for e in matcher._entries])
    matcher._emb_matrix = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # arctic_core rot=0
            [0.0, 1.0, 0.0, 0.0],  # spinegrowth_signet rot=0
            [1.0, 0.0, 0.0, 0.0],  # arctic_core rot=90 (must be skipped!)
            [0.0, 0.0, 1.0, 0.0],  # knight_s_blessing (ronan unique)
            [0.0, 0.0, 0.99, 0.14],  # dark_iron_anvil (dorf unique - filtered out for ronan!)
            [1.0, 0.0, 0.0, 0.0],  # banana (common - must be skipped!)
        ],
        dtype=np.float32,
    )
    thumb = np.full((48, 48, 3), (80, 190, 230), dtype=np.uint8)
    mask = np.full((48, 48), 255, dtype=np.uint8)
    hsv_u = np.zeros(144, dtype=np.float32)
    hsv_u[0] = 1.0
    n_ent = len(matcher._entries)
    matcher._hsv_matrix = np.stack([hsv_u] * n_ent, axis=0)
    matcher._thumb_bgr = np.stack([thumb] * n_ent, axis=0)
    matcher._thumb_mask = np.stack([mask] * n_ent, axis=0)

    # Matte brown modal card with 2 distinct bright sprites at x=0.255 and x=0.588.
    fh, fw = 2400, 1080
    card = np.full((fh, fw, 3), (48, 52, 65), dtype=np.uint8)
    for xf in (0.255, 0.588):
        cx, cy = int(fw * xf), int(fh * 0.323)
        card[cy - 50 : cy + 50, cx - 50 : cx + 50] = (80, 190, 230)

    # 1. Relic modal for Ronan: matches Tink's arctic_core (cross-hero!) + spinegrowth_signet.
    matcher._embed_batch = lambda crops, **kw: np.array(  # type: ignore[method-assign]
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]][: len(crops)],
        dtype=np.float32,
    )
    hits_r = matcher.identify_reward_modal_slots(
        card, (0.255, 0.588), is_unique_modal=False, hero="ronan", score_threshold=0.55
    )
    assert hits_r[0.255][0] == "arctic_core"
    assert hits_r[0.588][0] == "spinegrowth_signet"

    # 2. Unique modal for Ronan: filters out Dorf's dark_iron_anvil so knight_s_blessing wins cleanly.
    matcher._embed_batch = lambda crops, **kw: np.array(  # type: ignore[method-assign]
        [[0.0, 0.0, 1.0, 0.0]] * len(crops),
        dtype=np.float32,
    )
    hits_u = matcher.identify_reward_modal_slots(
        card, (0.255,), is_unique_modal=True, hero="ronan", score_threshold=0.55
    )
    assert hits_u[0.255][0] == "knight_s_blessing"

    # 3. Duplicate guard: if two slots tie on the same item_id, both are dropped to fall back to tooltip!
    hits_dup = matcher.identify_reward_modal_slots(
        card, (0.255, 0.588), is_unique_modal=True, hero="ronan", score_threshold=0.55
    )
    assert hits_dup == {}

    # 4. Blank frame returns {} (never falsely matches).
    blank = np.zeros((fh, fw, 3), dtype=np.uint8)
    assert matcher.identify_reward_modal_slots(blank, (0.255, 0.588), is_unique_modal=False, hero="ronan") == {}


def test_handle_preturn_modal_dinov2_partial_match_taps_only_uncertain_slot() -> None:
    """When DINOv2 matches 3/4 Relic slots, only the 1 uncertain slot is tapped for tooltip OCR."""
    cal = load_calibration()
    catalog = load_full_catalog()
    frame = np.full((1600, 720, 3), 25, dtype=np.uint8)
    tip_frame = np.full((1600, 720, 3), 180, dtype=np.uint8)

    # OCR calls: 0) initial header, 1) tooltip for the 1 uncertain slot (#3), 2) fresh reroll scan, 3) post-drag Shop.
    ocr_plan = [
        [OcrBox(text="Choose a Relic", score=0.99, x=180, y=320, w=260, h=40)],
        [
            OcrBox(text="Sniper's Monocle", score=0.99, x=180, y=200, w=240, h=36),
            OcrBox(text="Relic Melee Weapon Crit Bleed", score=0.98, x=160, y=260, w=320, h=36),
        ],
        [OcrBox(text="Choose a Relic", score=0.99, x=180, y=320, w=260, h=40)],
        [OcrBox(text="Shop", score=0.99, x=300, y=120, w=100, h=30)],
    ]

    class _PartialOcr:
        def __init__(self) -> None:
            self.idx = 0

        def __call__(self, _img: np.ndarray) -> str:
            return ""

        def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
            res = ocr_plan[min(self.idx, len(ocr_plan) - 1)]
            self.idx += 1
            return res

    class _PartialDino:
        def identify_reward_modal_slots(
            self, frame_in: np.ndarray, slot_xs: Any, **kwargs: Any
        ) -> dict[float, tuple[str, float]]:
            del frame_in, kwargs
            xs = list(slot_xs)
            # Match slots 0, 1, 3 via DINOv2; leave slot 2 uncertain -> only slot 2 gets tapped!
            return {
                float(xs[0]): ("cursed_idol", 0.90),
                float(xs[1]): ("fortress_ring", 0.91),
                float(xs[3]): ("blood_moon_berry", 0.89),
            }

    ctrl = DryRunController(frames=[tip_frame, frame, frame, frame], resolution=(720, 1600))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_PartialOcr())
    tracker = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    act = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.0,
        hero="ronan",
        tracker=tracker,
    )
    act._settle_delay_s = 0.01
    act._dinov2_matcher = _PartialDino()  # type: ignore[assignment]
    act._sleep = lambda _s: None  # type: ignore[method-assign]

    state = GameState(
        screen=ScreenState.SHOP,
        round_num=4,
        gold=12,
        grid=GridState(rows=6, cols=9, unlocked_mask=[[True] * 9 for _ in range(6)]),
    )
    ops: list[dict[str, Any]] = []
    act._handle_preturn_relic_or_boon(
        frame, state, cal.scale_to(1600, 720), 1, ops, lambda _r, _f: state
    )

    clicks = [g for g in ctrl.gesture_log if g["op"] == "click"]
    # Only 2 clicks total: 1 inspect tap on slot #3 + 1 dismiss tap (saved 3 inspect + 3 dismiss = 6 clicks!).
    assert len(clicks) == 2
    assert abs(clicks[0]["x"] - int(720 * 0.588)) <= 2
    # Must pick Sniper's Monocle (from slot #3 tooltip) over the 3 lower-scoring DINOv2 Relics!
    assert ops[-1]["kind"] == "choose_relic"
    assert ops[-1]["relic_name"] == "Sniper's Monocle"


def test_build_relic_unique_score_text_scores_known_relics_consistently() -> None:
    """`build_relic_unique_score_text` must preserve apostrophes and wiki synergy keywords."""
    txt = build_relic_unique_score_text("sniper_s_monocle")
    assert "sniper's monocle" in txt.lower()
    assert score_hero_relic_or_unique("ronan", txt) > 10.0


def test_handle_preturn_relic_blocks_gem_reroll_and_skips_6g_reroll_when_hand_is_strong() -> None:
    """End-to-end safety: gem-icon Reroll 6 is NEVER tapped, and strong initial Relic skips 6g reroll."""
    cal = load_calibration()
    catalog = load_full_catalog()
    reroll_btn = OcrBox(text="Reroll", score=0.98, x=260, y=694, w=110, h=32)
    six_box = OcrBox(text="6", score=0.97, x=415, y=694, w=24, h=32)
    header_with_rr = [
        OcrBox(text="Choose a Relic", score=0.99, x=180, y=320, w=260, h=40),
        reroll_btn,
        six_box,
    ]

    def _run_case(frame_in: np.ndarray, ids: list[str], gold: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ocr_plan = [
            header_with_rr,
            header_with_rr,
            [OcrBox(text="Shop", score=0.99, x=300, y=120, w=100, h=30)],
        ]

        class _Ocr:
            def __init__(self) -> None:
                self.i = 0

            def __call__(self, _img: np.ndarray) -> str:
                return ""

            def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
                out = ocr_plan[min(self.i, len(ocr_plan) - 1)]
                self.i += 1
                return out

        class _Dino:
            def identify_reward_modal_slots(
                self, _fr: np.ndarray, slot_xs: Any, **kw: Any
            ) -> dict[float, tuple[str, float]]:
                del kw
                return {float(xf): (iid, 0.93) for xf, iid in zip(list(slot_xs), ids, strict=False)}

        ctrl = DryRunController(frames=[frame_in] * 4, resolution=(720, 1600))
        rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_Ocr())
        act = BackpackShopTurnAction(
            recognizer=rec,
            catalog=catalog,
            calibration=cal,
            controller=ctrl,
            settle_delay_s=0.0,
            hero="ronan",
        )
        act._settle_delay_s = 0.01
        act._dinov2_matcher = _Dino()  # type: ignore[assignment]
        act._sleep = lambda _s: None  # type: ignore[method-assign]
        st = GameState(
            screen=ScreenState.SHOP,
            round_num=4,
            gold=gold,
            grid=GridState(rows=6, cols=9, unlocked_mask=[[True] * 9 for _ in range(6)]),
        )
        ops: list[dict[str, Any]] = []
        act._handle_preturn_relic_or_boon(frame_in, st, cal.scale_to(1600, 720), 1, ops, lambda _r, _f: st)
        return ops, ctrl.gesture_log

    # Case 1: 4 terrible Relics, plenty of gold, but Reroll 6 has a GEM icon -> ZERO clicks!
    gem_frame = _make_active_6g_reroll_frame(with_gold_coin=False, with_gem_icon=True)
    ops_gem, log_gem = _run_case(
        gem_frame, ["cursed_idol", "arcane_crystal", "plaguebringer_s_pendant", "eternal_heart"], gold=20
    )
    assert not any(op.get("kind") == "reroll_relic" for op in ops_gem)
    assert [g for g in log_gem if g["op"] == "click"] == []

    # Case 2: Verified 6g gold coin, plenty of gold, but Spinegrowth Signet already offered -> NO reroll!
    gold_frame = _make_active_6g_reroll_frame(with_gold_coin=True)
    ops_strong, log_strong = _run_case(
        gold_frame, ["cursed_idol", "spinegrowth_signet", "blood_moon_berry", "fortress_ring"], gold=20
    )
    assert not any(op.get("kind") == "reroll_relic" for op in ops_strong)
    assert [g for g in log_strong if g["op"] == "click"] == []
    assert ops_strong[-1]["relic_name"] == "Spinegrowth Signet"


def test_handle_preturn_unique_modal_dinov2_zero_taps() -> None:
    """Unique modal with all 3 Uniques matched by DINOv2 makes 0 inspect taps and drags the top Unique."""
    cal = load_calibration()
    catalog = load_full_catalog()
    frame = np.full((1600, 720, 3), 25, dtype=np.uint8)
    ocr_plan = [
        [OcrBox(text="Choose a Unique", score=0.99, x=180, y=320, w=280, h=40)],
        [OcrBox(text="Shop", score=0.99, x=300, y=120, w=100, h=30)],
    ]

    class _Ocr:
        def __init__(self) -> None:
            self.i = 0

        def __call__(self, _img: np.ndarray) -> str:
            return ""

        def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
            out = ocr_plan[min(self.i, len(ocr_plan) - 1)]
            self.i += 1
            return out

    class _UniqueDino:
        def identify_reward_modal_slots(
            self, _fr: np.ndarray, slot_xs: Any, *, is_unique_modal: bool, **kw: Any
        ) -> dict[float, tuple[str, float]]:
            del kw
            assert is_unique_modal is True
            ids = ["ironwill_banner", "knight_s_blessing", "hungering_ward"]
            return {float(xf): (iid, 0.95) for xf, iid in zip(list(slot_xs), ids, strict=False)}

    ctrl = DryRunController(frames=[frame] * 4, resolution=(720, 1600))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_Ocr())
    act = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.0,
        hero="ronan",
    )
    act._settle_delay_s = 0.01
    act._dinov2_matcher = _UniqueDino()  # type: ignore[assignment]
    act._sleep = lambda _s: None  # type: ignore[method-assign]
    st = GameState(
        screen=ScreenState.SHOP,
        round_num=9,
        gold=14,
        grid=GridState(rows=6, cols=9, unlocked_mask=[[True] * 9 for _ in range(6)]),
    )
    ops: list[dict[str, Any]] = []
    act._handle_preturn_relic_or_boon(frame, st, cal.scale_to(1600, 720), 1, ops, lambda _r, _f: st)

    assert [g for g in ctrl.gesture_log if g["op"] == "click"] == []
    drags = [g for g in ctrl.gesture_log if g["op"] == "drag"]
    assert len(drags) == 1
    # With full wiki ability text, Hungering Ward (+20.5: Armor + Block + Melee/Weapon/Crit)
    # outscores Knight's Blessing (+12.5) and Ironwill Banner (+4.5), matching live tooltip OCR.
    assert ops[-1]["relic_name"] == "Hungering Ward"


def test_build_relic_unique_score_text_includes_wiki_tooltip_abilities() -> None:
    """Wiki tooltip abilities must be included so DINOv2 scoring matches live tooltip OCR."""
    dorf_bag = build_relic_unique_score_text("reinforced_mining_bag")
    assert "mineral" in dorf_bag.lower() and "mining" in dorf_bag.lower()
    assert score_hero_relic_or_unique("dorf", dorf_bag) >= 15.0

    ronan_ward = build_relic_unique_score_text("hungering_ward")
    assert "block" in ronan_ward.lower() and "armor" in ronan_ward.lower()
    assert score_hero_relic_or_unique("ronan", ronan_ward) >= 15.0

    fortress = build_relic_unique_score_text("fortress_ring")
    assert score_hero_relic_or_unique("ronan", fortress) >= 8.0


def test_handle_preturn_relic_never_double_rerolls_same_round_on_reentry() -> None:
    """Re-entering `_handle_preturn_relic_or_boon` on the same round must NOT spend 6g twice."""
    cal = load_calibration()
    catalog = load_full_catalog()
    gold_frame = _make_active_6g_reroll_frame(with_gold_coin=True)
    reroll_btn = OcrBox(text="Reroll", score=0.98, x=260, y=694, w=110, h=32)
    six_box = OcrBox(text="6", score=0.97, x=415, y=694, w=24, h=32)
    modal_boxes = [
        OcrBox(text="Choose a Relic", score=0.99, x=180, y=320, w=260, h=40),
        reroll_btn,
        six_box,
    ]

    class _AlwaysModalOcr:
        def __call__(self, _img: np.ndarray) -> str:
            return ""

        def detect_boxes(
            self, _img: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            if offset_xy != (0, 0):
                return []
            return list(modal_boxes)

    class _WeakDino:
        def identify_reward_modal_slots(
            self, _fr: np.ndarray, slot_xs: Any, **kw: Any
        ) -> dict[float, tuple[str, float]]:
            del kw
            ids = ["cursed_idol", "arcane_crystal", "plaguebringer_s_pendant", "eternal_heart"]
            return {float(xf): (iid, 0.92) for xf, iid in zip(list(slot_xs), ids, strict=False)}

    ctrl = DryRunController(frames=[gold_frame] * 20, resolution=(720, 1600))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_AlwaysModalOcr())
    tracker = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    act = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.0,
        hero="ronan",
        tracker=tracker,
    )
    act._settle_delay_s = 0.01
    act._dinov2_matcher = _WeakDino()  # type: ignore[assignment]
    act._sleep = lambda _s: None  # type: ignore[method-assign]
    st = GameState(
        screen=ScreenState.SHOP,
        round_num=4,
        gold=25,
        grid=GridState(rows=6, cols=9, unlocked_mask=[[True] * 9 for _ in range(6)]),
    )
    ops: list[dict[str, Any]] = []
    # Call twice on round 4 (simulating modal surviving drag and re-entering from actions.py):
    act._handle_preturn_relic_or_boon(gold_frame, st, cal.scale_to(1600, 720), 1, ops, lambda _r, _f: st)
    act._handle_preturn_relic_or_boon(gold_frame, st, cal.scale_to(1600, 720), 1, ops, lambda _r, _f: st)

    reroll_ops = [op for op in ops if op.get("kind") == "reroll_relic"]
    assert len(reroll_ops) == 1


def test_handle_preturn_relic_never_double_rerolls_when_round_num_is_none() -> None:
    """When HUD OCR returns round_num=None (live Relic modal), re-entry still enforces 1-reroll cap."""
    cal = load_calibration()
    catalog = load_full_catalog()
    gold_frame = _make_active_6g_reroll_frame(with_gold_coin=True)
    reroll_btn = OcrBox(text="Reroll", score=0.98, x=260, y=694, w=110, h=32)
    six_box = OcrBox(text="6", score=0.97, x=415, y=694, w=24, h=32)
    modal_boxes = [
        OcrBox(text="Choose a Relic", score=0.99, x=180, y=320, w=260, h=40),
        reroll_btn,
        six_box,
    ]
    shop_boxes = [OcrBox(text="Shop", score=0.99, x=300, y=120, w=100, h=30)]

    class _ModeOcr:
        def __init__(self, *, close_after_drag: bool = False) -> None:
            self.close_after_drag = close_after_drag
            self.override_boxes: list[OcrBox] | None = None
            self.calls = 0

        def __call__(self, _img: np.ndarray) -> str:
            return ""

        def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
            if self.override_boxes is not None:
                return list(self.override_boxes)
            self.calls += 1
            # 1=initial header, 2=fresh reroll scan, 3=post-reroll header, 4+=post-drag check
            if self.close_after_drag and self.calls >= 4:
                return list(shop_boxes)
            return list(modal_boxes)

    class _WeakDino:
        def identify_reward_modal_slots(
            self, _fr: np.ndarray, slot_xs: Any, **kw: Any
        ) -> dict[float, tuple[str, float]]:
            del kw
            ids = ["cursed_idol", "arcane_crystal", "plaguebringer_s_pendant", "eternal_heart"]
            return {float(xf): (iid, 0.92) for xf, iid in zip(list(slot_xs), ids, strict=False)}

    def _make_action(
        *, tracker: PersistentBoardTracker | None, close_after_drag: bool = False
    ) -> tuple[BackpackShopTurnAction, _ModeOcr]:
        ocr = _ModeOcr(close_after_drag=close_after_drag)
        ctrl = DryRunController(frames=[gold_frame] * 40, resolution=(720, 1600))
        rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=ocr)
        act = BackpackShopTurnAction(
            recognizer=rec,
            catalog=catalog,
            calibration=cal,
            controller=ctrl,
            settle_delay_s=0.0,
            hero="ronan",
            tracker=tracker,
        )
        act._settle_delay_s = 0.01
        act._dinov2_matcher = _WeakDino()  # type: ignore[assignment]
        act._sleep = lambda _s: None  # type: ignore[method-assign]
        return act, ocr

    grid = GridState(rows=6, cols=9, unlocked_mask=[[True] * 9 for _ in range(6)])
    st_none = GameState(screen=ScreenState.SHOP, round_num=None, gold=25, grid=grid)
    st_r4 = GameState(screen=ScreenState.SHOP, round_num=4, gold=25, grid=grid)
    st_r14 = GameState(screen=ScreenState.SHOP, round_num=14, gold=25, grid=grid)
    scaled_cal = cal.scale_to(1600, 720)

    # 1. With tracker (tracker.round_num=4): round_num=None falls back to tracker.round_num=4,
    #    debits tracker.gold (-6g), and blocks re-entry on None, recovered 4, HUD rank-shield
    #    misread 14, and consecutive runner polls bumping tracker.round_num (5 -> 6) while unclosed.
    tracker = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    tracker.round_num = 4
    tracker.gold = 25
    act_tr, ocr_tr = _make_action(tracker=tracker)
    ops_tr: list[dict[str, Any]] = []
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_tr, lambda _r, _f: st_none)
    assert tracker.gold == 19
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_tr, lambda _r, _f: st_none)
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_r4, scaled_cal, 1, ops_tr, lambda _r, _f: st_r4)
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_r14, scaled_cal, 1, ops_tr, lambda _r, _f: st_r14)
    # Consecutive runner poll on the same unclosed modal increments match_turns / tracker.round_num:
    tracker.round_num = 5
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_tr, lambda _r, _f: st_none)
    # Empty/blank OCR frame must NOT clear the open-modal guard:
    ocr_tr.override_boxes = []
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_tr, lambda _r, _f: st_none)
    ocr_tr.override_boxes = None
    tracker.round_num = 6
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_tr, lambda _r, _f: st_none)
    assert len([op for op in ops_tr if op.get("kind") == "reroll_relic"]) == 1

    # New match (set_tracker) clears the guard cleanly so the next match can reroll once.
    tracker_m2 = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    tracker_m2.round_num = 4
    tracker_m2.gold = 25
    act_tr.set_tracker(tracker_m2)
    ops_m2: list[dict[str, Any]] = []
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_m2, lambda _r, _f: st_none)
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_m2, lambda _r, _f: st_none)
    assert len([op for op in ops_m2 if op.get("kind") == "reroll_relic"]) == 1

    # 2. Without tracker (tracker=None): non-None sentinel + open-modal guard still block double-reroll
    #    on repeated round_num=None, flapping None -> 4, and rank-shield misread -> 14 while open.
    act_no_tr, ocr_no_tr = _make_action(tracker=None)
    ops_no_tr: list[dict[str, Any]] = []
    act_no_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_no_tr, lambda _r, _f: st_none)
    act_no_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_no_tr, lambda _r, _f: st_none)
    act_no_tr._handle_preturn_relic_or_boon(gold_frame, st_r4, scaled_cal, 1, ops_no_tr, lambda _r, _f: st_r4)
    act_no_tr._handle_preturn_relic_or_boon(gold_frame, st_r14, scaled_cal, 1, ops_no_tr, lambda _r, _f: st_r14)
    assert len([op for op in ops_no_tr if op.get("kind") == "reroll_relic"]) == 1
    # After observing a normal non-Relic Shop frame (late close), a distinct later round unlocks:
    ocr_no_tr.override_boxes = list(shop_boxes)
    act_no_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_no_tr, lambda _r, _f: st_none)
    ocr_no_tr.override_boxes = None
    st_r9 = GameState(screen=ScreenState.SHOP, round_num=9, gold=25, grid=grid)
    act_no_tr._handle_preturn_relic_or_boon(gold_frame, st_r9, scaled_cal, 1, ops_no_tr, lambda _r, _f: st_r9)
    assert len([op for op in ops_no_tr if op.get("kind") == "reroll_relic"]) == 2

    # 3. Advancing to a later round (tracker.round_num=9, round_num=None) unlocks both after
    #    confirmed modal close AND after a late close followed by a normal non-Relic shop turn.
    tracker_close = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    tracker_close.round_num = 4
    act_close, ocr_close = _make_action(tracker=tracker_close, close_after_drag=True)
    ops_close: list[dict[str, Any]] = []
    act_close._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_close, lambda _r, _f: st_none)
    assert len([op for op in ops_close if op.get("kind") == "reroll_relic"]) == 1
    tracker_close.round_num = 9
    ocr_close.calls = 0
    act_close._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_close, lambda _r, _f: st_none)
    assert len([op for op in ops_close if op.get("kind") == "reroll_relic"]) == 2

    # Late-close case: Round 4 never saw "Shop" during drag, then Round 5 saw normal Shop (clears
    # open-modal guard), so a subsequent Round 9 Relic modal cleanly unlocks.
    ocr_tr.override_boxes = list(shop_boxes)
    tracker_m2.round_num = 5
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_m2, lambda _r, _f: st_none)
    ocr_tr.override_boxes = None
    tracker_m2.round_num = 9
    act_tr._handle_preturn_relic_or_boon(gold_frame, st_none, scaled_cal, 1, ops_m2, lambda _r, _f: st_none)
    assert len([op for op in ops_m2 if op.get("kind") == "reroll_relic"]) == 2


def test_execute_turn_relic_modal_round_num_none_failed_drag_never_double_rerolls() -> None:
    """End-to-end execute_turn(): round_num=None + failed drag + in-turn recovery & next poll never double-rerolls."""
    cal = load_calibration()
    catalog = load_full_catalog()
    gold_frame = _make_active_6g_reroll_frame(with_gold_coin=True)
    modal_boxes = [
        OcrBox(text="Choose a Relic", score=0.99, x=180, y=320, w=260, h=40),
        OcrBox(text="Reroll", score=0.98, x=260, y=694, w=110, h=32),
        OcrBox(text="6", score=0.97, x=415, y=694, w=24, h=32),
    ]

    class _AlwaysModalOcr:
        def __call__(self, _img: np.ndarray) -> str:
            return ""

        def detect_boxes(
            self, _img: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            if offset_xy != (0, 0):
                return []
            return list(modal_boxes)

    class _WeakDino:
        def identify_reward_modal_slots(
            self, _fr: np.ndarray, slot_xs: Any, **kw: Any
        ) -> dict[float, tuple[str, float]]:
            del kw
            ids = ["cursed_idol", "arcane_crystal", "plaguebringer_s_pendant", "eternal_heart"]
            return {float(xf): (iid, 0.92) for xf, iid in zip(list(slot_xs), ids, strict=False)}

    ctrl = DryRunController(frames=[gold_frame] * 50, resolution=(720, 1600))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=_AlwaysModalOcr())
    grid = GridState(rows=6, cols=9, unlocked_mask=[[True] * 9 for _ in range(6)])

    def _attach_spy(act: BackpackShopTurnAction) -> tuple[list[int], list[list[dict[str, Any]]]]:
        orig = act._handle_preturn_relic_or_boon
        call_counts = [0]
        seen_ops: list[list[dict[str, Any]]] = []

        def _spy(
            last_frame: Any,
            current_state: GameState,
            scaled_c: Any,
            weapons_bought: int,
            executed_ops: list[dict[str, Any]],
            recognize_fn: Any,
        ) -> tuple[Any, GameState, int]:
            call_counts[0] += 1
            seen_ops.append(executed_ops)
            return orig(last_frame, current_state, scaled_c, weapons_bought, executed_ops, recognize_fn)

        act._handle_preturn_relic_or_boon = _spy  # type: ignore[method-assign]
        return call_counts, seen_ops

    # 1. Tracker-less execute_turn() with round_num=None and empty shop_offers triggers both
    #    preturn (actions.py:816) AND mid-turn 0-offer recovery (actions.py:3007):
    act_no_tr = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.0,
        hero="ronan",
        tracker=None,
    )
    act_no_tr._settle_delay_s = 0.01
    act_no_tr._dinov2_matcher = _WeakDino()  # type: ignore[assignment]
    act_no_tr._sleep = lambda _s: None  # type: ignore[method-assign]
    act_no_tr._dismiss_dimmed_modal_if_open = lambda fr, _ops: fr  # type: ignore[method-assign]
    calls_no_tr, ops_ref_no_tr = _attach_spy(act_no_tr)
    st_none = GameState(screen=ScreenState.SHOP, round_num=None, gold=25, grid=grid, shop_offers=[])
    act_no_tr.execute_turn(st_none, frame_shape=(1600, 720), initial_frame=gold_frame)
    # Confirm both preturn (816) and in-turn 0-offer recovery (3007) entered _handle_preturn_relic_or_boon:
    assert calls_no_tr[0] >= 2
    ops_no_tr = ops_ref_no_tr[0]
    rerolls_no_tr = [op for op in ops_no_tr if op.get("kind") == "reroll_relic"]
    choose_drags = [op for op in ops_no_tr if op.get("kind") == "choose_relic"]
    assert len(choose_drags) >= 10
    assert len(rerolls_no_tr) == 1

    # 2. Tracker-attached execute_turn() across two consecutive polls where runner.py bumps
    #    tracker.round_num (5 -> 6) while the modal remains unclosed:
    tracker = PersistentBoardTracker.for_hero("ronan", catalog, rows=6, cols=9, live_start=True)
    tracker.round_num = 5
    tracker.gold = 25
    ctrl2 = DryRunController(frames=[gold_frame] * 80, resolution=(720, 1600))
    act_tr = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl2,
        settle_delay_s=0.0,
        hero="ronan",
        tracker=tracker,
    )
    act_tr._settle_delay_s = 0.01
    act_tr._dinov2_matcher = _WeakDino()  # type: ignore[assignment]
    act_tr._sleep = lambda _s: None  # type: ignore[method-assign]
    act_tr._dismiss_dimmed_modal_if_open = lambda fr, _ops: fr  # type: ignore[method-assign]
    calls_tr, ops_ref_tr = _attach_spy(act_tr)
    act_tr.execute_turn(st_none, frame_shape=(1600, 720), initial_frame=gold_frame)
    assert calls_tr[0] >= 2
    ops_poll1 = ops_ref_tr[0]
    assert len([op for op in ops_poll1 if op.get("kind") == "reroll_relic"]) == 1
    assert tracker.gold == 19

    # Next runner poll bumps match_turns / tracker.round_num 5 -> 6 on the same unclosed modal:
    tracker.round_num = 6
    st_r6 = GameState(screen=ScreenState.SHOP, round_num=6, gold=19, grid=grid, shop_offers=[])
    ops_ref_tr.clear()
    act_tr.execute_turn(st_r6, frame_shape=(1600, 720), initial_frame=gold_frame)
    assert len(ops_ref_tr) >= 1
    assert len([op for op in ops_ref_tr[0] if op.get("kind") == "reroll_relic"]) == 0
    assert tracker.gold == 19


def test_identify_reward_modal_slots_normalizes_multiword_hero_and_dedupes_same_id_margin() -> None:
    """Multi-word hero ('hob_gang' vs 'hob gang') and multi-entry same item_id must still match."""
    catalog = load_full_catalog()
    hob_unique = next(
        (
            iid
            for iid, it in catalog.items.items()
            if str(it.rarity).lower() == "unique"
            and (it.hero or "").strip().lower().replace("_", " ") == "hob gang"
        ),
        None,
    )
    assert hob_unique is not None
    matcher = Dinov2ItemMatcher.__new__(Dinov2ItemMatcher)
    matcher._catalog = catalog
    # Two rot=0 entries for the SAME item_id (e.g. template + live crop) stored with hero="hob gang".
    matcher._entries = [
        {"item_id": hob_unique, "rotation": 0, "hero": "hob gang"},
        {"item_id": hob_unique, "rotation": 0, "hero": "hob gang"},
    ]
    matcher._entry_item_ids = [hob_unique, hob_unique]
    matcher._entry_rots = [0, 0]
    matcher._entry_heroes = np.array(["hob gang", "hob gang"])
    matcher._emb_matrix = np.array([[1.0, 0.0], [0.99, 0.14]], dtype=np.float32)
    thumb = np.full((48, 48, 3), (80, 190, 230), dtype=np.uint8)
    mask = np.full((48, 48), 255, dtype=np.uint8)
    hsv_u = np.zeros(144, dtype=np.float32)
    hsv_u[0] = 1.0
    matcher._hsv_matrix = np.stack([hsv_u, hsv_u], axis=0)
    matcher._thumb_bgr = np.stack([thumb, thumb], axis=0)
    matcher._thumb_mask = np.stack([mask, mask], axis=0)
    matcher._embed_batch = lambda crops, **kw: np.array([[1.0, 0.0]] * len(crops), dtype=np.float32)  # type: ignore[method-assign]

    fh, fw = 2400, 1080
    card = np.full((fh, fw, 3), (48, 52, 65), dtype=np.uint8)
    cx, cy = int(fw * 0.50), int(fh * 0.325)
    card[cy - 50 : cy + 50, cx - 50 : cx + 50] = (80, 190, 230)

    hits = matcher.identify_reward_modal_slots(
        card, (0.50,), is_unique_modal=True, hero="hob_gang", score_threshold=0.55
    )
    assert hits[0.50][0] == hob_unique
