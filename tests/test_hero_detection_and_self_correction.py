"""Tests for circular SHOP portrait hero detection, live hero self-correction, and Shared item penalties."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.runner import (
    BotRunner,
    _detect_rolled_shop_hero,
    _extract_shop_portrait_crop,
    _match_shop_portrait,
    _maybe_learn_hero_portrait,
)
from backpack_brawl_bot.automation.thought_feed import ThoughtFeed
from backpack_brawl_bot.models import (
    Coord,
    GameState,
    GridState,
    PlacedItem,
    ScreenState,
    ShopOffer,
    load_full_catalog,
)
from backpack_brawl_bot.solver.hero_strategy import score_hero_offer
from backpack_brawl_bot.state import PersistentBoardTracker
from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration
from backpack_brawl_bot.vision.dinov2_item_matcher import (
    _BAG_BACKDROP_BGR,
    Dinov2ItemMatcher,
    _aggregate_portrait_scores,
    _load_normalized_portrait_bgr,
    _resolve_portrait_hero_name,
)
from backpack_brawl_bot.vision.tooltip import ItemTooltip


def _make_tracker(hero: str) -> PersistentBoardTracker:
    mask = [[False] * 9 for _ in range(6)]
    for r in range(1, 5):
        for c in range(2, 6):
            mask[r][c] = True
    return PersistentBoardTracker(
        rows=6,
        cols=9,
        hero=hero,
        unlocked_mask=mask,
        gold=10,
        lives=5,
        trophies=0,
        round_num=1,
    )


def _make_synthetic_tab_shop_frame_with_portrait(hero_name: str) -> np.ndarray:
    """Build a synthetic 1752x2800 Tab S8+ SHOP frame with a real hero portrait in the circular HUD slot."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    frame = np.full((2800, 1752, 3), (45, 58, 72), dtype=np.uint8)
    portrait_path = Path("data/hero_portraits") / f"{hero_name}.png"
    ref = cv2.imread(str(portrait_path))
    assert ref is not None and ref.size > 0, f"Missing portrait fixture: {portrait_path}"

    play_x = int(cal.board_grid.x)
    play_w = int(cal.board_grid.width)
    rr = cal.hud_rois["round"]
    cx = play_x + round(play_w * 0.1505)
    cy = round(rr.y + rr.height * 0.5 + play_w * 0.0383)
    r = round(play_w * 0.118)
    diam = r * 2
    resized = cv2.resize(ref, (diam, diam), interpolation=cv2.INTER_AREA)

    # Paste inside circular mask and draw gold ring around the rim like live SHOP UI.
    mask = np.zeros((diam, diam), dtype=np.uint8)
    cv2.circle(mask, (r, r), int(r * 0.92), 255, -1)
    roi = frame[cy - r : cy + r, cx - r : cx + r]
    roi[mask > 0] = resized[mask > 0]
    cv2.circle(frame, (cx, cy), r, (80, 175, 225), 14)
    return frame


def test_portrait_matcher_distinguishes_mycella_skara_nymphedora_on_tab_1752x2800() -> None:
    """Circular-masked HSV+NCC portrait matching cleanly separates Mycella, Skara, and Nymphedora on 1752x2800."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_full_catalog()

    for expected_hero in ("mycella", "skara", "nymphedora", "ronan"):
        frame = _make_synthetic_tab_shop_frame_with_portrait(expected_hero)
        extracted = _extract_shop_portrait_crop(frame, cal)
        assert extracted is not None
        hero, src = _detect_rolled_shop_hero(frame, cal, catalog)
        assert hero == expected_hero, f"Expected {expected_hero}, got {hero} ({src})"
        assert src.startswith("portrait_hsv("), f"Expected high-confidence portrait match, got {src}"

    # Blank frame must fail closed to unmatched.
    blank = np.zeros((2800, 1752, 3), dtype=np.uint8)
    h_blank, src_blank = _detect_rolled_shop_hero(blank, cal, catalog)
    assert h_blank is None
    assert src_blank == "unmatched"


def test_portrait_matcher_uses_dinov2_helper_when_available() -> None:
    """When dinov2_matcher exposes `match_hero_portrait`, `_detect_rolled_shop_hero` prefers it and marks tentative margins."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_full_catalog()
    frame = _make_synthetic_tab_shop_frame_with_portrait("mycella")

    class _StrongDinoPortrait:
        def match_hero_portrait(
            self, portrait_bgr: np.ndarray, portraits_dir: Path, *, mask_u8: np.ndarray | None = None
        ) -> tuple[str | None, float, float]:
            assert portrait_bgr.size > 0
            assert mask_u8 is not None and int((mask_u8 > 0).sum()) > 100
            assert portraits_dir.is_dir()
            return "mycella", 0.904, 0.373

    hero, src = _detect_rolled_shop_hero(
        frame, cal, catalog, dinov2_matcher=_StrongDinoPortrait()
    )
    assert hero == "mycella"
    assert src.startswith("portrait_dinov2(0.904,m=0.373)")

    class _TentativeDinoPortrait:
        def match_hero_portrait(
            self, portrait_bgr: np.ndarray, portraits_dir: Path, *, mask_u8: np.ndarray | None = None
        ) -> tuple[str | None, float, float]:
            del portrait_bgr, portraits_dir, mask_u8
            return "skara", 0.610, 0.045

    hero_t, src_t = _detect_rolled_shop_hero(
        frame, cal, catalog, dinov2_matcher=_TentativeDinoPortrait()
    )
    assert hero_t == "skara"
    assert "tentative" in src_t


def test_portrait_matcher_on_saved_real_shop_screenshots() -> None:
    """Verify real saved Mycella, Skara, Nymphedora, Chana (1752x2800), and Pepper (1752x2800) screenshots."""
    catalog = load_full_catalog()
    cal_1080 = load_calibration(Path("config/calibration_1080x2400.yaml"))
    cal_tab = load_calibration(Path("config/calibration_1752x2800.yaml"))

    real_cases: list[tuple[str, Path, Any, bool]] = [
        ("mycella", Path("runs/campaign_mycella_a1_20261207_142528/mycella_m1_r1_shop.jpg"), cal_1080, False),
        ("skara", Path("runs/campaign_skara_a1_20261207_211141/skara_m1_r1_shop.jpg"), cal_1080, False),
        ("nymphedora", Path("runs/campaign_nymphedora_a1_20261207_005202/nymphedora_m1_r1_shop.jpg"), cal_1080, False),
        ("chana", Path("runs/watchdog_m1_r13.jpg"), cal_tab, True),
        ("pepper", Path("runs/watchdog_m1_r17.jpg"), cal_tab, True),
    ]
    checked = 0
    for expected_hero, img_path, cal, restore_tab in real_cases:
        if not img_path.exists():
            continue
        frame = cv2.imread(str(img_path))
        assert frame is not None
        if restore_tab:
            frame = cv2.resize(frame, (1752, 2800), interpolation=cv2.INTER_CUBIC)
        hero, src = _detect_rolled_shop_hero(frame, cal, catalog)
        assert hero == expected_hero, f"{img_path}: expected {expected_hero}, got {hero} ({src})"
        checked += 1
    assert checked >= 1


def test_attempt18_replay_ocr_spore_hot_switches_skara_to_mycella_and_preserves_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attempt #18 replay: bad Turn-1 Skara guess -> OCR observes Spore -> hot-switches to Mycella in-place."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_full_catalog()
    feed_path = tmp_path / "thoughts.jsonl"
    feed = ThoughtFeed(path=feed_path, enabled=True, hero="skara", bot_version="0.9.45")

    tracker = _make_tracker("skara")
    tracker.round_num = 1
    tracker.gold = 10
    tracker.trophies = 2
    tracker.placed_items.clear()
    tracker.record_buy(
        "wooden_sword",
        origin=Coord(row=2, col=3),
        cost=0,
        catalog=catalog,
        to_storage=False,
    )
    tracker.storage_items = ["banana"]
    placed_before = [(ti.item_id, ti.origin) for ti in tracker.placed_items]

    # Bright non-dimmed wood-toned frame so _is_dimmed_modal_open / _is_storage_drawer_open stay False.
    frame = np.full((2800, 1752, 3), (95, 135, 185), dtype=np.uint8)
    ctrl = DryRunController(frames=[frame] * 8, resolution=(1752, 2800))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog)

    action = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        max_shop_steps=1,
        settle_delay_s=0.0,
        hero="skara",
        tracker=tracker,
        thought_feed=feed,
    )
    action.set_random_hero_mode(True, locked_by_exclusive=False)

    # Mock tooltip inspection: slot 0 -> Spore (Mycella), slot 1 -> Fungus Sprite (Mycella).
    slot_tips = {
        0: ItemTooltip(name="Spore", rarity="common", category="accessory", stamina_cost=0.0, is_bag=False, has_craft=True),
        1: ItemTooltip(name="Fungus Sprite", rarity="rare", category="accessory", stamina_cost=0.0, is_bag=False, has_craft=False),
    }

    def _fake_inspect(_ctrl: Any, _rec: Any, _fr: Any, _xy: Any, _cache: Any, **kwargs: Any) -> ItemTooltip:
        return slot_tips[int(kwargs["slot_index"])]

    monkeypatch.setattr(
        "backpack_brawl_bot.automation.actions.inspect_shop_offer_tooltip",
        _fake_inspect,
    )
    # Keep state clean without clicking Fight! or mutating offers mid-test.
    monkeypatch.setattr(rec, "classify_screen", lambda _img: (ScreenState.SHOP, 0.99))
    monkeypatch.setattr(rec, "parse_hud", lambda _img, **_kw: {"round": 1, "gold": 10, "lives": 5, "trophies": 2})
    monkeypatch.setattr(rec, "detect_unlocked_mask", lambda _img: [list(r) for r in tracker.unlocked_mask])
    monkeypatch.setattr(rec, "detect_occupied_cells", lambda _img, _m: {Coord(row=2, col=3)})
    monkeypatch.setattr(rec, "parse_shop", lambda _img: [])

    state = GameState(
        screen=ScreenState.SHOP,
        round_num=1,
        gold=10,
        lives=5,
        trophies=2,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=[list(r) for r in tracker.unlocked_mask],
            placed_items=[ti.to_placed_item() for ti in tracker.placed_items],
            storage_items=["banana"],
        ),
        shop_offers=[
            ShopOffer(slot_index=0, item_id=None, cost=2, drag_xy=(500, 500)),
            ShopOffer(slot_index=1, item_id=None, cost=4, drag_xy=(900, 500)),
        ],
    )

    summary = action.execute_turn(state, frame_shape=(2800, 1752), initial_frame=frame)

    # 1. In-place hot-switch succeeded.
    assert action.hero == "mycella"
    assert action.hero_locked_by_exclusive is True
    assert summary["hero"] == "mycella"
    assert tracker.hero == "mycella"
    assert feed.hero == "mycella"

    # 2. Match progress was preserved (not wiped).
    assert tracker.round_num == 1
    assert tracker.trophies == 2
    assert any((ti.item_id, ti.origin) == placed_before[0] for ti in tracker.placed_items)
    assert "banana" in tracker.storage_items

    # 3. [SESSION] thought emitted and correction queued for runner.py.
    thoughts = [json.loads(line) for line in feed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    session_msgs = [t for t in thoughts if t["tag"] == "SESSION" and "Hero self-corrected" in t["msg"]]
    assert len(session_msgs) == 1
    assert "Skara -> Mycella" in session_msgs[0]["msg"]
    assert "Spore" in session_msgs[0]["msg"]
    assert session_msgs[0]["hero"] == "mycella"

    # 4. Subsequent Fungus Sprite scored positively for Mycella with ZERO `other_hero_mycella(-6.0)`.
    fungus_thoughts = [
        t for t in thoughts if t["tag"] in ("OFFER", "SKIP") and "Fungus Sprite" in t["msg"]
    ]
    assert fungus_thoughts, "Expected Fungus Sprite offer scoring thought"
    assert all("other_hero_mycella" not in t["msg"] for t in fungus_thoughts)
    assert any("hero_mycella(+6.0)" in t["msg"] for t in fungus_thoughts)

    corrs = action.consume_hero_corrections()
    assert len(corrs) == 1
    assert corrs[0]["from_hero"] == "skara"
    assert corrs[0]["to_hero"] == "mycella"
    assert "spore" in corrs[0]["evidence"]


def test_two_distinct_hero_exclusive_items_override_even_locked_hero_and_unique_modal_triggers() -> None:
    """Two distinct hero-exclusive items override even a bad prior lock; Unique modal ops also self-correct."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_full_catalog()
    tracker = _make_tracker("skara")
    ctrl = DryRunController(frames=[np.zeros((2800, 1752, 3), dtype=np.uint8)], resolution=(1752, 2800))
    action = BackpackShopTurnAction(
        recognizer=BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog),
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.0,
        hero="skara",
        tracker=tracker,
    )
    # Simulate a bad prior exclusive lock on Skara.
    action.set_random_hero_mode(True, locked_by_exclusive=True)

    # First disagreeing item alone does NOT override an existing lock.
    assert action._observe_hero_exclusive_item("spore", source="dinov2_shop") is False
    assert action.hero == "skara"

    # Second distinct Mycella-exclusive item overrides the bad prior lock immediately!
    assert action._observe_hero_exclusive_item("fungus_sprite", source="dinov2_shop") is True
    assert action.hero == "mycella"
    assert tracker.hero == "mycella"
    corrs = action.consume_hero_corrections()
    assert len(corrs) == 1
    assert set(corrs[0]["evidence"]) == {"spore", "fungus_sprite"}

    # Unique modal scan also corrects an unlocked hero immediately.
    action.set_hero("skara")
    action.set_tracker(tracker)
    tracker.hero = "skara"
    action.set_random_hero_mode(True, locked_by_exclusive=False)
    switched = action._scan_reward_ops_for_hero_evidence(
        [{"kind": "choose_relic", "relic_name": "Sporeweaver's Sac", "candidates": []}]
    )
    assert switched is True
    assert action.hero == "mycella"
    assert tracker.hero == "mycella"


def test_tentative_early_turn_hero_does_not_blind_dinov2() -> None:
    """In random-hero mode on round <= 2 while unlocked, DINOv2 board & shop matchers run unfiltered (hero=None)."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_full_catalog()
    tracker = _make_tracker("skara")
    tracker.round_num = 1
    frame = np.full((2800, 1752, 3), 25, dtype=np.uint8)
    ctrl = DryRunController(frames=[frame] * 4, resolution=(1752, 2800))
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=catalog)

    action = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.1,
        hero="skara",
        tracker=tracker,
    )
    action.set_random_hero_mode(True, locked_by_exclusive=False)

    board_heroes_seen: list[str | None] = []
    shop_heroes_seen: list[str | None] = []

    class _ProbeMatcher:
        def recognize_board_and_storage(
            self,
            _frame: np.ndarray,
            _cal: Any,
            _mask: list[list[bool]],
            _obb: Any,
            *,
            occupied_cells: Any = None,
            hero: str | None = None,
        ) -> tuple[list[PlacedItem], list[str], dict[str, object]]:
            del occupied_cells
            board_heroes_seen.append(hero)
            if hero is None:
                return (
                    [PlacedItem(instance_id="p1", item_id="spore", origin=Coord(row=2, col=3), rotation=0)],
                    ["fungus_sprite"],
                    {"board_count": 1, "storage_count": 1, "scanned_storage": True},
                )
            return [], [], {"board_count": 0, "storage_count": 0, "scanned_storage": True}

        def identify_shop_offers(
            self,
            _frame: np.ndarray,
            _offers: list[Any],
            *,
            hero: str | None = None,
        ) -> dict[int, tuple[str, float]]:
            shop_heroes_seen.append(hero)
            return {}

    action._dinov2_matcher = _ProbeMatcher()  # type: ignore[assignment]
    action._obb_detector = object()  # type: ignore[assignment]

    obs = GameState(
        screen=ScreenState.SHOP,
        round_num=1,
        gold=10,
        lives=5,
        trophies=0,
        grid=GridState(rows=6, cols=9, unlocked_mask=[list(r) for r in tracker.unlocked_mask]),
        shop_offers=[],
    )
    action._reconcile_tracker_state(obs, frame)

    assert board_heroes_seen == [None], f"Expected unfiltered hero=None, got {board_heroes_seen}"
    # Because unfiltered board + storage observed 2 distinct Mycella items, hero self-corrected!
    assert action.hero == "mycella"
    assert tracker.hero == "mycella"


def test_runner_propagates_hero_self_correction_to_jsonl_and_feed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BotRunner updates active_hero, feed.hero, tracker.hero, and writes hero_self_corrected JSONL."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    catalog = load_full_catalog()
    frame = _make_synthetic_tab_shop_frame_with_portrait("skara")

    class _FakeShopAction:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args
            self._dinov2_matcher = None
            self._obb_detector = None
            self.last_prefight_frame = None
            self._hero = str(kwargs.get("hero", "ronan"))
            self._tracker = kwargs.get("tracker")
            self._thought_feed = kwargs.get("thought_feed")
            self._pending: list[dict[str, Any]] = []

        def set_hero(self, h: str) -> None:
            self._hero = h

        def set_tracker(self, tracker: Any) -> None:
            self._tracker = tracker

        def set_random_hero_mode(self, enabled: bool, *, locked_by_exclusive: bool = False) -> None:
            del enabled, locked_by_exclusive

        def consume_hero_corrections(self) -> list[dict[str, Any]]:
            out = list(self._pending)
            self._pending.clear()
            return out

        def execute_turn(self, state: Any, **_kwargs: Any) -> dict[str, Any]:
            # Simulate OCR self-correction Skara -> Mycella during Turn 1.
            self._hero = "mycella"
            if self._tracker is not None:
                self._tracker.hero = "mycella"
            if self._thought_feed is not None:
                self._thought_feed.hero = "mycella"
            self._pending.append(
                {
                    "from_hero": "skara",
                    "to_hero": "mycella",
                    "evidence": ["spore"],
                    "source": "ocr_tooltip",
                }
            )
            return {
                "screen": "SHOP",
                "hero": "mycella",
                "round_num": state.round_num,
                "gold": 4,
                "buys": 1,
                "sells": 0,
                "rerolls": 0,
                "ops_count": 1,
                "unlocked_cells": 14,
                "occupied_cells": 4,
                "storage_blobs": 0,
                "bought_names": ["Spore"],
            }

    class _ShopRec(BoardRecognizer):
        def classify_screen(self, image: np.ndarray) -> tuple[ScreenState, float]:
            del image
            return ScreenState.SHOP, 0.99

        def parse_hud(self, image: np.ndarray, **_kw: Any) -> dict[str, int | None]:
            del image
            return {"round": 1, "gold": 10, "lives": 5, "trophies": 0}

        def parse_grid(self, image: np.ndarray, **_kw: Any) -> GridState:
            del image
            mask = [[False] * 9 for _ in range(6)]
            for r in range(1, 5):
                for c in range(2, 6):
                    mask[r][c] = True
            return GridState(rows=6, cols=9, unlocked_mask=mask)

        def parse_shop(self, image: np.ndarray) -> list[ShopOffer]:
            del image
            return []

    monkeypatch.setattr("backpack_brawl_bot.automation.runner.BackpackShopTurnAction", _FakeShopAction)
    feed = ThoughtFeed(path=tmp_path / "live_thoughts.jsonl", enabled=True, hero="random")
    runner = BotRunner(
        recognizer=_ShopRec(cal=cal, templates=TemplateLibrary(), catalog=catalog),
        catalog=catalog,
        calibration=cal,
        runs_dir=tmp_path,
    )
    report = runner.run_live(
        controller=DryRunController(frames=[frame] * 6, resolution=(1752, 2800)),
        hero="random",
        max_matches=1,
        max_turns=1,
        poll_delay_s=0.0,
        collect_rewards=False,
        thought_feed=feed,
    )
    assert feed.hero == "mycella"
    rows = [json.loads(line) for line in report.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    corr_rows = [r for r in rows if r.get("event") == "hero_self_corrected"]
    assert len(corr_rows) == 1
    assert corr_rows[0]["from_hero"] == "skara"
    assert corr_rows[0]["to_hero"] == "mycella"
    assert corr_rows[0]["evidence"] == ["spore"]

    det_rows = [r for r in rows if r.get("event") == "random_hero_detected"]
    assert det_rows[-1]["rolled_hero"] == "mycella"
    assert det_rows[-1]["confirmed"] is True


def test_shared_items_never_receive_other_hero_penalty() -> None:
    """Shared items (Rock, Water Potion, Ginseng Root) must NEVER get `other_hero_*(-6.0)` on any hero."""
    catalog = load_full_catalog()

    for hero in ("skara", "mycella", "ronan", "chana", "enoch"):
        for iid, name, cost in (
            ("rock", "Rock", 1),
            ("water_potion", "Water Potion", 4),
            ("ginseng_root", "Ginseng Root", 4),
        ):
            assert (catalog.items[iid].hero or "").strip().lower() in ("", "shared", "neutral")
            tip = ItemTooltip(name=name, rarity="common", category="accessory", stamina_cost=0.0, is_bag=False, has_craft=True)
            _sc_cat, reason_cat = score_hero_offer(
                hero,
                tooltip=tip,
                item_id=iid,
                cost=cost,
                on_sale=False,
                round_num=2,
                unlocked_cells=14,
                weapons_count=1,
                empty_cells=6,
                catalog=catalog,
            )
            assert "other_hero_" not in reason_cat, f"{hero} got false penalty on {iid}: {reason_cat}"

            # Also verify when `catalog.items[iid].hero` is explicitly None (compiled catalog format).
            none_hero_item = catalog.items[iid].model_copy(update={"hero": None})
            none_cat = replace(catalog, items={**catalog.items, iid: none_hero_item})
            _sc_none, reason_none = score_hero_offer(
                hero,
                tooltip=tip,
                item_id=iid,
                cost=cost,
                on_sale=False,
                round_num=2,
                unlocked_cells=14,
                weapons_count=1,
                empty_cells=6,
                catalog=none_cat,
            )
            assert "other_hero_" not in reason_none, f"{hero} (hero=None) got false penalty on {iid}: {reason_none}"

            _sc_nocat, reason_nocat = score_hero_offer(
                hero,
                tooltip=tip,
                item_id=iid,
                cost=cost,
                on_sale=False,
                round_num=2,
                unlocked_cells=14,
                weapons_count=1,
                empty_cells=6,
                catalog=None,
            )
            assert "other_hero_" not in reason_nocat, f"{hero} (catalog=None) got false penalty on {iid}: {reason_nocat}"

    # Sanity check: a genuine hero-exclusive item (Spore -> Mycella) still gets other_hero_mycella on Skara,
    # and hero_mycella(+6.0) on Mycella.
    spore_tip = ItemTooltip(name="Spore", rarity="common", category="accessory", stamina_cost=0.0, is_bag=False, has_craft=True)
    sc_skara, r_skara = score_hero_offer(
        "skara",
        tooltip=spore_tip,
        item_id="spore",
        cost=2,
        on_sale=False,
        round_num=1,
        unlocked_cells=12,
        weapons_count=1,
        empty_cells=6,
        catalog=catalog,
    )
    sc_myc, r_myc = score_hero_offer(
        "mycella",
        tooltip=spore_tip,
        item_id="spore",
        cost=2,
        on_sale=False,
        round_num=1,
        unlocked_cells=12,
        weapons_count=1,
        empty_cells=6,
        catalog=catalog,
    )
    assert "other_hero_mycella(-6.0)" in r_skara
    assert "hero_mycella(+6.0)" in r_myc
    assert sc_myc > sc_skara


def _make_synthetic_tab_shop_frame_from_bgr(portrait_bgr: np.ndarray) -> np.ndarray:
    """Paste an arbitrary BGR portrait image into the circular 1752x2800 Tab S8+ SHOP HUD slot."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    frame = np.full((2800, 1752, 3), (45, 58, 72), dtype=np.uint8)
    play_x = int(cal.board_grid.x)
    play_w = int(cal.board_grid.width)
    rr = cal.hud_rois["round"]
    cx = play_x + round(play_w * 0.1505)
    cy = round(rr.y + rr.height * 0.5 + play_w * 0.0383)
    r = round(play_w * 0.118)
    diam = r * 2
    resized = cv2.resize(portrait_bgr, (diam, diam), interpolation=cv2.INTER_AREA)
    mask = np.zeros((diam, diam), dtype=np.uint8)
    cv2.circle(mask, (r, r), int(r * 0.92), 255, -1)
    roi = frame[cy - r : cy + r, cx - r : cx + r]
    roi[mask > 0] = resized[mask > 0]
    cv2.circle(frame, (cx, cy), r, (80, 175, 225), 14)
    return frame


def test_resolve_portrait_hero_name_handles_flat_skins_subdirs_and_multiword_heroes(
    tmp_path: Path,
) -> None:
    """Canonical hero name resolver strips variant suffixes cleanly and honors `<hero>/` subdirs."""
    root = tmp_path / "hero_portraits"
    assert _resolve_portrait_hero_name(root / "ronan.png", root) == "ronan"
    assert _resolve_portrait_hero_name(root / "ronan_skin01.png", root) == "ronan"
    assert _resolve_portrait_hero_name(root / "pepper_alt.png", root) == "pepper"
    assert _resolve_portrait_hero_name(root / "pepper_alt2.webp", root) == "pepper"
    assert _resolve_portrait_hero_name(root / "chana_learned_deadbeef.png", root) == "chana"
    assert _resolve_portrait_hero_name(root / "skara_2.jpg", root) == "skara"
    assert _resolve_portrait_hero_name(root / "hob_gang.png", root) == "hob_gang"
    assert _resolve_portrait_hero_name(root / "hob_gang_skin01.png", root) == "hob_gang"
    assert _resolve_portrait_hero_name(root / "pepper" / "alt.png", root) == "pepper"
    assert _resolve_portrait_hero_name(root / "hob_gang" / "learned_a1b2c3d4.png", root) == "hob_gang"


def test_per_hero_max_aggregation_preserves_margin_with_multiple_skins(tmp_path: Path) -> None:
    """Two nearly-identical skins for the same hero must NOT collapse `margin_over_second`."""
    best_h, best_s, margin = _aggregate_portrait_scores(
        ["pepper", "pepper", "chana"],
        [0.95, 0.94, 0.40],
    )
    assert best_h == "pepper"
    assert best_s == pytest.approx(0.95)
    assert margin == pytest.approx(0.55)

    # Also verify end-to-end inside Dinov2ItemMatcher.match_hero_portrait + runner Path B HSV.
    pdir = tmp_path / "portraits"
    (pdir / "pepper").mkdir(parents=True)
    pepper_img = np.full((120, 120, 3), (30, 140, 235), dtype=np.uint8)
    cv2.circle(pepper_img, (60, 60), 32, (20, 80, 210), -1)
    pepper_alt = pepper_img.copy()
    pepper_alt[55:65, 55:65] = (40, 150, 240)
    chana_img = np.full((120, 120, 3), (220, 90, 40), dtype=np.uint8)
    cv2.rectangle(chana_img, (25, 25), (95, 95), (245, 190, 60), -1)

    cv2.imwrite(str(pdir / "pepper.png"), pepper_img)
    cv2.imwrite(str(pdir / "pepper" / "pepper_skin01.png"), pepper_alt)
    cv2.imwrite(str(pdir / "chana.png"), chana_img)

    # Lightweight Dinov2ItemMatcher stub (avoids loading ONNX while exercising real cache & aggregation).
    matcher = Dinov2ItemMatcher.__new__(Dinov2ItemMatcher)
    matcher._portrait_cache = {}

    def _fake_embed_batch(
        bgr_list: list[np.ndarray], *, pad_value: tuple[int, ...] = _BAG_BACKDROP_BGR
    ) -> np.ndarray:
        del pad_value
        vecs: list[np.ndarray] = []
        for img in bgr_list:
            mean_bgr = img.mean(axis=(0, 1)).astype(np.float32)
            v = np.zeros(8, dtype=np.float32)
            v[:3] = mean_bgr
            v[3] = float(img.std())
            norm = float(np.linalg.norm(v))
            vecs.append(v / max(norm, 1e-6))
        return np.vstack(vecs)

    matcher._embed_batch = _fake_embed_batch  # type: ignore[method-assign]

    h_dino, sc_dino, m_dino = matcher.match_hero_portrait(pepper_img, pdir)
    assert h_dino == "pepper"
    assert sc_dino > 0.90
    assert m_dino > 0.30, f"Margin collapsed across pepper skins: {m_dino}"

    # Verify cache invalidates automatically when a new learned skin is added in-process.
    sig_before = next(iter(matcher._portrait_cache.values()))[0]
    (pdir / "ronan").mkdir(parents=True)
    ronan_img = np.full((120, 120, 3), (40, 210, 80), dtype=np.uint8)
    cv2.circle(ronan_img, (60, 60), 28, (20, 140, 40), -1)
    cv2.imwrite(str(pdir / "ronan" / "learned_1234abcd.png"), ronan_img)
    h_ronan, sc_ronan, m_ronan = matcher.match_hero_portrait(ronan_img, pdir)
    sig_after = next(iter(matcher._portrait_cache.values()))[0]
    assert sig_after != sig_before
    assert h_ronan == "ronan"
    assert sc_ronan > 0.90 and m_ronan > 0.20

    # Runner Path B HSV+NCC also preserves margin across multiple pepper skins.
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    frame = _make_synthetic_tab_shop_frame_from_bgr(pepper_img)
    h_hsv, src_hsv = _match_shop_portrait(frame, cal, dinov2_matcher=None, portraits_dir=pdir)
    assert h_hsv == "pepper"
    assert src_hsv.startswith("portrait_hsv("), f"Expected non-tentative HSV match, got {src_hsv}"


def test_rgba_transparent_alt_skin_compositing_and_matching(tmp_path: Path) -> None:
    """RGBA transparent landscape wiki skins (225x315) composite onto `_BAG_BACKDROP_BGR` and match cleanly."""
    rgba = np.zeros((225, 315, 4), dtype=np.uint8)
    # Draw an opaque emerald-green portrait head in the center square, leaving borders transparent.
    cv2.circle(rgba, (157, 112), 75, (60, 200, 90, 255), -1)
    cv2.circle(rgba, (157, 90), 25, (40, 240, 220, 255), -1)
    skin_path = tmp_path / "enoch_skin01.png"
    cv2.imwrite(str(skin_path), rgba)

    norm_bgr = _load_normalized_portrait_bgr(skin_path)
    assert norm_bgr is not None
    assert norm_bgr.shape == (225, 225, 3), f"Expected center-square crop (225, 225, 3), got {norm_bgr.shape}"
    # Corner pixel was alpha=0 -> blended cleanly to _BAG_BACKDROP_BGR.
    assert tuple(int(v) for v in norm_bgr[0, 0]) == _BAG_BACKDROP_BGR
    # Center pixel was opaque -> preserved foreground color.
    assert int(norm_bgr[112, 112, 1]) >= 195

    # Verify imported wiki alt skins in data/hero_portraits/<hero>/ match their canonical hero.
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    for hero_name, skin_rel in (
        ("ronan", "ronan/ronan_skin01.png"),
        ("pepper", "pepper/pepper_skin01.png"),
        ("chana", "chana/chana_skin01.png"),
        ("buzz", "buzz/buzz_skin01.png"),
        ("nymphedora", "nymphedora/nymphedora_skin01.png"),
    ):
        p = Path("data/hero_portraits") / skin_rel
        assert p.exists(), f"Missing imported alt skin: {p}"
        skin_bgr = _load_normalized_portrait_bgr(p)
        assert skin_bgr is not None
        frame = _make_synthetic_tab_shop_frame_from_bgr(skin_bgr)
        matched_h, src = _match_shop_portrait(frame, cal, dinov2_matcher=None)
        assert matched_h == hero_name, f"{skin_rel}: expected {hero_name}, got {matched_h} ({src})"


def test_maybe_learn_hero_portrait_live_cap_and_guards(tmp_path: Path) -> None:
    """`_maybe_learn_hero_portrait` saves unseen skins on live confirmation, caps at 5, and skips dry-run/high-score."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    pdir = tmp_path / "hero_portraits"
    pdir.mkdir()

    # Create a distinctive synthetic portrait frame (unseen skin for mycella).
    unseen_bgr = np.full((160, 160, 3), (180, 60, 210), dtype=np.uint8)
    cv2.circle(unseen_bgr, (80, 80), 45, (40, 220, 240), -1)
    cv2.rectangle(unseen_bgr, (50, 55), (110, 75), (20, 40, 180), -1)
    frame_unseen = _make_synthetic_tab_shop_frame_from_bgr(unseen_bgr)

    # 1. Dry-run (`poll_delay_s=0.0`) must NEVER write to disk.
    assert (
        _maybe_learn_hero_portrait(
            frame_unseen, cal, "mycella", dinov2_matcher=None, portraits_dir=pdir, poll_delay_s=0.0
        )
        is None
    )
    assert not (pdir / "mycella").exists()

    # 2. Live run (`poll_delay_s=0.5`) with low-score / unmatched crop saves atomically to `<hero>/learned_<sha1>.png`.
    class _LowScoreMatcher:
        def match_hero_portrait(
            self, portrait_bgr: np.ndarray, portraits_dir: Path, *, mask_u8: np.ndarray | None = None
        ) -> tuple[str | None, float, float]:
            del portrait_bgr, portraits_dir, mask_u8
            return "skara", 0.62, 0.05

    saved = _maybe_learn_hero_portrait(
        frame_unseen,
        cal,
        "mycella",
        dinov2_matcher=_LowScoreMatcher(),
        portraits_dir=pdir,
        poll_delay_s=0.5,
    )
    assert saved is not None
    assert saved.parent == pdir / "mycella"
    assert saved.name.startswith("learned_") and saved.suffix == ".png"
    assert saved.exists()
    assert not list((pdir / "mycella").glob(".tmp_*"))

    # 3. Already-high-score (`>= 0.85` for the confirmed hero) skips saving.
    class _HighScoreMatcher:
        def match_hero_portrait(
            self, portrait_bgr: np.ndarray, portraits_dir: Path, *, mask_u8: np.ndarray | None = None
        ) -> tuple[str | None, float, float]:
            del portrait_bgr, portraits_dir, mask_u8
            return "mycella", 0.92, 0.40

    assert (
        _maybe_learn_hero_portrait(
            frame_unseen,
            cal,
            "mycella",
            dinov2_matcher=_HighScoreMatcher(),
            portraits_dir=pdir,
            poll_delay_s=0.5,
        )
        is None
    )
    assert len(list((pdir / "mycella").glob("learned_*.png"))) == 1

    # 4. Cap at max 5 learned files per hero (add 4 more distinct crops -> 5 total; 6th returns None).
    for idx in range(1, 7):
        variant = unseen_bgr.copy()
        cv2.circle(variant, (30 + idx * 15, 30 + idx * 12), 18, (idx * 35, 255 - idx * 30, 120), -1)
        f_var = _make_synthetic_tab_shop_frame_from_bgr(variant)
        res = _maybe_learn_hero_portrait(
            f_var,
            cal,
            "mycella",
            dinov2_matcher=_LowScoreMatcher(),
            portraits_dir=pdir,
            poll_delay_s=0.5,
        )
        if idx <= 4:
            assert res is not None, f"Expected save for variant {idx}"
        else:
            assert res is None, f"Expected max-5 cap to block variant {idx}"
    assert len(list((pdir / "mycella").glob("learned_*.png"))) == 5
