"""Regression tests for fail-closed Banish safety, live gold resync, and 1752x2800 gold OCR fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from backpack_brawl_bot.automation import actions as actions_mod
from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.board_geometry import _button_center
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.shop_ops import _is_banish_overlay_open
from backpack_brawl_bot.models import (
    Coord,
    GameState,
    GridState,
    ScreenState,
    ShopOffer,
    load_full_catalog,
)
from backpack_brawl_bot.state import PersistentBoardTracker
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    CalibrationConfig,
    TemplateLibrary,
    load_calibration,
)
from backpack_brawl_bot.vision.ocr import OcrBox


def _bright_shop_frame(cal: CalibrationConfig, val: int = 135) -> np.ndarray:
    """Create a bright synthetic SHOP frame matching `cal.resolution`."""
    return np.full((cal.resolution.height, cal.resolution.width, 3), val, dtype=np.uint8)


def _dimmed_banish_frame(cal: CalibrationConfig, board_val: int = 55) -> np.ndarray:
    """Create a synthetic frame with the board region dimmed by the Banish overlay."""
    frame = _bright_shop_frame(cal, val=135)
    bg = cal.board_grid
    frame[bg.y : bg.y + bg.height, bg.x : bg.x + bg.width] = board_val
    return frame


def _purple_vortex_frame(cal: CalibrationConfig) -> np.ndarray:
    """Create a synthetic frame with a purple/violet Banish vortex in the board center."""
    frame = _bright_shop_frame(cal, val=135)
    bg = cal.board_grid
    vx0 = bg.x + int(bg.width * 0.25)
    vx1 = bg.x + int(bg.width * 0.75)
    vy0 = bg.y + int(bg.height * 0.20)
    vy1 = bg.y + int(bg.height * 0.80)
    # BGR purple (B=190, G=50, R=170 -> HSV H~146, S~188, V~190).
    frame[vy0:vy1, vx0:vx1] = (190, 50, 170)
    return frame


class _GoldByFrameRecognizer(BoardRecognizer):
    """BoardRecognizer test double returning per-frame gold values and optional OCR."""

    def __init__(
        self,
        cal: CalibrationConfig,
        catalog: Any,
        gold_sequence: list[int | None],
        ocr_fn: Any = None,
    ) -> None:
        super().__init__(cal=cal, templates=TemplateLibrary(), catalog=catalog, ocr_fn=ocr_fn)
        self._gold_seq = list(gold_sequence)
        self.gold_read_frames: list[np.ndarray] = []

    def parse_hud_int(self, image: np.ndarray, roi_name: str) -> int | None:
        if roi_name == "gold":
            self.gold_read_frames.append(image)
            if self._gold_seq:
                return self._gold_seq.pop(0)
            return None
        return None


def test_is_banish_overlay_open_positive_and_negative_signals() -> None:
    """_is_banish_overlay_open fails closed on unchanged boards and detects dim, purple, or OCR."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    bright = _bright_shop_frame(cal, val=135)
    dimmed = _dimmed_banish_frame(cal, board_val=55)
    purple = _purple_vortex_frame(cal)

    assert _is_banish_overlay_open(bright, bright.copy(), cal) is False
    assert _is_banish_overlay_open(bright, None, cal) is False
    assert _is_banish_overlay_open(bright, dimmed, cal) is True
    assert _is_banish_overlay_open(bright, purple, cal) is True
    # Already-purple items on the board before clicking must NOT false-positive when unchanged.
    assert _is_banish_overlay_open(purple, purple.copy(), cal) is False

    # OCR keyword match inside the board/overlay region positively confirms open.
    class _BanishOcr:
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [OcrBox(text="Drag item to Banish", score=0.95, x=100, y=100, w=300, h=50)]

    assert _is_banish_overlay_open(bright, bright.copy(), cal, ocr_fn=_BanishOcr()) is True


def test_banish_overlay_fails_to_open_never_drags_shop_item() -> None:
    """When the Banish overlay fails to open, _try_banish_junk MUST abort with 0 drags."""
    cat = load_full_catalog()
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    bright = _bright_shop_frame(cal, val=135)
    # Frames: before_frame (bright), open_frame (still bright — overlay did NOT open).
    ctrl = DryRunController(frames=[bright, bright.copy()])
    rec = _GoldByFrameRecognizer(cal=cal, catalog=cat, gold_sequence=[18])
    action = BackpackShopTurnAction(
        recognizer=rec, catalog=cat, calibration=cal, controller=ctrl, settle_delay_s=0.05
    )
    action._sleep = lambda _s: None  # type: ignore[method-assign]

    ops: list[dict[str, Any]] = []
    offer = ShopOffer(slot_index=0, item_id="carp", cost=5, drag_xy=(560, 600))
    ok, cost = action._try_banish_junk(
        offer, cal, gold=18, executed_ops=ops, rarity="rare", item_name="Carp"
    )

    drags = [g for g in ctrl.gesture_log if g["op"] == "drag"]
    clicks = [g for g in ctrl.gesture_log if g["op"] == "click"]
    assert ok is False and cost == 0
    assert action._banish_uses == 0
    assert ops == []
    assert len(drags) == 0, "Must NEVER drag a shop item when Banish overlay is not confirmed open"
    assert len(clicks) == 1
    assert action._last_banish_after_gold == 18


def test_banish_auto_closed_after_drag_never_clicks_button_again() -> None:
    """When Banish auto-closes after drag, _try_banish_junk never toggles btn a 2nd time."""
    cat = load_full_catalog()
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    bright = _bright_shop_frame(cal, val=135)
    dimmed = _dimmed_banish_frame(cal, board_val=55)

    # Case A: Exact banish success (10g -> 9g) with auto-close.
    ctrl_ok = DryRunController(frames=[bright, dimmed, bright.copy()])
    rec_ok = _GoldByFrameRecognizer(cal=cal, catalog=cat, gold_sequence=[9])
    act_ok = BackpackShopTurnAction(
        recognizer=rec_ok, catalog=cat, calibration=cal, controller=ctrl_ok, settle_delay_s=0.05
    )
    act_ok._sleep = lambda _s: None  # type: ignore[method-assign]
    ops_ok: list[dict[str, Any]] = []
    offer = ShopOffer(slot_index=1, item_id="fly_agaric", cost=6, drag_xy=(1100, 560))

    ok, cost = act_ok._try_banish_junk(
        offer, cal, gold=10, executed_ops=ops_ok, rarity="rare", item_name="Fly Agaric"
    )
    assert ok is True and cost == 1
    assert act_ok._banish_uses == 1
    assert act_ok._last_banish_after_gold == 9
    assert len([g for g in ctrl_ok.gesture_log if g["op"] == "drag"]) == 1
    assert len([g for g in ctrl_ok.gesture_log if g["op"] == "click"]) == 1
    assert ops_ok[-1]["kind"] == "banish"

    # Case B: Gold mismatch (10g -> 7g accidental buy) with overlay already closed -> NO 2nd click!
    ctrl_mm = DryRunController(frames=[bright, dimmed, bright.copy()])
    rec_mm = _GoldByFrameRecognizer(cal=cal, catalog=cat, gold_sequence=[7])
    act_mm = BackpackShopTurnAction(
        recognizer=rec_mm, catalog=cat, calibration=cal, controller=ctrl_mm, settle_delay_s=0.05
    )
    act_mm._sleep = lambda _s: None  # type: ignore[method-assign]
    ops_mm: list[dict[str, Any]] = []

    ok_mm, cost_mm = act_mm._try_banish_junk(
        offer, cal, gold=10, executed_ops=ops_mm, rarity="rare", item_name="Fly Agaric"
    )
    assert ok_mm is False and cost_mm == 0
    assert act_mm._banish_uses == 0
    assert act_mm._last_banish_after_gold == 7
    assert len([g for g in ctrl_mm.gesture_log if g["op"] == "drag"]) == 1
    assert len([g for g in ctrl_mm.gesture_log if g["op"] == "click"]) == 1

    # Case C: Gold OCR returns None (both initial read and retry) with overlay closed -> NO 2nd click!
    ctrl_none = DryRunController(frames=[bright, dimmed, bright.copy(), bright.copy()])
    rec_none = _GoldByFrameRecognizer(cal=cal, catalog=cat, gold_sequence=[None, None])
    act_none = BackpackShopTurnAction(
        recognizer=rec_none, catalog=cat, calibration=cal, controller=ctrl_none, settle_delay_s=0.05
    )
    act_none._sleep = lambda _s: None  # type: ignore[method-assign]

    ok_n, cost_n = act_none._try_banish_junk(
        offer, cal, gold=10, executed_ops=[], rarity="rare", item_name="Fly Agaric"
    )
    assert ok_n is False and cost_n == 0
    assert act_none._banish_uses == 0
    assert act_none._last_banish_after_gold is None
    assert len([g for g in ctrl_none.gesture_log if g["op"] == "click"]) == 1


def test_banish_still_open_after_drag_closes_once_before_reading_gold() -> None:
    """If Banish overlay remains open after drag, click btn once to close BEFORE reading gold."""
    cat = load_full_catalog()
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    bright = _bright_shop_frame(cal, val=135)
    dimmed = _dimmed_banish_frame(cal, board_val=55)
    closed_bright = _bright_shop_frame(cal, val=140)

    # before=bright, open=dimmed, post-drag=still dimmed, post-close=closed_bright (gold=9).
    ctrl = DryRunController(frames=[bright, dimmed, dimmed.copy(), closed_bright])
    rec = _GoldByFrameRecognizer(cal=cal, catalog=cat, gold_sequence=[9])
    action = BackpackShopTurnAction(
        recognizer=rec, catalog=cat, calibration=cal, controller=ctrl, settle_delay_s=0.05
    )
    action._sleep = lambda _s: None  # type: ignore[method-assign]

    ops: list[dict[str, Any]] = []
    offer = ShopOffer(slot_index=2, item_id="death_essence", cost=9, drag_xy=(480, 1000))
    ok, cost = action._try_banish_junk(
        offer, cal, gold=10, executed_ops=ops, rarity="epic", item_name="Death Essence"
    )

    btn = _button_center(cal, "banish")
    clicks = [g for g in ctrl.gesture_log if g["op"] == "click"]
    assert ok is True and cost == 1
    assert action._banish_uses == 1
    assert len(clicks) == 2
    assert btn is not None
    assert (clicks[0]["x"], clicks[0]["y"]) == btn
    assert (clicks[1]["x"], clicks[1]["y"]) == btn
    # Gold was read ONLY from the closed undimmed frame (mean 140), never from the dimmed frame.
    assert len(rec.gold_read_frames) == 1
    assert float(rec.gold_read_frames[0].mean()) == 140.0


def test_execute_turn_breaks_banish_loop_and_resyncs_gold_on_mismatch(monkeypatch: Any) -> None:
    """On Banish mismatch (10g -> 4g), actions.py breaks out immediately, never chains to a 2nd item, and resyncs gold before reroll."""
    cat = load_full_catalog()
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    bright = _bright_shop_frame(cal, val=135)

    # Two real Rare/Epic catalog items scored as negative junk so both enter banish_pool.
    epic_id = next(
        iid
        for iid, idef in cat.items.items()
        if str(idef.rarity).lower() == "epic" and not idef.is_bag
    )
    rare_id = next(
        iid
        for iid, idef in cat.items.items()
        if str(idef.rarity).lower() == "rare" and not idef.is_bag
    )
    offer_0 = ShopOffer(slot_index=0, item_id=epic_id, cost=12, drag_xy=(560, 600))
    offer_1 = ShopOffer(slot_index=1, item_id=rare_id, cost=12, drag_xy=(1140, 560))

    mask = [[False] * 9 for _ in range(6)]
    for r in range(2, 5):
        for c in range(2, 6):
            mask[r][c] = True

    live_gold = {"value": 10}

    class _TurnRecognizer:
        ocr_fn = None

        def classify_screen(self, _img: np.ndarray) -> tuple[ScreenState, float]:
            return ScreenState.SHOP, 0.99

        def parse_hud(
            self,
            _img: np.ndarray,
            *,
            gold_only: bool = False,
            previous_hud: dict[str, int | None] | None = None,
        ) -> dict[str, int | None]:
            del gold_only, previous_hud
            return {"gold": live_gold["value"], "round": 6, "lives": 5, "trophies": 3}

        def parse_hud_int(self, _img: np.ndarray, roi_name: str) -> int | None:
            if roi_name == "gold":
                return live_gold["value"]
            return None

        def parse_grid(
            self, _img: np.ndarray, *, skip_item_templates: bool = False
        ) -> GridState:
            del skip_item_templates
            return GridState(rows=6, cols=9, unlocked_mask=[list(r) for r in mask])

        def parse_shop(self, _img: np.ndarray) -> list[ShopOffer]:
            return [offer_0, offer_1]

        def detect_live_shop_offers(self, _img: np.ndarray) -> list[ShopOffer]:
            return [offer_0, offer_1]

        def detect_occupied_cells(
            self, _img: np.ndarray, _mask: list[list[bool]]
        ) -> set[Coord]:
            return set()

        def detect_open_floor_cells(self, _img: np.ndarray) -> set[Coord]:
            return set()

    tracker = PersistentBoardTracker(hero="ronan", rows=6, cols=9)
    tracker.unlocked_mask = [list(r) for r in mask]
    tracker.gold = 10
    tracker.round_num = 6

    ctrl = DryRunController(frames=[bright])
    rec = _TurnRecognizer()
    action = BackpackShopTurnAction(
        recognizer=rec,  # type: ignore[arg-type]
        catalog=cat,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.05,
        hero="ronan",
        tracker=tracker,
    )
    action._sleep = lambda _s: None  # type: ignore[method-assign]
    action._dinov2_matcher = None
    action._obb_detector = None
    action._shop_matcher = None
    action._macro_director = None

    monkeypatch.setattr(actions_mod, "score_hero_offer", lambda *_a, **_kw: (-25.0, "test_junk"))
    monkeypatch.setattr(
        BackpackShopTurnAction,
        "_handle_preturn_relic_or_boon",
        lambda _s, lf, cs, _cal, wb, _ops, _fn: (lf, cs, wb),
    )
    monkeypatch.setattr(
        BackpackShopTurnAction,
        "_rescue_storage_sweep",
        lambda _s, lf, cs, *_a, **_kw: (lf, cs),
    )
    monkeypatch.setattr(
        BackpackShopTurnAction,
        "_finalize_prefight_and_fight",
        lambda _s, lf, cs, *_a, **_kw: (lf, cs, []),
    )

    banish_calls: list[str] = []
    captured_ops: list[dict[str, Any]] | None = None

    def _fake_banish_mismatch(
        _self: Any,
        offer: ShopOffer,
        _cal: CalibrationConfig,
        _gold: int,
        _ops: list[dict[str, Any]],
        *,
        rarity: str | None = None,
        item_name: str = "",
    ) -> tuple[bool, int]:
        nonlocal captured_ops
        del offer, rarity
        captured_ops = _ops
        banish_calls.append(item_name)
        # Simulate accidental purchase burning 10g -> 4g (below Round 6 reroll floor of 6g!).
        live_gold["value"] = 4
        _self._last_banish_after_gold = 4
        return False, 0

    monkeypatch.setattr(BackpackShopTurnAction, "_try_banish_junk", _fake_banish_mismatch)

    init_state = GameState(
        screen=ScreenState.SHOP,
        round_num=6,
        gold=10,
        lives=5,
        trophies=3,
        grid=GridState(rows=6, cols=9, unlocked_mask=[list(r) for r in mask]),
        shop_offers=[offer_0, offer_1],
    )
    summary = action.execute_turn(
        init_state,
        frame_shape=(cal.resolution.height, cal.resolution.width),
        initial_frame=bright,
    )

    # 1. Must have attempted Banish AT MOST ONCE — never chained to the 2nd item!
    assert len(banish_calls) == 1
    # 2. Tracker gold must be resynced to live 4g (NOT stale 10g).
    assert tracker.gold == 4
    assert summary["gold"] == 4
    # 3. Because gold was resynced to 4g (< 6g Round-6 reroll floor), 0 rerolls executed!
    assert summary["rerolls"] == 0
    assert captured_ops is not None
    assert not any(op.get("kind") == "reroll" for op in captured_ops)


def test_execute_turn_resyncs_gold_before_reroll_when_above_floor(monkeypatch: Any) -> None:
    """When Banish mismatches (10g -> 7g, still above 6g floor), reroll sees live gold_before=7, never stale 10."""
    cat = load_full_catalog()
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    bright = _bright_shop_frame(cal, val=135)

    epic_id = next(
        iid
        for iid, idef in cat.items.items()
        if str(idef.rarity).lower() == "epic" and not idef.is_bag
    )
    rare_id = next(
        iid
        for iid, idef in cat.items.items()
        if str(idef.rarity).lower() == "rare" and not idef.is_bag
    )
    offer_0 = ShopOffer(slot_index=0, item_id=epic_id, cost=12, drag_xy=(560, 600))
    offer_1 = ShopOffer(slot_index=1, item_id=rare_id, cost=12, drag_xy=(1140, 560))

    mask = [[False] * 9 for _ in range(6)]
    for r in range(2, 5):
        for c in range(2, 6):
            mask[r][c] = True

    live_gold = {"value": 10}

    class _TurnRecognizer:
        ocr_fn = None

        def classify_screen(self, _img: np.ndarray) -> tuple[ScreenState, float]:
            return ScreenState.SHOP, 0.99

        def parse_hud(
            self,
            _img: np.ndarray,
            *,
            gold_only: bool = False,
            previous_hud: dict[str, int | None] | None = None,
        ) -> dict[str, int | None]:
            del gold_only, previous_hud
            return {"gold": live_gold["value"], "round": 6, "lives": 5, "trophies": 3}

        def parse_hud_int(self, _img: np.ndarray, roi_name: str) -> int | None:
            if roi_name == "gold":
                return live_gold["value"]
            return None

        def parse_grid(
            self, _img: np.ndarray, *, skip_item_templates: bool = False
        ) -> GridState:
            del skip_item_templates
            return GridState(rows=6, cols=9, unlocked_mask=[list(r) for r in mask])

        def parse_shop(self, _img: np.ndarray) -> list[ShopOffer]:
            return [offer_0, offer_1]

        def detect_live_shop_offers(self, _img: np.ndarray) -> list[ShopOffer]:
            return [offer_0, offer_1]

        def detect_occupied_cells(
            self, _img: np.ndarray, _mask: list[list[bool]]
        ) -> set[Coord]:
            return set()

        def detect_open_floor_cells(self, _img: np.ndarray) -> set[Coord]:
            return set()

    tracker = PersistentBoardTracker(hero="ronan", rows=6, cols=9)
    tracker.unlocked_mask = [list(r) for r in mask]
    tracker.gold = 10
    tracker.round_num = 6

    ctrl = DryRunController(frames=[bright])
    rec = _TurnRecognizer()
    action = BackpackShopTurnAction(
        recognizer=rec,  # type: ignore[arg-type]
        catalog=cat,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.05,
        hero="ronan",
        tracker=tracker,
    )
    action._sleep = lambda _s: None  # type: ignore[method-assign]
    action._dinov2_matcher = None
    action._obb_detector = None
    action._shop_matcher = None
    action._macro_director = None

    monkeypatch.setattr(actions_mod, "score_hero_offer", lambda *_a, **_kw: (-25.0, "test_junk"))
    monkeypatch.setattr(actions_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        BackpackShopTurnAction,
        "_handle_preturn_relic_or_boon",
        lambda _s, lf, cs, _cal, wb, _ops, _fn: (lf, cs, wb),
    )
    monkeypatch.setattr(
        BackpackShopTurnAction,
        "_rescue_storage_sweep",
        lambda _s, lf, cs, *_a, **_kw: (lf, cs),
    )
    monkeypatch.setattr(
        BackpackShopTurnAction,
        "_finalize_prefight_and_fight",
        lambda _s, lf, cs, *_a, **_kw: (lf, cs, []),
    )

    banish_calls: list[str] = []
    captured_ops: list[dict[str, Any]] | None = None

    def _fake_banish_mismatch(
        _self: Any,
        offer: ShopOffer,
        _cal: CalibrationConfig,
        _gold: int,
        _ops: list[dict[str, Any]],
        *,
        rarity: str | None = None,
        item_name: str = "",
    ) -> tuple[bool, int]:
        nonlocal captured_ops
        del offer, rarity
        captured_ops = _ops
        banish_calls.append(item_name)
        live_gold["value"] = 7
        _self._last_banish_after_gold = 7
        return False, 0

    monkeypatch.setattr(BackpackShopTurnAction, "_try_banish_junk", _fake_banish_mismatch)

    init_state = GameState(
        screen=ScreenState.SHOP,
        round_num=6,
        gold=10,
        lives=5,
        trophies=3,
        grid=GridState(rows=6, cols=9, unlocked_mask=[list(r) for r in mask]),
        shop_offers=[offer_0, offer_1],
    )
    action.execute_turn(
        init_state,
        frame_shape=(cal.resolution.height, cal.resolution.width),
        initial_frame=bright,
    )

    # First pass must attempt Banish only once (never chain 2nd item), and first reroll must use live 7g.
    assert len(banish_calls) >= 1
    assert captured_ops is not None
    reroll_ops = [op for op in captured_ops if op.get("kind") == "reroll"]
    assert len(reroll_ops) >= 1
    assert reroll_ops[0]["gold_before"] == 7
    assert tracker.gold <= 7


def test_parse_hud_int_gold_fallback_band_anchored_to_1752x2800_gold_roi() -> None:
    """parse_hud_int('gold') fallback band anchors to scaled.hud_rois['gold'] on 1752x2800."""
    cal = load_calibration(Path("config/calibration_1752x2800.yaml"))
    g_roi = cal.hud_rois["gold"]  # {x: 910, y: 1275, width: 120, height: 115}

    img = np.zeros((2800, 1752, 3), dtype=np.uint8)
    # Place unique bright marker inside the calibrated gold ROI (950, 1320).
    img[g_roi.y + 40 : g_roi.y + 60, g_roi.x + 30 : g_roi.x + 50] = (0, 255, 255)
    # Place a distinct marker at the OLD broken 1080x2400 hardcoded offset (400, 1120).
    img[1110:1130, 390:410] = (255, 0, 0)

    captured_bands: list[np.ndarray] = []

    class _FallbackGoldOcr:
        def __call__(self, _crop: np.ndarray) -> str:
            # Force primary ROI OCR miss so fallback band executes.
            return ""

        def detect_boxes(
            self, band: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del offset_xy
            captured_bands.append(band)
            # Return two numbers: true gold "14" near gold center (cx~180) and a far-right
            # neighbor distractor "5" (cx~340, overlapping Crafting Hammer).
            return [
                OcrBox(text="14", score=0.96, x=155, y=55, w=50, h=45),
                OcrBox(text="5", score=0.94, x=325, y=55, w=30, h=45),
            ]

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), ocr_fn=_FallbackGoldOcr())
    parsed = rec.parse_hud_int(img, "gold")

    assert parsed == 14
    assert len(captured_bands) == 1
    band = captured_bands[0]
    # Expected band: x in [910-120, 910+240] -> width 360; y in [1275-20, 1275+115+20] -> height 155.
    assert band.shape == (g_roi.height + 40, g_roi.width * 3, 3)
    # Calibrated gold marker (0, 255, 255) MUST be inside the band; old (255, 0, 0) marker MUST NOT.
    assert bool(np.any((band[:, :, 1] == 255) & (band[:, :, 2] == 255)))
    assert not bool(np.any((band[:, :, 0] == 255) & (band[:, :, 1] == 0)))
