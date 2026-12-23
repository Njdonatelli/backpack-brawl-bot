"""Unit tests for hero-aware `score_hero_offer` Storage selling and rescue prioritization."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
from backpack_brawl_bot.automation.controller import DryRunController
from backpack_brawl_bot.automation.storage_ops import evaluate_storage_item_for_hero
from backpack_brawl_bot.models import (
    Catalog,
    Coord,
    GameState,
    GridState,
    ItemDef,
    PlacedItem,
    RecipeDef,
    ScreenState,
)
from backpack_brawl_bot.models.catalog_compiler import load_compiled_catalog
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.state.board_tracker import PersistentBoardTracker, TrackedItem
from backpack_brawl_bot.vision import (
    BoardRecognizer,
    CalibrationConfig,
    TemplateLibrary,
    load_calibration,
)


def _make_cal() -> CalibrationConfig:
    return load_calibration().scale_to(1600, 720)


@lru_cache(maxsize=1)
def _compiled_catalog() -> Catalog:
    cat = load_compiled_catalog()
    assert cat is not None
    return cat


def _full_unlocked_mask() -> list[list[bool]]:
    return [[True] * 9 for _ in range(6)]


def _make_storage_frame(blobs: list[tuple[int, int, int, int, tuple[int, int, int]]]) -> np.ndarray:
    """Create a 1600x720 frame with dark Storage backdrop and bright rectangular item blobs."""
    frame = np.full((1600, 720, 3), (24, 22, 20), dtype=np.uint8)
    for x1, y1, x2, y2, bgr in blobs:
        frame[y1:y2, x1:x2] = bgr
    return frame


def _run_sell_sweep(
    *,
    catalog: Catalog,
    hero: str,
    ocr_texts: list[str] | None,
    board_ids: list[str],
    storage_ids: list[str] | None = None,
    round_num: int = 8,
    dinov2_dets: list[dict[str, Any]] | None = None,
    no_ocr: bool = False,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[int, list[dict[str, Any]], list[tuple[str, str]]]:
    """Run `_sell_storage_sweep` on a single 1x1 Storage blob at (130, 1470) and capture sells & thoughts."""
    monkeypatch.setattr("backpack_brawl_bot.automation.storage_ops.time.sleep", lambda _s: None)
    monkeypatch.setattr("backpack_brawl_bot.vision.tooltip.time.sleep", lambda _s: None)

    cal = _make_cal()
    frame_item = _make_storage_frame([(90, 1430, 170, 1510, (70, 180, 220))])
    frame_empty = _make_storage_frame([])
    mask = _full_unlocked_mask()

    class _FakeOCR:
        def detect_boxes(self, _img: np.ndarray) -> list[SimpleNamespace]:
            return [SimpleNamespace(text=t) for t in (ocr_texts or ())]

    class _FakeRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(
                cal=cal,
                templates=TemplateLibrary(),
                catalog=catalog,
                ocr_fn=None if no_ocr else _FakeOCR(),
            )

        def parse_hud_int(self, _img: np.ndarray, _field: str) -> int | None:
            return 12

    class _FakeCtrl:
        def __init__(self) -> None:
            self.sold = False
            self.modal_open = False
            self.drags: list[tuple[int, int, int, int]] = []
            self.clicks: list[tuple[int, int]] = []

        def click(self, x: int, y: int) -> None:
            self.clicks.append((x, y))
            self.modal_open = x > 100

        def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 260) -> None:
            del duration_ms
            self.drags.append((x1, y1, x2, y2))
            self.sold = True
            self.modal_open = False

        def screencap(self) -> np.ndarray:
            if self.sold:
                return frame_empty.copy()
            if self.modal_open:
                modal = frame_item.copy()
                modal[250:750, 100:620] = (180, 180, 180)
                return modal
            return frame_item.copy()

    tracker = PersistentBoardTracker(unlocked_mask=mask, gold=12, round_num=round_num)
    tracker.placed_items = [
        TrackedItem(instance_id=f"b{idx}", item_id=iid, origin=Coord(row=0, col=idx % 9))
        for idx, iid in enumerate(board_ids)
    ]
    tracker.storage_items = list(storage_ids or ())

    ctrl = _FakeCtrl()
    action = BackpackShopTurnAction(
        recognizer=_FakeRec(),
        catalog=catalog,
        calibration=cal,
        controller=ctrl,  # type: ignore[arg-type]
        tracker=tracker,
        settle_delay_s=0.01,
        hero=hero,
    )
    thoughts: list[tuple[str, str]] = []
    action._think = lambda tag, msg, **_kw: thoughts.append((tag, msg))  # type: ignore[method-assign]
    if dinov2_dets is not None:
        action._last_visual_sync = {
            "storage_detections": dinov2_dets,
            "board_ids": list(board_ids),
            "storage_ids": list(storage_ids or ()),
        }

    state = GameState(
        screen=ScreenState.SHOP,
        hero=hero,
        round_num=round_num,
        gold=12,
        grid=GridState(
            rows=6,
            cols=9,
            unlocked_mask=mask,
            placed_items=[
                PlacedItem(instance_id=f"p{idx}", item_id=iid, origin=Coord(row=0, col=idx % 9))
                for idx, iid in enumerate(board_ids)
            ],
            storage_items=list(storage_ids or ()),
        ),
    )
    ops: list[dict[str, Any]] = []
    _, _, sold = action._sell_storage_sweep(frame_item, state, cal, ops, max_sells=2)
    return sold, ops, thoughts


@pytest.mark.parametrize(
    ("item_id", "title", "subtitle"),
    [
        ("magic_essence", "Magic Essence", "Epic Accessory"),
        ("mana_potion", "Mana Potion", "Epic Potion"),
        ("mana_crystal", "Mana Crystal", "Rare Accessory"),
        ("starbloom", "Starbloom", "Common Plant"),
        ("night_dahlia", "Night Dahlia", "Rare Plant"),
    ],
)
def test_ronan_sells_dead_mana_storage_items_without_mana_spender(
    monkeypatch: pytest.MonkeyPatch,
    item_id: str,
    title: str,
    subtitle: str,
) -> None:
    """Ronan with no mana spenders sells Magic Essence, Mana Potion, Rare Mana Crystal, Starbloom, and Night Dahlia."""
    cat = _compiled_catalog()
    sold, ops, thoughts = _run_sell_sweep(
        catalog=cat,
        hero="ronan",
        ocr_texts=[title, subtitle],
        board_ids=["fanged_axe", "jagged_blade", "spiked_shield", "banana"],
        storage_ids=[item_id],
        # Include a matching high-confidence DINOv2 detection to prove visual fast-skip does NOT bypass selling!
        dinov2_dets=[{"x": 130, "y": 1470, "item_id": item_id, "score": 0.91}],
        monkeypatch=monkeypatch,
    )
    assert sold == 1, f"Expected Ronan to sell {title}, thoughts={thoughts}"
    assert any(op["kind"] == "sell_storage" for op in ops)
    sell_logs = [msg for tag, msg in thoughts if tag == "SELL" and "SELLING low-EV Storage item" in msg]
    assert sell_logs, f"Expected structured low-EV SELL thought log for {title}, got {thoughts}"
    assert "score=" in sell_logs[0]


def test_ronan_sells_rare_synthetic_blueberries_mana_producer_and_dinov2_only_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rare mana-producing 'Blueberries' (synthetic catalog item) sells via OCR and via DINOv2-only path."""
    blueberries = ItemDef(
        id="blueberries",
        name="Blueberries",
        cost=5,
        sell_value=3,
        rarity="rare",
        tags=("food", "mana"),
        cells=(Coord(row=0, col=0),),
        base_power=2.0,
        hero="Shared",
    )
    cat = Catalog(items={"blueberries": blueberries}, recipes={}, starter_seed=False)

    sold_ocr, _, thoughts_ocr = _run_sell_sweep(
        catalog=cat,
        hero="ronan",
        ocr_texts=["Blueberries", "Rare Food", "Gain 2 Mana"],
        board_ids=["wooden_sword", "fanged_axe"],
        storage_ids=["blueberries"],
        monkeypatch=monkeypatch,
    )
    assert sold_ocr == 1
    assert any(tag == "SELL" and "dead_mana_producer" in msg for tag, msg in thoughts_ocr)

    # Also verify high-confidence DINOv2 sells cleanly even if OCR is absent.
    sold_vis, _, thoughts_vis = _run_sell_sweep(
        catalog=cat,
        hero="ronan",
        ocr_texts=None,
        board_ids=["wooden_sword", "fanged_axe"],
        storage_ids=["blueberries"],
        dinov2_dets=[{"x": 130, "y": 1470, "item_id": "blueberries", "score": 0.89}],
        no_ocr=True,
        monkeypatch=monkeypatch,
    )
    assert sold_vis == 1
    assert any(tag == "SELL" and "dinov2 0.89" in msg for tag, msg in thoughts_vis)


@pytest.mark.parametrize(
    ("item_id", "title", "subtitle"),
    [
        ("mana_potion", "Mana Potion", "Epic Potion"),
        ("mana_crystal", "Mana Crystal", "Rare Accessory"),
        ("starbloom", "Starbloom", "Common Plant"),
    ],
)
def test_ronan_with_mana_spender_keeps_mana_storage_item(
    monkeypatch: pytest.MonkeyPatch,
    item_id: str,
    title: str,
    subtitle: str,
) -> None:
    """When Ronan owns a mana spender (Speed Essence on board or in Storage), mana producers stay kept."""
    cat = _compiled_catalog()
    sold_board, ops_board, _ = _run_sell_sweep(
        catalog=cat,
        hero="ronan",
        ocr_texts=[title, subtitle],
        board_ids=["fanged_axe", "jagged_blade", "spiked_shield", "speed_essence"],
        storage_ids=[item_id],
        monkeypatch=monkeypatch,
    )
    assert sold_board == 0 and ops_board == []

    # Mana spender sitting in Storage alongside the mana producer also protects it.
    sold_st, ops_st, _ = _run_sell_sweep(
        catalog=cat,
        hero="ronan",
        ocr_texts=[title, subtitle],
        board_ids=["fanged_axe", "jagged_blade", "spiked_shield"],
        storage_ids=[item_id, "cleansing_crown"],
        monkeypatch=monkeypatch,
    )
    assert sold_st == 0 and ops_st == []


@pytest.mark.parametrize(
    ("item_id", "title", "subtitle"),
    [
        ("magic_essence", "Magic Essence", "Epic Accessory"),
        ("mana_potion", "Mana Potion", "Epic Potion"),
        ("mana_crystal", "Mana Crystal", "Rare Accessory"),
        ("starbloom", "Starbloom", "Common Plant"),
    ],
)
def test_chana_mana_hero_keeps_mana_storage_items(
    monkeypatch: pytest.MonkeyPatch,
    item_id: str,
    title: str,
    subtitle: str,
) -> None:
    """Chana (mana hero) keeps mana producers <= cap in Storage even with zero spenders on board."""
    cat = _compiled_catalog()
    sold, ops, _ = _run_sell_sweep(
        catalog=cat,
        hero="chana",
        ocr_texts=[title, subtitle],
        board_ids=["wooden_sword"],
        storage_ids=[item_id],
        monkeypatch=monkeypatch,
    )
    assert sold == 0 and ops == []


def test_chana_starbloom_keeps_up_to_3_and_sells_surplus_4_plus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chana keeps <=3 Starblooms (board+storage) and sells surplus >=4 even with DINOv2 present."""
    cat = _compiled_catalog()
    # 2 on board + 1 in Storage = 3 total -> KEEP.
    sold_keep, ops_keep, _ = _run_sell_sweep(
        catalog=cat,
        hero="chana",
        ocr_texts=["Starbloom", "Common Plant"],
        board_ids=["starbloom", "starbloom"],
        storage_ids=["starbloom"],
        dinov2_dets=[{"x": 130, "y": 1470, "item_id": "starbloom", "score": 0.93}],
        monkeypatch=monkeypatch,
    )
    assert sold_keep == 0 and ops_keep == []

    # 3 on board + 1 in Storage = 4 total -> SELL surplus (bypasses is_protected & visual fast-skip).
    sold_board_surplus, ops_board_surplus, thoughts_bs = _run_sell_sweep(
        catalog=cat,
        hero="chana",
        ocr_texts=["Starbloom", "Common Plant"],
        board_ids=["starbloom", "starbloom", "starbloom"],
        storage_ids=["starbloom"],
        dinov2_dets=[{"x": 130, "y": 1470, "item_id": "starbloom", "score": 0.93}],
        monkeypatch=monkeypatch,
    )
    assert sold_board_surplus == 1 and any(op["kind"] == "sell_storage" for op in ops_board_surplus)
    assert any("surplus_cap(" in msg for tag, msg in thoughts_bs if tag == "SELL")

    # 0 on board + 4 in Storage = 4 total -> SELL surplus!
    sold_st_surplus, ops_st_surplus, _ = _run_sell_sweep(
        catalog=cat,
        hero="chana",
        ocr_texts=["Starbloom", "Common Plant"],
        board_ids=["wooden_sword"],
        storage_ids=["starbloom", "starbloom", "starbloom", "starbloom"],
        dinov2_dets=[{"x": 130, "y": 1470, "item_id": "starbloom", "score": 0.93}],
        monkeypatch=monkeypatch,
    )
    assert sold_st_surplus == 1 and any(op["kind"] == "sell_storage" for op in ops_st_surplus)


def test_active_one_step_craft_partner_protects_storage_item_even_with_negative_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An active 1-step craft partner on board or in Storage protects low-EV Storage items from selling."""
    cat = _compiled_catalog()

    # Fine Sword on board + Amethyst Pendant in Storage -> Amethyst Blade 1-step craft -> KEEP!
    sold_amethyst, ops_amethyst, _ = _run_sell_sweep(
        catalog=cat,
        hero="ronan",
        ocr_texts=["Amethyst Pendant", "Epic Accessory"],
        board_ids=["fine_sword", "spiked_shield", "banana"],
        storage_ids=["amethyst_pendant"],
        monkeypatch=monkeypatch,
    )
    assert sold_amethyst == 0 and ops_amethyst == []

    # Dagger on board + Mana Potion in Storage -> Magic Dagger 1-step craft -> KEEP!
    sold_potion, ops_potion, _ = _run_sell_sweep(
        catalog=cat,
        hero="ronan",
        ocr_texts=["Mana Potion", "Epic Potion"],
        board_ids=["dagger", "fanged_axe", "spiked_shield"],
        storage_ids=["mana_potion"],
        monkeypatch=monkeypatch,
    )
    assert sold_potion == 0 and ops_potion == []

    # Water Potion in Storage + Night Dahlia in Storage -> Mana Potion 1-step craft -> KEEP!
    sold_dahlia, ops_dahlia, _ = _run_sell_sweep(
        catalog=cat,
        hero="ronan",
        ocr_texts=["Night Dahlia", "Rare Plant"],
        board_ids=["fanged_axe", "spiked_shield"],
        storage_ids=["night_dahlia", "water_potion"],
        monkeypatch=monkeypatch,
    )
    assert sold_dahlia == 0 and ops_dahlia == []

    # Synthetic recipe with negative-scoring item -> still protected when partner is on board.
    junk_a = ItemDef(
        id="mana_crystal",
        name="Mana Crystal",
        cost=5,
        sell_value=3,
        rarity="rare",
        tags=("accessory",),
        cells=(Coord(row=0, col=0),),
        base_power=2.0,
        hero="Shared",
    )
    partner_b = ItemDef(
        id="iron_handle",
        name="Iron Handle",
        cost=3,
        sell_value=2,
        rarity="common",
        tags=("accessory",),
        cells=(Coord(row=0, col=0),),
        base_power=2.0,
        hero="Shared",
    )
    result_c = ItemDef(
        id="crystal_blade",
        name="Crystal Blade",
        cost=10,
        sell_value=5,
        rarity="epic",
        tags=("weapon",),
        cells=(Coord(row=0, col=0),),
        base_power=10.0,
        hero="Shared",
    )
    synth_cat = Catalog(
        items={"mana_crystal": junk_a, "iron_handle": partner_b, "crystal_blade": result_c},
        recipes={"r1": RecipeDef(id="r1", ingredients=("mana_crystal", "iron_handle"), result_id="crystal_blade")},
        starter_seed=False,
    )
    sold_synth, _, _ = _run_sell_sweep(
        catalog=synth_cat,
        hero="ronan",
        ocr_texts=["Mana Crystal", "Rare Accessory"],
        board_ids=["iron_handle"],
        storage_ids=["mana_crystal"],
        monkeypatch=monkeypatch,
    )
    assert sold_synth == 0


@pytest.mark.parametrize(
    ("item_id", "title", "subtitle"),
    [
        ("holy_libram", "Holy Libram", "Legendary Accessory"),
        ("staff_of_wisdom", "Staff of Wisdom", "Legendary Weapon"),
        ("celestial_teapot", "Celestial Teapot", "Mythic Accessory"),
        ("arcane_crystal", "Arcane Crystal", "Relic Accessory"),
        ("mana_stew", "Mana Stew", "Unique Food"),
        ("speed_essence", "Speed Essence", "Epic Accessory"),
        ("spiked_shield", "Spiked Shield", "Rare Armor"),
        ("knight_s_sigil", "Knight's Sigil", "Epic Accessory"),
        ("unknown", "Unknown", "Common Accessory"),
        ("garbled", "Damage", "Common Accessory"),
        ("non_ascii", "魔力水晶", "Common Accessory"),
    ],
)
def test_hard_protections_and_garbled_ocr_fail_closed_never_sold(
    monkeypatch: pytest.MonkeyPatch,
    item_id: str,
    title: str,
    subtitle: str,
) -> None:
    """Legendary+, Unique, Relic, Tier-S, protected_storage, and garbled OCR items are NEVER sold."""
    cat = _compiled_catalog()
    sold, ops, _ = _run_sell_sweep(
        catalog=cat,
        hero="ronan",
        ocr_texts=[title, subtitle],
        board_ids=["fanged_axe", "jagged_blade", "spiked_shield", "banana"],
        storage_ids=[item_id] if item_id in cat.items else [],
        monkeypatch=monkeypatch,
    )
    assert sold == 0 and ops == [], f"Protected/garbled item {title} was wrongly sold!"


def test_dorf_epic_weapon_rejected_only_by_stamina_cap_is_never_sold() -> None:
    """Capacity-only shop caps (`hard_stamina_overdraft`) must NEVER trigger Storage selling of real weapons."""
    cat = _compiled_catalog()
    brainsquasher = cat.items["brainsquasher"]
    mask = _full_unlocked_mask()
    state = GameState(
        screen=ScreenState.SHOP,
        hero="dorf",
        round_num=8,
        gold=12,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask),
    )
    tracker = PersistentBoardTracker(unlocked_mask=mask, gold=12, round_num=8)
    tracker.placed_items = [
        TrackedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=0, col=0)),
        TrackedItem(instance_id="w2", item_id="fanged_axe", origin=Coord(row=0, col=2)),
    ]
    ev = evaluate_storage_item_for_hero(
        brainsquasher,
        hero="dorf",
        policy=get_hero_policy("dorf"),
        current_state=state,
        tracker=tracker,
        catalog=cat,
    )
    assert ev.should_sell is False


def test_rescue_storage_sweep_skips_dead_mana_and_prioritizes_highest_score_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_rescue_storage_sweep` skips dead mana on Ronan and seats highest `score_hero_offer` gear first."""
    monkeypatch.setattr("backpack_brawl_bot.automation.storage_ops.time.sleep", lambda _s: None)
    cat = _compiled_catalog()
    cal = _make_cal()
    mask = _full_unlocked_mask()

    # Scenario 1: Only a dead Mana Crystal in Storage on Ronan with empty board cells -> 0 rescue drags!
    frame_mana = _make_storage_frame([(90, 1430, 170, 1510, (90, 180, 230))])
    ctrl_mana = DryRunController(frames=[frame_mana] * 4, resolution=(720, 1600))

    class _EmptyBoardRec(BoardRecognizer):
        def __init__(self, occ_cells: set[Coord]) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat)
            self._occ = set(occ_cells)

        def detect_occupied_cells(self, _img: np.ndarray, _mask: list[list[bool]]) -> set[Coord]:
            return set(self._occ)

    all_cells = {Coord(row=r, col=c) for r in range(6) for c in range(9)}
    # Leave two 1x1 empty cells so Storage items have space to seat.
    occ_two_empty = all_cells - {Coord(row=0, col=0), Coord(row=0, col=1)}

    tracker = PersistentBoardTracker(unlocked_mask=mask, gold=12, round_num=8)
    tracker.placed_items = [
        TrackedItem(instance_id="w1", item_id="fanged_axe", origin=Coord(row=2, col=2)),
        TrackedItem(instance_id="w2", item_id="jagged_blade", origin=Coord(row=2, col=4)),
        TrackedItem(instance_id="s1", item_id="spiked_shield", origin=Coord(row=2, col=6)),
    ]
    state = GameState(
        screen=ScreenState.SHOP,
        hero="ronan",
        round_num=8,
        gold=12,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask, storage_items=["mana_crystal"]),
    )
    act_mana = BackpackShopTurnAction(
        recognizer=_EmptyBoardRec(occ_two_empty),
        catalog=cat,
        calibration=cal,
        controller=ctrl_mana,
        tracker=tracker,
        settle_delay_s=0.0,
        hero="ronan",
    )
    act_mana._last_visual_sync = {
        "storage_detections": [{"x": 130, "y": 1470, "item_id": "mana_crystal", "score": 0.92}]
    }
    ops_mana: list[dict[str, Any]] = []
    act_mana._rescue_storage_sweep(frame_mana, state, cal, dy_off=0, executed_ops=ops_mana)
    assert [g for g in ctrl_mana.gesture_log if g["op"] == "drag"] == []
    assert ops_mana == []

    # Scenario 2: Two 1x1 blobs in Storage with only 1 empty board cell (`max_items=1`):
    # Left @(130, 1470) = Cactus (low Common filler score ~3.7 on R8 Ronan)
    # Right @(520, 1470) = Lucky Clover (high Tier-S Ronan score ~29.9)
    # Must rescue Right @(520, 1470) BEFORE Left @(130, 1470)!
    frame_two = _make_storage_frame(
        [
            (90, 1430, 170, 1510, (70, 180, 220)),   # Left: Cactus
            (480, 1430, 560, 1510, (70, 220, 110)),  # Right: Lucky Clover
        ]
    )
    occ_one_empty = all_cells - {Coord(row=0, col=0)}

    class _SeatOneRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat)
            self.calls = 0

        def detect_occupied_cells(self, _img: np.ndarray, _mask: list[list[bool]]) -> set[Coord]:
            self.calls += 1
            return set(occ_one_empty) if self.calls == 1 else set(all_cells)

    ctrl_prio = DryRunController(frames=[frame_two] * 6, resolution=(720, 1600))
    state_two = GameState(
        screen=ScreenState.SHOP,
        hero="ronan",
        round_num=8,
        gold=12,
        grid=GridState(rows=6, cols=9, unlocked_mask=mask, storage_items=["cactus", "lucky_clover"]),
    )
    act_prio = BackpackShopTurnAction(
        recognizer=_SeatOneRec(),
        catalog=cat,
        calibration=cal,
        controller=ctrl_prio,
        tracker=tracker,
        settle_delay_s=0.0,
        hero="ronan",
    )
    act_prio._last_visual_sync = {
        "storage_detections": [
            {"x": 130, "y": 1470, "item_id": "cactus", "score": 0.90},
            {"x": 520, "y": 1470, "item_id": "lucky_clover", "score": 0.91},
        ]
    }
    ops_prio: list[dict[str, Any]] = []
    act_prio._rescue_storage_sweep(frame_two, state_two, cal, dy_off=0, executed_ops=ops_prio, max_items=1)
    drags_prio = [g for g in ctrl_prio.gesture_log if g["op"] == "drag"]
    assert len(drags_prio) == 1
    assert drags_prio[0]["x1"] > 450, f"Expected Lucky Clover @(520,1470) rescued first, got drag={drags_prio[0]}"
