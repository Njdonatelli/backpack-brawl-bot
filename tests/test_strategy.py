"""Unit tests for tooltip parsing, Ronan strategy scoring, and win-streak tracking."""

from __future__ import annotations

from pathlib import Path

from backpack_brawl_bot.automation.runner import _handle_unknown_screen
from backpack_brawl_bot.models import load_catalog
from backpack_brawl_bot.solver.ronan_strategy import score_ronan_boon, score_ronan_offer
from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration
from backpack_brawl_bot.vision.ocr import OcrBox
from backpack_brawl_bot.vision.tooltip import ItemTooltip, parse_tooltip_texts


def test_parse_tooltip_texts_bag_and_weapon() -> None:
    bag_tip = parse_tooltip_texts(["Leather Bag", "Rare Bag", "4 spaces"])
    assert bag_tip.name == "Leather Bag"
    assert bag_tip.is_bag is True
    assert bag_tip.category == "bag"
    assert bag_tip.rarity == "rare"
    assert bag_tip.stamina_cost == 0.0

    sword_tip = parse_tooltip_texts(
        ["Knight Sword", "Epic Melee Weapon", "1.2 Stamina", "Craft +"]
    )
    assert sword_tip.name == "Knight Sword"
    assert sword_tip.is_bag is False
    assert sword_tip.category == "weapon"
    assert sword_tip.rarity == "epic"
    assert sword_tip.stamina_cost == 1.2
    assert sword_tip.has_craft is True

    # Shields/armor mentioning "damage" or "+2 Armor" must NOT become stamina weapons or craftables.
    buckler_tip = parse_tooltip_texts(
        ["Wooden Buckler", "Common Armor", "Block 6 damage", "+2 Armor on hit"]
    )
    assert buckler_tip.category == "armor"
    assert buckler_tip.stamina_cost == 0.0
    assert buckler_tip.has_craft is False


def test_score_ronan_offer_bag_stamina_cap_and_offclass() -> None:
    bag_tip = ItemTooltip(
        name="Leather Bag",
        category="bag",
        rarity="common",
        is_bag=True,
        stamina_cost=0.0,
        has_craft=False,
    )
    bag_sc, _ = score_ronan_offer(
        bag_tip, "leather_bag", cost=4, on_sale=False, round_num=2,
        unlocked_cells=12, weapons_count=1, empty_cells=4,
    )
    assert bag_sc >= 18.0

    sword_tip = ItemTooltip(
        name="Wooden Sword",
        category="weapon",
        rarity="common",
        is_bag=False,
        stamina_cost=1.0,
        has_craft=False,
    )
    # Under cap (1/2) -> positive
    ok_sc, _ = score_ronan_offer(
        sword_tip, "wooden_sword", cost=3, on_sale=False, round_num=2,
        unlocked_cells=12, weapons_count=1, empty_cells=4,
    )
    assert ok_sc > 0
    # At cap (2/2 in round 2) -> penalized
    cap_sc, _ = score_ronan_offer(
        sword_tip, "wooden_sword", cost=3, on_sale=False, round_num=2,
        unlocked_cells=12, weapons_count=2, empty_cells=4,
    )
    assert cap_sc < 0

    wand_tip = ItemTooltip(
        name="Apprentice Wand",
        category="weapon",
        rarity="common",
        is_bag=False,
        stamina_cost=1.0,
        has_craft=False,
    )
    wand_sc, _ = score_ronan_offer(
        wand_tip, "apprentice_wand", cost=5, on_sale=False, round_num=2,
        unlocked_cells=12, weapons_count=0, empty_cells=4,
    )
    assert wand_sc < 0

    # Broom is always avoided (even R1), while real stamina weapons beat bags when weapons_count < 2.
    broom_tip = ItemTooltip(
        name="Broom",
        category="weapon",
        rarity="common",
        is_bag=False,
        stamina_cost=1.0,
        has_craft=False,
    )
    broom_sc, _ = score_ronan_offer(
        broom_tip, "broom", cost=3, on_sale=False, round_num=1,
        unlocked_cells=16, weapons_count=1, empty_cells=4,
    )
    assert broom_sc < 0
    assert ok_sc > bag_sc

    # Hooked Blade must NOT be rejected by fisherman's hook junk filter.
    hooked_tip = ItemTooltip(
        name="Hooked Blade",
        category="weapon",
        rarity="rare",
        is_bag=False,
        stamina_cost=1.0,
        has_craft=False,
    )
    hooked_sc, _ = score_ronan_offer(
        hooked_tip, None, cost=4, on_sale=False, round_num=6,
        unlocked_cells=30, weapons_count=2, empty_cells=6,
    )
    assert hooked_sc > 20.0

    # Stop buying bags once board already has 40+ cells (or 34+ cells with 10+ empty).
    late_bag_sc, _ = score_ronan_offer(
        bag_tip, "leather_bag", cost=4, on_sale=False, round_num=8,
        unlocked_cells=40, weapons_count=2, empty_cells=10,
    )
    assert late_bag_sc < 0


def test_score_ronan_boon_and_survival_never_clicked(tmp_path: Path) -> None:
    import numpy as np

    from backpack_brawl_bot.automation.controller import DryRunController

    del tmp_path
    assert score_ronan_boon("Gain +4 Armor and Thorns") > score_ronan_boon("Random effect")

    cal = load_calibration()
    ctrl = DryRunController()
    frame = np.zeros((1600, 720, 3), dtype=np.uint8)

    class _VictoryOcr:
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [
                OcrBox(text="Victory!", score=0.99, x=200, y=200, w=200, h=60),
                OcrBox(text="Survival", score=0.99, x=150, y=1300, w=180, h=80),
                OcrBox(text="Finish", score=0.99, x=400, y=1300, w=180, h=80),
            ]

        def __call__(self, crop: np.ndarray) -> str:
            del crop
            return ""

    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=load_catalog(), ocr_fn=_VictoryOcr())
    act, is_end, _ = _handle_unknown_screen(frame, rec, ctrl, idle_polls=1)
    assert act == "ocr_tap:Finish"
    assert is_end is True
    assert ctrl.gesture_log[-1] == {"op": "click", "x": 490, "y": 1340}

    class _BareVictoryOcr(_VictoryOcr):
        def detect_boxes(
            self, image: np.ndarray, offset_xy: tuple[int, int] = (0, 0)
        ) -> list[OcrBox]:
            del image, offset_xy
            return [OcrBox(text="Victory!", score=0.99, x=200, y=200, w=200, h=60)]

    rec_bare = BoardRecognizer(
        cal=cal, templates=TemplateLibrary(), catalog=load_catalog(), ocr_fn=_BareVictoryOcr()
    )
    _, is_end_bare, _ = _handle_unknown_screen(frame, rec_bare, ctrl, idle_polls=1)
    assert is_end_bare is False


def test_score_enoch_offer_and_boon() -> None:
    from backpack_brawl_bot.solver.enoch_strategy import score_enoch_boon, score_enoch_offer

    pumpkin = ItemTooltip(
        name="Harvest Pumpkin",
        category="accessory",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    sc_p, _ = score_enoch_offer(
        pumpkin, None, cost=2, on_sale=False, round_num=2,
        unlocked_cells=12, weapons_count=1, empty_cells=4,
    )
    scythe = ItemTooltip(
        name="Grim Scythe",
        category="weapon",
        rarity="rare",
        is_bag=False,
        stamina_cost=1.0,
        has_craft=False,
    )
    sc_w, _ = score_enoch_offer(
        scythe, None, cost=8, on_sale=False, round_num=2,
        unlocked_cells=12, weapons_count=1, empty_cells=4,
    )
    assert sc_w > sc_p > 10.0
    assert score_enoch_boon("Inflict Curse and gain Lifesteal") > score_enoch_boon("Random")


def test_enoch_optimizer_winning_parameters() -> None:
    from backpack_brawl_bot.solver.enoch_strategy import (
        ENOCH_BAG_PRIORITY_UNTIL_ROUND,
        ENOCH_ENABLE_SELL_WEAK,
        ENOCH_MAX_REROLLS_PER_ROUND,
        ENOCH_MAX_STAMINA_RATIO,
        ENOCH_STAMINA_OVERDRAFT_PENALTY,
        ENOCH_TARGET_BAG_CELLS,
        score_enoch_offer,
    )

    assert ENOCH_TARGET_BAG_CELLS == 40
    assert ENOCH_BAG_PRIORITY_UNTIL_ROUND == 14
    assert ENOCH_MAX_STAMINA_RATIO == 1.35
    assert ENOCH_STAMINA_OVERDRAFT_PENALTY == 8.0
    assert ENOCH_MAX_REROLLS_PER_ROUND == 1
    assert ENOCH_ENABLE_SELL_WEAK is True

    bag_tip = ItemTooltip(
        name="Bag of Lost Souls",
        category="bag",
        rarity="epic",
        is_bag=True,
        stamina_cost=0.0,
        has_craft=False,
    )
    # Still gets full +24 bag expansion bonus at 32 cells (<40) in round 12 (<=14)
    bag_sc, bag_reason = score_enoch_offer(
        bag_tip, "bag_of_lost_souls", cost=7, on_sale=False, round_num=12,
        unlocked_cells=32, weapons_count=2, empty_cells=4,
    )
    assert "bag_expansion(+24)" in bag_reason
    assert bag_sc > 30.0

    # Stamina overdraft beyond 1.35x regen incurs -8.0 penalty when >=2 weapons
    scythe = ItemTooltip(
        name="Simple Sickle",
        category="weapon",
        rarity="common",
        is_bag=False,
        stamina_cost=1.5,
        has_craft=False,
    )
    sc_ok, _ = score_enoch_offer(
        scythe, "simple_sickle", cost=4, on_sale=False, round_num=6,
        unlocked_cells=24, weapons_count=2, empty_cells=4,
        stamina_demand_per_sec=0.5, stamina_regen=1.15,
    )
    sc_over, reason_over = score_enoch_offer(
        scythe, "simple_sickle", cost=4, on_sale=False, round_num=6,
        unlocked_cells=24, weapons_count=2, empty_cells=4,
        stamina_demand_per_sec=1.4, stamina_regen=1.15,
    )
    assert "stamina_overdraft" in reason_over
    assert sc_over == sc_ok - 8.0


def test_sell_storage_sweep_sells_items_and_updates_gold() -> None:
    import numpy as np

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.automation.controller import DryRunController
    from backpack_brawl_bot.models import GameState, GridState, ScreenState

    cal = load_calibration()
    catalog = load_catalog()

    # Build a synthetic 2400x1080 frame with a bright noisy item in Storage lower row.
    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)
    rng = np.random.default_rng(7)
    frame[2180:2290, 480:600] = rng.integers(0, 255, size=(110, 120, 3), dtype=np.uint8)
    empty_frame = np.zeros((2400, 1080, 3), dtype=np.uint8)

    class _GoldRec(BoardRecognizer):
        def parse_hud_int(self, image: np.ndarray, key: str) -> int | None:
            del image
            return 9 if key == "gold" else None

    ctrl = DryRunController(frames=[empty_frame])
    rec = _GoldRec(cal=cal, templates=TemplateLibrary(), catalog=catalog)
    action = BackpackShopTurnAction(
        recognizer=rec,
        catalog=catalog,
        calibration=cal,
        controller=ctrl,
        settle_delay_s=0.0,
        hero="ronan",
    )
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=4,
        gold=5,
        lives=5,
        trophies=3,
        grid=GridState(rows=7, cols=9, unlocked_mask=[[False] * 9 for _ in range(7)]),
    )
    ops: list[dict[str, object]] = []
    _after, updated_state, sold = action._sell_storage_sweep(frame, state, cal, ops)
    assert sold == 1
    assert updated_state.gold == 9
    assert ops[0]["kind"] == "sell_storage"
    assert len(ctrl.gesture_log) == 1
    assert ctrl.gesture_log[0]["op"] == "drag"
