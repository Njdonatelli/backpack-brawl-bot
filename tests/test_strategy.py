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
