"""Unit tests for the unified HeroStrategy seam covering all 18 playable heroes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backpack_brawl_bot.models import load_full_catalog
from backpack_brawl_bot.solver.enoch_strategy import (
    ENOCH_BAG_PRIORITY_UNTIL_ROUND,
    ENOCH_MAX_STAMINA_RATIO,
    ENOCH_TARGET_BAG_CELLS,
    score_enoch_boon,
    score_enoch_offer,
)
from backpack_brawl_bot.solver.hero_strategy import (
    DEFAULT_HERO_PROFILE,
    ENOCH_PROFILE,
    HERO_PROFILES,
    RONAN_PROFILE,
    HeroProfile,
    get_hero_profile,
    normalize_hero_id,
    score_hero_boon,
    score_hero_offer,
)
from backpack_brawl_bot.solver.ronan_strategy import score_ronan_boon, score_ronan_offer
from backpack_brawl_bot.vision.tooltip import ItemTooltip

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WIKIGG_HEROES_PATH = _REPO_ROOT / "data" / "wikigg_heroes.json"


def test_hero_profiles_cover_all_18_heroes_from_wikigg_and_unlocked() -> None:
    raw = json.loads(_WIKIGG_HEROES_PATH.read_text(encoding="utf-8"))
    wikigg_hero_ids = {normalize_hero_id(k) for k in raw["heroes"]}

    # All 17 wiki.gg heroes plus Skara & Maximus (official_encyclopedia.json) => 19 playable heroes.
    assert len(wikigg_hero_ids) == 17
    assert wikigg_hero_ids.issubset(set(HERO_PROFILES.keys()))
    assert "skara" in HERO_PROFILES
    assert "maximus" in HERO_PROFILES
    assert len(HERO_PROFILES) == 19

    for hid, prof in HERO_PROFILES.items():
        assert isinstance(prof, HeroProfile)
        assert prof.hero_id == hid
        assert prof.display_name
        assert 0.8 <= prof.stamina_regen <= 2.0
        assert prof.target_bag_cells >= 36
        assert prof.boon_keywords
        assert prof.tier_s
        assert prof.tier_a

    # Explicit Ronan & Enoch profiles match tuned constants and lookup aliases.
    assert get_hero_profile("Ronan") is RONAN_PROFILE
    assert get_hero_profile("ENOCH") is ENOCH_PROFILE
    assert get_hero_profile("Hob Gang").hero_id == "hob_gang"
    assert get_hero_profile("Hob Gang").item_hero_key == "hob gang"
    assert get_hero_profile("unknown_hero_xyz") is DEFAULT_HERO_PROFILE

    assert ENOCH_PROFILE.target_bag_cells == ENOCH_TARGET_BAG_CELLS == 52
    assert ENOCH_PROFILE.bag_priority_until_round == ENOCH_BAG_PRIORITY_UNTIL_ROUND == 14
    assert ENOCH_PROFILE.max_stamina_ratio == ENOCH_MAX_STAMINA_RATIO == 1.35
    assert RONAN_PROFILE.has_explicit_scorer is True
    assert ENOCH_PROFILE.has_explicit_scorer is True
    assert get_hero_profile("chana").has_explicit_scorer is False


def test_ronan_and_enoch_exact_facade_parity_and_milestone1_synergy() -> None:
    cat = load_full_catalog()

    # Ronan parity: `score_ronan_offer` == `score_hero_offer("ronan", ...)`
    sigil_tip = ItemTooltip(
        name="Knight's Sigil",
        category="accessory",
        rarity="epic",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    board_ronan = ["jagged_blade", "wooden_buckler", "banana"]
    sc_r_facade, rsn_r_facade = score_ronan_offer(
        sigil_tip,
        "knight_s_sigil",
        cost=7,
        on_sale=False,
        round_num=7,
        unlocked_cells=34,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=board_ronan,
        catalog=cat,
    )
    sc_r_unified, rsn_r_unified = score_hero_offer(
        "ronan",
        sigil_tip,
        "knight_s_sigil",
        cost=7,
        on_sale=False,
        round_num=7,
        unlocked_cells=34,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=board_ronan,
        catalog=cat,
    )
    assert sc_r_facade == sc_r_unified
    assert rsn_r_facade == rsn_r_unified
    # Milestone 1 synergy upgrade on Ronan: native kit + star match with wooden_buckler.
    assert "hero_ronan(+6.0)" in rsn_r_facade
    assert "stars_want_board(wooden_buckler" in rsn_r_facade

    # Knight's Sigil gains Milestone 1 star-tag synergy when paired with an Armor/Shield item
    # (wooden_buckler) vs a non-armor board (banana only).
    sc_sigil_no_armor, rsn_sigil_no_armor = score_ronan_offer(
        sigil_tip,
        "knight_s_sigil",
        cost=7,
        on_sale=False,
        round_num=7,
        unlocked_cells=34,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["jagged_blade", "banana"],
        catalog=cat,
    )
    assert sc_r_facade > sc_sigil_no_armor
    assert "stars_want_board(" not in rsn_sigil_no_armor

    # Spiked Shield gains bidirectional star + mechanic synergy when paired with Knight's Aegis.
    shield_tip = ItemTooltip(
        name="Spiked Shield",
        category="armor",
        rarity="rare",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc_shield_syn, rsn_shield_syn = score_ronan_offer(
        shield_tip,
        "spiked_shield",
        cost=6,
        on_sale=False,
        round_num=6,
        unlocked_cells=32,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["knight_s_aegis", "fanged_axe", "banana"],
        catalog=cat,
    )
    assert sc_shield_syn > 40.0
    assert "hero_mech(" in rsn_shield_syn
    assert "star_fit_board(knight_s_aegis" in rsn_shield_syn

    # Enoch parity: `score_enoch_offer` == `score_hero_offer("enoch", ...)`
    soil_tip = ItemTooltip(
        name="Graveyard Soil",
        category="accessory",
        rarity="rare",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    board_enoch = ["simple_sickle", "harvest_pumpkin", "eyeball"]
    sc_e_facade, rsn_e_facade = score_enoch_offer(
        soil_tip,
        "graveyard_soil",
        cost=4,
        on_sale=False,
        round_num=3,
        unlocked_cells=28,
        weapons_count=1,
        empty_cells=5,
        board_item_ids=board_enoch,
        catalog=cat,
    )
    sc_e_unified, rsn_e_unified = score_hero_offer(
        "enoch",
        soil_tip,
        "graveyard_soil",
        cost=4,
        on_sale=False,
        round_num=3,
        unlocked_cells=28,
        weapons_count=1,
        empty_cells=5,
        board_item_ids=board_enoch,
        catalog=cat,
    )
    assert sc_e_facade == sc_e_unified
    assert rsn_e_facade == rsn_e_unified
    assert "stars_want_board(simple_sickle" in rsn_e_facade

    # Boon parity for both Ronan & Enoch
    assert score_ronan_boon("Gain +4 Armor and Thorns") == score_hero_boon(
        "ronan", "Gain +4 Armor and Thorns"
    )
    assert score_enoch_boon("Inflict Curse and gain Lifesteal") == score_hero_boon(
        "enoch", "Inflict Curse and gain Lifesteal"
    )


@pytest.mark.parametrize(
    ("hero", "native_name", "native_id", "native_cat", "native_rarity", "board", "good_boon"),
    [
        (
            "chana",
            "Blazing Rod",
            "blazing_rod",
            "weapon",
            "rare",
            ["frost_tome", "icicle_shard"],
            "Inflict Burn and Chill, gain Mana",
        ),
        (
            "tink",
            "Clockwork",
            "clockwork",
            "accessory",
            "rare",
            ["gear", "spring"],
            "Craft Gear and Clockwork Tools faster",
        ),
        (
            "buzz",
            "Arcanefly",
            "arcanefly",
            "pet",
            "rare",
            ["brambleheart", "caterpillar"],
            "Summon Bee Pet and inflict Poison and Thorns",
        ),
        (
            "morrow",
            "Chum Bucket",
            "chum_bucket",
            "accessory",
            "epic",
            ["flotsam", "length_of_rope"],
            "Catch Fish from the Deep and inflict Chill",
        ),
    ],
)
def test_score_hero_offer_and_boon_for_chana_tink_buzz_morrow(
    hero: str,
    native_name: str,
    native_id: str,
    native_cat: str,
    native_rarity: str,
    board: list[str],
    good_boon: str,
) -> None:
    cat = load_full_catalog()

    native_tip = ItemTooltip(
        name=native_name,
        category=native_cat,
        rarity=native_rarity,
        is_bag=False,
        stamina_cost=0.8 if native_cat == "weapon" else 0.0,
        has_craft=True,
    )
    filler_tip = ItemTooltip(
        name="Sash",
        category="accessory",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    junk_tip = ItemTooltip(
        name="Pebble",
        category="accessory",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )

    sc_native, rsn_native = score_hero_offer(
        hero,
        native_tip,
        native_id,
        cost=5,
        on_sale=False,
        round_num=5,
        unlocked_cells=26,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=board,
        catalog=cat,
    )
    sc_filler, _ = score_hero_offer(
        hero,
        filler_tip,
        "sash",
        cost=3,
        on_sale=False,
        round_num=5,
        unlocked_cells=26,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=board,
        catalog=cat,
    )
    sc_junk, rsn_junk = score_hero_offer(
        hero,
        junk_tip,
        "pebble",
        cost=2,
        on_sale=False,
        round_num=5,
        unlocked_cells=26,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=board,
        catalog=cat,
    )

    assert sc_native > 20.0, f"{hero} native offer scored low: {sc_native} ({rsn_native})"
    assert f"hero_{hero}(+6.0)" in rsn_native
    assert sc_native > sc_filler + 18.0
    assert sc_junk == -20.0 and "hard_reject_junk" in rsn_junk

    # Boon scoring strongly prefers hero-aligned keywords over traps/neutral text.
    boon_good = score_hero_boon(hero, good_boon)
    boon_neutral = score_hero_boon(hero, "Random unrelated flavor text")
    boon_trap = score_hero_boon(hero, "Wrap It Up with a Boulder and Snowball")
    assert boon_good > boon_neutral
    assert boon_good > boon_trap + 10.0


def test_all_18_heroes_smoke_bag_junk_non_ascii_and_boons() -> None:
    bag_tip = ItemTooltip(
        name="Leather Bag",
        category="bag",
        rarity="common",
        is_bag=True,
        stamina_cost=0.0,
        has_craft=False,
    )
    junk_tip = ItemTooltip(
        name="Coal",
        category="accessory",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=False,
    )
    non_ascii_tip = ItemTooltip(
        name="Sword★",
        category="weapon",
        rarity="epic",
        is_bag=False,
        stamina_cost=1.0,
        has_craft=False,
    )

    for hero_id in HERO_PROFILES:
        sc_bag, rsn_bag = score_hero_offer(
            hero_id,
            bag_tip,
            "leather_bag",
            cost=4,
            on_sale=False,
            round_num=2,
            unlocked_cells=14,
            weapons_count=1,
            empty_cells=3,
        )
        assert sc_bag > 15.0, f"{hero_id} bag failed: {sc_bag} ({rsn_bag})"

        sc_junk, _ = score_hero_offer(
            hero_id,
            junk_tip,
            "coal",
            cost=2,
            on_sale=False,
            round_num=4,
            unlocked_cells=22,
            weapons_count=2,
            empty_cells=4,
        )
        assert sc_junk == -20.0, f"{hero_id} failed to reject junk: {sc_junk}"

        sc_bad, _ = score_hero_offer(
            hero_id,
            non_ascii_tip,
            None,
            cost=5,
            on_sale=False,
            round_num=4,
            unlocked_cells=22,
            weapons_count=1,
            empty_cells=4,
        )
        assert sc_bad == -25.0, f"{hero_id} failed non-ASCII reject: {sc_bad}"

        assert score_hero_boon(hero_id, "Gain Stamina and Haste") > 0.0


def test_enoch_recognizes_sack_pouch_and_satchel_without_tooltip() -> None:
    """Regression: Enoch bag keywords must include sack/pouch/satchel when tooltip is None."""
    for bag_id in ("stamina_sack", "critical_sack", "potion_pouch", "leather_satchel"):
        sc, rsn = score_hero_offer(
            "enoch",
            None,
            bag_id,
            cost=4,
            on_sale=False,
            round_num=3,
            unlocked_cells=24,
            weapons_count=2,
            empty_cells=2,
        )
        assert sc > 25.0, f"Enoch misclassified {bag_id}: {sc} ({rsn})"
        assert "bag_expansion(+28)" in rsn
        assert "off_class_filler" not in rsn


def test_actions_routes_non_ronan_non_enoch_hero_through_score_hero_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify BackpackShopTurnAction uses unified HeroStrategy (not Ronan scorer) for Chana."""
    import numpy as np

    from backpack_brawl_bot.automation import actions as actions_mod
    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.automation.controller import DryRunController
    from backpack_brawl_bot.models import (
        Coord,
        GameState,
        GridState,
        ScreenState,
        ShopOffer,
        load_heroes,
    )
    from backpack_brawl_bot.state import PersistentBoardTracker
    from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary, load_calibration

    cal = load_calibration()
    cat = load_full_catalog()
    heroes = load_heroes()
    tracker = PersistentBoardTracker.for_hero("chana", cat, heroes=heroes)
    unlocked_mask = tracker.unlocked_mask
    bought = {"done": False}

    class _ChanaRec(BoardRecognizer):
        def __init__(self) -> None:
            super().__init__(cal=cal, templates=TemplateLibrary(), catalog=cat)

        def detect_occupied_cells(
            self, image: object, mask: list[list[bool]]
        ) -> set[Coord]:
            del image, mask
            if bought["done"]:
                return {Coord(row=1, col=3), Coord(row=2, col=3), Coord(row=3, col=3)}
            return set()

        def detect_unlocked_mask(self, image: object) -> list[list[bool]]:
            del image
            return unlocked_mask

    class _ChanaCtrl(DryRunController):
        def drag(
            self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 400
        ) -> bool:
            bought["done"] = True
            return super().drag(x1, y1, x2, y2, duration_ms=duration_ms)

        def drag_and_rotate(
            self,
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            rotation_steps: int,
            *,
            tap_x: int = 800,
            tap_y: int = 1200,
            duration_ms: int = 400,
        ) -> bool:
            bought["done"] = True
            return super().drag_and_rotate(
                x1,
                y1,
                x2,
                y2,
                rotation_steps,
                tap_x=tap_x,
                tap_y=tap_y,
                duration_ms=duration_ms,
            )

    monkeypatch.setattr(
        actions_mod,
        "inspect_shop_offer_tooltip",
        lambda *_a, **_kw: ItemTooltip(
            name="Blazing Rod",
            category="weapon",
            rarity="rare",
            is_bag=False,
            stamina_cost=0.8,
            has_craft=True,
        ),
    )

    action = BackpackShopTurnAction(
        recognizer=_ChanaRec(),
        catalog=cat,
        calibration=cal,
        controller=_ChanaCtrl(),
        max_shop_steps=1,
        settle_delay_s=0.0,
        hero="chana",
        tracker=tracker,
    )
    state = GameState(
        screen=ScreenState.SHOP,
        round_num=3,
        gold=10,
        lives=5,
        trophies=2,
        grid=GridState(rows=7, cols=9, unlocked_mask=unlocked_mask, placed_items=[], storage_items=[]),
        shop_offers=[ShopOffer(slot_index=0, item_id=None, cost=5, drag_xy=(200, 700))],
    )
    summary = action.execute_turn(
        state,
        frame_shape=(1600, 720),
        initial_frame=np.zeros((1600, 720, 3), dtype=np.uint8),
    )
    assert summary["buys"] == 1
    assert any(ti.item_id == "blazing_rod" for ti in tracker.placed_items)


def test_ronan_shield_audit_r1_buckler_and_excludes_shield_spikes() -> None:
    """Round 1 Wooden Buckler gets +26 and Shield Spikes never counts as an active block shield."""
    buckler_tip = ItemTooltip(
        name="Wooden Buckler",
        category="armor",
        rarity="common",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc_r1, rsn_r1 = score_ronan_offer(
        buckler_tip,
        "wooden_buckler",
        cost=2,
        on_sale=False,
        round_num=1,
        unlocked_cells=16,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=["training_blade", "cactus"],
    )
    assert sc_r1 > 30.0
    assert "ronan_shield(+26)" in rsn_r1

    # Having Shield Spikes on board must NOT suppress ronan_shield(+26) (it gives 0 Block).
    sc_with_spikes, rsn_with_spikes = score_ronan_offer(
        buckler_tip,
        "wooden_buckler",
        cost=2,
        on_sale=False,
        round_num=7,
        unlocked_cells=32,
        weapons_count=1,
        empty_cells=8,
        board_item_ids=["training_blade", "shield_spikes", "cactus"],
        gold=20,
    )
    assert "ronan_shield(+26)" in rsn_with_spikes
    assert sc_with_spikes > 35.0


def test_ronan_rich_spend_unblocks_mid_late_upgrades_with_one_weapon() -> None:
    """Rich Ronan (>=16g, R6+) gets +8 rich_spend_upgrade on affordable craft upgrades without breaking weapon-first."""
    boots_tip = ItemTooltip(
        name="Leather Boots",
        category="armor",
        rarity="rare",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc_rich, rsn_rich = score_ronan_offer(
        boots_tip,
        "leather_boots",
        cost=5,
        on_sale=False,
        round_num=7,
        unlocked_cells=32,
        weapons_count=1,
        empty_cells=8,
        board_item_ids=["training_blade", "cactus"],
        gold=24,
    )
    assert "rich_spend_upgrade(+8)" in rsn_rich
    assert sc_rich > 15.0


def test_tooltip_inspect_retries_shifted_offset_when_first_tap_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    """inspect_shop_offer_tooltip retries shifted onto sprite body when tap #1 returns Unknown."""
    import numpy as np

    import backpack_brawl_bot.vision.tooltip as tooltip_mod
    from backpack_brawl_bot.vision.ocr import OcrBox

    monkeypatch.setattr(tooltip_mod.time, "sleep", lambda _s: None)
    clicks: list[tuple[int, int]] = []

    class _Ctrl:
        def click(self, x: int, y: int) -> None:
            clicks.append((x, y))

        def screencap(self) -> np.ndarray:
            return np.zeros((2400, 1080, 3), dtype=np.uint8)

    calls = {"n": 0}

    class _Ocr:
        def detect_boxes(self, _img: np.ndarray) -> list[OcrBox]:
            calls["n"] += 1
            if calls["n"] == 1:
                return [OcrBox(text="Shop", score=0.95, x=10, y=10, w=50, h=20)]
            return [
                OcrBox(text="Speed Essence", score=0.96, x=10, y=10, w=120, h=24),
                OcrBox(text="Epic, Accessory", score=0.95, x=10, y=40, w=120, h=20),
            ]

    class _Rec:
        ocr_fn = _Ocr()

    frame = np.zeros((2400, 1080, 3), dtype=np.uint8)
    tip = tooltip_mod.inspect_shop_offer_tooltip(_Ctrl(), _Rec(), frame, (300, 500), {})
    assert tip is not None
    assert tip.name == "Speed Essence"
    assert calls["n"] == 2
    assert clicks[0] == (300, 500)
    assert clicks[2] == (332, 532)
