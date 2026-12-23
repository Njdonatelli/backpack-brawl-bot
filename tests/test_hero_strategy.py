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
    _get_relic_unique_lookup,
    _norm_relic_text,
    get_hero_profile,
    normalize_hero_id,
    score_hero_boon,
    score_hero_offer,
    score_hero_relic_or_unique,
)
from backpack_brawl_bot.solver.ronan_strategy import score_ronan_boon, score_ronan_offer
from backpack_brawl_bot.solver.synergy import (
    evaluate_unused_benefit_penalty,
    get_hero_capability_profile,
    lookup_item_synergy_profile,
    score_craft_path,
    score_item_synergy,
)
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

    # Spiked Shield gains star + mechanic synergy when paired with Knight's Sigil (v8.1.2 Armor-star anchor).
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
        board_item_ids=["knight_s_sigil", "fanged_axe", "banana"],
        catalog=cat,
    )
    assert sc_shield_syn > 40.0
    assert "hero_mech(" in rsn_shield_syn
    assert "star_fit_board(knight_s_sigil" in rsn_shield_syn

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
        name="Stinkbug",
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
            "stinkbug",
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


def test_synergy_bracket_parsing_and_consumer_only_mana_hygiene() -> None:
    """Encyclopedia bracket tags parse Mana consumers, and consumer-only items never claim Mana production."""
    # Season 6-8 encyclopedia items wrap `[Mana]` in brackets; consumers must be detected.
    for iid in ("codex_of_sins", "drillbot", "spellcap_colony", "hurricane_focus"):
        prof = lookup_item_synergy_profile(iid)
        assert prof is not None, f"Missing synergy profile for {iid}"
        assert "mana" in prof.mechanics_consumed, f"{iid} failed to parse Mana consumer"

    # Consumer-only Shared Mana items must NOT falsely claim Mana production.
    for iid in ("speed_essence", "death_essence", "cleansing_crown", "holy_essence"):
        prof = lookup_item_synergy_profile(iid)
        assert prof is not None
        assert "mana" in prof.mechanics_consumed
        assert "mana" not in prof.mechanics_produced, f"{iid} falsely marked as Mana producer"

    # In Season 8 (v8.1.2), Plaguebringer's Pendant inflicts Poison per Star Plant/Potion/Fungus/Skull
    # and spends Mana to activate Poison; Hot Blooded consumes Burn without producing Burn.
    plague = lookup_item_synergy_profile("plaguebringer_s_pendant")
    assert plague is not None
    assert "poison" in plague.mechanics_consumed
    assert "mana" in plague.mechanics_consumed
    assert "poison" in plague.mechanics_produced
    hot_blooded = lookup_item_synergy_profile("hot_blooded")
    assert hot_blooded is not None
    assert "burn" in hot_blooded.mechanics_consumed
    assert "burn" not in hot_blooded.mechanics_produced

    # Opponent-Mana drain (`Use 3 Mana from opponent`) must not require self-Mana.
    serpent = lookup_item_synergy_profile("serpent_s_tongue")
    assert serpent is not None
    assert "mana" not in serpent.mechanics_consumed

    # Whetstone is excluded from pure star-tag penalties; Pet Trainer's Whistle isolates `pet`.
    whetstone = lookup_item_synergy_profile("whetstone")
    assert whetstone is not None and not whetstone.pure_star_target_tags
    whistle = lookup_item_synergy_profile("pet_trainer_s_whistle")
    assert whistle is not None and whistle.pure_star_target_tags == frozenset({"pet"})

    # Exact 6 zero-Mana heroes verified from catalog.
    zero_mana_heroes = {"fern", "harkon", "hob gang", "ronan", "skara", "zahir"}
    for hid in HERO_PROFILES:
        cap = get_hero_capability_profile(HERO_PROFILES[hid].item_hero_key)
        expected_uses = cap.hero_id not in zero_mana_heroes
        assert cap.uses_mana is expected_uses, f"{hid}: uses_mana={cap.uses_mana}, expected {expected_uses}"

    # Hob Gang key normalization works for both `"hob gang"` and `"hob_gang"`.
    syn_space = score_item_synergy("tactical_blowgun", "Tactical Blowgun", [], hero="hob gang")
    syn_under = score_item_synergy("tactical_blowgun", "Tactical Blowgun", [], hero="hob_gang")
    assert syn_space.hero_delta >= 6.0 and syn_under.hero_delta == syn_space.hero_delta
    syn_pot = score_item_synergy("poison_potion", "Poison Potion", [], hero="hob gang")
    assert syn_pot.hero_delta > 0.0


@pytest.mark.parametrize(
    ("hero", "native_id", "native_name", "native_cat"),
    [
        ("fern", "young_oakheart", "Young Oakheart", "pet"),
        ("harkon", "royal_seax", "Royal Seax", "weapon"),
        ("hob_gang", "tactical_blowgun", "Tactical Blowgun", "weapon"),
        ("ronan", "spiked_shield", "Spiked Shield", "armor"),
        ("skara", "bloody_bandages", "Bloody Bandages", "accessory"),
        ("zahir", "stolen_moment", "Stolen Moment", "accessory"),
    ],
)
def test_zero_mana_heroes_penalize_unused_mana_items_and_boons(
    hero: str, native_id: str, native_name: str, native_cat: str
) -> None:
    """All 6 zero-Mana heroes penalize pure Mana items, suppress Tier-A on Mana casters, and penalize Mana Boons."""
    cat = load_full_catalog()
    native_tip = ItemTooltip(
        name=native_name, category=native_cat, rarity="rare", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    sc_native, _ = score_hero_offer(
        hero,
        native_tip,
        native_id,
        cost=5,
        on_sale=False,
        round_num=6,
        unlocked_cells=30,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=[],
        catalog=cat,
    )
    for iid, name, catg, rar, cost in (
        ("mana_potion", "Mana Potion", "potion", "epic", 7),
        ("amethyst_pendant", "Amethyst Pendant", "accessory", "epic", 7),
        ("traveler_s_hat", "Traveler's Hat", "armor", "common", 3),
        ("night_dahlia", "Night Dahlia", "plant", "rare", 5),
        ("death_essence", "Death Essence", "accessory", "epic", 8),
        ("holy_essence", "Holy Essence", "accessory", "epic", 8),
    ):
        tip = ItemTooltip(name=name, category=catg, rarity=rar, is_bag=False, stamina_cost=0.0, has_craft=True)
        sc, rsn = score_hero_offer(
            hero,
            tip,
            iid,
            cost=cost,
            on_sale=False,
            round_num=6,
            unlocked_cells=30,
            weapons_count=2,
            empty_cells=6,
            board_item_ids=[],
            catalog=cat,
        )
        assert sc < 0.0, f"{hero} should score {iid} negative, got {sc} ({rsn})"
        assert sc < sc_native, f"{hero} native {native_id} ({sc_native}) should beat {iid} ({sc})"

    # Pure Mana casters (`Willow Wand`, `Staff of Wisdom`) must not receive `_UNIVERSAL_TIER_A(+6)`.
    for iid, name, rar, cost in (
        ("willow_wand", "Willow Wand", "rare", 6),
        ("staff_of_wisdom", "Staff of Wisdom", "legendary", 10),
    ):
        tip = ItemTooltip(name=name, category="weapon", rarity=rar, is_bag=False, stamina_cost=0.0, has_craft=True)
        _sc_c, rsn_c = score_hero_offer(
            hero,
            tip,
            iid,
            cost=cost,
            on_sale=False,
            round_num=6,
            unlocked_cells=30,
            weapons_count=2,
            empty_cells=6,
            board_item_ids=[],
            catalog=cat,
        )
        assert "tier_a(+6)" not in rsn_c, f"{hero} still gave tier_a(+6) to {iid}: {rsn_c}"

    # Mana Boons are penalized below neutral text on every zero-Mana hero.
    assert score_hero_boon(hero, "Gain 4 Mana at start of combat") < score_hero_boon(
        hero, "Neutral flavor text"
    )
    assert "mana" not in HERO_PROFILES[hero].boon_keywords


def test_skara_night_dahlia_dead_mana_craft_path_blocked() -> None:
    """Skara holding Water Potion must NOT chase Night Dahlia -> Mana Potion -> Magic Dagger."""
    cat = load_full_catalog()
    cpath = score_craft_path("night_dahlia", ["wooden_club", "water_potion"], cat, hero="skara")
    assert cpath.score_delta == 0.0, f"Dead Mana craft still credited: {cpath}"

    dahlia_tip = ItemTooltip(
        name="Night Dahlia", category="plant", rarity="rare", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    sc, rsn = score_hero_offer(
        "skara",
        dahlia_tip,
        "night_dahlia",
        cost=5,
        on_sale=False,
        round_num=5,
        unlocked_cells=28,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["wooden_club", "water_potion"],
        catalog=cat,
    )
    assert sc < 0.0, f"Skara should reject Night Dahlia: {sc} ({rsn})"
    assert "craft_1step(mana_potion" not in rsn
    assert "unused_mana_prod" in rsn

    # Speed Essence + Death Essence must not trigger false `mech_pair(mana)`.
    death_tip = ItemTooltip(
        name="Death Essence", category="accessory", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    sc_de, rsn_de = score_hero_offer(
        "skara",
        death_tip,
        "death_essence",
        cost=8,
        on_sale=False,
        round_num=7,
        unlocked_cells=32,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["wooden_club", "speed_essence"],
        catalog=cat,
    )
    assert "mech_pair(mana" not in rsn_de
    assert sc_de < 0.0


def test_board_aware_lifting_and_craft_ingredient_exemption() -> None:
    """Board Mana synergy and direct 1-step crafts lift penalties, while 3-ing partial crafts do not."""
    cat = load_full_catalog()

    # Board Mana producer (Bargain of Shared Sorcery) lifts Death Essence penalty on Zahir.
    death_tip = ItemTooltip(
        name="Death Essence", category="accessory", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    sc_no_supply, r_no = score_hero_offer(
        "zahir",
        death_tip,
        "death_essence",
        cost=8,
        on_sale=False,
        round_num=7,
        unlocked_cells=32,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["jambiya"],
        catalog=cat,
    )
    sc_with_supply, r_yes = score_hero_offer(
        "zahir",
        death_tip,
        "death_essence",
        cost=8,
        on_sale=False,
        round_num=7,
        unlocked_cells=32,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["jambiya", "bargain_of_shared_sorcery"],
        catalog=cat,
    )
    assert "unused_mana_cons" in r_no
    assert "unused_mana_cons" not in r_yes
    assert sc_with_supply > sc_no_supply + 12.0

    # Ronan holding Fine Sword waives unused Mana penalty on Amethyst Pendant (both catalog=cat and catalog=None).
    pend_tip = ItemTooltip(
        name="Amethyst Pendant", category="accessory", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    sc_ronan_craft, r_rc = score_hero_offer(
        "ronan",
        pend_tip,
        "amethyst_pendant",
        cost=7,
        on_sale=False,
        round_num=7,
        unlocked_cells=34,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["fine_sword"],
        catalog=cat,
    )
    assert "unused_mana_prod" not in r_rc
    assert sc_ronan_craft > 15.0
    sc_ronan_nocat, r_rnc = score_hero_offer(
        "ronan",
        pend_tip,
        "amethyst_pendant",
        cost=7,
        on_sale=False,
        round_num=7,
        unlocked_cells=34,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["fine_sword"],
        catalog=None,
    )
    assert "unused_mana_prod" not in r_rnc
    assert sc_ronan_nocat > 5.0

    # Mycella holding Fleshcap Cluster crafts Apple Fritter Critter cleanly with Donut.
    donut_tip = ItemTooltip(
        name="Donut", category="food", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    sc_myc_craft, r_mc = score_hero_offer(
        "mycella",
        donut_tip,
        "donut",
        cost=8,
        on_sale=False,
        round_num=7,
        unlocked_cells=34,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=["fleshcap_cluster", "walkermelon"],
        catalog=cat,
    )
    assert "craft_1step(apple_fritter_critter" in r_mc
    assert "unused_star_tag" not in r_mc
    assert sc_myc_craft > 20.0

    # Partial 3-ingredient craft (`Speed Essence` + `Fine Sword` missing `Whetstone`) must NOT waive penalty.
    speed_tip = ItemTooltip(
        name="Speed Essence", category="accessory", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    _sc_sp, r_sp = score_hero_offer(
        "skara",
        speed_tip,
        "speed_essence",
        cost=8,
        on_sale=False,
        round_num=7,
        unlocked_cells=32,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["fine_sword"],
        catalog=cat,
    )
    assert "partial_unused_mana(-5.0)" in r_sp


def test_heavy_vs_light_mana_heroes_mana_battery_scoring() -> None:
    """Heavy-Mana heroes get 0 penalty on Mana Potion/Amethyst Pendant; light-Mana heroes soften without a board sink."""
    for heavy in ("chana", "tink", "sage", "mycella", "buzz", "celeste", "maximus"):
        for iid, label in (("mana_potion", "Mana Potion"), ("amethyst_pendant", "Amethyst Pendant")):
            pen, rsns = evaluate_unused_benefit_penalty(iid, label, [], hero=heavy)
            assert pen == 0.0, f"{heavy} should not penalize {iid}: {pen} ({rsns})"

    pen_no_sink, rsns_no = evaluate_unused_benefit_penalty("mana_potion", "Mana Potion", [], hero="nymphedora")
    pen_with_sink, rsns_yes = evaluate_unused_benefit_penalty(
        "mana_potion", "Mana Potion", ["sniper_scope"], hero="nymphedora"
    )
    assert pen_no_sink == -5.0 and "no_board_mana_sink(-5.0)" in rsns_no
    assert pen_with_sink == 0.0 and not rsns_yes

    # Celestial Teapot self-produces its Mana and stays unpenalized across all heroes.
    for hero in ("ronan", "skara", "zahir", "chana", "mycella"):
        tp_pen, tp_rsns = evaluate_unused_benefit_penalty("celestial_teapot", "Celestial Teapot", [], hero=hero)
        assert tp_pen == 0.0 and not tp_rsns


def test_unused_star_tags_non_mana_payoffs_and_relics() -> None:
    """Pure star-tag items, non-Mana payoffs, and dead Relics are penalized while staples stay safe."""
    cat = load_full_catalog()

    # Donut penalized on non-Food heroes when 0 Food on board, lifted when Food on board.
    donut_tip = ItemTooltip(
        name="Donut", category="food", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    for hero in ("ronan", "skara", "dorf", "celeste", "tink"):
        sc_no, r_no = score_hero_offer(
            hero,
            donut_tip,
            "donut",
            cost=7,
            on_sale=False,
            round_num=6,
            unlocked_cells=30,
            weapons_count=2,
            empty_cells=6,
            board_item_ids=[],
            catalog=cat,
        )
        assert sc_no < 0.0, f"{hero} should reject standalone Donut: {sc_no} ({r_no})"
        assert "unused_star_tag(food,-12.0)" in r_no
    sc_with_food, r_food = score_hero_offer(
        "skara",
        donut_tip,
        "donut",
        cost=7,
        on_sale=False,
        round_num=6,
        unlocked_cells=30,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["banana"],
        catalog=cat,
    )
    assert "unused_star_tag(food" not in r_food
    assert sc_with_food > 0.0

    # Pet Collar penalized on Skara (0 class Pets), Ancient Vessel on Maximus (0 class Plants).
    collar_tip = ItemTooltip(
        name="Pet Collar", category="accessory", rarity="legendary", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    sc_collar, r_collar = score_hero_offer(
        "skara",
        collar_tip,
        "pet_collar",
        cost=9,
        on_sale=False,
        round_num=7,
        unlocked_cells=32,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=["wooden_club"],
        catalog=cat,
    )
    assert sc_collar < 0.0 and "unused_star_tag(pet,-12.0)" in r_collar

    # Ancient Vessel targets Plant/Skull in v8.1.2; penalized on Dorf (0 class Plants & 0 class Skulls).
    vessel_tip = ItemTooltip(
        name="Ancient Vessel", category="accessory", rarity="mythic", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    _sc_vessel, r_vessel = score_hero_offer(
        "dorf",
        vessel_tip,
        "ancient_vessel",
        cost=11,
        on_sale=False,
        round_num=8,
        unlocked_cells=34,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=[],
        catalog=cat,
    )
    assert "unused_star_tag(plant,-12.0)" in r_vessel

    # Non-self-producing mechanic payoffs: Hot Blooded (Burn) on Mycella, Toxic Symbiosis (Poison) on Skara.
    hb_pen, hb_rsns = evaluate_unused_benefit_penalty("hot_blooded", "Hot Blooded", [], hero="mycella")
    assert hb_pen == -9.0 and "unused_mech_cons(burn,-9.0)" in hb_rsns

    hot_tip = ItemTooltip(
        name="Hot Blooded", category="accessory", rarity="relic", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    _sc_hot, r_hot = score_hero_offer(
        "mycella",
        hot_tip,
        "hot_blooded",
        cost=8,
        on_sale=False,
        round_num=8,
        unlocked_cells=34,
        weapons_count=1,
        empty_cells=6,
        board_item_ids=[],
        catalog=cat,
    )
    assert "unused_mech_cons(burn,-9.0)" in r_hot

    toxic_tip = ItemTooltip(
        name="Toxic Symbiosis", category="accessory", rarity="relic", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    _sc_tox, r_tox = score_hero_offer(
        "skara",
        toxic_tip,
        "toxic_symbiosis",
        cost=8,
        on_sale=False,
        round_num=8,
        unlocked_cells=34,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=[],
        catalog=cat,
    )
    assert "unused_mech_cons(poison,-9.0)" in r_tox

    # Opponent-buff scaling (`Per Regeneration on opponent`) on Axe of Abraxas must NOT falsely penalize non-Regen heroes.
    axe_pen, axe_rsns = evaluate_unused_benefit_penalty("axe_of_abraxas", "Axe of Abraxas", [], hero="nymphedora")
    assert axe_pen == 0.0 and not axe_rsns

    # Relic scoring: dead Relics downgraded below Gambler's Dice on mismatched heroes, high on matching heroes.
    assert score_hero_relic_or_unique("tink", "Exhaustion Stone Relic") < 0.0
    assert score_hero_relic_or_unique("nymphedora", "Exhaustion Stone Relic") > 4.0
    assert score_hero_relic_or_unique("mycella", "Mega Strike Jewel Relic") < 0.0
    assert score_hero_relic_or_unique("skara", "Mega Strike Jewel Relic") > 4.0
    assert score_hero_relic_or_unique("ronan", "Gambler's Dice Relic") >= 5.0
    assert score_hero_relic_or_unique("ronan", "Arcane Crystal Relic Gain 1 Mana and 5 Armor") < score_hero_relic_or_unique(
        "ronan", "Gambler's Dice Relic"
    )
    assert score_hero_relic_or_unique(
        "skara",
        "Pet Trainer's Whistle Relic Gain 1 Luck per Star Pet On Star Melee Weapon hit 20% chance all Star Pet gain +1 Damage",
    ) < score_hero_relic_or_unique("skara", "Gambler's Dice Relic")
    # Board-aware Relic/Unique scoring & hard <=1 Relic / <=1 Round-8 Unique enforcement via synergy_engine.
    assert score_hero_relic_or_unique(
        "ronan",
        "Spinegrowth Signet Relic",
        board_items=["spiked_shield", "thornwall"],
        locked_relic_id="gambler_s_dice",
    ) == -25.0
    assert score_hero_relic_or_unique(
        "ronan",
        "Knight's Blessing Unique",
        board_items=["spiked_shield", "thornwall"],
        locked_relic_id="spinegrowth_signet",
    ) > 0.0

    # Hyphenated Relic/Unique names normalize and match with word boundaries.
    lookup = _get_relic_unique_lookup()
    for card_name, expected_id in (
        ("Proto-Golem Unique", "proto_golem"),
        ("Six-Spoke Ship's Wheel Unique", "six_spoke_ship_s_wheel"),
    ):
        norm_txt = _norm_relic_text(card_name)
        matched = next((rid for pat, rid in lookup if pat.search(norm_txt)), None)
        assert matched == expected_id, f"{card_name!r} resolved to {matched!r}, expected {expected_id!r}"
