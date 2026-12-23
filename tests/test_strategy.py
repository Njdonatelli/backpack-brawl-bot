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

    # Broom is rejected from R1 onward (causes early stamina starvation without sustain);
    # real stamina weapons still beat bags when weapons_count < 2.
    broom_tip = ItemTooltip(
        name="Broom",
        category="weapon",
        rarity="common",
        is_bag=False,
        stamina_cost=1.0,
        has_craft=False,
    )
    broom_r1_sc, _ = score_ronan_offer(
        broom_tip, "broom", cost=3, on_sale=False, round_num=1,
        unlocked_cells=16, weapons_count=1, empty_cells=4,
    )
    assert broom_r1_sc < 0
    broom_late_sc, _ = score_ronan_offer(
        broom_tip, "broom", cost=3, on_sale=False, round_num=4,
        unlocked_cells=28, weapons_count=2, empty_cells=4,
    )
    assert broom_late_sc < 0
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

    assert ENOCH_TARGET_BAG_CELLS == 52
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
    # Still gets full +28 bag expansion bonus at 32 cells (<48) in round 12 (<=14)
    bag_sc, bag_reason = score_enoch_offer(
        bag_tip, "bag_of_lost_souls", cost=7, on_sale=False, round_num=12,
        unlocked_cells=32, weapons_count=2, empty_cells=4,
    )
    assert "bag_expansion(+28)" in bag_reason
    assert bag_sc > 30.0

    # Stamina overdraft beyond 1.35x regen incurs -8.0 penalty on non-scythe weapons when >=2 weapons
    axe = ItemTooltip(
        name="Battle Axe",
        category="weapon",
        rarity="rare",
        is_bag=False,
        stamina_cost=1.5,
        has_craft=False,
    )
    sc_ok, _ = score_enoch_offer(
        axe, "battle_axe", cost=6, on_sale=False, round_num=6,
        unlocked_cells=24, weapons_count=2, empty_cells=4,
        stamina_demand_per_sec=0.5, stamina_regen=1.15,
    )
    sc_over, reason_over = score_enoch_offer(
        axe, "battle_axe", cost=6, on_sale=False, round_num=6,
        unlocked_cells=24, weapons_count=2, empty_cells=4,
        stamina_demand_per_sec=1.4, stamina_regen=1.15,
    )
    assert "stamina_overdraft" in reason_over
    assert abs(sc_over - (sc_ok - 8.0)) < 1e-6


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


def test_rarecroqs_ronan_upgrades() -> None:
    """Verify RareCroqs 15-0 Ronan learnings: unblocked items, boons, belted stamina, Hero Bag, hammer gate."""
    import numpy as np

    from backpack_brawl_bot.automation.actions import BackpackShopTurnAction
    from backpack_brawl_bot.automation.controller import DryRunController
    from backpack_brawl_bot.models import load_full_catalog
    from backpack_brawl_bot.solver.placement import PlacementSolver
    from backpack_brawl_bot.solver.synergy import detect_build_arc
    from backpack_brawl_bot.state import PersistentBoardTracker
    from backpack_brawl_bot.vision import BoardRecognizer, TemplateLibrary

    cat = load_full_catalog()

    # 1. Previously rejected winning items now score positively
    wc_tip = ItemTooltip(
        name="Wing Clipper", category="weapon", rarity="epic", is_bag=False, stamina_cost=1.0, has_craft=False
    )
    wc_sc, _ = score_ronan_offer(
        wc_tip, "wing_clipper", cost=11, on_sale=False, round_num=10,
        unlocked_cells=36, weapons_count=2, empty_cells=6,
        board_item_ids=["vanguard_belt", "stamina_potion", "knight_s_aegis"], catalog=cat,
    )
    assert wc_sc > 10.0

    wp_tip = ItemTooltip(
        name="Water Potion", category="potion", rarity="common", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    wp_sc, _ = score_ronan_offer(
        wp_tip, "water_potion", cost=3, on_sale=False, round_num=3,
        unlocked_cells=20, weapons_count=2, empty_cells=6,
    )
    assert wp_sc > 10.0

    se_tip = ItemTooltip(
        name="Speed Essence", category="accessory", rarity="epic", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    se_sc, se_rsn = score_ronan_offer(
        se_tip, "speed_essence", cost=8, on_sale=False, round_num=8,
        unlocked_cells=32, weapons_count=2, empty_cells=6,
        board_item_ids=["knight_s_aegis", "cactus"], catalog=cat,
    )
    assert se_sc > 10.0
    assert "speed_essence_shield" in se_rsn

    hp_tip = ItemTooltip(
        name="Health Potion", category="potion", rarity="uncommon", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    sp_tip = ItemTooltip(
        name="Stamina Potion", category="potion", rarity="uncommon", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    hp_sc, _ = score_ronan_offer(
        hp_tip, "health_potion", cost=4, on_sale=False, round_num=5,
        unlocked_cells=28, weapons_count=2, empty_cells=6,
    )
    sp_sc, _ = score_ronan_offer(
        sp_tip, "stamina_potion", cost=4, on_sale=False, round_num=5,
        unlocked_cells=28, weapons_count=2, empty_cells=6,
    )
    assert sp_sc > hp_sc + 12.0

    # 2. Boon scoring prefers Spirit of Heistmas & Sticky Fingers over traps
    assert score_ronan_boon("The Spirit of Heistmas") > score_ronan_boon("Gambler's Fortitude")
    assert score_ronan_boon("Sticky Fingers") > score_ronan_boon("Wrap It Up")

    # 3. Belted Stamina Potion + Heavenly Skull boosts effective stamina regen
    arc_plain = detect_build_arc(["wooden_sword", "cactus"], catalog=cat, round_num=8)
    arc_belted = detect_build_arc(
        ["wooden_sword", "vanguard_belt", "tenacity_potion", "heavenly_skull"], catalog=cat, round_num=8
    )
    assert arc_belted.effective_stamina_regen >= arc_plain.effective_stamina_regen + 1.1

    # 4. Ronan Hero Bag pulls Cactus inside Hero Bag cells (rows 2..3, cols 4..6)
    tracker = PersistentBoardTracker.for_hero("ronan", cat, live_start=True)
    grid = tracker.to_game_state().grid
    grid.placed_items.clear()
    grid.storage_items = ["cactus"]
    sol = PlacementSolver().solve(grid, cat)
    assert len(sol.placements) == 1
    assert (sol.placements[0].origin.row, sol.placements[0].origin.col) in grid.bag_bonuses

    # 5. Crafting Hammer saves 5g when lives >= 4 before R13
    cal = load_calibration()
    lit_frame = np.full((2400, 1080, 3), 85, dtype=np.uint8)
    roi = cal.buttons["crafting_hammer"]
    lit_frame[roi.y : roi.y + roi.height, roi.x : roi.x + roi.width] = (20, 165, 245)
    ctrl = DryRunController(frames=[lit_frame])
    rec = BoardRecognizer(cal=cal, templates=TemplateLibrary(), catalog=cat)
    action = BackpackShopTurnAction(
        recognizer=rec, catalog=cat, calibration=cal, controller=ctrl, settle_delay_s=0.0, hero="ronan"
    )
    ops: list[dict[str, object]] = []
    ok_hi, cost_hi = action._try_use_crafting_hammer(
        lit_frame, cal, gold=10, round_num=7, lives=5, has_planned_craft=True, executed_ops=ops
    )
    assert ok_hi is False and cost_hi == 0
    ok_lo, cost_lo = action._try_use_crafting_hammer(
        lit_frame, cal, gold=10, round_num=7, lives=3, has_planned_craft=True, executed_ops=ops
    )
    assert ok_lo is True and cost_lo == 5


def test_v0944_endgame_carry_upgrade_not_overdraft_blocked() -> None:
    """Verify R8+ Legendary/Mythic & Rare+ upgrades over cheap early weapons pass with >=1 sustain."""
    from backpack_brawl_bot.models import load_full_catalog

    cat = load_full_catalog()
    board_with_banana = ["fanged_axe", "fanged_axe", "wooden_buckler", "banana", "leather_armor"]
    board_no_sustain = ["fanged_axe", "fanged_axe", "wooden_buckler", "leather_armor"]

    lance_tip = ItemTooltip(
        name="Tournament Lance",
        category="weapon",
        rarity="rare",
        is_bag=False,
        stamina_cost=1.5,
        has_craft=False,
    )
    soul_tip = ItemTooltip(
        name="Soulstealer",
        category="weapon",
        rarity="mythic",
        is_bag=False,
        stamina_cost=1.6,
        has_craft=False,
    )

    sc_lance, rsn_lance = score_ronan_offer(
        lance_tip,
        "tournament_lance",
        cost=7,
        on_sale=False,
        round_num=11,
        unlocked_cells=44,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=board_with_banana,
        catalog=cat,
        gold=24,
    )
    assert sc_lance > 15.0, rsn_lance
    assert "stamina_overdraft" not in rsn_lance

    sc_soul, rsn_soul = score_ronan_offer(
        soul_tip,
        "soulstealer",
        cost=14,
        on_sale=False,
        round_num=12,
        unlocked_cells=48,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=board_with_banana,
        catalog=cat,
        gold=31,
    )
    assert sc_soul > 15.0, rsn_soul
    assert "stamina_overdraft" not in rsn_soul

    # Zero sustain at R11 must still enforce the hard stamina overdraft ceiling!
    sc_dry, rsn_dry = score_ronan_offer(
        lance_tip,
        "tournament_lance",
        cost=7,
        on_sale=False,
        round_num=11,
        unlocked_cells=44,
        weapons_count=2,
        empty_cells=6,
        board_item_ids=board_no_sustain,
        catalog=cat,
        gold=24,
    )
    assert sc_dry <= -14.0, rsn_dry
    assert "stamina" in rsn_dry or "cap" in rsn_dry, rsn_dry


def test_enoch_nick_feedback_tuning_rules() -> None:
    """Verify Nick's 27 live Enoch rules: Scythe > Dagger, no Bananas, Medium Bags to 52, Hero Bag wrap."""
    from backpack_brawl_bot.automation.board_geometry import _bag_candidate_targets, _cell_center
    from backpack_brawl_bot.automation.user_feedback import build_item_directives
    from backpack_brawl_bot.models import Coord, load_full_catalog
    from backpack_brawl_bot.solver.enoch_strategy import score_enoch_offer
    from backpack_brawl_bot.solver.hero_policy import (
        ENOCH_POLICY,
        get_hero_policy,
        validate_hero_policy,
    )

    cat = load_full_catalog()
    assert get_hero_policy("enoch") is ENOCH_POLICY
    assert validate_hero_policy(ENOCH_POLICY, cat) == []
    assert ENOCH_POLICY.is_junk_board("Banana") is True
    assert ENOCH_POLICY.is_protected_board("Banana") is False

    # 1. Scythe line crushes plain Dagger even when weapons_count >= 2
    sickle_tip = ItemTooltip(
        name="Simple Sickle", category="weapon", rarity="common", is_bag=False, stamina_cost=1.0, has_craft=True
    )
    dagger_tip = ItemTooltip(
        name="Dagger", category="weapon", rarity="rare", is_bag=False, stamina_cost=0.0, has_craft=True
    )
    sc_sickle, rsn_sickle = score_enoch_offer(
        sickle_tip, "simple_sickle", cost=4, on_sale=False, round_num=6,
        unlocked_cells=36, weapons_count=2, empty_cells=4,
        board_item_ids=["simple_sickle", "harvest_pumpkin"], catalog=cat,
    )
    sc_dagger, rsn_dagger = score_enoch_offer(
        dagger_tip, "dagger", cost=4, on_sale=False, round_num=6,
        unlocked_cells=36, weapons_count=2, empty_cells=4,
        board_item_ids=["simple_sickle", "harvest_pumpkin"], catalog=cat,
    )
    assert sc_sickle > sc_dagger + 25.0, f"sickle={sc_sickle} ({rsn_sickle}) vs dagger={sc_dagger} ({rsn_dagger})"

    # 2. Banana and OCR typo 'Witd Rose' hard-rejected on Enoch; hero-scoped feedback preserves Ronan Banana
    ban_tip = ItemTooltip(name="Banana", category="accessory", rarity="common", is_bag=False, stamina_cost=0.0, has_craft=True)
    rose_tip = ItemTooltip(name="Witd Rose", category="accessory", rarity="common", is_bag=False, stamina_cost=0.0, has_craft=False)
    sc_ban, _ = score_enoch_offer(ban_tip, "banana", cost=3, on_sale=False, round_num=4, unlocked_cells=28, weapons_count=1, empty_cells=5)
    sc_rose, _ = score_enoch_offer(rose_tip, None, cost=3, on_sale=False, round_num=4, unlocked_cells=28, weapons_count=1, empty_cells=5)
    assert sc_ban == -20.0
    assert sc_rose == -20.0

    dirs = build_item_directives([{"kind": "avoid", "text": "Enoch does not need bananas", "item": "Enoch does not need bananas"}])
    assert dirs.delta_for("Banana", hero="enoch")[0] < 0
    assert dirs.delta_for("Banana", hero="ronan")[0] == 0.0

    # 3. Medium Bag stays high priority past 40 unlocked cells + Clover combines with Poison Apple
    bag_tip = ItemTooltip(name="Medium Bag", category="bag", rarity="common", is_bag=True, stamina_cost=0.0, has_craft=False)
    sc_bag, rsn_bag = score_enoch_offer(bag_tip, "medium_bag", cost=3, on_sale=False, round_num=8, unlocked_cells=42, weapons_count=2, empty_cells=2)
    assert sc_bag > 30.0, rsn_bag
    assert "medium_bag_value" in rsn_bag

    clov_tip = ItemTooltip(name="Lucky Clover", category="accessory", rarity="uncommon", is_bag=False, stamina_cost=0.0, has_craft=True)
    sc_clov, rsn_clov = score_enoch_offer(
        clov_tip, "lucky_clover", cost=3, on_sale=True, round_num=5, unlocked_cells=32, weapons_count=1, empty_cells=6,
        board_item_ids=["poison_apple", "simple_sickle"], catalog=cat,
    )
    assert "clover_poison_apple_craft(+18)" in rsn_clov
    assert "sale(+7.5)" in rsn_clov
    assert sc_clov > 50.0

    # 4. New 2x2 bags prioritize wrapping around the Character-Specific Hero Bag (rows 2..3, cols 4..6)
    cal = load_calibration()
    mask = [[False for _ in range(9)] for _ in range(6)]
    for r in (2, 3):
        for c in (2, 3, 4, 5, 6):
            mask[r][c] = True
    targs = _bag_candidate_targets(cal, mask, min_w=2, min_h=2)
    assert targs
    tx, ty = targs[0]
    # Top/bottom/right adjacent to Hero Bag (cols 4..6): x must be near cols 4..7, NOT far left col 0..1!
    c3_x, _ = _cell_center(cal, Coord(row=0, col=3))
    assert tx >= c3_x, f"Expected first 2x2 bag near Hero Bag perimeter (>=x={c3_x}), got ({tx}, {ty})"


def test_milestone1_enoch_hero_and_item_synergy() -> None:
    from backpack_brawl_bot.models import load_catalog
    from backpack_brawl_bot.solver.enoch_strategy import score_enoch_offer
    from backpack_brawl_bot.solver.synergy import (
        detect_build_arc,
        load_wiki_synergy_index,
        score_item_synergy,
    )
    from backpack_brawl_bot.vision.tooltip import ItemTooltip

    idx = load_wiki_synergy_index()
    assert len(idx) >= 500
    # In Season 8 (v8.1.2), Graveyard Soil targets Star Melee / Ranged / Pet (matching Simple Sickle).
    assert {"melee", "ranged", "pet"}.issubset(idx["graveyard_soil"].star_target_tags)
    assert "pet" in idx["bat_visor"].star_target_tags
    assert "soul_trapper" in idx["simple_sickle"].types

    # Enoch archetype detection distinguishes soul_scythe and pet_swarm
    arc_soul = detect_build_arc(
        ["simple_sickle", "grim_scythe", "graveyard_soil"], hero="enoch", round_num=4
    )
    assert arc_soul.arc == "soul_scythe"
    arc_pet = detect_build_arc(
        ["black_cat", "haunted_bat", "all_seeing_bat"], hero="enoch", round_num=5
    )
    assert arc_pet.arc == "pet_swarm"

    # Item-to-item star matching: Graveyard Soil wants Simple Sickle; Bat Visor wants Black Cat
    syn_soil_hit = score_item_synergy(
        "graveyard_soil", "Graveyard Soil", ["simple_sickle"], hero="enoch", round_num=3
    )
    syn_soil_empty = score_item_synergy(
        "graveyard_soil", "Graveyard Soil", [], hero="enoch", round_num=3
    )
    assert syn_soil_hit.star_delta >= 3.0
    assert "simple_sickle" in syn_soil_hit.matched_stars
    assert syn_soil_hit.total >= syn_soil_empty.total + 3.0

    syn_visor_pet = score_item_synergy(
        "bat_visor", "Bat Visor", ["black_cat", "haunted_bat"], hero="enoch", round_num=5
    )
    syn_visor_none = score_item_synergy(
        "bat_visor", "Bat Visor", ["sash"], hero="enoch", round_num=5
    )
    assert syn_visor_pet.star_delta >= 6.0
    assert syn_visor_none.star_delta == 0.0
    assert syn_visor_pet.total > syn_visor_none.total + 5.0

    # Blind craft(+12) is gone: off-class common filler with has_craft=True is rejected (< 0)
    cat = load_catalog()
    board = ["simple_sickle", "harvest_pumpkin", "eyeball"]
    for name, iid, catg, cost in (
        ("Sash", "sash", "accessory", 3),
        ("Traveler's Hat", "traveler_s_hat", "armor", 3),
        ("Nightshade", "nightshade", "accessory", 2),
    ):
        tip = ItemTooltip(
            name=name,
            category=catg,
            rarity="common",
            is_bag=False,
            stamina_cost=0.0,
            has_craft=True,
        )
        sc, rsn = score_enoch_offer(
            tip,
            iid,
            cost=cost,
            on_sale=False,
            round_num=3,
            unlocked_cells=28,
            weapons_count=1,
            empty_cells=5,
            board_item_ids=board,
            catalog=cat,
        )
        assert sc < 0.0, f"{name} should be rejected, got {sc} ({rsn})"

    # Hero-synergistic Enoch items decisively outrank off-class filler
    soil_tip = ItemTooltip(
        name="Graveyard Soil",
        category="accessory",
        rarity="rare",
        is_bag=False,
        stamina_cost=0.0,
        has_craft=True,
    )
    sc_soil, rsn_soil = score_enoch_offer(
        soil_tip,
        "graveyard_soil",
        cost=4,
        on_sale=False,
        round_num=3,
        unlocked_cells=28,
        weapons_count=1,
        empty_cells=5,
        board_item_ids=board,
        catalog=cat,
    )
    assert sc_soil > 25.0, rsn_soil
    assert "stars_want_board(simple_sickle" in rsn_soil
