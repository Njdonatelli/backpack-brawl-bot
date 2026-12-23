"""Regression tests for Sprint 1-3 video-intelligence and random-hero upgrades."""

from __future__ import annotations

from backpack_brawl_bot.automation.turn_phases import ObservedBoard, ScoredOffer, ShopPlanner
from backpack_brawl_bot.automation.upgrade_swap import _protected_instances
from backpack_brawl_bot.models import Coord, GridState, PlacedItem, load_full_catalog
from backpack_brawl_bot.solver.board_ev import evaluate_board
from backpack_brawl_bot.solver.hero_policy import get_hero_policy
from backpack_brawl_bot.solver.hero_strategy import (
    score_hero_offer,
    score_hero_relic_or_unique,
)
from backpack_brawl_bot.solver.placement import PlacementSolver
from backpack_brawl_bot.state import TrackedItem
from backpack_brawl_bot.vision.tooltip import ItemTooltip


def test_catalog_hero_uniques_not_mislabeled_common() -> None:
    """Verified Hero Uniques across pending campaign heroes must never revert to rarity=common."""
    catalog = load_full_catalog()
    expected_uniques = (
        "fungalmancer_focus",
        "fleshfeeder_slug",
        "inkblood_croaker",
        "mindcap_crown",
        "spellcap_colony",
        "gladiatrix_girdle",
        "rudis",
        "sponsor_s_banner",
        "retiarius_net",
        "dark_iron_anvil",
        "forgemaster_s_tongs",
        "grandma_s_dusty_blast_box",
        "bombus",
        "buzzing_bungalow",
        "bat_visor",
        "bloodsucker_s_visage",
        "iceburn_scepter",
    )
    for iid in expected_uniques:
        assert iid in catalog.items, f"Missing item {iid}"
        assert catalog.items[iid].rarity.lower() == "unique", f"{iid} has rarity={catalog.items[iid].rarity}"


def test_celestial_teapot_not_hard_banned_anywhere() -> None:
    """Celestial Teapot must not be hard-banned across default, Ronan, Dorf, or generic heroes."""
    catalog = load_full_catalog()
    tip = ItemTooltip(
        name="Celestial Teapot", rarity="epic", category="accessory", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    for hero in ("ronan", "dorf", "buzz", "skara", "mycella", "chana", "pepper"):
        policy = get_hero_policy(hero)
        assert not policy.is_avoid_always("Celestial Teapot"), f"{hero} still hard-bans teapot in policy"
        sc, reason = score_hero_offer(
            hero,
            tip,
            "celestial_teapot",
            cost=9,
            on_sale=False,
            round_num=8,
            unlocked_cells=32,
            weapons_count=2,
            empty_cells=6,
            catalog=catalog,
        )
        assert "avoid_always" not in reason, f"{hero} still rejects teapot in hero_strategy: {reason}"
        assert sc > -10.0


def test_relic_scorer_boosts_gamblers_dice_and_penalizes_traps() -> None:
    """Relic scorer must value Gambler's Dice positively and penalize Dorf/Buzz traps."""
    dice_sc = score_hero_relic_or_unique("ronan", "Gambler's Dice Relic +50% rarity upgrade on reroll")
    assert dice_sc >= 5.0
    bellows_sc = score_hero_relic_or_unique("dorf", "Blast Furnace Bellows Unique")
    assert bellows_sc < 0.0
    frostwing_sc = score_hero_relic_or_unique("buzz", "Frostwing Unique")
    assert frostwing_sc < 0.0


def test_skara_rock_allowed_and_early_clover_deferred() -> None:
    """Skara needs Rocks for Bonebreaker's Bludgeon and defers Lucky Clover in R1-R7."""
    catalog = load_full_catalog()
    skara_pol = get_hero_policy("skara")
    assert not skara_pol.is_junk_shop("Rock")
    assert not skara_pol.is_disposable_starter_weapon("Wooden Club")

    clover_tip = ItemTooltip(
        name="Lucky Clover", rarity="common", category="accessory", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    sc_r2, r_r2 = score_hero_offer(
        "skara", clover_tip, "lucky_clover", 2, False, 2, 16, 2, 6, catalog=catalog
    )
    sc_r9, r_r9 = score_hero_offer(
        "skara", clover_tip, "lucky_clover", 2, False, 9, 36, 2, 6, catalog=catalog
    )
    assert "skara_defer_early_clover" in r_r2
    assert "skara_defer_early_clover" not in r_r9
    assert sc_r9 > sc_r2


def test_mycella_fungal_hat_penalizes_cleansing_crown() -> None:
    """Mycella running Fungal Hat/Sporeweaver's Hat must penalize Cleansing Crown."""
    catalog = load_full_catalog()
    crown_tip = ItemTooltip(
        name="Cleansing Crown", rarity="epic", category="armor", is_bag=False, stamina_cost=0.0, has_craft=False
    )
    _sc, reason = score_hero_offer(
        "mycella",
        crown_tip,
        "cleansing_crown",
        8,
        False,
        11,
        40,
        1,
        6,
        board_item_ids=["sporeweaver_s_hat", "walkermelon"],
        catalog=catalog,
    )
    assert "mycella_fungal_hat_anti_cleanse" in reason


def test_board_ev_food_diversity_and_econ_decay() -> None:
    """Distinct food types outscore duplicate foods; early econ generators decay by R14."""
    catalog = load_full_catalog()
    ev_dup = evaluate_board(["potato", "potato", "potato"], catalog, hero="pepper", round_num=4, unlocked_cells=24)
    ev_div = evaluate_board(["potato", "watermelon", "donut"], catalog, hero="pepper", round_num=4, unlocked_cells=24)
    assert ev_div.mechanic_synergy_ev > ev_dup.mechanic_synergy_ev

    ev_early = evaluate_board(["cauldron"], catalog, hero="mycella", round_num=3, unlocked_cells=20)
    ev_late = evaluate_board(["cauldron"], catalog, hero="mycella", round_num=14, unlocked_cells=40)
    assert ev_early.mechanic_synergy_ev > ev_late.mechanic_synergy_ev + 4.0


def test_upgrade_swap_liquidates_tempo_relic_at_r13_and_allows_0_weapon_pivot() -> None:
    """Tempo Relics unlock for R13+ swap, and verified R14+ high-tier boards allow 0-weapon pivots."""
    catalog = load_full_catalog()
    placed = [
        TrackedItem(instance_id="w1", item_id="wooden_sword", origin=Coord(row=0, col=0), acquired_round=1, source="starter"),
        TrackedItem(instance_id="r1", item_id="rat_king_s_crown", origin=Coord(row=0, col=2), acquired_round=5, source="relic"),
        *[
            TrackedItem(instance_id=f"f{i}", item_id="donut", origin=Coord(row=1 + i // 4, col=i % 4), acquired_round=4, source="shop")
            for i in range(7)
        ],
    ]
    prot_r8 = _protected_instances(placed, catalog, round_num=8)
    assert "r1" in prot_r8
    assert "w1" in prot_r8

    prot_r13 = _protected_instances(placed, catalog, round_num=13)
    assert "r1" not in prot_r13
    assert "w1" in prot_r13

    prot_r14 = _protected_instances(placed, catalog, round_num=14)
    assert "r1" not in prot_r14
    assert "w1" not in prot_r14


def test_shop_planner_banishes_obsolete_leather_bag_and_respects_lock_reroll_floor() -> None:
    """Late-game obsolete Leather Bag is banishable and locked slots raise reroll floor."""
    planner = ShopPlanner(hero="mycella")
    obs = ObservedBoard(
        gold=8,
        round_num=10,
        board_item_ids=("walkermelon",),
        unlocked_cells=40,
        occupied_cells=frozenset(Coord(row=r, col=c) for r in range(5) for c in range(8) if (r, c) != (0, 0)),
        empty_cells=(Coord(row=0, col=0),),
        storage_items=(),
        weapons_count=1,
        stamina_demand_per_sec=0.5,
        stamina_regen=1.05,
    )
    bag_offer = ScoredOffer(
        slot_index=0,
        item_id="leather_bag",
        label="Leather Bag",
        score=-12.0,
        cost=4,
        rarity="common",
        is_bag=True,
        reason="enough_bag_space",
    )
    step = planner.plan_step(obs, [bag_offer], can_lock=False, can_banish=True, max_rerolls=2)
    assert step.action == "banish"
    assert step.slot_index == 0

    # Unaffordable bag lock on small board uses integer unlocked_cells cleanly (no TypeError).
    obs_small = ObservedBoard(
        gold=1,
        round_num=3,
        board_item_ids=("walkermelon",),
        unlocked_cells=18,
        occupied_cells=frozenset(),
        empty_cells=(Coord(row=0, col=0),),
        storage_items=(),
        weapons_count=1,
        stamina_demand_per_sec=0.5,
        stamina_regen=1.05,
    )
    good_bag = ScoredOffer(
        slot_index=1,
        item_id="fanny_pack",
        label="Fanny Pack",
        score=20.0,
        cost=5,
        rarity="rare",
        is_bag=True,
        reason="bag_expansion",
    )
    step_lock_bag = planner.plan_step(obs_small, [good_bag], can_lock=True, can_banish=False, max_rerolls=0)
    assert step_lock_bag.action == "lock"
    assert step_lock_bag.slot_index == 1

    # With 3 locked labels, reroll is suppressed.
    step_rr = planner.plan_step(
        obs,
        [],
        can_lock=False,
        can_banish=False,
        max_rerolls=3,
        already_locked_labels=("a", "b", "c"),
    )
    assert step_rr.action == "fight"


def test_placement_stacks_two_separate_fanny_packs() -> None:
    """Straddling two separate Fanny Packs must score higher than touching only one."""
    catalog = load_full_catalog()
    mask = [[True] * 5 for _ in range(4)]
    # Two non-adjacent Fanny Pack cells at (0,0) and (0,2) so a 1x4 weapon (errant_lance) straddles BOTH.
    fanny_tags = ("weapon", "accessory", "armor", "food", "pet", "potion", "tool")
    grid_two = GridState(
        rows=4,
        cols=5,
        unlocked_mask=mask,
        placed_items=[PlacedItem(instance_id="w1", item_id="errant_lance", origin=Coord(row=0, col=0))],
        bag_bonuses={(0, 0): (fanny_tags, 3.5), (0, 2): (fanny_tags, 3.5)},
    )
    grid_one = GridState(
        rows=4,
        cols=5,
        unlocked_mask=mask,
        placed_items=[PlacedItem(instance_id="w1", item_id="errant_lance", origin=Coord(row=0, col=0))],
        bag_bonuses={(0, 0): (fanny_tags, 3.5)},
    )
    sol_two = PlacementSolver(time_limit_s=1.0).solve(grid_two, catalog)
    sol_one = PlacementSolver(time_limit_s=1.0).solve(grid_one, catalog)
    assert sol_two.objective_value > sol_one.objective_value + 3.0
